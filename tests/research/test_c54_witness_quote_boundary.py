"""Offline private-envelope replay and strict quote-boundary regressions."""
import copy
import json
from pathlib import Path

import httpx
import pytest

from paper_search.research import completion
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research.c60_review_helpers import packet, replay, review_checks
from tests.research.replay import load_replay

ARTIFACT = Path('artifacts/c60-coherent-completion-20261028/r1-c54_witness_quote_boundary')
ARTIFACT.mkdir(parents=True, exist_ok=True)
FIXTURE = load_replay(Path(__file__).parent / 'fixtures/c54-c53-private.json')


def evidence(answer):
    sources = {str(c.id): c.model_dump(mode='json') for c in answer.citations}
    return {str(c.id): {'id': str(c.id), 'text': c.text, 'kind': c.kind.value,
                       'sources': [sources[str(ref)] for ref in c.citation_ids]}
            for c in answer.claims}


@pytest.mark.asyncio
@pytest.mark.parametrize('index,legal_review', [(0, False), (1, False), (0, True)])
async def test_actual_private_envelope(index, legal_review):
    fixture = FIXTURE[index]
    before = copy.deepcopy(fixture)
    second = fixture['private_response']
    if legal_review:
        # C60 requires an explicit full semantic review; code never widens quotes.
        full = json.loads(fixture['source_response']['choices'][0]['message']['content'])
        patch = json.loads(second['choices'][0]['message']['content'])
        claims = evidence(EvidenceAnswer.model_validate(fixture['answer']))
        for entry in patch['requirements']:
            check = next(r for r in full['requirements'] if r['requirement_id'] == entry['requirement_id'])
            check['witnesses'] = entry['witnesses']
            for witness in check['witnesses']:
                witness['answer_quote'] = claims[witness['claim_id']]['text']
        second = packet(full)
    result, calls, records, ctx = await replay(fixture, second)
    assert result.complete == legal_review
    assert not result.missing_evidence and not result.rejected_claim_ids
    assert fixture == before
    if legal_review:
        assert all(w.answer_quote in evidence(EvidenceAnswer.model_validate(fixture['answer']))[
            w.claim_id]['text'] for r in result.requirements for w in r.witnesses)
    else:
        assert result.verification_errors
    (ARTIFACT / f'actual-{index}-{legal_review}.json').write_text(json.dumps({
        'calls': calls, 'records': records, 'result': result.model_dump(mode='json'),
        'usage': ctx.ledger.usage.model_dump(mode='json')}, ensure_ascii=False, indent=2, default=str))


def example(text='Orchid uses a prism to resolve ambiguity'):
    check = completion.RequirementReview(requirement_id='r', complete=True, supported=True,
        claim_ids=['c'], items=[{'subject': 'Orchid', 'target': 'ambiguity'}], witnesses=[{
            'item_index': 0, 'claim_id': 'c', 'answer_quote': 'resolve ambiguity',
            'relation': 'resolves', 'subject_quote': 'Orchid', 'target_quote': 'ambiguity',
            'relation_quote': 'resolve', 'mapping': 'DIRECT'}])
    claims = {'c': {'text': text, 'kind': 'PAPER_FACT', 'sources': [{'paper_id': 'p'}]}}
    return check, claims


@pytest.mark.parametrize('case,expected', [
    ('narrow', False), ('explicit_full_quote', True), ('source_only', False), ('foreign_claim', False),
    ('anchor_outside', False), ('empty_quote', False), ('role_mismatch', False),
    ('sentence', False), ('semicolon', False), ('newline', False), ('missing_paper', False),
    ('reversed_respective', False), ('missing_item', False), ('inference_edge', False),
])
def test_unrelated_boundaries(case, expected):
    check, claims = example()
    witness = check.witnesses[0]
    if case != 'narrow':
        witness.answer_quote = claims['c']['text']
    if case == 'explicit_full_quote':
        witness.answer_quote = claims['c']['text']
    elif case == 'source_only':
        witness.answer_quote = 'source quotation only'
        claims['c']['sources'][0]['quoted_span'] = witness.answer_quote
    elif case == 'foreign_claim':
        claims['foreign'] = copy.deepcopy(claims['c'])
        witness.claim_id = 'foreign'
    elif case == 'anchor_outside':
        witness.subject_quote = 'absent'
    elif case == 'empty_quote':
        witness.answer_quote = ''  # Pydantic construction is intentionally bypassed for defense.
    elif case == 'role_mismatch':
        claims['c']['text'] = 'Orchid uses a prism to resolve ambiguity with a lens'
        witness.subject_quote = 'prism'
    elif case in ('sentence', 'semicolon', 'newline'):
        boundary = {'sentence': '. ', 'semicolon': '; ', 'newline': '\n'}[case]
        claims['c']['text'] = witness.answer_quote = (
            f'Orchid uses a prism{boundary}Others resolve ambiguity')
    elif case == 'missing_paper':
        claims['c']['sources'] = [{'paper_id': 'other'}]
    elif case == 'inference_edge':
        claims['c']['kind'] = 'SYSTEM_INFERENCE'
    elif case == 'missing_item':
        check.items.append(completion.CoverageItem(subject='Fern', target='clarity'))
    elif case == 'reversed_respective':
        claims['c']['text'] = 'Orchid and Fern resolve ambiguity and clarity respectively'
        witness.mapping = 'RESPECTIVE'
        witness.target_quote = 'clarity'
        witness.answer_quote = claims['c']['text']
        check.items[0].target = 'clarity'
        check.items.append(completion.CoverageItem(subject='Fern', target='ambiguity'))
        check.witnesses.append(witness.model_copy(update={
            'item_index': 1, 'subject_quote': 'Fern', 'target_quote': 'ambiguity'}))
    before = check.model_dump()
    papers = {'p', 'q'} if case == 'inference_edge' else {'p'}
    assert completion._witnesses_cover(check, claims, papers) == expected
    assert check.model_dump() == before


@pytest.mark.asyncio
async def test_literal_role_feedback_uses_only_current_claims():
    fixture = FIXTURE[1]
    full = json.loads(fixture['source_response']['choices'][0]['message']['content'])
    patch = json.loads(fixture['private_response']['choices'][0]['message']['content'])
    for entry in patch['requirements']:
        check = next(r for r in full['requirements'] if r['requirement_id'] == entry['requirement_id'])
        check['witnesses'] = entry['witnesses']
    result, _, records, _ = await replay(fixture, packet(full))
    assert not result.complete and result.verification_errors
    assert not result.missing_evidence
    assert records[1]['output'].model_dump(mode='json') == (
        completion.CompletionReview.model_validate(full).model_dump(mode='json'))


@pytest.mark.asyncio
@pytest.mark.parametrize('repair_ok', [True, False])
async def test_controller_persists_quote_normalization(tmp_path, repair_ok):
    import re

    from paper_search.research.models import JobKind, PlanTask, ResearchPlan, TopicRead
    from paper_search.research.repository import ResearchRepository
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    task = PlanTask(question='Explain each method', answer_requirements=[
        AnswerRequirement(id='method', description='Explain method relation', paper_ids=[paper.id])])
    topic = TopicRead(title='C54 isolated', paper_ids=[paper.id], scope=scope,
                     plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    calls, claim_id = [], []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][1 if schema == 'CompletionReview' else -1]['content']
        calls.append(schema)
        if schema == 'DecisionDraft':
            assert calls.count(schema) == 1, 'pending verification must not be scheduled again'
            output = {'action': 'ANSWER_QUESTION', 'reason': 'offline fixture', 'args': {}}
        elif schema == 'AnswerDraft':
            sources = [(prefix, sid, source)
                       for prefix, raw in re.findall(r'quote prefix=([^\n]+)\n([^\n]+)', prompt)
                       for sid, source in json.loads(raw).items()]
            prefix, sid, source = next(x for x in sources if 'evidence grounding' in x[2]['text'])
            ref = {'passage': source['passage'], 'quote': prefix + sid}
            output = {'claims': [{'text': 'The module optimizes evidence grounding', 'citations': [ref]}]}
        elif schema == 'CompletionReview':
            evidence = json.loads(prompt.split('Evidence:\n', 1)[1])
            claim_id[:] = [evidence[0]['id']]
            context = json.loads(prompt.split('Locked source context:\n', 1)[1].split('\nEvidence:', 1)[0])
            output = {'complete': True, 'claim_ids': claim_id,
                      'claim_reviews': [{'claim_id': claim_id[0], 'supported': True,
                                        'context_chunk_ids': [s['chunk_id'] for s in evidence[0]['sources']
                                                              if s['chunk_id'] in
                                                              {c['chunk_id'] for c in context}]}],
                      'requirements': [{'requirement_id': 'method', 'complete': True, 'supported': True,
                                        'claim_ids': claim_id,
                                        'items': [{'subject': 'module', 'target': 'evidence grounding'}],
                                        'witnesses': []}]}
            output['requirements'][0]['witnesses'] = [{
                'item_index': 0, 'claim_id': claim_id[0],
                'answer_quote': ('The module optimizes evidence grounding'
                                 if calls.count(schema) == 2 and repair_ok
                                 else 'optimizes evidence grounding'),
                'relation': 'optimization', 'subject_quote': 'module',
                'target_quote': 'evidence grounding', 'relation_quote': 'optimizes', 'mapping': 'DIRECT'}]
        else:
            assert schema == 'ReportDraft'
            output = {'missing_evidence': []}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop',
                                   'message': {'content': json.dumps(output)}}],
                                   'usage': {'prompt_tokens': 20, 'completion_tokens': 30}})

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    for key in ('controller', 'qa', 'comparison', 'reports'):
        services[key].model = model
    job = services['jobs'].submit(JobKind.RESEARCH, {'topic_id': str(topic.id)})
    await services['jobs'].drain(timeout=3)
    reopened = ResearchRepository(repo.path)
    final, state = reopened.job(job.id), reopened.load_state(job.id)
    assert str(task.id) in state.task_completion_reviews, (calls, final.model_dump())
    review = state.task_completion_reviews[str(task.id)]
    assert review['complete'] == repair_ok
    assert review['missing_evidence'] == []
    assert not state.task_missing_evidence.get(str(task.id))
    assert calls.count('CompletionReview') == 2
    assert final.usage == state.usage
    assert final.usage.corrections == 1
    if repair_ok:
        assert final.state == 'COMPLETED' and final.stop_reason == 'PLAN_COMPLETE'
    else:
        assert final.stop_reason == 'VERIFICATION_PENDING'
        assert review['verification_errors']
    events = reopened.events(job.id)
    repairs = [e for e in events if e.payload.get('review_phase') == 'coherent_completion_review']
    assert len(repairs) == 1 and repairs[0].payload['semantic_support_rechecked'] is True
    raw = json.loads(repairs[0].payload['response']['choices'][0]['message']['content'])
    assert raw['requirements'][0]['witnesses'][0]['answer_quote'] == (
        'The module optimizes evidence grounding' if repair_ok else 'optimizes evidence grounding')
    assert final.usage.model_calls == final.usage.http_requests == len(calls)
    assert final.usage.output_recoveries == 0
    assert not any(e.payload.get('action') == 'RETRIEVE_PASSAGES' for e in events)
    (ARTIFACT / f'controller-{repair_ok}.json').write_text(json.dumps({
        'state': final.state, 'stop_reason': final.stop_reason, 'calls': calls,
        'review': review, 'usage': final.usage.model_dump(mode='json'),
        'repair_events': [e.model_dump(mode='json') for e in repairs], 'raw_provider': raw,
        'reopened_repository': True, 'new_retrieval_actions': 0,
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
async def test_private_batch_still_rolls_back_if_second_item_has_wrong_role():
    first, claims = example()
    second = first.model_copy(deep=True, update={'requirement_id': 's'})
    first.witnesses = []
    second.witnesses = []
    before = [r.model_dump() for r in (first, second)]
    good, _ = example()
    good.witnesses[0].answer_quote = claims['c']['text']
    bad = good.model_copy(deep=True, update={'requirement_id': 's'})
    bad.witnesses[0].subject_quote = 'prism'
    result, calls, records, ctx = await review_checks(claims['c']['text'], [first, second], [good, bad])
    assert not result.complete and result.verification_errors and not result.missing_evidence
    assert result.requirements[0].complete and not result.requirements[1].complete
    assert [r.model_dump() for r in (first, second)] == before
    assert records[1]['output'].requirements[0].witnesses[0].answer_quote == claims['c']['text']
    (ARTIFACT / 'atomic-full-review.json').write_text(json.dumps({
        'result': result.model_dump(mode='json'), 'records': records,
        'usage': ctx.ledger.usage.model_dump(mode='json')}, ensure_ascii=False, indent=2, default=str))
