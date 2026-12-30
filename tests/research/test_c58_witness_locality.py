"""C57 provider replay and local relation contract regressions; no live requests."""
import copy
import json
from pathlib import Path

import httpx
import pytest

from paper_search.research import completion
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.c60_review_helpers import packet, replay, review_checks
from tests.research.replay import load_replay

ARTIFACT = Path('artifacts/c60-coherent-completion-20261028/r1-c58_witness_locality')
ARTIFACT.mkdir(parents=True, exist_ok=True)
FIXTURES = load_replay(Path(__file__).parent / 'fixtures/c58-c57-B.json')


def evidence(answer):
    sources = {str(c.id): c.model_dump(mode='json') for c in answer.citations}
    return {str(c.id): {'id': str(c.id), 'text': c.text, 'kind': c.kind.value,
                       'sources': [sources[str(ref)] for ref in c.citation_ids]}
            for c in answer.claims}


def relation_check(text, pairs):
    check = completion.RequirementReview(requirement_id='r', complete=True, supported=True,
        claim_ids=['c'], items=[{'subject': s, 'target': t} for s, t, _ in pairs], witnesses=[
            {'item_index': i, 'claim_id': 'c', 'answer_quote': text, 'relation': p,
             'subject_quote': s, 'target_quote': t, 'relation_quote': p, 'mapping': 'DIRECT'}
            for i, (s, t, p) in enumerate(pairs)])
    claims = {'c': {'text': text, 'kind': 'PAPER_FACT', 'sources': [{'paper_id': 'p'}]}}
    return check, claims


@pytest.mark.parametrize('cloak_peer', [False, True])
def test_wrong_pair_cannot_hide_peer_in_large_predicate(cloak_peer):
    text = 'Aurora uses amber, Boreal uses blue'
    check, claims = relation_check(text, [('Aurora', 'blue', 'uses'),
                                         ('Boreal', 'blue', 'uses')])
    if cloak_peer:
        check.witnesses[0].relation_quote = 'uses amber, Boreal uses'
    assert not completion._witnesses_cover(check, claims, {'p'})


@pytest.mark.parametrize('text,pairs', [
    ('Aurora uses a prism to filter signals, while a lens reconstructs signals',
     [('prism', 'signals', 'filter'), ('lens', 'signals', 'reconstructs')]),
    ('Aurora filters signals, while Aurora reconstructs details',
     [('Aurora', 'signals', 'filters'), ('Aurora', 'details', 'reconstructs')]),
    ('The spectral prism filters signals, while the prism reconstructs details',
     [('spectral prism', 'signals', 'filters'), ('prism', 'details', 'reconstructs')]),
])
def test_explicit_local_relations_allow_contained_peer_anchors(text, pairs):
    check, claims = relation_check(text, pairs)
    assert completion._witnesses_cover(check, claims, {'p'})


@pytest.mark.parametrize('case', ['semicolon', 'sentence', 'newline', 'intervening',
                                 'role', 'source_only', 'reverse'])
def test_local_relation_rejections(case):
    text = 'Aurora filters signals, while Boreal reconstructs details'
    check, claims = relation_check(text, [('Aurora', 'signals', 'filters'),
                                         ('Boreal', 'details', 'reconstructs')])
    w = check.witnesses[0]
    if case in ('semicolon', 'sentence', 'newline'):
        boundary = {'semicolon': '; ', 'sentence': '. ', 'newline': '\n'}[case]
        claims['c']['text'] = w.answer_quote = 'Aurora lists modules' + boundary + 'Boreal filters signals'
    elif case == 'intervening':
        w.target_quote = check.items[0].target = 'details'
        w.relation_quote = 'reconstructs'
    elif case == 'role':
        w.subject_quote = 'Boreal'
    elif case == 'source_only':
        claims['c']['sources'][0]['quoted_span'] = text
        claims['c']['text'] = 'Aurora lists modules'
    else:
        claims['c']['text'] = text = 'Aurora and Boreal filter signals and details respectively'
        for witness in check.witnesses:
            witness.answer_quote = text
            witness.relation_quote = 'filter'
            witness.mapping = 'RESPECTIVE'
        w.target_quote = check.items[0].target = 'details'
        check.witnesses[1].target_quote = check.items[1].target = 'signals'
    assert not completion._witnesses_cover(check, claims, {'p'})


@pytest.mark.asyncio
async def test_feedback_identifies_real_boundary_instead_of_recommending_distant_subject():
    fixture = FIXTURES[0]
    full = json.loads(fixture['source_response']['choices'][0]['message']['content'])
    patch = json.loads(fixture['private_response']['choices'][0]['message']['content'])
    for entry in patch['requirements']:
        check = next(r for r in full['requirements'] if r['requirement_id'] == entry['requirement_id'])
        check['witnesses'] = entry['witnesses']
    result, calls, records, _ = await replay(fixture, packet(full))
    assert not result.complete and result.verification_errors and not result.missing_evidence
    assert 'Validation errors:' in calls[1]['messages'][-1]['content']
    assert records[1]['output'].requirements[0].witnesses == (
        completion.CompletionReview.model_validate(full).requirements[0].witnesses)


@pytest.mark.asyncio
@pytest.mark.parametrize('index,legal_review', [(0, False), (1, False), (1, True)])
async def test_actual_B_review_and_private_through_provider(index, legal_review):
    fixture = FIXTURES[index]
    before = copy.deepcopy(fixture)
    second = fixture['private_response']
    if legal_review:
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
    assert result.complete == legal_review, result.model_dump()
    assert not result.missing_evidence and not result.rejected_claim_ids
    assert bool(result.unverified_claim_ids) is not legal_review
    assert fixture == before
    if not legal_review:
        assert result.verification_errors
    (ARTIFACT / f'B-replay-{index}-{legal_review}.json').write_text(json.dumps({
        'calls': calls, 'records': records, 'result': result.model_dump(mode='json'),
        'usage': ctx.ledger.usage.model_dump(mode='json')}, ensure_ascii=False, indent=2, default=str))


@pytest.mark.asyncio
@pytest.mark.parametrize('case', ['direct', 'repair', 'role', 'semicolon', 'source_only'])
async def test_controller_local_relations_persist_without_extra_requests(tmp_path, case):
    import re

    from paper_search.research.models import (
        JobKind,
        PlanTask,
        ResearchPlan,
        TopicRead,
    )
    from paper_search.research.repository import ResearchRepository
    from tests.research.test_repair_regressions import build_real_stack

    services, repo, _ = build_real_stack(tmp_path)
    paper = repo.register_paper(fakes.fixture_papers()['a'], ['c58-local-corpus'])
    text = 'Aurora uses a prism to filter signals, while a lens reconstructs signals'
    document = services['documents'].import_pdf(paper.id, fakes.write_pdf([[text]]), 'local.pdf')
    ready = await services['documents'].ingest(document.id, fakes.job_context(), services['index'])
    scope = [{'document_id': ready.id, 'index_id': ready.active_index_id}]
    task = PlanTask(question='Explain each mechanism and purpose', answer_requirements=[
        AnswerRequirement(id='method', description='Explain both mechanisms', paper_ids=[paper.id])])
    topic = TopicRead(title='C58 isolated', paper_ids=[paper.id], scope=scope,
                     plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    check, _ = relation_check(text, [('prism', 'signals', 'filter'), ('lens', 'signals', 'reconstructs')])
    calls, claim_ids = [], []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][1 if schema == 'CompletionReview' else -1]['content']
        calls.append(schema)
        if schema == 'DecisionDraft':
            assert calls.count(schema) == 1
            output = {'action': 'ANSWER_QUESTION', 'reason': 'offline fixture', 'args': {}}
        elif schema == 'AnswerDraft':
            sources = [(prefix, sid, source)
                       for prefix, raw in re.findall(r'quote prefix=([^\n]+)\n([^\n]+)', prompt)
                       for sid, source in json.loads(raw).items()]
            prefix, sid, source = next(x for x in sources if text in x[2]['text'])
            claim_text = 'Aurora lists modules' if case == 'source_only' else text
            if case == 'semicolon':
                claim_text = 'Aurora uses a prism; a lens reconstructs signals'
            output = {'claims': [{'text': claim_text, 'citations': [
                {'passage': source['passage'], 'quote': prefix + sid}]}]}
        elif schema == 'CompletionReview':
            assert 'actual roles of the same local relation' in prompt
            supplied = json.loads(prompt.split('Evidence:\n', 1)[1])
            claim_ids[:] = [supplied[0]['id']]
            context = json.loads(prompt.split('Locked source context:\n', 1)[1].split('\nEvidence:', 1)[0])
            check.claim_ids = claim_ids.copy()
            for witness in check.witnesses:
                witness.claim_id = claim_ids[0]
            output = {'complete': True, 'claim_ids': claim_ids,
                'claim_reviews': [{'claim_id': claim_ids[0], 'supported': True,
                    'context_chunk_ids': [s['chunk_id'] for s in supplied[0]['sources']
                                         if s['chunk_id'] in {c['chunk_id'] for c in context}]}],
                'requirements': [{**check.model_dump(), 'requirement_id': 'method',
                                  'witnesses': [w.model_dump() for w in check.witnesses]
                                  if case == 'direct' else []}]}
            if calls.count(schema) == 2:
                repaired = check.model_copy(deep=True)
                if case == 'role':
                    repaired.witnesses[0].subject_quote = 'lens'
                elif case == 'semicolon':
                    for witness in repaired.witnesses:
                        witness.answer_quote = 'Aurora uses a prism; a lens reconstructs signals'
                    repaired.witnesses[0].relation_quote = 'reconstructs'
                output['requirements'][0]['witnesses'] = [w.model_dump() for w in repaired.witnesses]
        else:
            assert schema == 'ReportDraft'
            output = {'missing_evidence': []}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(output)}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 30}})

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    for key in ('controller', 'qa', 'comparison', 'reports'):
        services[key].model = model
    job = services['jobs'].submit(JobKind.RESEARCH, {'topic_id': str(topic.id)})
    await services['jobs'].drain(timeout=3)
    reopened = ResearchRepository(repo.path)
    final, state = reopened.job(job.id), reopened.load_state(job.id)
    review = state.task_completion_reviews[str(task.id)]
    accepted = case in ('direct', 'repair')
    assert review['complete'] == accepted
    assert review['missing_evidence'] == [] and not state.task_missing_evidence.get(str(task.id))
    assert final.stop_reason == ('PLAN_COMPLETE' if accepted else 'VERIFICATION_PENDING')
    assert final.usage == state.usage
    assert calls.count('CompletionReview') == 1 + int(case != 'direct')
    assert final.usage.corrections == int(case != 'direct')
    assert final.usage.model_calls == final.usage.http_requests == len(calls)
    assert final.usage.output_recoveries == 0
    answers = reopened.answers_for_job(job.id)
    assert len(answers) == 1
    assert answers[0].status == ('ANSWERED' if accepted else 'PARTIAL')
    assert answers[0].claims[0].text == ('Aurora lists modules' if case == 'source_only' else
        'Aurora uses a prism; a lens reconstructs signals' if case == 'semicolon' else text)
    assert all(c.quoted_span == text for c in answers[0].citations)
    if not accepted:
        assert review['verification_errors']
    events = reopened.events(job.id)
    repairs = [e.payload for e in events if e.payload.get('review_phase') == 'coherent_completion_review']
    assert len(repairs) == int(case != 'direct')
    if repairs:
        assert repairs[0]['semantic_support_rechecked'] is True
    assert not any(e.payload.get('action') == 'RETRIEVE_PASSAGES' for e in events)
    (ARTIFACT / f'controller-{case}.json').write_text(json.dumps({
        'state': final.state, 'stop_reason': final.stop_reason, 'calls': calls,
        'review': review, 'usage': final.usage.model_dump(mode='json'),
        'repair_events': repairs, 'answer': answers[0].model_dump(mode='json'),
        'reopened_repository': True,
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
async def test_private_feedback_preserves_peer_context_and_atomic_rollback():
    text = 'Aurora filters signals, while Boreal reconstructs details'
    check, _ = relation_check(text, [('Aurora', 'details', 'reconstructs'),
                                      ('Boreal', 'details', 'reconstructs')])
    before = check.model_dump()
    result, calls, records, _ = await review_checks(text, [check], [check])
    assert not result.complete and result.verification_errors and not result.missing_evidence
    assert check.model_dump() == before
    prompt = calls[1]['messages'][1]['content']
    assert text in prompt and 'Boreal' in prompt
    assert records[1]['output'].requirements[0].items == check.items
    assert records[1]['output'].requirements[0].witnesses[0].subject_quote == 'Aurora'


@pytest.mark.asyncio
async def test_later_invalid_requirement_rolls_back_earlier_legal_normalization():
    text = 'Aurora filters signals'
    good, _ = relation_check(text, [('Aurora', 'signals', 'filters')])
    bad = good.model_copy(deep=True, update={'requirement_id': 's'})
    bad.witnesses[0].subject_quote = 'signals'
    first = [good.model_copy(deep=True), bad.model_copy(deep=True)]
    for check in first:
        check.witnesses = []
    before = [r.model_dump() for r in first]
    result, _, records, _ = await review_checks(text, first, [good, bad])
    assert not result.complete and result.verification_errors and not result.missing_evidence
    assert result.requirements[0].complete and not result.requirements[1].complete
    assert [r.model_dump() for r in first] == before
    assert records[1]['output'].requirements[0].witnesses[0].answer_quote == text
