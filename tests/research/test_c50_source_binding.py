"""C49 source attachment replay, offline transport only."""
import copy
import json
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from paper_search.research.completion import review_completion
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.replay import load_replay

FIXTURE = load_replay(Path(__file__).parent / 'fixtures/c50-c49-source-binding.json')
ARTIFACT = Path('artifacts/c60-coherent-completion-20261028/r1-c50_source_binding')
ARTIFACT.mkdir(parents=True, exist_ok=True)


async def replay(mode='success', mutate=None, ctx=None, alter=None, after=None, witness_missing=False):
    answer = EvidenceAnswer.model_validate(FIXTURE['answer'])
    target = next(c for c in answer.claims if c.kind.value == 'SYSTEM_INFERENCE')
    missing = next(c for c in answer.citations if str(c.id) not in map(str, target.citation_ids)
                   and str(c.chunk_id).startswith('5a379f2'))
    if alter:
        alter(answer, missing)
    calls, records = [], []
    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        envelope = copy.deepcopy(FIXTURE['provider'])
        if witness_missing and len(calls) == 1:
            raw = json.loads(envelope['choices'][0]['message']['content'])
            raw['requirements'][0]['witnesses'] = []
            envelope['choices'][0]['message']['content'] = json.dumps(raw)
        if len(calls) > 1:
            if mode == 'failure':
                raise httpx.ReadError('offline failure')
            patch = {'claim_id': str(target.id), 'supported': mode != 'unsupported',
                     'citation_ids': [str(x) for x in target.citation_ids] + [str(missing.id)]}
            if mutate:
                mutate(patch)
            envelope['choices'][0]['message']['content'] = json.dumps(patch)
        if after:
            after(len(calls), ctx)
        return httpx.Response(200, json=envelope)
    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    ctx = ctx or fakes.job_context()
    result = await review_completion(FIXTURE['question'], answer.claims, answer.citations, model, ctx,
                                    requirements=[AnswerRequirement.model_validate(x) for x in
                                                  FIXTURE['task']['answer_requirements']],
                                    source_context=FIXTURE['context'],
                                    validated_citations=answer.citations, observer=records.append)
    return result, answer, target, missing, calls, records, ctx


@pytest.mark.asyncio
async def test_original_provider_short_quotes_bind_only_after_semantic_recheck():
    result, answer, target, missing, calls, records, ctx = await replay()
    assert result.complete, result.model_dump()
    assert target.citation_ids[-1] == missing.id
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert records[1]['review_phase'] == 'source_binding_review'
    (ARTIFACT / 'provider-audit.json').write_text(json.dumps({
        'calls': calls, 'records': records, 'usage': ctx.ledger.snapshot().model_dump(),
        'review': result.model_dump(), 'answer': answer.model_dump(mode='json'),
    }, ensure_ascii=False, indent=2, default=str))


@pytest.mark.asyncio
@pytest.mark.parametrize('mutation', [
    lambda p: p.update(claim_id='foreign'),
    lambda p: p.update(citation_ids=['foreign']),
    lambda p: p.update(text='rewritten claim'),
    lambda p: p.pop('supported'),
    lambda p: p.update(citation_ids=p['citation_ids'][-1:]),
    lambda p: p.update(citation_ids=p['citation_ids'][:-1]),
    lambda p: p.update(citation_ids=p['citation_ids'] * 2),
])
async def test_invalid_patch_never_attaches(mutation):
    result, _, target, missing, calls, _, ctx = await replay(mutate=mutation)
    assert not result.complete and str(target.id) in result.unverified_claim_ids
    assert missing.id not in target.citation_ids
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['unsupported', 'failure'])
async def test_recheck_failure_does_not_retry_or_complete(mode):
    result, _, target, missing, calls, _, ctx = await replay(mode)
    assert not result.complete and missing.id not in target.citation_ids
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    if mode == 'unsupported':
        assert str(target.id) in result.rejected_claim_ids and result.missing_evidence
    else:
        assert str(target.id) in result.unverified_claim_ids and not result.missing_evidence


@pytest.mark.asyncio
@pytest.mark.parametrize('field,value', [
    ('paper_id', '00000000-0000-0000-0000-000000000000'),
    ('document_id', '00000000-0000-0000-0000-000000000000'),
    ('index_id', '00000000-0000-0000-0000-000000000000'),
    ('page', 999), ('span_start', -1), ('span_end', 999999),
    ('quoted_span', 'unrelated invented quote'), ('chunk_id', 'foreign'),
])
async def test_candidate_identity_or_location_tampering_has_no_request(field, value):
    def alter(answer, missing):
        setattr(missing, field, UUID(value) if field in {'paper_id', 'document_id', 'index_id'} else value)
    result, _, target, missing, calls, _, ctx = await replay(alter=alter)
    assert not result.complete and str(target.id) in result.unverified_claim_ids
    assert missing.id not in target.citation_ids
    assert len(calls) == 1 and ctx.ledger.usage.corrections == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['no_candidate', 'normal', 'budget'])
async def test_no_unnecessary_request(mode):
    def alter(answer, missing):
        if mode == 'no_candidate':
            answer.citations.remove(missing)
        elif mode == 'normal':
            target = next(c for c in answer.claims if c.kind.value == 'SYSTEM_INFERENCE')
            target.citation_ids.append(missing.id)
    ctx = fakes.job_context()
    if mode == 'budget':
        ctx.ledger.usage.corrections = ctx.ledger.budget.max_corrections
    result, _, target, _, calls, _, _ = await replay(alter=alter, ctx=ctx)
    assert len(calls) == 1
    assert result.complete == (mode == 'normal')
    if mode != 'normal':
        assert str(target.id) in result.unverified_claim_ids


@pytest.mark.asyncio
@pytest.mark.parametrize('stop', ['cancel', 'deadline'])
async def test_stop_after_binding_response_prevents_acceptance(stop):
    def after(count, ctx):
        if count == 2:
            if stop == 'cancel':
                ctx.cancel_requested = lambda: True
            else:
                ctx.deadline = ctx.ledger.now() - 1
    result, _, target, missing, calls, _, _ = await replay(after=after)
    assert not result.complete and missing.id not in target.citation_ids
    assert len(calls) == 2


@pytest.mark.asyncio
async def test_same_chunk_unrelated_exact_quote_is_semantically_rejected():
    def alter(answer, missing):
        item = next(c for c in FIXTURE['context'] if c['chunk_id'] == missing.chunk_id)
        # This is a real, correctly located sentence in the same reviewed chunk.
        quote = 'This baseline yields the\nhighest errors, with an RMSE of 5.23 on E-DAIC'
        offset = item['text'].index(quote)
        missing.quoted_span = quote
        missing.span_start = item['span_start'] + offset
        missing.span_end = missing.span_start + len(quote)
    result, _, target, missing, calls, _, _ = await replay('unsupported', alter=alter)
    assert len(calls) == 2
    prompt = calls[1]['messages'][-1]['content']
    assert any(c['quoted_span'] == missing.quoted_span
               for c in json.loads(prompt.split('\n', 1)[1])['candidates'])
    assert 'No full chunks' in prompt
    assert not result.complete and str(target.id) in result.rejected_claim_ids
    assert missing.id not in target.citation_ids


@pytest.mark.asyncio
@pytest.mark.parametrize('binding_ok', [True, False])
async def test_controller_persists_binding_and_safe_report(tmp_path, binding_ok):
    import re

    from paper_search.research.models import AnswerRequirement, JobKind, PlanTask, ResearchPlan, TopicRead
    from paper_search.research.repository import ResearchRepository
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    task = PlanTask(question='Explain each method', answer_requirements=[
        AnswerRequirement(id='method', description='Explain method relation', paper_ids=[paper.id])])
    topic = TopicRead(title='C50 isolated', paper_ids=[paper.id], scope=scope,
                     plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    calls = []
    claim_text = 'The module optimizes evidence grounding'
    local = {}

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][-1]['content']
        calls.append(schema)
        if schema == 'DecisionDraft':
            assert calls.count(schema) == 1
            output = {'action': 'ANSWER_QUESTION', 'reason': 'offline fixture', 'args': {}}
        elif schema == 'AnswerDraft':
            blocks = re.findall(r'\[(\d+)\] paper=([^ ]+) page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)',
                                prompt, re.S)
            from paper_search.research.evidence import quote_is_substring
            first = next(int(i) for i, _, text in blocks if quote_is_substring(fakes.A_PAGE1_METHOD, text))
            second = next((int(i), text) for i, _, text in blocks
                          if not quote_is_substring(fakes.A_PAGE1_METHOD, text))
            quote = second[1].strip()[:60]
            output = {'claims': [
                {'text': claim_text, 'citations': [{'passage': first, 'quote': fakes.A_PAGE1_METHOD}]},
                {'text': 'Existing additional evidence',
                 'citations': [{'passage': second[0], 'quote': quote}]}]}
        elif schema == 'CompletionReview':
            evidence = json.loads(prompt.split('Evidence:\n', 1)[1])
            local['claim_id'] = evidence[0]['id']
            local['refs'] = [s['id'] for c in evidence for s in c['sources']]
            ids = [s['chunk_id'] for c in evidence for s in c['sources']]
            output = {'complete': True, 'claim_ids': [evidence[0]['id']],
                      'claim_reviews': [{'claim_id': c['id'], 'supported': True,
                                        'context_chunk_ids': ids if n == 0 else [c['sources'][0]['chunk_id']]}
                                       for n, c in enumerate(evidence)],
                      'requirements': [{'requirement_id': 'method', 'complete': True, 'supported': True,
                                        'claim_ids': [evidence[0]['id']],
                                        'items': [{'subject': 'module', 'target': 'evidence grounding'}],
                                        'witnesses': [{'item_index': 0, 'claim_id': evidence[0]['id'],
                                                      'answer_quote': claim_text, 'relation': 'optimization',
                                                      'subject_quote': 'module',
                                                      'target_quote': 'evidence grounding',
                                                      'relation_quote': 'optimizes'}]}]}
        elif schema == '_SourceBindingClaim':
            output = {'claim_id': local['claim_id'], 'supported': True,
                      'citation_ids': local['refs'] if binding_ok else ['foreign']}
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
    review = state.task_completion_reviews[str(task.id)]
    assert review['complete'] == binding_ok, (calls, review)
    assert final.usage.corrections == 1 and final.usage == state.usage
    assert calls.count('_SourceBindingClaim') == 1
    if binding_ok:
        assert final.stop_reason == 'PLAN_COMPLETE'
    else:
        assert final.stop_reason == 'VERIFICATION_PENDING' and review['verification_errors']
    report = reopened.report(state.report_id)
    assert (claim_text in [c.text for c in report.claims]) == binding_ok
    if not binding_ok:
        assert f'核验待完成声明（非事实缺口）：{claim_text}' in report.markdown
    events = reopened.events(job.id)
    assert not any(e.payload.get('action') == 'RETRIEVE_PASSAGES' for e in events)
    assert len([e for e in events if e.payload.get('review_phase') == 'source_binding_review']) == 1
    (ARTIFACT / f'controller-{binding_ok}.json').write_text(json.dumps({
        'final': final.model_dump(mode='json'), 'review': review, 'calls': calls,
        'report': report.model_dump(mode='json'), 'new_retrieval_actions': 0,
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('spent', [0, 1])
async def test_source_and_witness_share_total_two_corrections(spent):
    ctx = fakes.job_context()
    ctx.ledger.usage.corrections = spent
    result, _, _, _, calls, records, ctx = await replay(ctx=ctx, witness_missing=True)
    assert not result.complete and result.verification_errors
    assert len(calls) == 2
    assert ctx.ledger.usage.corrections == spent + 1
    assert records[1]['review_phase'] == 'source_binding_review'
    assert all(row['review_phase'] != 'coherent_completion_review' for row in records)
    assert records[1]['semantic_support_rechecked'] is True
