"""C46 provider replay; all HTTP stays inside MockTransport."""
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from paper_search.research.budget import JobCancelled
from paper_search.research.completion import CompletionReview, _witnesses_cover, review_completion
from paper_search.research.models import AnswerRequirement, EvidenceAnswer
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import QAService
from tests.research import fakes
from tests.research.replay import load_replay

FIXTURE = load_replay(Path(__file__).parent / 'fixtures/c48-c46-boundaries.json')
ARTIFACT = Path('artifacts/c60-coherent-completion-20261028/r1-c48_c46_boundaries')
ARTIFACT.mkdir(parents=True, exist_ok=True)


def original():
    return json.loads(FIXTURE['provider']['choices'][0]['message']['content'])


def repaired():
    review = original()
    checks = review['requirements'][1:]
    a, b, _ = checks[0]['witnesses']
    a.update(target_quote='多任务优化', relation_quote='先进行 LQ-former 预训练以完成多模态对齐')
    b.update(subject_quote='多任务优化', relation_quote='联合学习理由生成与分数回归',
             target_quote='鼓励一致性并提升可解释性')
    w = checks[1]['witnesses'][0]
    w.update(subject_quote='EviDep', relation_quote='以证据学习与 NIG 分布显式量化',
             target_quote='偶然与认知不确定性')
    w2 = copy.deepcopy(w)
    w2.update(item_index=1, subject_quote='MLlm-DR', relation_quote='通过联合理由生成与分数回归的多任务优化',
              target_quote='提升可解释性')
    checks[1]['witnesses'].append(w2)
    return review


def inputs():
    answer = EvidenceAnswer.model_validate(FIXTURE['answer'])
    requirements = [AnswerRequirement.model_validate(r) for r in FIXTURE['task']['answer_requirements']]
    return answer, requirements


async def replay_review(response=None, *, mutate=None, ctx=None, after_first=None):
    calls, records = [], []
    payload = original()
    if mutate:
        mutate(payload)

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= 2
        envelope = copy.deepcopy(FIXTURE['provider'])
        if len(calls) == 1:
            output = payload
        else:
            if isinstance(response, Exception):
                raise response
            output = response if response is not None else repaired()
        if len(calls) != 1 or mutate:
            envelope['choices'][0]['message']['content'] = json.dumps(output, ensure_ascii=False)
        return httpx.Response(200, json=envelope)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond), max_output_tokens=2048)
    answer, requirements = inputs()
    ctx = ctx or fakes.job_context()
    def observe(record):
        records.append(record)
        if len(records) == 1 and after_first:
            after_first(ctx)

    result = await review_completion(FIXTURE['task']['question'], answer.claims, answer.citations,
                                     model, ctx, requirements=requirements,
                                     source_context=FIXTURE['context'], observer=observe)
    return result, calls, records, ctx


def test_real_quote_block_has_literal_options():
    chunk = SimpleNamespace(**FIXTURE['chunk'])
    passage = SimpleNamespace(chunk=chunk, document_id='doc', paper_id='paper')
    retrieval = SimpleNamespace(passages=[passage])
    audit = {'raw_citations': [{'valid': False, 'passage': 0, 'claim_ordinal': 0,
                               'citation_ordinal': 0, 'reason': 'QUOTE_NOT_IN_SPAN'}]}
    selections = QAService._quote_options(retrieval, audit, 'c48')
    assert selections['sources']
    (ARTIFACT / 'green-real-quote-options.json').write_text(json.dumps(selections, indent=2))
    for s in selections['sources'].values():
        assert chunk.text[s['span_start']:s['span_end']] == s['text']
        assert len(s['text']) <= 600


@pytest.mark.asyncio
async def test_real_provider_repair_preserves_semantics():
    result, calls, records, ctx = await replay_review()
    (ARTIFACT / 'replay-result.json').write_text(
        json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
    assert result.complete
    assert len(calls) == len(records) == ctx.ledger.usage.model_calls == 2
    assert ctx.ledger.usage.http_requests == 2
    assert ctx.ledger.usage.corrections == 1
    raw = original()
    assert [r.model_dump() for r in result.claim_reviews] == raw['claim_reviews']
    for a, b in zip(result.requirements, raw['requirements'], strict=True):
        assert [i.model_dump() for i in a.items] == b['items']
    assert records[0]['response'] == FIXTURE['provider']
    assert records[0]['output'].model_dump() == original()
    assert ctx.ledger.usage.input_tokens == sum(r['usage']['input_tokens'] for r in records)
    assert ctx.ledger.usage.output_tokens == sum(r['usage']['output_tokens'] for r in records)
    (ARTIFACT / 'provider-replay-audits.json').write_text(json.dumps(
        [{**r, 'output': r['output'].model_dump() if r['output'] else None} for r in records],
        ensure_ascii=False, indent=2))


def test_original_witnesses_still_rejected():
    answer, requirements = inputs()
    citations = {str(c.id): c.model_dump(mode='json') for c in answer.citations}
    claims = {str(c.id): {'text': c.text, 'kind': c.kind.value,
                         'sources': [citations[str(i)] for i in c.citation_ids]} for c in answer.claims}
    review = CompletionReview.model_validate(original())
    assert not _witnesses_cover(review.requirements[1], claims, {str(p) for p in requirements[1].paper_ids})
    assert not _witnesses_cover(review.requirements[2], claims, {str(p) for p in requirements[2].paper_ids})


@pytest.mark.asyncio
@pytest.mark.parametrize('bad', ['items', 'supported', 'extra_requirement', 'wrong_item_index', 'partial',
                               'missing_requirement', 'wrong_id', 'source_quote', 'bad_anchor'])
async def test_private_patch_rejects_mutation_or_incomplete_witnesses(bad):
    patch = repaired()
    entry = patch['requirements'][1]
    if bad == 'items':
        entry['items'] = []
    elif bad == 'supported':
        entry['supported'] = False
    elif bad == 'extra_requirement':
        patch['requirements'].append(dict(entry, requirement_id='outside'))
    elif bad == 'wrong_item_index':
        entry['witnesses'][0]['item_index'] = 999
    elif bad == 'partial':
        entry['witnesses'].pop()
    elif bad == 'missing_requirement':
        patch['requirements'].pop()
    elif bad == 'wrong_id':
        entry['requirement_id'] = 'unknown'
    elif bad == 'source_quote':
        entry['witnesses'][0]['answer_quote'] = FIXTURE['context'][0]['text']
    else:
        entry['witnesses'][0]['relation_quote'] = 'invented predicate'
    result, calls, records, ctx = await replay_review(patch)
    assert not result.complete
    assert bool(result.missing_evidence) == (bad == 'supported')
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert records[0]['response'] == FIXTURE['provider']
    assert records[1]['semantic_support_rechecked'] is True
    assert records[1]['review_phase'] == 'coherent_completion_review'
    assert json.loads(records[1]['response']['choices'][0]['message']['content']) == patch


@pytest.mark.asyncio
@pytest.mark.parametrize('reason', ['missing', 'unsupported', 'unverified', 'raw_rejected',
                                   'incomplete', 'valid', 'source_edge', 'no_correction',
                                   'no_model', 'no_http', 'no_tokens', 'cancel', 'timeout'])
async def test_only_structural_failure_may_request_repair(reason):
    ctx = fakes.job_context()

    def mutate(payload):
        if reason == 'missing':
            payload['missing_evidence'] = ['real fact gap']
        elif reason == 'unsupported':
            payload['claim_reviews'][0]['supported'] = False
        elif reason == 'unverified':
            payload['claim_reviews'][0]['context_chunk_ids'] = ['unknown']
        elif reason == 'raw_rejected':
            payload['rejected_claim_ids'] = [payload['claim_reviews'][0]['claim_id']]
        elif reason == 'incomplete':
            payload['requirements'][1]['complete'] = False
        elif reason == 'valid':
            for p in repaired()['requirements']:
                check = next(r for r in payload['requirements'] if r['requirement_id'] == p['requirement_id'])
                check.update(p)
        elif reason == 'source_edge':
            payload['requirements'][2]['claim_ids'] = [payload['requirements'][0]['claim_ids'][0]]
        elif reason.startswith('no_'):
            key = {'no_correction': 'max_corrections', 'no_model': 'max_model_calls',
                   'no_http': 'max_http_requests', 'no_tokens': 'max_model_tokens'}[reason]
            # Limit after the first response, which has already reserved its capacity.
            setattr(ctx.ledger.budget, key, 0 if reason == 'no_correction' else 1)

    def after_first(ctx):
        if reason == 'cancel':
            ctx.cancel_requested = lambda: True
        elif reason == 'timeout':
            ctx.deadline = ctx.ledger.now() - 1
        elif reason == 'no_tokens':
            ctx.ledger.budget.max_model_tokens = 1

    if reason == 'cancel':
        with pytest.raises(JobCancelled):
            await replay_review(ctx=ctx, after_first=after_first)
        assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
        assert ctx.ledger.usage.corrections == 0
        assert not any(row['pending'] for row in ctx.ledger.breakdown().values())
        return
    second = repaired()
    if reason == 'source_edge':
        mutate(second)  # A full re-review still cannot omit a required paper edge.
    result, calls, _, ctx = await replay_review(
        response=second, mutate=mutate if reason != 'no_tokens' else None,
        ctx=ctx, after_first=after_first)
    assert len(calls) == (2 if reason == 'source_edge' else 1)
    assert result.complete == (reason == 'valid')
    if reason not in ('missing', 'unsupported', 'incomplete', 'raw_rejected'):
        assert result.missing_evidence == []
    if reason == 'source_edge':
        assert result.verification_errors and ctx.ledger.usage.corrections == 1
    if reason == 'raw_rejected':
        assert result.rejected_claim_ids and result.missing_evidence


@pytest.mark.asyncio
async def test_failed_provider_does_not_complete_or_retry():
    result, calls, records, ctx = await replay_review(httpx.ConnectError('offline failure'))
    assert not result.complete and result.verification_errors and not result.missing_evidence
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert records[-1]['review_phase'] == 'coherent_completion_review'
    assert records[-1]['semantic_support_rechecked'] is True
    assert records[0]['response'] == FIXTURE['provider']


@pytest.mark.asyncio
@pytest.mark.parametrize('suffix', [' ', '\n', '\t\n ', '', 'actual'])
async def test_quote_whitespace_offsets_and_provider_id_decode(suffix):
    from paper_search.research.qa import AnswerDraft

    chunk = SimpleNamespace(**FIXTURE['chunk'])
    if suffix != 'actual':
        chunk.text = ('  First exact paragraph contains sufficient grounding.  \n \n'
                      'Second exact paragraph contains distinct grounding.' + suffix)
    passage = SimpleNamespace(chunk=chunk, document_id='doc', paper_id='paper')
    retrieval = SimpleNamespace(passages=[passage])
    audit = {'raw_citations': [{'valid': False, 'passage': 0, 'claim_ordinal': 0,
                               'citation_ordinal': 0, 'reason': 'QUOTE_NOT_IN_SPAN'}]}
    options = QAService._quote_options(retrieval, audit, 'c48')
    binding = options['references'][0]
    assert 1 <= len(options['sources']) <= 24
    for source in options['sources'].values():
        assert '\n \n' not in source['text']
        assert chunk.text[source['span_start']:source['span_end']] == source['text']
    marker = binding['prefix'] + binding['sources'][0]
    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={
            'choices': [{'message': {'content': json.dumps({'choices': [marker]})}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 5}})))
    draft = AnswerDraft.model_validate({'claims': [{'text': 'Fixed answer', 'citations': [
        {'passage': 0, 'quote': 'invalid quote'}]}]})
    service = QAService(None, None, model)
    choices = await service._generate('question', retrieval, fakes.job_context(), [],
                                      quote_repair=draft, quote_selections=options)
    draft.claims[0].citations[0].quote = choices.choices[0]
    resolved, mappings = service._resolve_quotes(draft, retrieval, options)
    assert mappings[0]['valid']
    assert resolved.claims[0].citations[0].quote == options['sources'][binding['sources'][0]]['text']


@pytest.mark.asyncio
async def test_empty_quote_candidates_do_not_send_repair(replay, monkeypatch):
    from tests.research.test_c34_qa_quote_recovery import run, setup

    service, calls, _, _ = setup(replay)
    monkeypatch.setattr(service, '_quote_options', lambda *args: {
        'sources': {}, 'references': [{'sources': []}]})
    answer, ctx, records = await run(replay, service)
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
    assert len(service.index.queries) == 1
    assert answer.status == 'PARTIAL' and answer.completion['verification_errors']
    assert answer.missing_evidence == []
    assert records[-1]['model_called'] is False
    assert records[-1]['provider_failure']['detail'] == 'NO_LEGAL_QUOTE_OPTIONS'


# Reuse only the isolated fixture setup; no historical suite is invoked here.
from tests.research.test_c34_qa_quote_recovery import replay as replay  # noqa: E402, F401


@pytest.mark.asyncio
@pytest.mark.parametrize('repair_ok', [True, False])
async def test_controller_persists_private_repair_without_new_retrieval(tmp_path, repair_ok):
    import re

    from paper_search.research.models import JobKind, PlanTask, ResearchPlan, TopicRead
    from paper_search.research.repository import ResearchRepository
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    task = PlanTask(question='Explain each method', answer_requirements=[
        AnswerRequirement(id='method', description='Explain method relation', paper_ids=[paper.id])])
    topic = TopicRead(title='C48 isolated', paper_ids=[paper.id], scope=scope,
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
            if calls.count(schema) == 2:
                assert 'First review:' in body['messages'][-1]['content']
                output['requirements'][0]['witnesses'] = [{
                    'item_index': 0, 'claim_id': claim_id[0],
                    'answer_quote': 'The module optimizes evidence grounding', 'relation': 'optimization',
                    'subject_quote': 'module' if repair_ok else 'outside answer',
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
    assert not any(e.payload.get('action') == 'RETRIEVE_PASSAGES' for e in events)
    (ARTIFACT / f'controller-{repair_ok}.json').write_text(json.dumps({
        'state': final.state, 'stop_reason': final.stop_reason, 'calls': calls,
        'review': review, 'usage': final.usage.model_dump(mode='json'),
        'repair_events': [e.model_dump(mode='json') for e in repairs],
        'reopened_repository': True, 'new_retrieval_actions': 0,
    }, ensure_ascii=False, indent=2))
