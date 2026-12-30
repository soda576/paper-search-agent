"""C51 literal failure replay and scripted source-ID production; no live providers."""
import copy
import json
from pathlib import Path
from uuid import UUID, uuid4

import httpx
import pytest

from paper_search.research.models import DocumentScope, RetrievalResult, RetrievedPassage
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft, QAService
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay
from tests.research.test_c34_qa_quote_recovery import Index

ARTIFACT = Path('artifacts/c52-quote-first-20261025')
FIXTURE = load_replay(Path(__file__).parent / 'fixtures/c52-c51-quote-first.json')


def envelope(raw):
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
        'content': json.dumps(raw)}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 30}})


catalog = fakes.quote_catalog

@pytest.fixture
def replay(tmp_path):
    repo = ResearchRepository(str(tmp_path / 'research.sqlite3'))
    repo.migrate()
    with repo.transaction() as conn:
        for table, rows in FIXTURE['tables'].items():
            for row in rows:
                conn.execute(f"INSERT INTO {table} ({','.join(row)}) VALUES "
                             f"({','.join('?' for _ in row)})", list(row.values()))
    audit = FIXTURE['audits'][-1]
    passages = []
    for cid in audit['retrieval']['chunk_ids']:
        chunk = repo.chunk(cid)
        document_id, paper_id = repo.index_owner(chunk.index_id)
        passages.append(RetrievedPassage(chunk=chunk, document_id=document_id,
                                         paper_id=paper_id, fusion_score=1))
    return repo, [DocumentScope.model_validate(x) for x in FIXTURE['scope']], passages


@pytest.mark.asyncio
async def test_c51_spent_local_repair_literal_correction_still_blocked(replay):
    repo, scope, passages = replay
    ctx = fakes.job_context()
    qid = UUID(FIXTURE['audits'][-1]['question_id'])
    for old in FIXTURE['audits'][:2]:
        old = {**old, 'job_id': str(ctx.job_id)}
        repo.save_qa_audit(old)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        return httpx.Response(200, json=FIXTURE['audits'][-1]['response'])

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    qa = QAService(repo, Index(passages), model)
    answer = await qa.answer(FIXTURE['audits'][-1]['question'], scope, ctx,
                             question_id=qid, phase='correction')
    assert len(answer.claims) == 6 and answer.failure.code == 'CITATION_VALIDATION_FAILED'
    assert answer.completion['verification_errors']
    assert len(calls) == ctx.ledger.usage.model_calls == 1
    assert len(repo.qa_audits(job_id=ctx.job_id, question_id=qid)) == 3
    (ARTIFACT / 'c51-literal-blocked.json').write_text(json.dumps({
        'answer': answer.model_dump(mode='json'), 'calls': calls,
        'audits': repo.qa_audits(job_id=ctx.job_id, question_id=qid),
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('phase', ['initial', 'correction'])
async def test_source_ids_resolve_even_after_two_prior_calls(replay, phase):
    repo, scope, passages = replay
    ctx, qid = fakes.job_context(), uuid4()
    for old in FIXTURE['audits'][:2]:
        repo.save_qa_audit({**old, 'job_id': str(ctx.job_id), 'question_id': str(qid),
                            'attempt_id': str(uuid4())})
    calls, raw_outputs = [], []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        sources = catalog(body['messages'][-1]['content'])
        assert sources, 'generation must offer bounded source IDs'
        sid, (prefix, source) = next(iter(sources.items()))
        raw = {'claims': [{'text': 'Scripted unchanged claim', 'kind': 'SYSTEM_INFERENCE',
                          'citations': [{'passage': source['passage'], 'quote': prefix + sid}]}]}
        raw_outputs.append(raw)
        return envelope(raw)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    qa = QAService(repo, Index(passages), model)
    answer = await qa.answer('Unrelated neutral question', scope, ctx, question_id=qid, phase=phase)
    assert answer.failure is None and len(answer.claims) == 1
    assert answer.claims[0].text == 'Scripted unchanged claim'
    assert answer.claims[0].kind.value == 'SYSTEM_INFERENCE'
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
    assert len(qa.index.queries) == 1 and ctx.ledger.usage.output_recoveries == 0
    audit = repo.qa_audit(answer.attempt_id)
    assert audit['raw_response'] == AnswerDraft.model_validate(raw_outputs[0]).model_dump(mode='json')
    selection = audit['quote_selection']
    assert all(m['valid'] for m in selection['resolved'])
    assert selection['strict_audit']['kept_claims'] == 1
    assert selection['reconstructed_draft'] != audit['raw_response']
    assert not selection['semantic_support_verified']
    for sid, (_, source) in catalog(calls[0]['messages'][-1]['content']).items():
        assert len(source['text']) <= 600
        assert int(sid.split('s')[1]) < 24 and source['passage'] < 8
    (ARTIFACT / f'provider-{phase}.json').write_text(json.dumps({
        'calls': calls, 'audit': audit, 'answer': answer.model_dump(mode='json'),
        'usage': ctx.ledger.snapshot().model_dump(mode='json'),
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['old_nonce', 'unknown', 'wrong_passage', 'cross_source'])
async def test_invalid_id_is_rejected_without_repair(replay, mode):
    repo, scope, passages = replay
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        sid, (prefix, source) = next(iter(catalog(body['messages'][-1]['content']).items()))
        quote, pi = prefix + sid, source['passage']
        if mode == 'old_nonce':
            quote = '@quote:old:' + sid
        elif mode == 'unknown':
            quote = prefix + 'unknown'
        elif mode == 'wrong_passage':
            pi = 999
        else:
            pi = (pi + 1) % len(passages)
        return envelope({'claims': [{'text': 'Unchanged claim', 'citations': [
            {'passage': pi, 'quote': quote}]}]})

    qa = QAService(repo, Index(passages), OpenAICompatibleResearchModel(
        'https://offline.invalid', 'offline', None, transport=httpx.MockTransport(respond)))
    answer = await qa.answer('neutral', scope, fakes.job_context())
    assert not answer.claims and answer.failure.code == 'CITATION_VALIDATION_FAILED'
    assert len(calls) == 1


@pytest.mark.parametrize('field', ['span_start', 'span_end', 'paper_id', 'document_id',
                                    'index_id', 'chunk_id', 'text', 'page', 'duplicate'])
def test_source_identity_offset_and_ambiguity_guards(replay, field):
    _, _, passages = replay
    retrieval = RetrievalResult(query='neutral', passages=passages, status='EVIDENCE_FOUND')
    options = QAService._quote_options(retrieval, {'raw_citations': [
        {'valid': False, 'passage': 0, 'claim_ordinal': 0, 'citation_ordinal': 0, 'reason': ''}]}, 'nonce')
    binding = options['references'][0]
    sid = binding['sources'][0]
    draft = AnswerDraft(claims=[{'text': 'Original', 'citations': [
        {'passage': 0, 'quote': binding['prefix'] + sid}]}])
    source = options['sources'][sid]
    if field == 'duplicate':
        passages[0].chunk.text += '\n' + source['text']
    elif field in ('span_start', 'span_end', 'page'):
        source[field] += 1
    else:
        source[field] += 'tampered'
    raw = copy.deepcopy(draft)
    resolved, mappings = QAService._resolve_quotes(draft, retrieval, options)
    assert not mappings[0]['valid'] and resolved == draft == raw


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['complete', 'unsupported', 'missing_pair'])
async def test_controller_source_ids_initial_and_correction_to_report(tmp_path, mode):
    from paper_search.research.models import AnswerRequirement, JobKind, PlanTask, ResearchPlan, TopicRead
    from tests.research.test_repair_regressions import indexed_scope

    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    task = PlanTask(question='Explain module optimization', answer_requirements=[
        AnswerRequirement(id='method', description='Explain module optimization', paper_ids=[paper.id])])
    topic = TopicRead(title='C52 isolated', paper_ids=[paper.id], scope=scope,
                     plan=ResearchPlan(tasks=[task], revision=1), plan_revision=1)
    repo.save_topic(topic)
    calls, outputs = [], []
    claim_text = 'The module optimizes evidence grounding'

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body['messages'][0]['content'].split('\n', 1)[1])['title']
        prompt = body['messages'][-1]['content']
        calls.append({'schema': schema, 'request': body})
        if schema == 'DecisionDraft':
            output = {'action': 'ANSWER_QUESTION', 'reason': 'offline fixture', 'args': {}}
        elif schema == 'AnswerDraft':
            sources = catalog(prompt)
            sid, (prefix, source) = next((sid, pair) for sid, pair in sources.items()
                                        if 'evidence grounding' in pair[1]['text'])
            # First round leaves a factual gap; correction supplies a distinct fixed claim.
            n = sum(c['schema'] == schema for c in calls)
            output = {'claims': [{'text': claim_text + ('.' if n == 2 else ''),
                                  'citations': [{'passage': source['passage'], 'quote': prefix + sid}]}]}
        elif schema == 'CompletionReview':
            evidence = json.loads(prompt.split('Evidence:\n', 1)[1])
            n = sum(c['schema'] == schema for c in calls)
            complete = n == 2 and mode == 'complete'
            supported = mode != 'unsupported'
            output = {'complete': complete, 'claim_ids': [evidence[-1]['id']],
                      'missing_evidence': [] if complete else ['Missing requested optimization relationship'],
                      'claim_reviews': [{'claim_id': c['id'], 'supported': supported,
                                        'context_chunk_ids': [s['chunk_id'] for s in c['sources']]}
                                       for c in evidence],
                      'requirements': [{'requirement_id': 'method', 'complete': complete,
                                        'supported': supported, 'claim_ids': [evidence[-1]['id']],
                                        'missing_evidence': [] if complete else ['Missing relationship'],
                                        'items': [{'subject': 'module', 'target': 'evidence grounding'}],
                                        'witnesses': [{'item_index': 0, 'claim_id': evidence[-1]['id'],
                                                      'answer_quote': claim_text, 'relation': 'optimization',
                                                      'subject_quote': 'module',
                                                      'relation_quote': 'optimizes',
                                                      'target_quote': 'evidence grounding'}]}]}
        else:
            assert schema == 'ReportDraft', schema  # No repair/recheck schemas allowed.
            output = {'missing_evidence': []}
        outputs.append(output)
        return envelope(output)

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'offline', None,
                                          transport=httpx.MockTransport(respond))
    for key in ('controller', 'qa', 'comparison', 'reports'):
        services[key].model = model
    budget_before = services['jobs'].default_budget.model_dump()
    job = services['jobs'].submit(JobKind.RESEARCH, {'topic_id': str(topic.id)})
    await services['jobs'].drain(timeout=3)
    reopened = ResearchRepository(repo.path)
    final, state = reopened.job(job.id), reopened.load_state(job.id)
    assert state is not None, final
    review = state.task_completion_reviews[str(task.id)]
    assert review['complete'] == (mode == 'complete'), (calls, review)
    assert services['jobs'].default_budget.model_dump() == budget_before
    schemas = [c['schema'] for c in calls]
    assert schemas.count('AnswerDraft') == schemas.count('CompletionReview') == 2, schemas
    assert final.usage.model_calls == final.usage.http_requests == len(calls)
    assert len(calls) == (8 if mode == 'missing_pair' else 7)
    assert final.usage.corrections == 1 and final.usage.output_recoveries == 0
    assert final.usage == state.usage
    report = reopened.report(state.report_id)
    assert final.stop_reason == 'PLAN_COMPLETE'  # Existing loop also stops after exhausted tasks.
    if mode == 'complete':
        assert len(report.claims) == 2
    elif mode == 'unsupported':
        assert not report.claims
    else:
        assert report.missing_evidence
    audits = reopened.qa_audits(job_id=job.id, question_id=task.id)
    assert [a['phase'] for a in audits] == ['initial', 'correction']
    assert all(a['kind'] == 'generation' and a['quote_selection']['strict_audit']['kept_claims'] == 1
               for a in audits)
    events = reopened.events(job.id)
    assert not any(e.payload.get('action') == 'RETRIEVE_PASSAGES' for e in events)
    (ARTIFACT / f'controller-{mode}.json').write_text(json.dumps({
        'scripted_not_real_model_success': True, 'calls': calls, 'outputs': outputs,
        'audits': audits, 'final': final.model_dump(mode='json'), 'review': review,
        'report': report.model_dump(mode='json'), 'budget': budget_before,
        'events': [e.model_dump(mode='json') for e in events],
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['cancel_before', 'cancel_after', 'budget', 'deadline_after'])
async def test_id_generation_preserves_stop_and_budget(replay, mode):
    repo, scope, passages = replay
    ctx, calls = fakes.job_context(), []
    if mode == 'cancel_before':
        ctx.cancel_requested = lambda: True
    if mode == 'budget':
        ctx.ledger.budget.max_model_calls = 0

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        sid, (prefix, source) = next(iter(catalog(body['messages'][-1]['content']).items()))
        if mode == 'cancel_after':
            ctx.cancel_requested = lambda: True
        if mode == 'deadline_after':
            ctx.deadline = ctx.ledger.now() - 1
        return envelope({'claims': [{'text': 'Cannot accept after stop', 'citations': [
            {'passage': source['passage'], 'quote': prefix + sid}]}]})

    qa = QAService(repo, Index(passages), OpenAICompatibleResearchModel(
        'https://offline.invalid', 'offline', None, transport=httpx.MockTransport(respond)))
    answer = await qa.answer('neutral', scope, ctx)
    assert not answer.claims
    assert answer.failure.category == ('CANCELLED' if mode.startswith('cancel') else 'BUDGET')
    assert len(calls) == ctx.ledger.usage.model_calls == (1 if mode.endswith('after') else 0)
    assert ctx.ledger.usage.corrections == ctx.ledger.usage.output_recoveries == 0


@pytest.mark.asyncio
async def test_mixed_literal_and_ids_preserve_raw_draft_and_unique_text(replay):
    repo, scope, passages = replay
    ctx, calls, outputs = fakes.job_context(), [], []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        prompt = body['messages'][-1]['content']
        sources = catalog(prompt)
        sid, (prefix, source) = next(iter(sources.items()))
        # The first source in each passage is in order, and source text is sent only once.
        for pi in range(min(len(passages), 8)):
            spans = [s['span_start'] for _, s in sources.values() if s['passage'] == pi]
            assert spans == sorted(spans)
        assert 'section=' in prompt
        output = {'claims': [{'text': 'Keep original text', 'kind': 'AUTHOR_LIMITATION',
                              'citations': [{'passage': source['passage'], 'quote': source['text']},
                                            {'passage': source['passage'], 'quote': prefix + sid}]}],
                  'missing_evidence': ['Keep original gap']}
        outputs.append(output)
        return envelope(output)

    qa = QAService(repo, Index(passages), OpenAICompatibleResearchModel(
        'https://offline.invalid', 'offline', None, transport=httpx.MockTransport(respond)))
    answer = await qa.answer('neutral', scope, ctx)
    assert answer.failure is None and len(calls) == 1
    audit = repo.qa_audit(answer.attempt_id)
    raw = AnswerDraft.model_validate(outputs[0])
    resolved = AnswerDraft.model_validate(audit['quote_selection']['reconstructed_draft'])
    assert QAService._quote_only(raw, resolved, audit)
    assert raw.claims[0].citations[0] == resolved.claims[0].citations[0]
    assert answer.missing_evidence == raw.missing_evidence
