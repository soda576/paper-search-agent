"""Offline C26: actual C25 initial response; all supplemental responses synthetic."""
import json
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from paper_search.research.evidence import validate_citation
from paper_search.research.models import (
    DocumentScope,
    JobKind,
    JobState,
    ResearchJobRead,
    RetrievalResult,
    RetrievedPassage,
)
from paper_search.research.providers import OpenAICompatibleResearchModel, ProviderFailed
from paper_search.research.qa import QAService
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay

FIXTURE = Path(__file__).parent / 'fixtures/c26-partial-replay.json'


@pytest.fixture
def replay(tmp_path):
    data = load_replay(FIXTURE)
    repo = ResearchRepository(str(tmp_path / 'research.sqlite3'))
    repo.migrate()
    with repo.transaction() as conn:
        for table, rows in data['tables'].items():
            for row in rows:
                keys = list(row)
                conn.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                             list(row.values()))
    scope = [DocumentScope.model_validate(s) for s in data['scope']]
    passages = []
    for chunk_id in data['chunk_ids']:
        chunk = repo.chunk(chunk_id)
        document_id, paper_id = repo.index_owner(chunk.index_id)
        passages.append(RetrievedPassage(chunk=chunk, document_id=document_id,
                                        paper_id=paper_id, fusion_score=1))
    return repo, scope, passages, data


class Index:
    def __init__(self, scope, first, second):
        self.scope, self.first, self.second = scope, first, second
        self.queries = []
        self.failure = None

    async def retrieve(self, query, scope, ctx):
        assert scope == self.scope
        self.queries.append(query)
        if len(self.queries) > 1 and self.failure:
            raise self.failure
        return RetrievalResult(query=query, scope=scope, status='EVIDENCE_FOUND',
                               passages=self.first if len(self.queries) == 1 else self.second)

    def expand_context(self, retrieval, limit, **kwargs):
        assert limit == 8
        return retrieval


def setup(replay, outputs=None, *, neutral=False):
    repo, scope, passages, data = replay
    if neutral:
        for p, text in zip(passages[:2], ['Cedar records the sensor signal.',
                                         'Cedar calibrates using a reference pulse.'], strict=True):
            with repo.transaction() as conn:
                conn.execute('UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?',
                             (text, str(p.document_id), p.chunk.page))
                conn.execute('UPDATE chunks SET text=?, span_start=0, span_end=? WHERE id=?',
                             (text, len(text), p.chunk.id))
            p.chunk = repo.chunk(p.chunk.id)
        first = {'claims': [{'text': 'Cedar records signals.', 'citations': [
            {'passage': 0, 'quote': passages[0].chunk.text}]}],
                 'missing_evidence': ['Reference pulse calibration procedure']}
        second = {'claims': [{'text': 'Cedar calibrates using a reference pulse.', 'citations': [
            {'passage': 0, 'quote': passages[1].chunk.text}]}], 'missing_evidence': []}
        index = Index(scope, passages[:1], passages[1:2])
    else:
        first = data['raw']
        second = {'claims': [data['raw']['claims'][0]], 'missing_evidence': ['Synthetic remaining gap']}
        index = Index(scope, passages, passages)
    scripted = [first, second] if outputs is None else outputs(first, second)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= len(scripted), 'unexpected provider request'
        raw = scripted[len(calls) - 1]
        if isinstance(raw, int):
            return httpx.Response(raw, json={'error': {'message': 'synthetic provider failure'}})
        content = calls[-1]['messages'][-1]['content']
        if 'Quote selection options:\n' in content:
            options = json.loads(content.split('Quote selection options:\n')[1]
                                 .split('\nOriginal AnswerDraft:')[0])
            raw = {'choices': ['@quote:invalid-scripted-selection' for _ in options['references']]}
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {
            'content': json.dumps(raw)}}], 'usage': {'prompt_tokens': 20, 'completion_tokens': 20}})

    model = OpenAICompatibleResearchModel('https://offline.invalid', 'fixture', None,
                                          transport=httpx.MockTransport(respond))
    return QAService(repo, index, model), calls, first, second


async def run(replay, qa, **kwargs):
    repo, scope, _, data = replay
    ctx = kwargs.pop('ctx', fakes.job_context())
    repo.save_job(ResearchJobRead(id=ctx.job_id, kind=JobKind.QA, state=JobState.RUNNING), input_payload={})
    result = await qa.answer_with_correction(data['question'], scope, ctx, **kwargs)
    repo.save_answer(ctx.job_id, result)
    assert ResearchRepository(repo.path).answers_for_job(ctx.job_id) == [result]
    assert all(validate_citation(c, scope, repo)[0] for c in result.citations)
    return result, ctx


@pytest.mark.asyncio
async def test_actual_c25_partial_replay(replay, tmp_path):
    qa, calls, first, _ = setup(replay)
    result, ctx = await run(replay, qa, correct_partial=True)
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    assert ctx.ledger.usage.corrections == 1
    assert len(result.claims) == 5 and result.status == 'PARTIAL'
    assert result.missing_evidence == ['Synthetic remaining gap']
    assert all(gap in qa.index.queries[1] for gap in first['missing_evidence'])
    assert all(gap in calls[1]['messages'][-1]['content'] for gap in first['missing_evidence'])
    audits = replay[0].qa_audits(job_id=ctx.job_id, question_id=result.question_id)
    assert [a['phase'] for a in audits] == ['initial', 'correction']
    assert audits[0]['raw_response'] == first
    assert result.attempt_ids == [a['attempt_id'] for a in audits]
    (tmp_path / 'c25-replay-witness.json').write_text(json.dumps({
        'second_response': 'SYNTHETIC, not a quality acceptance', 'answer': result.model_dump(mode='json'),
        'audits': audits, 'queries': qa.index.queries,
    }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
async def test_neutral_new_passage_completes_without_losing_first_claim(replay):
    qa, calls, first, _ = setup(replay, neutral=True)
    result, _ = await run(replay, qa, correct_partial=True)
    assert len(calls) == 2 and result.status == 'ANSWERED'
    assert len(result.claims) == len(result.citations) == 2
    assert result.claims[0].text == first['claims'][0]['text']
    assert not result.missing_evidence and result.completion['complete']
    assert 'reference pulse' not in calls[0]['messages'][-1]['content'].lower().split('passages:')[1]
    assert 'Reference pulse calibration procedure' in qa.index.queries[1]


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [
    'service', 'budget', 'budget_model', 'insufficient', 'invalid', 'remaining',
    'cancel_after_initial', 'provider_error',
])
async def test_failed_or_partial_supplement_preserves_valid_first(replay, mode):
    def outputs(first, second):
        if mode == 'provider_error':
            return [first, 401]
        if mode == 'insufficient':
            second = {'claims': [], 'missing_evidence': ['Calibration still unavailable']}
        elif mode == 'invalid':
            second['claims'][0]['citations'][0]['quote'] = 'fabricated quote'
        elif mode == 'remaining':
            second['missing_evidence'] = ['New real remaining gap']
        return [first, second]
    qa, calls, first, _ = setup(replay, outputs, neutral=True)
    ctx = fakes.job_context()
    if mode == 'service':
        qa.index.failure = ProviderFailed('OFFLINE_SERVICE_FAILED', 'synthetic failure')
    if mode == 'cancel_after_initial':
        original = qa.answer

        async def cancel_after_answer(*args, **kwargs):
            answer = await original(*args, **kwargs)
            ctx.cancel_requested = lambda: True
            return answer

        qa.answer = cancel_after_answer
    if mode == 'budget':
        ctx.ledger.budget.max_corrections = 0
    if mode == 'budget_model':
        ctx.ledger.budget.max_model_calls = 1
    result, _ = await run(replay, qa, ctx=ctx, correct_partial=True)
    assert result.status == 'PARTIAL' and result.claims[0].text == first['claims'][0]['text']
    assert result.missing_evidence and not result.completion['complete']
    if mode != 'remaining':
        assert first['missing_evidence'][0] in result.missing_evidence
    else:
        assert result.missing_evidence == ['New real remaining gap']
    if mode in ('budget', 'budget_model', 'service', 'invalid', 'cancel_after_initial', 'provider_error'):
        assert result.failure is not None
    assert len(calls) <= 2


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', [
    'default_agent', 'answered', 'empty_gap', 'invalid', 'correction', 'cancel', 'provider_error',
])
async def test_no_extra_automatic_call(replay, mode):
    def outputs(first, second):
        if mode == 'provider_error':
            return [401]
        if mode in ('answered', 'empty_gap'):
            first['missing_evidence'] = [] if mode == 'answered' else ['  ']
        if mode == 'invalid':
            first['claims'][0]['citations'][0]['quote'] = 'fabricated quote'
            return [first, first]  # Quote recovery must not become corrective retrieval.
        return [first]
    qa, calls, _, _ = setup(replay, outputs, neutral=True)
    kwargs = {'correct_partial': mode != 'default_agent'}
    if mode == 'correction':
        kwargs['phase'] = 'correction'
    if mode == 'cancel':
        kwargs['ctx'] = fakes.job_context(cancel=lambda: True)
    result, _ = await run(replay, qa, **kwargs)
    assert len(calls) == (0 if mode == 'cancel' else 2 if mode == 'invalid' else 1)
    if mode == 'invalid':
        assert len(qa.index.queries) == 1
        assert result.failure.code == 'CITATION_VALIDATION_FAILED'


@pytest.mark.parametrize('failed', [False, True])
def test_single_qa_api_job_persists_answer_and_audit_links(replay, tmp_path, failed):
    # Uses the real API, run_qa binding, JobManager and SQLite. No PDF ingestion.
    from tests.research.test_research_api import build_client, wait_for

    qa, calls, _, _ = setup(replay, neutral=True)
    repo, scope, _, _ = replay
    client, research = build_client(tmp_path, model=qa.model)
    if failed:
        qa.index.failure = ProviderFailed('OFFLINE_SERVICE_FAILED', 'synthetic failure')
    research['index'].retrieve = qa.index.retrieve
    research['index'].expand_context = qa.index.expand_context
    with client:
        conv = client.post('/api/v1/research/conversations', json={
            'scope': [s.model_dump(mode='json') for s in scope]}).json()
        response = client.post(f"/api/v1/research/conversations/{conv['id']}/questions",
                               json={'question': 'How does Cedar record and calibrate signals?'})
        assert response.status_code == 200
        job = wait_for(client, response.json()['job']['id'])
        assert job['state'] == ('FAILED' if failed else 'COMPLETED')
        result = client.get(f"/api/v1/research/jobs/{job['id']}/result").json()['result']
        assert result['status'] == ('PARTIAL' if failed else 'ANSWERED')
        assert len(result['claims']) == len(calls) == (1 if failed else 2)
        if failed:
            assert result['failure']['code'] == 'OFFLINE_SERVICE_FAILED'
            assert result['missing_evidence']
        stored = ResearchRepository(repo.path).answers_for_job(UUID(job['id']))[0]
        assert stored.model_dump(mode='json') == result
        audits = repo.qa_audits(job_id=UUID(job['id']), question_id=stored.question_id)
        assert stored.attempt_ids == [a['attempt_id'] for a in audits]
        messages = client.get(f"/api/v1/research/conversations/{conv['id']}/messages").json()
        assert messages[-1]['answer'] == result
        (tmp_path / 'api-witness.json').write_text(json.dumps({
            'job': job, 'result': result, 'audits': audits, 'messages': messages,
        }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize('mode', ['no_scope', 'model_error', 'verification_errors'])
async def test_other_ineligible_results_do_not_correct(replay, mode):
    qa, calls, _, _ = setup(replay, neutral=True)
    if mode == 'no_scope':
        replay[1].clear()
    elif mode == 'model_error':
        qa.model = None
    else:
        original = qa.answer

        async def pending(*args, **kwargs):
            answer = await original(*args, **kwargs)
            answer.completion = {'verification_errors': ['Pending verification']}
            return answer

        qa.answer = pending
    result, _ = await run(replay, qa, correct_partial=True)
    assert len(calls) == (1 if mode == 'verification_errors' else 0)
    assert len(qa.index.queries) <= 1
    assert result.status != 'ANSWERED'


@pytest.mark.asyncio
async def test_agent_tools_partial_keeps_external_correction_allowance(replay):
    from uuid import uuid4

    from paper_search.research.models import (
        PlanTask,
        ResearchAction,
        ResearchDecision,
        ResearchPlan,
        ResearchState,
    )
    from paper_search.research.reports import ReportService
    from paper_search.research.tools import ResearchTools

    qa, calls, _, _ = setup(replay, neutral=True)
    repo, scope, passages, _ = replay
    ctx = fakes.job_context()
    repo.save_job(ResearchJobRead(id=ctx.job_id, kind=JobKind.RESEARCH, state=JobState.RUNNING),
                  input_payload={})
    task = PlanTask(question='Describe Cedar')
    state = ResearchState(topic_id=uuid4(), job_id=ctx.job_id, scope=scope,
                          plan=ResearchPlan(tasks=[task]))
    tools = ResearchTools(repo, None, qa.index, qa, None, ReportService(repo))
    tools._remember_passages(state, task, [passages[0].chunk.id])
    outcome = await tools._answer_question(
        ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id), state, ctx,
    )
    assert outcome.status == 'PARTIAL'
    assert len(calls) == ctx.ledger.usage.model_calls == 1
    assert ctx.ledger.usage.corrections == 0
    assert repo.answers_for_job(ctx.job_id)[0].status == 'PARTIAL'


@pytest.mark.asyncio
@pytest.mark.parametrize('entry', [False, True])
async def test_existing_empty_evidence_correction_remains(replay, entry):
    def outputs(first, second):
        return [{'claims': [], 'missing_evidence': ['No evidence initially']}, second]

    qa, calls, _, _ = setup(replay, outputs, neutral=True)
    result, ctx = await run(replay, qa, correct_partial=entry)
    assert result.status == 'ANSWERED' and len(result.claims) == 1
    assert len(calls) == 2 and ctx.ledger.usage.corrections == 1
    assert 'method experiment result limitation' in qa.index.queries[1]


@pytest.mark.asyncio
async def test_gap_query_is_bounded_and_keeps_original_question(replay):
    def outputs(first, second):
        first['missing_evidence'] = ['Calibration protocol ' + 'x' * 4000]
        return [first, second]

    qa, _, _, _ = setup(replay, outputs, neutral=True)
    await run(replay, qa, correct_partial=True)
    query = qa.index.queries[1]
    assert query.startswith(replay[3]['question'] + '\nMissing evidence: Calibration protocol')
    assert len(query) <= len(replay[3]['question']) + len('\nMissing evidence: ') + 1600
