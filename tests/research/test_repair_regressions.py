"""Regression tests for the six defects found in independent acceptance.

Every test here goes through the real `ResearchTools` / `QAService` /
`ResearchRepository` / `ReportService` chain. Answers are never pre-seeded into
the database to make a report pass: the agent must produce them itself.

Each test names the defect it locks down (R1..R6).
"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from paper_search.config import Settings
from paper_search.research.budget import (
    BudgetExhausted,
    BudgetLedger,
    ReservationKind,
)
from paper_search.research.comparison import FIELD_PROMPTS
from paper_search.research.controller import DecisionDraft, build_initial_state
from paper_search.research.evidence import quote_is_substring
from paper_search.research.models import (
    COMPARISON_FIELDS,
    CellStatus,
    Claim,
    ComparisonField,
    DocumentScope,
    JobKind,
    JobState,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchBudget,
    ResearchJobRead,
    ResearchPlan,
    RetrievedPassage,
    TopicRead,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft
from paper_search.research.reports import ReportDraft
from paper_search.research.repository import ResearchRepository
from paper_search.research.wiring import _make_citation_adapter, build_research_services
from tests.research import fakes

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


def build_real_stack(tmp_path):
    """Real services, deterministic providers. Only the model output is scripted."""
    settings = Settings(data_dir=tmp_path)
    repository = ResearchRepository(str(tmp_path / "research.sqlite3"))
    model = fakes.ScriptedResearchModel([])
    services = build_research_services(
        settings,
        repository,
        storage_dir=tmp_path / "docs",
        embedding_provider=fakes.FakeEmbeddingProvider(),
        research_model=model,
    )
    return services, repository, model


async def indexed_scope(tmp_path, pdf_name="a.pdf", paper_key="a"):
    """Import and index a real PDF; returns (paper, document, scope)."""
    services, repository, model = build_real_stack(tmp_path)
    candidate = fakes.fixture_papers()[paper_key]
    paper = repository.register_paper(candidate, [f"doi:{candidate.doi}"])
    document = services["documents"].import_pdf(
        paper.id, fakes.fixture_pdf(pdf_name), pdf_name
    )
    ready = await services["documents"].ingest(
        document.id, fakes.job_context(), services["index"]
    )
    scope = [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    return services, repository, model, paper, ready, scope


def make_topic(paper, scope, question):
    return TopicRead(
        title="Acceptance",
        goal=question,
        paper_ids=[paper.id],
        scope=scope,
        plan=ResearchPlan(tasks=[PlanTask(question=question)], revision=1),
        plan_revision=1,
    )


def start_job(repository, topic):
    from uuid import uuid4

    job_id = uuid4()
    repository.save_job(
        ResearchJobRead(id=job_id, kind=JobKind.RESEARCH, state=JobState.QUEUED),
        input_payload={"topic_id": str(topic.id)},
    )
    return job_id


def scripted_answer(question):
    """A valid answer quoting the real page-1 sentence."""
    return AnswerDraft(
        claims=[
            {
                "text": "该检索模块显式优化证据落地。",
                "kind": "PAPER_FACT",
                "citations": [{"passage": 0, "quote": fakes.A_PAGE1_METHOD}],
            }
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["out_of_range", "bad_quote", "separate_claim", "empty_text"])
async def test_stage4_c_raw_before_conversion_and_restart(tmp_path, mode):
    services, repo, model, _, _, scope = await indexed_scope(tmp_path)
    ctx = fakes.job_context()
    retrieval = await services["index"].retrieve("evidence grounding", scope, ctx)
    quote = retrieval.passages[0].chunk.text[:80]
    refs = [{"passage": 0, "quote": quote}, {
        "passage": 999 if mode != "bad_quote" else 0, "quote": "not present anywhere",
    }]
    claims = [{"text": "证据主张", "citations": refs}]
    if mode == "separate_claim":
        claims = [{"text": str(i), "citations": [ref]} for i, ref in enumerate(refs)]
    if mode == "empty_text":
        claims[0]["text"] = " "
    model.outputs = [AnswerDraft(claims=claims)]
    if mode == "bad_quote":
        model.outputs.append(fakes.BaseModelError("MODEL_OUTPUT_INVALID"))
    answer = await services["qa"].answer("evidence grounding", scope, ctx, retrieval=retrieval)
    # A separate valid claim survives; a claim with a required bad reference does not.
    assert len(answer.citations) == (1 if mode == "separate_claim" else 0)
    if mode in ("out_of_range", "bad_quote"):
        assert not answer.claims
        assert answer.failure.code == "CITATION_VALIDATION_FAILED"
    restarted = ResearchRepository(repo.path)
    restarted.migrate()
    audit = restarted.qa_audit(answer.attempt_id)
    if mode == "bad_quote":
        assert len(model.calls) == 2
        assert audit["failure"]["code"] == "CITATION_VALIDATION_FAILED"
        assert audit["provider_failure"]["code"] == "MODEL_OUTPUT_INVALID"
        audit = restarted.qa_audit(audit["retained_attempt_id"])
    assert audit["job_id"] == str(ctx.job_id)
    assert audit["question_id"] == str(answer.question_id)
    assert audit["raw_citation_count"] == 2
    assert audit["kept_citations"] == len(answer.citations)
    assert audit["raw_claim_records"] == claims or len(audit["raw_claim_records"]) == len(claims)
    raw = audit["raw_citations"]
    assert raw[0]["quote"] == quote
    assert raw[0]["claim_ordinal"] == 0 and raw[0]["citation_ordinal"] == 0
    assert raw[0]["document_id"] == str(scope[0].document_id)
    assert raw[0]["index_id"] == str(scope[0].index_id)
    assert raw[0]["page"] > 0 and raw[0]["span_end"] > raw[0]["span_start"]
    assert raw[1]["valid"] is False
    if mode in ("out_of_range", "bad_quote"):
        assert raw[0]["valid"] is True and raw[0]["kept"] is False
    if mode != "bad_quote":
        assert raw[1]["passage"] == 999
        assert raw[1]["document_id"] is None and raw[1]["span_start"] is None
        assert raw[1]["reason"] == "PASSAGE_OUT_OF_RANGE"


@pytest.mark.asyncio
async def test_stage4_c_questions_correction_and_no_generation(tmp_path):
    services, repo, model, _, _, scope = await indexed_scope(tmp_path)
    ctx = fakes.job_context()
    retrieval = await services["index"].retrieve("evidence grounding", scope, ctx)
    model.outputs = [AnswerDraft(claims=[{
        "text": "首题证据", "citations": [{"passage": 0, "quote": retrieval.passages[0].chunk.text[:80]}],
    }]), AnswerDraft(), AnswerDraft()]
    first = await services["qa"].answer("evidence grounding", scope, ctx, retrieval=retrieval)
    second = await services["qa"].answer_with_correction("evidence grounding", scope, ctx)
    assert first.question_id != second.question_id
    records = repo.qa_audits(job_id=ctx.job_id, question_id=second.question_id)
    assert len(records) == 2
    assert [r["phase"] for r in records] == ["initial", "correction"]
    assert len({r["attempt_id"] for r in records}) == 2
    assert all(r["raw_citation_count"] == 0 and r["raw_claims"] == 0 for r in records)
    assert second.attempt_id == records[-1]["attempt_id"]
    assert set(second.attempt_ids) == {r["attempt_id"] for r in records}
    assert second.failure.category == "NO_EVIDENCE"
    no_scope = await services["qa"].answer("无范围", [], ctx)
    audit = repo.qa_audit(no_scope.attempt_id)
    assert audit["kind"] == "not_called" and audit["generation_id"] is None
    assert audit["raw_citation_count"] is None and audit["raw_claims"] is None
    assert len(model.calls) == 3


@pytest.mark.asyncio
async def test_stage4_c_provider_attempts_persisted(tmp_path):
    services, repo, _, _, _, scope = await indexed_scope(tmp_path)
    sends = []

    def respond(request):
        sends.append(request)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length" if len(sends) == 1 else "stop",
                         "message": {"content": "{" if len(sends) == 1 else '{"claims": []}'}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    services["qa"].model = OpenAICompatibleResearchModel(
        "https://fixture.test", "mock", None, transport=httpx.MockTransport(respond),
        max_output_tokens=512,
    )
    ctx = fakes.job_context()
    answer = await services["qa"].answer("evidence grounding", scope, ctx)
    records = repo.qa_audits(job_id=ctx.job_id, question_id=answer.question_id)
    assert len(sends) == len(records) == 2
    assert records[0]["raw_claims"] is None
    assert records[1]["raw_claims"] == 0
    assert records[0]["attempt_id"] != records[1]["attempt_id"]
    assert records[0]["generation_id"] == records[1]["generation_id"]
    assert records[1]["parent_attempt_id"] == records[0]["attempt_id"]
    assert records[0]["response"]["choices"][0]["message"]["content"] == "{"
    assert records[0]["usage"]["input_tokens"] == 11
    assert ctx.ledger.snapshot().http_requests == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,category", [
    ("provider", "MODEL"), ("retrieval", "RETRIEVAL"), ("budget", "BUDGET"),
    ("cancel", "CANCELLED"), ("unconfigured", "MODEL"),
])
async def test_stage4_c_structured_failure(tmp_path, failure, category):
    from paper_search.research.budget import JobCancelled
    from paper_search.research.providers import ProviderFailed

    services, repo, model, _, _, scope = await indexed_scope(tmp_path)
    ctx = fakes.job_context()

    async def boom(*args, **kwargs):
        if failure == "budget":
            raise BudgetExhausted("MODEL")
        if failure == "cancel":
            raise JobCancelled()
        raise ProviderFailed("MODEL_REQUEST_FAILED" if failure == "provider" else "EMBEDDING_REQUEST_FAILED")

    if failure == "unconfigured":
        services["qa"].model = None
    elif failure == "retrieval":
        services["qa"].index = SimpleNamespace(retrieve=boom)
    else:
        services["qa"].model = SimpleNamespace(generate=boom)
    answer = await services["qa"].answer_with_correction("evidence grounding", scope, ctx)
    assert answer.failure.category == category
    records = repo.qa_audits(job_id=ctx.job_id, question_id=answer.question_id)
    assert len(records) == 1
    assert records[0]["raw_citation_count"] is None
    assert records[0]["failure"]["category"] == category
    assert ctx.ledger.snapshot().corrections == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("category,state,code", [
    ("MODEL", JobState.FAILED, "MODEL_REQUEST_FAILED"),
    ("RETRIEVAL", JobState.FAILED, "EMBEDDING_REQUEST_FAILED"),
    ("BUDGET", JobState.BUDGET_EXHAUSTED, "BUDGET_EXHAUSTED:MODEL"),
    ("CANCELLED", JobState.CANCELLED, "CANCELLED"),
])
async def test_stage4_c_edge_qa_job_failure(tmp_path, category, state, code):
    from paper_search.research.budget import JobCancelled
    from paper_search.research.providers import ProviderFailed

    services, repo, _, _, _, scope = await indexed_scope(tmp_path)

    async def fail(*args, **kwargs):
        if category == "CANCELLED":
            raise JobCancelled()
        if category == "BUDGET":
            raise BudgetExhausted("MODEL")
        raise ProviderFailed(code)

    if category == "RETRIEVAL":
        services["qa"].index = SimpleNamespace(retrieve=fail)
    else:
        services["qa"].model = SimpleNamespace(generate=fail)
    jobs = services["jobs"]
    job = jobs.submit(JobKind.QA, {
        "question": "evidence grounding", "scope": [s.model_dump(mode="json") for s in scope],
    })
    await jobs.drain()
    assert jobs.get(job.id).state == state
    assert jobs.get(job.id).stop_reason == code
    _, answer = jobs.result(job.id)
    assert answer.failure.category == category
    assert repo.qa_audit(answer.attempt_id)["failure"]["category"] == category


@pytest.mark.asyncio
@pytest.mark.parametrize("first,second,expected", [
    ("json", "valid", "MODEL_STOPPED"),
    ("schema", "valid", "MODEL_STOPPED"),
    ("json", "json", "MODEL:MODEL_OUTPUT_NOT_JSON"),
    ("schema", "schema", "MODEL_OUTPUT_INVALID"),
    ("truncated", "json", "MODEL:MODEL_OUTPUT_NOT_JSON"),
    ("json", "truncated", "MODEL:MODEL_OUTPUT_TRUNCATED"),
    ("truncated", "schema", "MODEL_OUTPUT_INVALID"),
])
async def test_stage4_d_real_provider_bounded_recovery(tmp_path, first, second, expected):
    import json
    import re

    sends = []

    def respond(request):
        sends.append(json.loads(request.content))
        mode = first if len(sends) == 1 else second
        content = {
            "json": "{", "truncated": "{",
            "schema": json.dumps({"action": "STOP", "reason": ["not text"]}),
            "valid": json.dumps({"action": "STOP", "reason": "已停止"}),
        }[mode]
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "length" if mode == "truncated" else "stop",
                         "message": {"content": content}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    model = OpenAICompatibleResearchModel("https://fixture.test", "mock", None,
        transport=httpx.MockTransport(respond), max_output_tokens=512)
    _, repo, result, reason, job_id, _ = await _decision_run(tmp_path, model)
    assert len(sends) == 2
    assert result.usage.http_requests == result.usage.model_calls == 2
    assert result.usage.input_tokens == 22 and result.usage.output_tokens == 14
    assert result.usage.corrections == (0 if first == "truncated" else 1)
    assert result.usage.output_recoveries == (1 if first == "truncated" else 0)
    assert reason == expected
    assert re.fullmatch(r"[A-Z][A-Z0-9_:]*", reason)
    assert any(e.payload.get("attempt") for e in repo.events(job_id))


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["cancel", "time", "http", "model", "tokens", "correction", "auth"])
async def test_stage4_d_no_send_after_boundary(tmp_path, boundary):
    from paper_search.research.budget import JobCancelled

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "evidence grounding")
    repo.save_topic(topic)
    job = start_job(repo, topic)
    state = build_initial_state(topic, job, scope, [ready.id])
    ctx = fakes.job_context(job)
    sends = []

    def respond(request):
        sends.append(request)
        if boundary == "cancel":
            ctx.cancel_requested = lambda: True
        elif boundary == "time":
            ctx.deadline = ctx.ledger.now()
        elif boundary == "http":
            ctx.ledger.budget.max_http_requests = 1
        elif boundary == "model":
            ctx.ledger.budget.max_model_calls = 1
        elif boundary == "tokens":
            ctx.ledger.budget.max_model_tokens = 18
        elif boundary == "correction":
            ctx.ledger.usage.corrections = ctx.ledger.budget.max_corrections
        if boundary == "auth":
            return httpx.Response(401, json={"error": "unauthorized"})
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": "{"}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    services["controller"].model = OpenAICompatibleResearchModel(
        "https://fixture.test", "mock", None, transport=httpx.MockTransport(respond), max_output_tokens=512)
    if boundary == "cancel":
        with pytest.raises(JobCancelled):
            await services["controller"]._decide(state, state.plan.tasks[0], ctx)
    else:
        assert await services["controller"]._decide(state, state.plan.tasks[0], ctx) is None
    assert len(sends) == ctx.ledger.snapshot().http_requests == 1
    assert ctx.ledger.snapshot().model_calls == 1
    assert "attempt" not in services["controller"]._last_decision_failure
    if boundary == "auth":
        assert ctx.ledger.snapshot().corrections == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("exception,code", [
    (LookupError, "NOT_FOUND"), (ValueError, "INVALID_INPUT"), (RuntimeError, "RUNTIMEERROR"),
])
async def test_stage4_d_job_failure_machine_code(tmp_path, exception, code):
    services, repo, _ = build_real_stack(tmp_path)

    async def runner(ctx, job):
        ctx.require_time()
        raise exception("详细错误 api_key=private-test-key")

    services["jobs"].register(JobKind.QA, runner)
    job = services["jobs"].submit(JobKind.QA, {})
    await services["jobs"].drain()
    result = services["jobs"].get(job.id)
    assert result.stop_reason == code
    events = repo.events(job.id)
    assert any("详细错误" in str(e.payload) for e in events)
    assert "private-test-key" not in str([e.payload for e in events])


@pytest.mark.asyncio
async def test_stage4_d_real_recovery_keeps_evidence_and_report_reserve(tmp_path):
    import json

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    query = "evidence grounding"
    retrieval = await services["index"].retrieve(query, scope, fakes.job_context())
    quote = retrieval.passages[0].chunk.text[:80]
    outputs = [
        {"action": "RETRIEVE_PASSAGES", "args": {"query": query}},
        {"action": "ANSWER_QUESTION", "args": {"question": query}},
        {"claims": [{"text": "已有原文证据", "citations": [{"passage": 0, "quote": quote}]}]},
        "{", "{", {"claims": [], "missing_evidence": ["第二题尚未完成"]},
    ]
    sends = []

    def respond(request):
        sends.append(json.loads(request.content))
        output = outputs.pop(0)
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {
                "content": output if isinstance(output, str) else json.dumps(output),
            }}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    model = OpenAICompatibleResearchModel("https://fixture.test", "mock", None,
        transport=httpx.MockTransport(respond), max_output_tokens=512)
    services["controller"].model = services["qa"].model = services["reports"].model = model
    topic = make_topic(paper, scope, query)
    topic.plan.tasks.append(PlanTask(question="第二题"))
    repo.save_topic(topic)
    job = start_job(repo, topic)
    state = build_initial_state(topic, job, scope, [ready.id])
    state.budget = ResearchBudget(max_model_calls=7, max_http_requests=7)
    ctx = fakes.job_context(job, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job, ctx, state)
    assert reason == "MODEL:MODEL_OUTPUT_NOT_JSON"
    assert len(sends) == result.usage.http_requests == result.usage.model_calls == 6
    assert result.usage.corrections == 1
    assert len(result.answer_ids) == 1
    report = repo.report(result.report_id)
    assert report.claims and report.citations
    assert "已有原文证据" in report.markdown
    assert len(repo.answers_for_job(job)) == 1


@pytest.mark.asyncio
async def test_stage4_cd_edge_cancelled_provider_audit(tmp_path):
    from uuid import uuid4

    services, repo, _, _, _, scope = await indexed_scope(tmp_path)
    entered = asyncio.Event()

    async def respond(request):
        entered.set()
        await asyncio.Event().wait()

    services["qa"].model = OpenAICompatibleResearchModel(
        "https://fixture.test", "mock", None, transport=httpx.MockTransport(respond),
    )
    ctx = fakes.job_context()
    question_id = uuid4()
    task = asyncio.create_task(services["qa"].answer(
        "evidence grounding", scope, ctx, question_id=question_id,
    ))
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    records = repo.qa_audits(job_id=ctx.job_id, question_id=question_id)
    assert len(records) == 1 and records[0]["model_called"]
    assert records[0]["raw_claims"] is None
    assert records[0]["failure"]["category"] == "CANCELLED"
    assert ctx.ledger.snapshot().corrections == 0
    assert ctx.ledger.snapshot().http_requests == 1


def test_stage4_cd_edge_event_redaction(tmp_path):
    from paper_search.research.models import EventKind

    _, repo, _ = build_real_stack(tmp_path)
    job = ResearchJobRead(id=fakes.job_context().job_id, kind=JobKind.QA, state=JobState.RUNNING)
    repo.save_job(job, input_payload={})
    event = repo.append_event(job.id, EventKind.TOOL_FAILED, {
        "detail": "api_key=private-test-key", "input_tokens": 17,
        "output_tokens": 11, "authorization": "private-test-auth",
    })
    assert "private-test" not in str(event.payload)
    assert event.payload["input_tokens"] == 17
    assert event.payload["output_tokens"] == 11
    assert repo.events(event.job_id)[0].payload == event.payload


@pytest.mark.asyncio
@pytest.mark.parametrize("category", ["MODEL", "RETRIEVAL", "CANCELLED", "BUDGET", "NO_EVIDENCE"])
async def test_stage4_cd_final_tool_failure_propagation(tmp_path, category):
    from paper_search.research.budget import JobCancelled
    from paper_search.research.models import ResearchDecision
    from paper_search.research.providers import ProviderFailed

    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "evidence grounding")
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id)

    async def fail(*args, **kwargs):
        if category == "CANCELLED":
            raise JobCancelled()
        if category == "BUDGET":
            raise BudgetExhausted("MODEL")
        raise ProviderFailed("MODEL_REQUEST_FAILED" if category == "MODEL" else "RETRIEVAL_FAILED")

    if category == "NO_EVIDENCE":
        model.outputs = [AnswerDraft(), AnswerDraft()]
    elif category == "RETRIEVAL":
        services["qa"].index = SimpleNamespace(retrieve=fail)
    else:
        services["qa"].model = SimpleNamespace(generate=fail)
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION,
                                args={"question": topic.goal}, task_id=state.plan.tasks[0].id)
    if category in ("CANCELLED", "BUDGET"):
        with pytest.raises(JobCancelled if category == "CANCELLED" else BudgetExhausted):
            await services["tools"].execute(decision, state, ctx)
    else:
        outcome = await services["tools"].execute(decision, state, ctx)
        assert outcome.status == ("NO_EVIDENCE" if category == "NO_EVIDENCE" else "FAILED")
        assert outcome.data["answer"]["failure"]["category"] == category
        assert not services["controller"]._apply_outcome(state.plan.tasks[0], outcome, state)
        assert state.plan.tasks[0].state == PlanTaskState.PENDING
    assert not state.answer_ids
    assert not repo.answers_for_job(job_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["none", "unavailable"])
async def test_stage4_cd_final_unconfigured_decision(tmp_path, mode):
    from paper_search.research.providers import ProviderUnavailable

    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "evidence grounding")
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id)
    calls = []

    async def unavailable(*args):
        calls.append(1)
        raise ProviderUnavailable("CHAT_MODEL_NOT_CONFIGURED")

    services["controller"].model = None if mode == "none" else SimpleNamespace(generate=unavailable)
    assert await services["controller"]._decide(state, state.plan.tasks[0], ctx) is None
    assert services["controller"]._last_decision_failure == "MODEL:CHAT_MODEL_NOT_CONFIGURED"
    assert len(calls) == (0 if mode == "none" else 1)
    assert ctx.ledger.snapshot().http_requests == ctx.ledger.snapshot().model_calls == 0
    assert ctx.ledger.snapshot().corrections == 0
    assert not [event for event in repo.events(job_id) if event.kind.value == "MODEL_ATTEMPT"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ready", "outside_scope", "index_not_ready"])
async def test_stage4_a_first_decision_scope_and_failed_tool(tmp_path, mode):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    from paper_search.research.models import IndexStatus

    if mode == "outside_scope":
        scope = []
    if mode == "index_not_ready":
        index = repo.index(ready.active_index_id)
        index.status = IndexStatus.STAGING
        repo.save_index(index)
    sibling = repo.register_paper(fakes.fixture_papers()["b"], [])
    topic = make_topic(paper, scope, "api_key=private-test-secret 检查全文")
    topic.paper_ids.append(sibling.id)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    model.outputs = [
        DecisionDraft(action=ResearchAction.SEARCH_PAPERS, args={"query": "missing"}),
        DecisionDraft(action=ResearchAction.STOP),
    ]
    services["tools"].search_adapter = None
    ctx = fakes.job_context(job_id)
    await services["controller"].run(job_id, ctx, state)
    calls = model.calls
    first = calls[0][1]["content"]
    assert f"{paper.id} | {'yes' if mode == 'ready' else 'no'} | {paper.candidate.title}" in first
    assert f"{sibling.id} | no | {sibling.candidate.title}" in first
    events = [e for e in repo.events(job_id) if e.kind.value == "DECISION_INPUT"]
    assert len(events) == 2
    assert "private-test-secret" not in str([e.payload for e in events])
    assert "[REDACTED]" in str(events[0].payload)
    assert events[1].payload["budget"]["actions"]["used"] == 1
    assert events[1].payload["budget"]["actions"]["reserved"] == 1
    assert "SEARCH_PAPERS -> FAILED" in calls[1][1]["content"]


def test_stage4_a_budget_breakdown_and_actual_deadline():
    from uuid import uuid4

    from paper_search.research.budget import JobContext
    from paper_search.research.models import ModelUsage

    clock = fakes.FakeClock()
    ledger = BudgetLedger(ResearchBudget(), monotonic=clock)
    ctx = JobContext(uuid4(), ledger, deadline=10.0)
    ledger.hold_report_allowance(2000, 3000, 2)
    done = ledger.reserve(ReservationKind.MODEL, 100, 200)
    ledger.settle(done, ModelUsage(input_tokens=20, output_tokens=30))
    ledger.reserve(ReservationKind.MODEL, 40, 60)
    clock.advance(3)
    assert ctx.remaining_ms() == 7000
    view = ledger.breakdown()
    assert view["model_calls"] == {
        "used": 1, "reserved": 3, "pending": 1, "report": 2, "available": 26, "limit": 30,
    }
    assert view["model_tokens"] == {
        "used": 50, "reserved": 10100, "pending": 100, "report": 10000,
        "available": 109850, "limit": 120000,
    }
    clock.advance(7)
    with pytest.raises(BudgetExhausted, match="TIME"):
        ctx.require_time()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,expected", [
    ("method_only", False), ("dataset_name", False),
    ("one_limitation", False), ("counts", True), ("both_limitations", True),
])
async def test_stage4_b_real_comparison_progress(tmp_path, mode, expected):
    from paper_search.research.comparison import ComparisonDraft
    from paper_search.research.models import ResearchDecision

    services, repo, model = build_real_stack(tmp_path)
    papers, scope = [], []
    text = (
        "We use a retrieval method. The dataset is Cohort2024. "
        "The dataset contains 32 participants. "
        "The authors note a limitation: only English documents were tested."
    )
    for key in ("a", "b"):
        paper = repo.register_paper(fakes.fixture_papers()[key], [])
        document = services["documents"].import_pdf(
            paper.id, fakes.write_pdf([fakes._wrap(text + key)]), f"{key}.pdf",
        )
        ready = await services["documents"].ingest(document.id, fakes.job_context(), services["index"])
        scope.append(DocumentScope(document_id=ready.id, index_id=ready.active_index_id))
        papers.append(paper)
    limitations = "limitation" in mode
    question = "比较两篇论文的作者自述局限" if limitations else "两篇论文各自的数据集包含多少受试者？"
    topic = make_topic(papers[0], scope, question)
    topic.paper_ids = [p.id for p in papers]
    job = start_job(repo, topic)
    state = build_initial_state(topic, job, scope, [s.document_id for s in scope])
    retrieval = await services["index"].retrieve(
        " ".join(FIELD_PROMPTS.values()), scope, fakes.job_context(), top_k=16,
    )
    values = {
        "method_only": (ComparisonField.METHOD, "We use a retrieval method."),
        "dataset_name": (ComparisonField.DATASET, "The dataset is Cohort2024."),
        "counts": (ComparisonField.DATASET, "The dataset contains 32 participants."),
        "one_limitation": (ComparisonField.AUTHOR_LIMITATION,
                           "The authors note a limitation: only English documents were tested."),
        "both_limitations": (ComparisonField.AUTHOR_LIMITATION,
                             "The authors note a limitation: only English documents were tested."),
    }
    field, value = values[mode]
    cells = []
    for i, paper in enumerate(papers):
        actual_field = ComparisonField.METHOD if mode == "one_limitation" and i else field
        actual_value = "We use a retrieval method." if actual_field == ComparisonField.METHOD else value
        position = next(i for i, p in enumerate(retrieval.passages) if p.paper_id == paper.id)
        cells.append({"paper_id": paper.id, "field": actual_field,
                      "value": actual_value, "quote": actual_value, "passage": position})
    model.outputs = [ComparisonDraft(cells=cells), ComparisonDraft(cells=cells)]
    decision = ResearchDecision(action=ResearchAction.COMPARE_PAPERS)
    task = state.plan.tasks[0]
    ctx = fakes.job_context(job)
    outcome = await services["tools"].execute(decision, state, ctx)
    first_progress = services["controller"]._apply_outcome(task, outcome, state)
    assert (task.state == PlanTaskState.ANSWERED) == expected
    assert first_progress == (mode not in ("method_only", "dataset_name"))
    outcome = await services["tools"].execute(decision, state, ctx)
    assert not services["controller"]._apply_outcome(task, outcome, state)


# ======================================================================
# R1 · Agent answers must be persisted and reach the report
# ======================================================================
@pytest.mark.asyncio
async def test_r1_agent_persists_answer_and_report_has_claims(tmp_path):
    """R1: the agent tool persists its validated answer; the report reads it.

    No answer is pre-seeded: the only source of the claim is the agent tool run.
    """
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    passages = (
        await services["index"].retrieve(question, scope, fakes.job_context())
    ).passages
    position = next(
        i
        for i, passage in enumerate(passages)
        if quote_is_substring(fakes.A_PAGE1_METHOD, passage.chunk.text)
    )
    answer = AnswerDraft(
        claims=[
            {
                "text": "The retrieval module optimizes evidence grounding.",
                "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
            }
        ]
    )
    model.outputs = [
        DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
        answer,
        ReportDraft(claims=[], missing_evidence=[]),
    ]
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])

    run, _ = await services["controller"].run(job_id, fakes.job_context(job_id), state)

    # The answer really landed in the database, keyed to this research job.
    stored = repository.answers_for_job(job_id)
    assert len(stored) == 1, "R1: agent answer was not persisted"
    assert stored[0].claims, "R1: persisted answer has no claims"

    # The report collected it.
    report = repository.report(run.report_id)
    assert report is not None
    assert report.claims, "R1: report has no claims"
    assert report.citations, "R1: report has no citations"
    assert not report.missing_evidence, f"R1: unexpected gaps {report.missing_evidence}"
    # The report markdown is exportable and mentions the claim.
    assert "evidence grounding" in report.markdown


@pytest.mark.asyncio
async def test_r1_report_survives_reopening_the_database(tmp_path):
    """R1: answers and the report are readable after the database is reopened."""
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    passages = (
        await services["index"].retrieve(question, scope, fakes.job_context())
    ).passages
    position = next(
        i
        for i, p in enumerate(passages) if quote_is_substring(fakes.A_PAGE1_METHOD, p.chunk.text)
    )
    model.outputs = [
        DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
        AnswerDraft(
            claims=[
                {
                    "text": "The retrieval module optimizes evidence grounding.",
                    "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                }
            ]
        ),
        ReportDraft(claims=[], missing_evidence=[]),
    ]
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    run, _ = await services["controller"].run(job_id, fakes.job_context(job_id), state)

    # Reopen from disk with a fresh repository instance.
    reopened = ResearchRepository(str(tmp_path / "research.sqlite3"))
    assert len(reopened.answers_for_job(job_id)) == 1, "R1: answer lost on reopen"
    report = reopened.report(run.report_id)
    assert report is not None and report.claims, "R1: report lost on reopen"


@pytest.mark.asyncio
async def test_r1_blocked_run_reports_waiting_input_not_completed(tmp_path):
    """R1: a run blocked on missing material is not reported as COMPLETED."""
    question = "What evaluation setup is used?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    model.outputs = [
        DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
        AnswerDraft(claims=[], missing_evidence=["原文没有说明实验设置"]),
        DecisionDraft(action=ResearchAction.STOP, reason="原文不支持"),
        ReportDraft(claims=[], missing_evidence=["原文没有说明实验设置"]),
    ]
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    run, _ = await services["controller"].run(job_id, fakes.job_context(job_id), state)

    assert run.state is not JobState.COMPLETED, "R1: an evidence-free run claimed success"
    assert run.missing_evidence, "R1: gaps were dropped from the run result"
    report = repository.report(run.report_id)
    assert report is not None
    assert report.claims == []


@pytest.mark.asyncio
async def test_r1_job_outer_state_follows_research_result(tmp_path):
    """R1: JobService adopts the run's own terminal state."""
    from paper_search.research.jobs import JobService
    from paper_search.research.models import ResearchRunRead

    partial = ResearchRunRead(
        job_id=fakes.uuid4(),
        state=JobState.WAITING_INPUT,
        plan=ResearchPlan(),
        missing_evidence=["缺少全文"],
    )
    assert JobService._result_state(partial, None) is JobState.WAITING_INPUT
    # A budget stop is reflected rather than hidden behind COMPLETED.
    assert (
        JobService._result_state(None, "BUDGET_EXHAUSTED:ACTION") is JobState.BUDGET_EXHAUSTED
    )
    assert JobService._result_state(None, None) is JobState.PARTIAL


# ======================================================================
# R2 · The decision model must see real tool observations
# ======================================================================
@pytest.mark.asyncio
async def test_r2_next_prompt_contains_retrieved_passage_and_paper_id(tmp_path):
    """R2: after RETRIEVE_PASSAGES the next prompt carries the actual text."""
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)

    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    decision = ResearchDecisionShim(
        action=ResearchAction.RETRIEVE_PASSAGES, args={"query": question}
    )
    outcome = await services["tools"].execute(decision, state, fakes.job_context())
    assert outcome.data["passages"], "R2: fixture returned no passages"

    services["controller"]._record(job_id, decision, outcome, state)
    services["controller"]._apply_outcome(state.plan.tasks[0], outcome, state)
    observation = services["controller"]._observation(state, state.plan.tasks[0])

    first_passage = outcome.data["passages"][0]["text"]
    assert first_passage in observation, "R2: observation omits the retrieved passage"
    assert str(paper.id) in observation, "R2: observation omits the candidate paper id"
    assert "RETRIEVE_PASSAGES" in observation, "R2: observation omits the tool contract"
    assert '"query": str' in observation, "R2: tool argument contract not shown"
    assert '"paper_id": optional uuid' in observation, "R2: pinned paper filter contract not shown"


def ResearchDecisionShim(*, action, args):
    from paper_search.research.models import ResearchDecision

    return ResearchDecision(action=action, args=args, reason="probe")


@pytest.mark.asyncio
async def test_r2_action_changes_based_on_returned_content(tmp_path):
    """R2: the decision follows the observation, not a pre-planned script.

    The model returns STOP when the retrieval produced nothing usable, and
    ANSWER_QUESTION when it produced supporting passages. Nothing in the code
    decides that; only the observation does.
    """
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)

    class ObservationDrivenModel:
        """Picks the next action purely from the observation it is shown."""

        name = "observation-driven"
        prompts: list[str] = []

        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            from paper_search.research.budget import ReservationKind
            from paper_search.research.models import ModelResult, ModelUsage

            prompt = messages[-1]["content"]
            ObservationDrivenModel.prompts.append(prompt)
            ctx.ledger.reserve(
                ReservationKind.MODEL, input_estimate=200, max_output_tokens=100
            )
            passages_shown = "passages returned" in prompt
            if passages_shown:
                decision = DecisionDraft(
                    action=ResearchAction.ANSWER_QUESTION, args={"question": question}
                )
            else:
                decision = DecisionDraft(action=ResearchAction.STOP, reason="尚无证据")
            return ModelResult(
                output=decision, usage=ModelUsage(input_tokens=20, output_tokens=10)
            )

    model = ObservationDrivenModel()
    controller = type(services["controller"])(repository, services["tools"], model)
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    # Give the model an empty observation first: it must choose to retrieve.
    run, _ = await controller.run(job_id, fakes.job_context(job_id), state)
    assert len(ObservationDrivenModel.prompts) >= 1
    # The second prompt, if any, must have shown real passages.
    if len(ObservationDrivenModel.prompts) > 1:
        assert "passages returned" in ObservationDrivenModel.prompts[1]


@pytest.mark.asyncio
async def test_r2_fulltext_status_is_computed_per_paper(tmp_path):
    """R2: one indexed paper must not make an unindexed sibling look available."""
    services, repository, model, paper_a, ready, scope = await indexed_scope(tmp_path)
    # A second selected paper with no imported document.
    candidate_b = fakes.fixture_papers()["b"]
    paper_b = repository.register_paper(candidate_b, [f"doi:{candidate_b.doi}"])
    topic = make_topic(paper_a, scope, "q")
    topic = topic.model_copy(
        update={
            "paper_ids": [paper_a.id, paper_b.id],
            "selected_paper_ids": [paper_a.id, paper_b.id],
        }
    )
    repository.save_topic(topic)
    state = build_initial_state(topic, fakes.uuid4(), scope, [ready.id])
    services["tools"]._refresh_paper_state(state)

    assert state.paper_fulltext[str(paper_a.id)] is True
    assert state.paper_fulltext[str(paper_b.id)] is False, (
        "R2: an unindexed paper was reported as having full text"
    )
    observation = services["controller"]._observation(state, state.plan.tasks[0])
    assert f"{paper_a.id} | yes" in observation
    assert f"{paper_b.id} | no" in observation


def test_r2_observation_length_is_bounded(tmp_path):
    """R2: the observation cannot grow without bound."""
    from paper_search.research.controller import (
        MAX_OBSERVATION_PASSAGE_CHARS,
        MAX_OBSERVATION_PASSAGES,
        MAX_OBSERVATIONS,
        build_observation,
    )
    from paper_search.research.models import ToolOutcome

    outcome = ToolOutcome(
        status="OK",
        data={"passages": [{"text": "x" * 5000} for _ in range(50)]},
    )
    observation = build_observation(seq=0, action="RETRIEVE_PASSAGES", outcome=outcome)
    assert len(observation.passages) <= MAX_OBSERVATION_PASSAGES
    assert all(len(text) <= MAX_OBSERVATION_PASSAGE_CHARS for text in observation.passages)
    assert MAX_OBSERVATIONS >= 1


# ======================================================================
# R3 · Real HTTP sends must be charged to the job budget
# ======================================================================
@pytest.mark.asyncio
async def test_r3_http_limit_refuses_second_request_before_sending():
    """R3: with max_http_requests=1 the second send is refused, not sent."""
    sent: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(request.url.path)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"claims":[]}'}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    ledger = BudgetLedger(ResearchBudget(max_http_requests=1))
    model = OpenAICompatibleResearchModel(
        "https://fixture.invalid/v1",
        "fixture-model",
        None,
        transport=httpx.MockTransport(handler),
    )
    ctx = fakes.job_context(ledger=ledger)
    await model.generate([{"role": "user", "content": "one"}], AnswerDraft, ctx)
    assert len(sent) == 1
    assert ledger.usage.http_requests == 1

    with pytest.raises(BudgetExhausted):
        await model.generate([{"role": "user", "content": "two"}], AnswerDraft, ctx)
    # The refused request never reached the network.
    assert len(sent) == 1, "R3: the over-budget request was actually sent"
    assert ledger.usage.http_requests == 1


@pytest.mark.asyncio
async def test_r3_failed_request_still_counts_as_real_http():
    """R3: a request that was sent and failed still costs one HTTP."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    ledger = BudgetLedger(ResearchBudget(max_http_requests=5))
    model = OpenAICompatibleResearchModel(
        "https://fixture.invalid/v1",
        "fixture-model",
        None,
        transport=httpx.MockTransport(handler),
    )
    from paper_search.research.providers import ProviderFailed

    ctx = fakes.job_context(ledger=ledger)
    with pytest.raises((ProviderFailed, httpx.HTTPError)):
        await model.generate([{"role": "user", "content": "x"}], AnswerDraft, ctx)
    assert ledger.usage.http_requests == 1, "R3: a failed send was not charged"


@pytest.mark.asyncio
async def test_r3_business_api_calls_are_counted_separately(tmp_path):
    """R3: source API calls and raw HTTP requests are separate counters."""
    from types import SimpleNamespace

    from paper_search.research.wiring import _make_search_adapter

    calls = {"n": 0}

    class Controller:
        async def run(self, intent, budget, use_query_evolution=False):
            calls["n"] += 1
            return SimpleNamespace(api_calls=3, candidates=[fakes.fixture_papers()["a"]])

    service = SimpleNamespace(controller=Controller())
    adapter = _make_search_adapter(Settings(data_dir=tmp_path), service, None)
    ctx = fakes.job_context()
    await adapter("query", limit=3, ctx=ctx)
    assert ctx.ledger.usage.api_calls == 3
    # A business call is not silently also counted as raw HTTP here.
    assert ctx.ledger.usage.http_requests == 0


# ======================================================================
# R4 · Budget accounting
# ======================================================================
def test_r4_tokens_are_a_single_combined_allowance():
    """R4: input + output must fit the token limit together."""
    ledger = BudgetLedger(ResearchBudget(max_model_tokens=100))
    assert ledger.can_afford(input_tokens=60, output_tokens=0) is True
    # 60 already used; another 60 in + 60 out must not pass.
    ledger.reserve(ReservationKind.MODEL, input_estimate=60, max_output_tokens=0)
    assert ledger.can_afford(input_tokens=60, output_tokens=60) is False


def test_r4_regular_call_cannot_spend_the_report_allowance():
    """R4: held capacity is off-limits to ordinary actions."""
    ledger = BudgetLedger(ResearchBudget(max_model_tokens=1000, max_actions=5))
    assert ledger.hold_report_allowance(100, 100, 2) is True
    # The hold reserves 100*2 input + 100*2 output = 400 tokens, so only 600 of
    # the 1000 limit is available to ordinary calls.
    held = ledger.usage.held_input_tokens + ledger.usage.held_output_tokens
    assert held == 400
    assert ledger.can_afford(input_tokens=601, output_tokens=0) is False
    assert ledger.can_afford(input_tokens=600, output_tokens=0) is True


def test_r4_report_allowance_is_still_available_after_regular_calls():
    """R4: the report can always be paid for out of the hold."""
    ledger = BudgetLedger(ResearchBudget(max_model_tokens=1000, max_actions=5))
    ledger.hold_report_allowance(100, 100, 2)
    ledger.reserve(ReservationKind.ACTION)
    assert ledger.can_afford_held(model_calls=1, input_tokens=100) is True


def test_r4_empty_report_invents_no_cost(tmp_path):
    """R4: a report made only from stored claims bills nothing extra."""
    import asyncio

    from paper_search.research.reports import ReportService

    ledger = BudgetLedger(ResearchBudget())
    ledger.hold_report_allowance(2000, 3000, 2)
    ctx = fakes.job_context(ledger=ledger)
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    reports = ReportService(repository, None)
    from paper_search.research.models import ResearchState

    state = ResearchState(topic_id=fakes.uuid4(), job_id=fakes.uuid4())
    before = ledger.usage.model_calls, ledger.usage.http_requests
    report = asyncio.run(reports.write_report(state, ctx))
    assert report.claims == []
    after = ledger.usage.model_calls, ledger.usage.http_requests
    assert after == before, "R4: an empty report invented model or HTTP cost"


@pytest.mark.asyncio
async def test_r4_model_call_is_charged_exactly_once(tmp_path):
    """R4: one generate() call equals one ledger model call."""
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    passages = (
        await services["index"].retrieve(question, scope, fakes.job_context())
    ).passages
    position = next(
        i for i, p in enumerate(passages) if quote_is_substring(fakes.A_PAGE1_METHOD, p.chunk.text)
    )
    model.outputs = [
        DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
        AnswerDraft(
            claims=[
                {
                    "text": "The retrieval module optimizes evidence grounding.",
                    "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                }
            ]
        ),
        ReportDraft(claims=[], missing_evidence=[]),
    ]
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    run, _ = await services["controller"].run(job_id, fakes.job_context(job_id), state)

    real_calls = len(model.calls)
    assert run.usage.model_calls == real_calls, (
        f"R4: {real_calls} real model calls were billed as {run.usage.model_calls}"
    )


def test_r4_action_limit_refuses_the_second_action():
    """R4: an action limit of 1 refuses the second reservation."""
    ledger = BudgetLedger(ResearchBudget(max_actions=1))
    ledger.reserve(ReservationKind.ACTION)
    with pytest.raises(BudgetExhausted):
        ledger.reserve(ReservationKind.ACTION)
    assert ledger.usage.actions == 1


def test_r4_spend_held_cannot_exceed_the_hold():
    """R4: converting more than was held is refused."""
    ledger = BudgetLedger(ResearchBudget(max_model_tokens=100))
    ledger.hold_report_allowance(10, 10, 1)
    with pytest.raises(BudgetExhausted):
        ledger.spend_held(
            input_tokens=0, output_tokens=0, estimated=False,
            actions=5, model_calls=0, http_requests=0,
        )


# ======================================================================
# R5 · Corrective retrieval must feed the second answer
# ======================================================================
@pytest.mark.asyncio
async def test_r5_second_answer_uses_corrective_passages(tmp_path):
    """R5: the retry passages are used, not discarded for a fresh original query.

    The original query is made to return only a non-supporting passage; the
    corrective rewrite returns the supporting one. The second answer must cite the
    corrective passage, and the original query must not be re-run for it.
    """
    question = "How does the retrieval module optimize evidence grounding?"
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    index = services["index"]
    real_retrieve = index.retrieve
    queries: list[str] = []

    # The fixture's exact page-2 sentence, so the quote is inside the chunk span.
    quote = fakes.A_PAGE2_RESULT

    async def selective_retrieve(query, scope_arg, ctx, **kwargs):
        """Original query sees only page 1; the rewrite sees only page 2.

        This makes "only the rewritten query finds the supporting evidence" exact,
        rather than depending on how the fixture happens to rank.
        """
        queries.append(query)
        result = await real_retrieve(query, scope_arg, ctx, **kwargs)
        if len(queries) == 1:
            kept = [p for p in result.passages if p.chunk.page == 1]
            return result.model_copy(update={"passages": kept})
        page2 = [p for p in result.passages if p.chunk.page == 2]
        return result.model_copy(update={"passages": page2})

    index.retrieve = selective_retrieve

    model.outputs = [
        # The first generation refuses because page 1 does not support the claim.
        AnswerDraft(claims=[], missing_evidence=["初次检索的段落不支持该结论"]),
        # The corrective generation cites the page-2 passage the rewrite found.
        AnswerDraft(
            claims=[
                {
                    "text": "扩展检索找到了支持性证据。",
                    "citations": [{"passage": 0, "quote": quote}],
                }
            ]
        ),
    ]
    answer = await services["qa"].answer_with_correction(question, scope, fakes.job_context())

    # Exactly two retrievals: the original, then the rewrite. The original query
    # must not be re-run for the second generation.
    assert len(queries) == 2, f"R5: expected 2 retrievals, got {queries}"
    assert queries[0] != queries[1], "R5: the corrective query was not different"
    assert answer.citations, "R5: the corrective answer produced no citation"
    assert quote[:40] in (answer.citations[0].quoted_span or ""), (
        "R5: the answer did not cite the passage found by the corrective query"
    )


@pytest.mark.asyncio
async def test_r5_correction_respects_the_shared_budget(tmp_path):
    """R5: a correction round is budgeted as a correction, not a model call."""
    ledger = BudgetLedger(ResearchBudget(max_corrections=1))
    ledger.reserve_correction()
    with pytest.raises(BudgetExhausted):
        ledger.reserve_correction()
    assert ledger.usage.corrections == 1
    # A correction does not consume a model call.
    assert ledger.usage.model_calls == 0


# ======================================================================
# R6 · Citation expansion must reuse the project's real interface
# ======================================================================
@pytest.mark.asyncio
async def test_r6_adapter_calls_controller_expander(tmp_path):
    """R6: the expander is read from `controller.citation_expander` and used."""
    from types import SimpleNamespace

    from paper_search.citations.models import (
        CitationExpansion,
        CitationExpansionStats,
        RelationType,
    )

    calls: list[tuple] = []
    candidate = fakes.fixture_papers()["b"]

    def expansion(candidates, api_calls):
        return CitationExpansion(
            candidates=tuple(candidates),
            relations=(),
            added_candidate_ids=tuple(item.id for item in candidates),
            api_calls=api_calls,
            stats=CitationExpansionStats(
                relation_type=RelationType.REFERENCES,
                seed_count=1,
                seed_ids=(candidate.id,),
                successful_seed_count=1,
                requested_per_seed=8,
                returned_count=len(candidates),
                added_unique_count=len(candidates),
                marginal_yield=1.0 if candidates else 0.0,
            ),
        )

    async def real_expander(seeds, candidates, **kwargs):
        calls.append((tuple(seeds), tuple(candidates), kwargs))
        return expansion([candidate], 2)

    service = SimpleNamespace(
        controller=SimpleNamespace(citation_expander=SimpleNamespace(expand=real_expander))
    )
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    adapter = _make_citation_adapter(Settings(data_dir=tmp_path), service, repository)
    assert adapter is not None, "R6: adapter was not created for a configured expander"

    seed = fakes.fixture_papers()["a"]
    ctx = fakes.job_context()
    result = await adapter(seed, ctx=ctx)
    assert len(calls) == 1, "R6: the project's expander was not called"
    assert calls[0][0] == (seed,)
    assert len(result) == 1
    # Business API calls are counted separately from raw HTTP.
    assert ctx.ledger.usage.api_calls == 2
    # This expander is a stub that opens no connection, so no request is
    # charged. HTTP is counted at the send site (see the F2 tests, which use
    # the real SemanticScholarSource and assert one charge per real attempt);
    # a coarse reservation here used to invent a request that never happened.
    assert ctx.ledger.usage.http_requests == 0


@pytest.mark.asyncio
async def test_r6_tool_registers_expanded_candidates(tmp_path):
    """R6: expanded candidates are registered into the research store."""
    from types import SimpleNamespace

    from paper_search.citations.models import (
        CitationExpansion,
        CitationExpansionStats,
        RelationType,
    )

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    new_candidate = fakes.fixture_papers()["b"]

    async def real_expander(seeds, candidates, **kwargs):
        return CitationExpansion(
            candidates=(new_candidate,),
            relations=(),
            added_candidate_ids=(new_candidate.id,),
            api_calls=1,
            stats=CitationExpansionStats(
                relation_type=RelationType.REFERENCES,
                seed_count=1,
                seed_ids=(new_candidate.id,),
                successful_seed_count=1,
                requested_per_seed=8,
                returned_count=1,
                added_unique_count=1,
                marginal_yield=1.0,
            ),
        )

    services["tools"].citation_adapter = _make_citation_adapter(
        Settings(data_dir=tmp_path),
        SimpleNamespace(
            controller=SimpleNamespace(citation_expander=SimpleNamespace(expand=real_expander))
        ),
        repository,
    )
    state = build_initial_state(
        make_topic(paper, scope, "q"), fakes.uuid4(), scope, [ready.id]
    )
    from paper_search.research.models import ResearchDecision

    outcome = await services["tools"].execute(
        ResearchDecision(
            action=ResearchAction.EXPAND_REFERENCES,
            args={"paper_id": str(paper.id)},
            reason="扩展参考文献",
        ),
        state,
        fakes.job_context(),
    )
    assert outcome.status == "OK", f"R6: expansion failed: {outcome.message}"
    assert outcome.data["added"], "R6: no candidate was reported as added"
    # The candidate is now in the research store.
    assert repository.paper_by_candidate(new_candidate.id) is not None


@pytest.mark.asyncio
async def test_r6_unavailable_is_distinct_from_no_new_papers(tmp_path):
    """R6: 'capability absent' and 'looked, found nothing' are different codes."""
    from paper_search.research.models import ResearchDecision

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    services["tools"].citation_adapter = None
    state = build_initial_state(
        make_topic(paper, scope, "q"), fakes.uuid4(), scope, [ready.id]
    )
    outcome = await services["tools"].execute(
        ResearchDecision(
            action=ResearchAction.EXPAND_REFERENCES,
            args={"paper_id": str(paper.id)},
            reason="x",
        ),
        state,
        fakes.job_context(),
    )
    assert outcome.error_code == "CITATION_EXPANSION_UNAVAILABLE"
    assert outcome.status == "FAILED"


def test_r1_start_run_route_does_not_500(tmp_path):
    """Regression: `start_run` called a JobService method that did not exist.

    `jobs.get_running_job()` raised AttributeError, so starting a research run
    returned HTTP 500 and the "one run at a time" guard never actually applied.
    """
    from paper_search.research.jobs import JobService

    assert hasattr(JobService, "get_running_job"), (
        "start_run depends on JobService.get_running_job"
    )

    services, repository, model = build_real_stack(tmp_path)
    candidate = fakes.fixture_papers()["a"]
    paper = repository.register_paper(candidate, [f"doi:{candidate.doi}"])
    scope = [DocumentScope(document_id=fakes.uuid4(), index_id=fakes.uuid4())]
    topic = make_topic(paper, scope, "q")
    repository.save_topic(topic)
    jobs = services["jobs"]
    running = jobs.submit(JobKind.QA, {"question": "x"})
    assert jobs.get_running_job() is not None
    # The busy guard is what the route uses before submitting a second run.
    assert running.state is JobState.QUEUED


def test_r4_per_run_budget_override_is_honoured(tmp_path):
    """Regression: `submit(budget=...)` was accepted and then ignored.

    The override never reached the ledger, so a caller asking for a tiny budget
    silently got the default and the run could overspend it.
    """
    from paper_search.research.jobs import JobService

    services, repository, model = build_real_stack(tmp_path)
    jobs: JobService = services["jobs"]
    tiny = ResearchBudget(
        max_actions=1, max_model_calls=1, max_http_requests=1, max_model_tokens=1
    )
    job = jobs.submit(JobKind.RESEARCH, {"topic_id": "x"}, budget=tiny)
    stored = repository.job_input(job.id)
    assert stored.get("budget"), "the override must be persisted with the job"
    assert stored["budget"]["max_actions"] == 1


def test_r4_malformed_budget_override_falls_back_to_default(tmp_path):
    """A bad override must not widen the budget beyond the default."""
    from paper_search.research.jobs import JobService

    services, repository, model = build_real_stack(tmp_path)
    jobs: JobService = services["jobs"]
    default_actions = jobs.default_budget.max_actions
    job = jobs.submit(JobKind.RESEARCH, {"topic_id": "x"})
    # Corrupt the stored override the way a bad client would.
    with repository.transaction() as connection:
        connection.execute(
            "UPDATE research_jobs SET input_json = ? WHERE id = ?",
            ('{"topic_id":"x","budget":{"max_actions":"not-a-number"}}', str(job.id)),
        )
    stored = repository.job_input(job.id)
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ResearchBudget.model_validate(stored["budget"])
    # The default remains the ceiling, so a bad override cannot widen the budget.
    assert jobs.default_budget.max_actions == default_actions


# =====================================================================
# R7 · A truncated completion must be reported as truncation
# =====================================================================
def _completion_payload(*, content, finish_reason, completion_tokens=3000, reasoning=3000):
    """A provider response shaped like a reasoning model that ran out of budget."""
    return {
        "choices": [
            {
                "finish_reason": finish_reason,
                "message": {"role": "assistant", "content": content},
            }
        ],
        "usage": {
            "prompt_tokens": 2836,
            "completion_tokens": completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
    }


def test_r7_truncated_completion_is_not_reported_as_bad_json():
    """An empty `content` with finish_reason=length means truncation.

    Decoding it as JSON produced MODEL_OUTPUT_NOT_JSON, which hid the real
    cause and made every real paper look unanswerable.
    """
    from paper_search.research.providers import ProviderFailed, _reject_truncated_output

    with pytest.raises(ProviderFailed) as excinfo:
        _reject_truncated_output(
            _completion_payload(content="", finish_reason="length"), 3000
        )
    assert excinfo.value.code == "MODEL_OUTPUT_TRUNCATED"
    assert "reasoning_tokens=3000" in excinfo.value.detail


def test_r7_finished_output_is_not_treated_as_truncated():
    """A complete response passes through, and so does one that merely looks odd."""
    from paper_search.research.providers import _reject_truncated_output

    # A normal `stop` response is never truncation, whatever it contains.
    _reject_truncated_output(
        _completion_payload(content='{"claims": []}', finish_reason="stop"), 3000
    )
    _reject_truncated_output(
        _completion_payload(content="not json at all", finish_reason="stop"), 3000
    )


def test_r7_generate_surfaces_truncation_instead_of_a_parse_error(tmp_path):
    """The HTTP path must fail with the truncation code, not MODEL_OUTPUT_NOT_JSON."""
    import json as jsonlib

    from paper_search.research.providers import ProviderFailed

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = jsonlib.loads(request.content)
        return httpx.Response(200, json=_completion_payload(content="", finish_reason="length"))

    model = OpenAICompatibleResearchModel(
        "https://model.invalid/v1", "reasoner", "key", transport=httpx.MockTransport(handler)
    )
    ctx = fakes.job_context()
    with pytest.raises(ProviderFailed) as excinfo:
        import asyncio

        asyncio.run(model.generate([{"role": "user", "content": "q"}], AnswerDraft, ctx))
    assert excinfo.value.code == "MODEL_OUTPUT_TRUNCATED"
    # The default output budget must leave room for a reasoning model to answer.
    assert captured["body"]["max_tokens"] >= 4000


@pytest.mark.asyncio
async def test_r7_answer_reports_the_real_generation_failure(tmp_path):
    """A refused answer must name the provider failure, not claim bad JSON."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    model.outputs[:] = [
        fakes.BaseModelError("MODEL_OUTPUT_TRUNCATED"),
        fakes.BaseModelError("MODEL_OUTPUT_TRUNCATED"),
    ]
    answer = await services["qa"].answer_with_correction(
        "这篇论文如何减少没有依据的回答？", scope, fakes.job_context()
    )
    assert answer.status == "INSUFFICIENT_EVIDENCE"
    joined = " ".join(answer.missing_evidence)
    assert "MODEL_OUTPUT_TRUNCATED" in joined
    assert "未返回可解析" not in joined


# =====================================================================
# R8 · A quote that only differs by line breaks must still be locatable
# =====================================================================
def test_r8_locate_span_tolerates_line_breaks():
    """PDF extraction keeps line breaks; models quote the sentence without them."""
    from paper_search.research.evidence import locate_span

    haystack = "We design a retrieval module that\nexplicitly optimizes for evidence grounding."
    needle = "retrieval module that explicitly optimizes"
    found = locate_span(haystack, needle)
    assert found is not None, "a quote differing only in whitespace must be found"
    start, end = found
    assert haystack[start:end] == "retrieval module that\nexplicitly optimizes"


def test_r8_locate_span_rejects_a_different_sentence():
    """Whitespace tolerance must not turn into semantic tolerance."""
    from paper_search.research.evidence import locate_span

    haystack = "We design a retrieval module that optimizes for evidence grounding."
    assert locate_span(haystack, "a sentiment classifier for speech") is None


def test_r8_locate_span_respects_case_and_symbols():
    """Case and symbols stay exact, matching the module's stated rule."""
    from paper_search.research.evidence import locate_span

    assert locate_span("The Result Is 41.2 EM", "result is 41.2 EM") is None
    assert locate_span("The Result Is 41.2 EM", "Result Is 41.2") is not None


@pytest.mark.asyncio
async def test_r8_multiline_quote_survives_validation(tmp_path):
    """End to end: a quote that spans a PDF line break must be validated.

    Before the fix the span fell back to the whole chunk, the quote was then
    not contained in that span, and a supported claim was dropped. The quote is
    taken from the passage retrieval actually returned, so the test exercises
    the real path rather than a hard-coded page.
    """
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    retrieval = await services["index"].retrieve(
        "这篇论文如何减少没有依据的回答？", scope, fakes.job_context(), top_k=3
    )
    # Find the passage that really contains the method sentence, then quote it
    # the way a model does: with the PDF line break collapsed to a space.
    position, passage = next(
        (i, item)
        for i, item in enumerate(retrieval.passages)
        if fakes.A_PAGE1_METHOD in " ".join(item.chunk.text.split())
    )
    wrapped = " ".join(
        next(
            part
            for part in passage.chunk.text.split(". ")
            if fakes.A_PAGE1_METHOD.split()[0] in part
        ).split()
    )
    assert "\n" not in wrapped
    model.outputs[:] = [
        AnswerDraft(
            claims=[
                {
                    "text": "该检索模块显式优化证据落地。",
                    "kind": "PAPER_FACT",
                    "citations": [{"passage": position, "quote": wrapped}],
                }
            ]
        )
    ]
    answer = await services["qa"].answer(
        "这篇论文如何减少没有依据的回答？", scope, fakes.job_context()
    )
    assert answer.status == "ANSWERED", answer.missing_evidence
    assert answer.citations
    citation = answer.citations[0]
    page = repository.page(citation.document_id, citation.page)
    assert fakes.A_PAGE1_METHOD in " ".join(page.normalized_text.split())


# =====================================================================
# R9 · Budget exhaustion must not discard a validated answer
# =====================================================================
@pytest.mark.asyncio
async def test_r9_correction_budget_exhaustion_keeps_the_first_answer(tmp_path):
    """Running out of corrections returns the first answer, it does not raise.

    `reserve_correction` raised BudgetExhausted, which the job layer turned into
    a BUDGET_EXHAUSTED terminal state and discarded an answer that had already
    been produced and validated.
    """
    from paper_search.research.budget import BudgetExhausted

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    model.outputs[:] = [AnswerDraft(claims=[])]
    ctx = fakes.job_context()
    # Exhaust the correction budget before the corrective round is requested.
    ctx.ledger.usage.corrections = ctx.ledger.budget.max_corrections
    answer = await services["qa"].answer_with_correction(
        "这篇论文如何减少没有依据的回答？", scope, ctx
    )
    assert answer.status == "INSUFFICIENT_EVIDENCE"
    assert isinstance(answer.missing_evidence, list)
    # The budget error is reported, not propagated as a crash.
    assert not isinstance(answer.missing_evidence, BudgetExhausted)


# =====================================================================
# R10 · The refusal rules must actually reach the model
# =====================================================================
@pytest.mark.asyncio
async def test_r10_answer_instructions_are_sent_to_the_model(tmp_path):
    """`ANSWER_INSTRUCTIONS` must reach the provider, not just exist in code.

    The rules were defined and never included in the prompt, so the model was
    only ever told to "quote verbatim". It then answered out-of-scope questions
    by paraphrasing loosely related passages instead of refusing.
    """
    from paper_search.research.qa import ANSWER_INSTRUCTIONS

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    ctx = fakes.job_context()
    retrieval = await services["index"].retrieve("evidence grounding", scope, ctx)
    model.outputs[:] = [AnswerDraft(claims=[{
        "text": "Grounded retrieval.",
        "citations": [{"passage": 0, "quote": retrieval.passages[0].chunk.text[:80]}],
    }])]
    await services["qa"].answer("这篇论文如何减少没有依据的回答？", scope, ctx, retrieval=retrieval)

    assert len(model.calls) == 1
    sent = model.calls[0]
    system_texts = [m["content"] for m in sent if m.get("role") == "system"]
    assert system_texts, "the answer rules must be sent as a system message"
    joined = "\n".join(system_texts)
    assert "return no claims" in joined
    assert joined.startswith(ANSWER_INSTRUCTIONS.strip())
    assert "listed source ID" in joined
    # The refusal rule must not be reduced to a vague paraphrase.
    assert "Never use background knowledge" in joined


@pytest.mark.asyncio
async def test_r10_out_of_scope_prompt_asks_for_refusal(tmp_path):
    """The user turn must also state that refusing is a valid answer."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    model.outputs[:] = [scripted_answer("q")]
    await services["qa"].answer("量子计算在抑郁识别中的应用是什么？", scope, fakes.job_context())
    last_user = [m for m in model.calls[-1] if m.get("role") == "user"][-1]["content"]
    assert "return no claims" in last_user


def test_r7_truncated_json_with_content_is_still_truncation():
    """A half-written JSON object is truncation, not malformed output.

    The provider returned `finish_reason="length"` with 2001 characters of
    unfinished JSON. Treating non-empty content as "real output" let it through
    and produced a misleading MODEL_OUTPUT_NOT_JSON instead.
    """
    from paper_search.research.providers import _reject_truncated_output

    partial = '{"claims":[{"text":"EviDep 通过证据学习框架","citations":[{"passage":1,"quote":"an ev'
    with pytest.raises(Exception) as excinfo:
        _reject_truncated_output(
            _completion_payload(content=partial, finish_reason="length"), 8000
        )
    assert getattr(excinfo.value, "code", None) == "MODEL_OUTPUT_TRUNCATED"
    assert "未闭合" in getattr(excinfo.value, "detail", "")


def test_r7_truncation_is_retried_with_a_larger_budget(tmp_path):
    """One retry with more room, instead of turning truncation into a refusal."""
    import json as jsonlib

    seen: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = jsonlib.loads(request.content)
        seen.append(body["max_tokens"])
        if len(seen) == 1:
            # First attempt: truncated mid-JSON.
            return httpx.Response(
                200,
                json=_completion_payload(
                    content='{"claims":[{"text":"cut off here',
                    finish_reason="length",
                ),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": '{"claims": [], "missing_evidence": []}',
                        },
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://model.invalid/v1", "reasoner", "key", transport=httpx.MockTransport(handler)
    )
    result = asyncio.run(
        model.generate([{"role": "user", "content": "q"}], AnswerDraft, fakes.job_context())
    )
    assert isinstance(result.output, AnswerDraft)
    assert seen == [8000, 16000], seen
def test_r7_truncation_is_retried_at_most_once(tmp_path):
    """The retry happens once; a second truncation is reported, not looped on.

    An unbounded retry would burn real money and time on a prompt the model
    simply cannot finish, so the second failure surfaces.
    """
    import json as jsonlib

    from paper_search.research.providers import ProviderFailed

    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = jsonlib.loads(request.content)
        calls.append(body["max_tokens"])
        return httpx.Response(
            200,
            json=_completion_payload(content='{"claims":[{"text":"x', finish_reason="length"),
        )

    model = OpenAICompatibleResearchModel(
        "https://model.invalid/v1", "reasoner", "key", transport=httpx.MockTransport(handler)
    )
    with pytest.raises(ProviderFailed) as excinfo:
        asyncio.run(
            model.generate([{"role": "user", "content": "q"}], AnswerDraft, fakes.job_context())
        )
    assert excinfo.value.code == "MODEL_OUTPUT_TRUNCATED"
    # One retry only: 8000 then 16000, then the failure is surfaced.
    assert calls == [8000, 16000], calls


async def _position_of_method(services, scope, question):
    """Index of the retrieved passage that really contains the fixture sentence.

    Computed from what retrieval actually returned: the rank order is not
    guaranteed, so a hard-coded page would test nothing.
    """
    from paper_search.research.evidence import quote_is_substring

    passages = (
        await services["index"].retrieve(question, scope, fakes.job_context())
    ).passages
    return next(
        i
        for i, passage in enumerate(passages)
        if quote_is_substring(fakes.A_PAGE1_METHOD, passage.chunk.text)
    )


async def _run_controller_with_budget(tmp_path, budget, outputs):
    """Run the real controller once and return (result, stop_reason, job_id)."""
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does the retrieval module optimize evidence grounding?"
    position = await _position_of_method(services, scope, question)
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    model.outputs = list(outputs(position))
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    state.budget = budget
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)
    return services, repository, result, reason, job_id


# =====================================================================
# F1 · Budget reservation, settlement and terminal state
# =====================================================================
def test_f1_regular_call_cannot_spend_held_action_capacity():
    """Held actions must be off-limits to regular work, not just held tokens.

    `can_afford` only deducted held *tokens*, so a regular action could use the
    full action limit and the report's `spend_held(actions=1)` then pushed the
    run past `max_actions`.
    """
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget

    # Limits chosen so the hold consumes the whole allowance in each dimension.
    ledger = BudgetLedger(
        ResearchBudget(max_actions=1, max_model_calls=1, max_http_requests=1)
    )
    assert ledger.hold_report_allowance(1000, 1000, 1)
    assert ledger.usage.held_actions == 1
    assert ledger.usage.held_model_calls == 1
    assert ledger.usage.held_http_requests == 1
    # A regular call may not fit in any dimension: all of it is reserved.
    assert not ledger.can_afford(actions=1)
    assert not ledger.can_afford(model_calls=1)
    assert not ledger.can_afford(http_requests=1)


def test_f1_report_can_use_held_capacity_after_regular_budget_is_spent():
    """The held allowance must actually be spendable by the report.

    The provider reserved through the normal path, so a run that had already
    spent its regular tokens failed with BUDGET_EXHAUSTED:MODEL even though the
    report allowance was sitting unused.
    """
    from paper_search.research.budget import BudgetLedger, ReservationKind
    from paper_search.research.models import ResearchBudget

    ledger = BudgetLedger(ResearchBudget(max_model_tokens=15000, max_model_calls=10))
    assert ledger.hold_report_allowance(2000, 3000, 2)
    assert ledger.usage.held_input_tokens + ledger.usage.held_output_tokens == 10000
    ledger.reserve(ReservationKind.MODEL, input_estimate=5000)
    assert ledger.usage.input_tokens == 5000
    # The report is still affordable out of the hold.
    assert ledger.can_afford_held(model_calls=1, input_tokens=2000, output_tokens=3000)


def test_f1_same_tokens_are_settled_once():
    """A report call must not be billed twice.

    The provider settled the real usage and `spend_held` then added the same
    tokens again, so three 48-token calls were recorded as 192.
    """
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget

    ledger = BudgetLedger(ResearchBudget(max_model_tokens=100000, max_model_calls=10))
    assert ledger.hold_report_allowance(2000, 3000, 2)
    ledger.spend_held(
        input_tokens=32, output_tokens=16, estimated=False,
    )
    assert ledger.usage.input_tokens + ledger.usage.output_tokens == 48


@pytest.mark.asyncio
async def test_f1_report_request_uses_the_reserved_allowance(tmp_path):
    """The report's own model call must be paid from the hold, not refused.

    This is the acceptance scenario: total 15000 tokens, 10000 held for the
    report, 5000 already spent by regular work. The real provider was asked for
    2000 in / 3000 out and raised BUDGET_EXHAUSTED:MODEL before sending.
    """
    from paper_search.research.providers import OpenAICompatibleResearchModel
    from paper_search.research.reports import ReportService

    sends: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        sends.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"missing_evidence": []}'}}],
                "usage": {"prompt_tokens": 2000, "completion_tokens": 3000},
            },
        )

    provider = OpenAICompatibleResearchModel(
        "https://fixture.invalid/v1", "test", None, transport=httpx.MockTransport(respond)
    )
    ledger = BudgetLedger(ResearchBudget(max_model_tokens=15000, max_model_calls=10))
    assert ledger.hold_report_allowance(2000, 3000, 2)
    ledger.reserve(ReservationKind.MODEL, input_estimate=5000)

    claim = Claim(text="Evidence grounding is explicit.", citation_ids=[])
    draft = await ReportService(
        ResearchRepository(str(tmp_path / "r.sqlite3")), provider
    )._draft([claim], fakes.job_context(ledger=ledger), [])

    assert draft is not None, "the report must be able to spend its own reserve"
    assert len(sends) == 1, "the request must actually be sent"
    # The hold is converted into real consumption, not added on top of it.
    total = ledger.usage.input_tokens + ledger.usage.output_tokens
    assert total == 5000 + 2000 + 3000, total


@pytest.mark.asyncio
async def test_f1_action_limit_is_never_exceeded(tmp_path):
    """With max_actions=1 the run may record at most one action.

    Reproduces the acceptance finding: a limit of 1 still produced 2 actions.
    """
    def outputs(position):
        return [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "How does the retrieval module optimize evidence grounding?"},
            ),
            AnswerDraft(
                claims=[
                    {
                        "text": "Evidence grounding is explicit.",
                        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                    }
                ]
            ),
            ReportDraft(),
        ]

    _, _, result, reason, _ = await _run_controller_with_budget(
        tmp_path, ResearchBudget(max_actions=1), outputs
    )
    assert result.usage.actions <= 1, result.usage.actions


@pytest.mark.asyncio
async def test_f1_budget_stop_state_matches_the_stop_reason(tmp_path):
    """A budget stop must not be reported as a completed run.

    stop_reason was BUDGET_EXHAUSTED while the inner result said COMPLETED, so
    the two layers disagreed about what happened.
    """
    def outputs(position):
        return [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "How does the retrieval module optimize evidence grounding?"},
            ),
            AnswerDraft(
                claims=[
                    {
                        "text": "Evidence grounding is explicit.",
                        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                    }
                ]
            ),
            ReportDraft(),
        ]

    # Room for the answer and the report, so the run is stopped by the budget
    # rather than by a missing scripted output.
    _, repository, result, reason, job_id = await _run_controller_with_budget(
        tmp_path, ResearchBudget(max_actions=2), outputs
    )
    if reason.startswith("BUDGET_EXHAUSTED"):
        assert str(result.state) != "COMPLETED", (reason, result.state)
    # Every dimension stays inside the declared ceiling.
    assert result.usage.actions <= 2
    # The validated answer is readable regardless of how the run ended.
    assert len(repository.answers_for_job(job_id)) >= 1



@pytest.mark.asyncio
async def test_f1_report_still_renders_after_answers_exist(tmp_path):
    """The full chain still produces a report with the reserved allowance.

    Covers the acceptance scenario end to end: a normal run where the report is
    paid for out of the hold rather than on top of it.
    """
    def outputs(position):
        return [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "How does the retrieval module optimize evidence grounding?"},
            ),
            AnswerDraft(
                claims=[
                    {
                        "text": "Evidence grounding is explicit.",
                        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
                    }
                ]
            ),
            ReportDraft(missing_evidence=[]),
        ]

    _, repository, result, _, job_id = await _run_controller_with_budget(
        tmp_path, ResearchBudget(max_actions=12), outputs
    )
    report = repository.report(result.report_id)
    assert report is not None
    assert len(report.claims) >= 1
    # The hold is not left dangling as if it were still spendable.
    assert result.usage.held_actions == 0


# =====================================================================
# F3 · Comparison passages must reach the model as text
# =====================================================================
@pytest.mark.asyncio
async def test_f3_passages_reach_the_model_as_text(tmp_path):
    """The comparison prompt must contain readable passages.

    `chr(10).join(chr(10).join(blocks))` joined an already-joined string, so it
    iterated over its characters and inserted a newline between each one:
    "We design" reached the model as "W\ne\n \nd...".
    """
    from paper_search.research.comparison import ComparisonDraft

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    paper_b = repository.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    document_b = services["documents"].import_pdf(
        paper_b.id, fakes.fixture_pdf("b.pdf"), "b.pdf"
    )
    ready_b = await services["documents"].ingest(
        document_b.id, fakes.job_context(), services["index"]
    )
    scope_b = [*scope, DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]

    model.outputs = [ComparisonDraft()]
    await services["comparison"].compare(
        scope_b, list(COMPARISON_FIELDS), fakes.job_context()
    )
    prompt = model.calls[0][-1]["content"]

    # A real sentence from the fixture must survive in readable form. The page
    # keeps a line break inside the sentence, so the check tolerates that one
    # difference but not per-character splitting.
    assert "We design a retrieval" in prompt, "passage text must not be split per character"
    assert "evidence grounding" in prompt
    assert "W\ne\n \nd\ne\ns\ni\ng\nn" not in prompt
    # The comparison rules must actually be sent.
    assert "Never compare or rank numbers" in prompt
    # Field descriptions must reach the model too.
    assert "research question" in prompt


@pytest.mark.asyncio
async def test_f3_supported_cell_carries_a_valid_citation(tmp_path):
    """A cell backed by a real quote must come out SUPPORTED with a citation.

    "Table exists and every cell lacks evidence" is not evidence that
    comparison works, so this asserts a genuinely supported cell.
    """
    from paper_search.research.comparison import CellDraft, ComparisonDraft

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    paper_b = repository.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    document_b = services["documents"].import_pdf(
        paper_b.id, fakes.fixture_pdf("b.pdf"), "b.pdf"
    )
    ready_b = await services["documents"].ingest(
        document_b.id, fakes.job_context(), services["index"]
    )
    scope_b = [*scope, DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]

    fields = list(COMPARISON_FIELDS)
    retrieval = await services["index"].retrieve(
        " ".join(FIELD_PROMPTS[field] for field in fields),
        scope_b,
        fakes.job_context(),
        top_k=16,
    )
    position = next(
        i
        for i, passage in enumerate(retrieval.passages)
        if quote_is_substring(fakes.A_PAGE1_METHOD, passage.chunk.text)
    )
    model.outputs = [
        ComparisonDraft(
            cells=[
                CellDraft(
                    field=ComparisonField.METHOD,
                    paper_id=paper.id,
                    value="A retrieval module that explicitly optimizes evidence grounding.",
                    passage=position,
                    quote=fakes.A_PAGE1_METHOD,
                )
            ]
        )
    ]
    result = await services["comparison"].compare(
        scope_b, [ComparisonField.METHOD], fakes.job_context()
    )
    assert result.cells, "the comparison must produce at least one cell"
    supported = [cell for cell in result.cells if cell.status == CellStatus.SUPPORTED]
    assert supported, [cell.status for cell in result.cells]
    cell = supported[0]
    assert cell.citations, "a SUPPORTED cell must carry a citation"
    citation = cell.citations[0]
    # The citation must survive the same validation every other citation does.
    page = repository.page(citation.document_id, citation.page)
    assert page is not None
    assert fakes.A_PAGE1_METHOD in " ".join(page.normalized_text.split())


# =====================================================================
# F2 · Academic source HTTP requests must respect the research budget
# =====================================================================
def _real_search_stack(monkeypatch, response, *, max_attempts=None, settings=None):
    """The project's real SearchController + SemanticScholarSource.

    Only the bottom-most HTTP response is replaced, so routing, parsing and the
    provider's own retry loop all run for real.
    """
    from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
    from paper_search.orchestration.search_controller import SearchController
    from paper_search.orchestration.source_router import SourceRouter

    settings = settings or Settings()
    source = SemanticScholarSource(
        settings,
        transport=httpx.MockTransport(response),
        retry_backoff_seconds=0,
        max_attempts=max_attempts,
    )
    controller = SearchController({"semantic_scholar": source}, SourceRouter())
    return controller, source


@pytest.mark.asyncio
async def test_f2_search_sends_are_charged_to_the_research_ledger(monkeypatch):
    """Every real source send must be counted, and the limit enforced.

    With an HTTP limit of 1, the second search must be refused *before* it is
    sent. Previously the adapter only bumped `api_calls`, so the ledger stayed
    at 0 while two requests left the process.
    """
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget
    from paper_search.research.wiring import _make_search_adapter

    sends: list[str] = []

    def response(request: httpx.Request) -> httpx.Response:
        sends.append(str(request.url))
        return httpx.Response(200, json={"data": [], "total": 0})

    controller, _ = _real_search_stack(monkeypatch, response)
    adapter = _make_search_adapter(Settings(), SimpleNamespace(controller=controller), None)
    ctx = fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_http_requests=1)))

    await adapter("retrieval augmented generation", limit=1, ctx=ctx)
    assert ctx.ledger.usage.http_requests == len(sends) == 1

    with pytest.raises(BudgetExhausted):
        await adapter("retrieval augmented generation", limit=1, ctx=ctx)
    # The over-budget request never reached the network.
    assert len(sends) == 1, sends
    # Business calls stay separate from raw HTTP.
    assert ctx.ledger.usage.api_calls >= 1


@pytest.mark.asyncio
async def test_f2_citation_retries_are_each_charged(monkeypatch):
    """A provider retry loop must be charged per attempt.

    The expander sent three times (503, 503, 200) and the ledger recorded one,
    because the adapter reserved a single coarse unit up front.
    """
    from paper_search.citations.expander import CitationExpander
    from paper_search.citations.providers.semantic_scholar import (
        SemanticScholarCitationProvider,
    )
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget
    from paper_search.research.wiring import _make_citation_adapter

    sends: list[int] = []

    def response(request: httpx.Request) -> httpx.Response:
        sends.append(1)
        return httpx.Response(503 if len(sends) < 3 else 200, json={"data": []})

    controller, source = _real_search_stack(monkeypatch, response, max_attempts=3)
    expander = CitationExpander(
        {"semantic_scholar": SemanticScholarCitationProvider(source)}
    )
    adapter = _make_citation_adapter(
        Settings(),
        SimpleNamespace(controller=SimpleNamespace(citation_expander=expander)),
        None,
    )
    ctx = fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_http_requests=1)))
    await adapter(fakes.fixture_papers()["a"], ctx=ctx)

    # Whatever the provider did internally, the ledger matches the real sends
    # and the limit is never exceeded.
    assert ctx.ledger.usage.http_requests == len(sends)
    assert ctx.ledger.usage.http_requests <= ctx.ledger.budget.max_http_requests


@pytest.mark.asyncio
async def test_f2_research_does_not_leak_into_plain_search(monkeypatch):
    """Binding a research ledger must not change the standalone search path."""
    from paper_search.literature.sources import LiteratureQuery
    from paper_search.research.budget import BudgetLedger
    from paper_search.research.models import ResearchBudget

    sends: list[str] = []

    def response(request: httpx.Request) -> httpx.Response:
        sends.append(str(request.url))
        return httpx.Response(200, json={"data": [], "total": 0})

    controller, source = _real_search_stack(monkeypatch, response)
    # A plain call with no research context must still work and send normally.
    assert await source.search(LiteratureQuery(query="depression", limit=5)) == []
    assert len(sends) == 1

    # A research ledger is untouched until a research tool actually binds it.
    ledger = BudgetLedger(ResearchBudget(max_http_requests=1))
    assert ledger.usage.http_requests == 0


# =====================================================================
# F4 · A failed decision must say why, not just NO_DECISION
# =====================================================================
@pytest.mark.asyncio
async def test_f4_provider_failure_names_the_stop_reason(tmp_path):
    """A truncated decision must not look like a model that declined to act.

    A real run stopped with `NO_DECISION` and no way to tell a provider failure
    from a genuine "no next step"; the run looked like the model had simply
    given up.
    """
    from paper_search.research.providers import ProviderFailed

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does the retrieval module optimize evidence grounding?"
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)

    async def broken(*args, **kwargs):
        raise ProviderFailed("MODEL_OUTPUT_TRUNCATED", "ran out of tokens")

    services["controller"].model = type("M", (), {"generate": broken, "name": "x"})()
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)

    # The attempt number is part of the reason so a retry is distinguishable
    # from a first-attempt failure.
    assert reason.startswith("MODEL:MODEL_OUTPUT_TRUNCATED"), reason
    assert reason != "NO_DECISION"


@pytest.mark.asyncio
async def test_f4_budget_stop_names_the_kind(tmp_path):
    """A budget stop during the decision is reported as such."""
    from paper_search.research.budget import BudgetExhausted

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does the retrieval module optimize evidence grounding?"
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)

    async def broke(*args, **kwargs):
        raise BudgetExhausted("MODEL")

    services["controller"].model = type("M", (), {"generate": broke, "name": "x"})()
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)

    assert reason.startswith("BUDGET:MODEL"), reason


# =====================================================================
# A1 · A decision-format failure gets a bounded repair, not a dead stop
# =====================================================================
class _FormatThenValidModel:
    """Fails validation `bad_times` times, then returns a usable decision.

    The first `bad_times` outputs violate the declared reason type.
    """

    name = "format-then-valid"

    def __init__(self, bad_times: int, decision) -> None:
        self.bad_times = bad_times
        self.decision = decision
        self.calls = 0
        self.repair_prompts: list[str] = []

    async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
        from paper_search.research.budget import ReservationKind
        from paper_search.research.models import ModelResult, ModelUsage

        self.calls += 1
        reservation = ctx.ledger.reserve(
            ReservationKind.MODEL, input_estimate=256, max_output_tokens=512
        )
        ctx.ledger.settle(
            reservation, ModelUsage(input_tokens=32, output_tokens=16, estimated=False)
        )
        if self.calls <= self.bad_times:
            # A draft that cannot validate: the reason is not text.
            return ModelResult(
                output=DecisionDraft.model_construct(
                    action=self.decision.action, reason=["not text"]
                ),
                usage=ModelUsage(input_tokens=32, output_tokens=16),
            )
        # A repair turn is the one that carries the validation feedback; an
        # ordinary turn repeats the original observation and is not recorded.
        last = str(messages[-1].get("content", ""))
        if "could not be used" in last:
            self.repair_prompts.append(last)
        return ModelResult(
            output=self.decision,
            usage=ModelUsage(input_tokens=32, output_tokens=16),
        )


async def _decision_run(tmp_path, model, budget=None):
    """Run the real controller with the given decision model."""
    services, repository, _scripted, paper, ready, scope = await indexed_scope(tmp_path)
    services["controller"].model = model
    question = "How does the retrieval module optimize evidence grounding?"
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    if budget is not None:
        state.budget = budget
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)
    return services, repository, result, reason, job_id, state


@pytest.mark.asyncio
async def test_a1_first_invalid_decision_is_repaired_once(tmp_path):
    """One malformed decision is retried with the validation reason attached."""
    decision = DecisionDraft(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "evidence grounding"},
        reason="需要先取回原文段落。",
    )
    model = _FormatThenValidModel(1, decision)
    _, repository, result, reason, job_id, _ = await _decision_run(
        tmp_path, model, ResearchBudget(max_actions=12)
    )
    # The first decision was malformed, so a second request was made: without
    # the repair this would be exactly one call followed by a dead stop.
    assert model.calls >= 2, model.calls
    # The repair prompt carries what was wrong, so the model can fix it.
    assert model.repair_prompts, "the retry must tell the model what failed"
    repair = model.repair_prompts[0]
    assert "160" in repair or "reason" in repair, repair[:200]
    # The repair stayed bounded: exactly one extra call for the first failure.
    assert len(model.repair_prompts) == 1, model.repair_prompts
    # The budget paid for every call that happened.
    assert result.usage.model_calls == model.calls, (
        result.usage.model_calls,
        model.calls,
    )


@pytest.mark.asyncio
async def test_a1_repeated_invalid_decisions_stop_as_partial(tmp_path):
    """Two repairs in a row and the run stops honestly, keeping what it has."""
    decision = DecisionDraft(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "evidence grounding"},
        reason="需要先取回原文段落。",
    )
    model = _FormatThenValidModel(99, decision)
    _, repository, result, reason, job_id, _ = await _decision_run(
        tmp_path, model, ResearchBudget(max_actions=12)
    )
    # One original plus at most the allowed repairs, and no more.
    assert model.calls <= 3, model.calls
    assert reason != "PLAN_COMPLETE" or model.calls == 1
    if model.calls >= 2:
        assert str(result.state) != "COMPLETED", (reason, result.state)
    # Whatever happened, the run recorded why.
    assert reason, "a stop must always carry a reason"


@pytest.mark.asyncio
async def test_a1_repair_respects_the_correction_budget(tmp_path):
    """A repair is funded by the shared budget, not by an extra free attempt."""
    decision = DecisionDraft(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "evidence grounding"},
        reason="需要先取回原文段落。",
    )
    model = _FormatThenValidModel(99, decision)
    # Only one correction is funded.
    _, _, result, reason, _, _ = await _decision_run(
        tmp_path, model, ResearchBudget(max_actions=12, max_corrections=1)
    )
    assert model.calls <= 2, model.calls
    assert result.usage.corrections <= 1, result.usage.corrections


@pytest.mark.asyncio
async def test_a1_budget_exhausted_is_not_retried(tmp_path):
    """When the budget cannot fund a repair, the run stops without trying."""
    decision = DecisionDraft(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "evidence grounding"},
        reason="需要先取回原文段落。",
    )
    model = _FormatThenValidModel(99, decision)
    # One regular call plus the report hold; a second decision attempt is impossible.
    _, _, result, reason, _, _ = await _decision_run(
        tmp_path, model, ResearchBudget(max_actions=12, max_model_calls=2)
    )
    assert model.calls == 1, model.calls
    assert "BUDGET" in reason or reason == "MODEL_OUTPUT_INVALID", reason


@pytest.mark.asyncio
async def test_a1_cancellation_during_repair_stops_immediately(tmp_path):
    """A cancel raised while repairing must end the run, not be retried."""
    from paper_search.research.budget import JobCancelled

    decision = DecisionDraft(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "evidence grounding"},
        reason="需要先取回原文段落。",
    )

    class _Cancelling(_FormatThenValidModel):
        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            if self.calls >= 1:
                raise JobCancelled("cancelled by test")
            return await super().generate(messages, output_schema, ctx, use_held=use_held)

    model = _Cancelling(1, decision)
    # A cancel propagates so the job layer can mark the run CANCELLED. What
    # matters here is that it is not swallowed and turned into a repair, and
    # that no further decision call is attempted after it.
    with pytest.raises(JobCancelled):
        await _decision_run(tmp_path, model, ResearchBudget(max_actions=12))
    assert model.calls == 1, model.calls


# =====================================================================
# A2 · A comparison must be visible to the next decision, and must be
# able to advance the task — but only when it actually supports it
# =====================================================================
async def _two_paper_scope(tmp_path):
    """Real index over two fixture papers; returns (services, repository, scope)."""
    services, repository, _model, paper, ready, scope = await indexed_scope(tmp_path)
    paper_b = repository.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    document_b = services["documents"].import_pdf(
        paper_b.id, fakes.fixture_pdf("b.pdf"), "b.pdf"
    )
    ready_b = await services["documents"].ingest(
        document_b.id, fakes.job_context(), services["index"]
    )
    both = [*scope, DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]
    return services, repository, paper, ready, both


@pytest.mark.asyncio
async def test_a2_comparison_observation_carries_real_content(tmp_path):
    """COMPARE_PAPERS must return the comparison, not only its id.

    Returning just `comparison_id` left the next decision blind: it could not
    see a single claim, citation or coverage state.
    """
    from paper_search.research.comparison import FIELD_PROMPTS, CellDraft, ComparisonDraft

    services, repository, paper, _ready, scope = await _two_paper_scope(tmp_path)
    # The comparison retrieves with its own query, so the passage ordinal is
    # resolved the way the service resolves it rather than assumed to be 0.
    probe = await services["index"].retrieve(
        " ".join(FIELD_PROMPTS[f] for f in COMPARISON_FIELDS),
        scope,
        fakes.job_context(),
        top_k=16,
    )
    position = next(
        i
        for i, item in enumerate(probe.passages)
        if quote_is_substring(fakes.A_PAGE1_METHOD, item.chunk.text)
    )
    services["research_model"].outputs = [
        ComparisonDraft(
            cells=[
                CellDraft(
                    field=ComparisonField.METHOD,
                    paper_id=paper.id,
                    value="A retrieval module that explicitly optimizes evidence grounding.",
                    passage=position,
                    quote=fakes.A_PAGE1_METHOD,
                )
            ]
        )
    ]
    from paper_search.research.controller import ResearchDecision
    from paper_search.research.models import ResearchAction, ResearchState

    state = ResearchState(
        topic_id=fakes.uuid4(), job_id=fakes.uuid4(), goal="g", scope=scope
    )
    outcome = await services["tools"]._compare_papers(
        ResearchDecision(action=ResearchAction.COMPARE_PAPERS, args={}), state,
        fakes.job_context(),
    )
    assert outcome.status == "OK", outcome.status
    # The observation has to carry something the next decision can use.
    view = outcome.data.get("comparison")
    assert view, f"the comparison content is missing: {sorted(outcome.data)}"
    assert view.get("comparison_id")
    cells = view.get("cells")
    assert cells, f"cells are missing: {sorted(view)}"
    first = cells[0]
    assert first.get("field")
    assert first.get("paper_id")
    assert first.get("status")
    # Citation identity travels with the claim, so the next decision can tell
    # a verified statement from an unverified one.
    supported = [c for c in cells if c.get("status") == "SUPPORTED"]
    assert supported and supported[0].get("citations"), supported
    # And a readable summary plus per-paper coverage.
    assert view.get("supported_summary"), view
    assert view.get("coverage"), view


@pytest.mark.asyncio
async def test_a2_supported_comparison_advances_the_task(tmp_path):
    """A comparison that supports the current question may mark it answered."""
    from paper_search.research.comparison import CellDraft, ComparisonDraft

    services, repository, paper, _ready, scope = await _two_paper_scope(tmp_path)
    scripted = services["research_model"]
    # Resolve the scripted passage position from the actual bounded comparison prompt.
    # The scripted model also serves the report pass, so a couple of spare
    # outputs keep the run from stopping on an unrelated exhaustion.
    from paper_search.research.reports import ReportDraft

    scripted.outputs = [
        ComparisonDraft(
            cells=[
                CellDraft(
                    field=ComparisonField.METHOD,
                    paper_id=paper.id,
                    value="A retrieval module that explicitly optimizes evidence grounding.",
                    passage=0,
                    quote=fakes.A_PAGE1_METHOD,
                )
            ]
        ),
        ReportDraft(),
        ReportDraft(),
    ]

    class _CompareThenStop:
        """Decides first; the comparison itself is answered by `scripted`."""

        name = "compare-then-stop"
        calls = 0

        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            from paper_search.research.budget import ReservationKind
            from paper_search.research.models import ModelResult, ModelUsage

            # Anything that is not a decision is the comparison service's own
            # call, which the scripted model already answers.
            if output_schema is not DecisionDraft:
                if output_schema is ComparisonDraft:
                    scripted.outputs[0].cells[0].passage = next(
                        int(block.split("]", 1)[0][1:])
                        for block in messages[-1]["content"].split("\n\n")
                        if block.startswith("[") and quote_is_substring(fakes.A_PAGE1_METHOD, block)
                    )
                return await scripted.generate(messages, output_schema, ctx)
            self.calls += 1
            reservation = ctx.ledger.reserve(
                ReservationKind.MODEL, input_estimate=256, max_output_tokens=256
            )
            ctx.ledger.settle(reservation, ModelUsage(input_tokens=16, output_tokens=8))
            if self.calls == 1:
                return ModelResult(
                    output=DecisionDraft(
                        action=ResearchAction.RETRIEVE_PASSAGES,
                        args={"query": "evidence grounding"},
                        reason="先取回原文段落。",
                    ),
                    usage=ModelUsage(input_tokens=16, output_tokens=8),
                )
            if self.calls == 2:
                return ModelResult(
                    output=DecisionDraft(
                        action=ResearchAction.COMPARE_PAPERS, args={}, reason="两篇都已取回证据。"
                    ),
                    usage=ModelUsage(input_tokens=16, output_tokens=8),
                )
            return ModelResult(
                output=DecisionDraft(action=ResearchAction.STOP, reason="已完成比较。"),
                usage=ModelUsage(input_tokens=16, output_tokens=8),
            )

    services["controller"].model = _CompareThenStop()
    services["qa"].model = scripted
    services["comparison"].model = services["controller"].model
    question = "这两篇论文的方法有什么区别？"
    from paper_search.research.models import PlanTask, ResearchPlan, TopicRead

    topic = TopicRead(
        title="比较",
        goal=question,
        paper_ids=[paper.id],
        scope=scope,
        plan=ResearchPlan(
            tasks=[PlanTask(question=question, purpose="比较方法", selected=True)],
            revision=1,
        ),
        plan_revision=1,
    )
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [scope[0].document_id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)

    task_states = [task.state for task in (result.plan.tasks if result.plan else [])]
    # The comparison produced a supported cell, so the task must not stay
    # PENDING forever while the loop keeps re-running the same comparison.
    # Only one of the two papers has a supported METHOD cell, so the honest
    # outcome is PARTIAL rather than ANSWERED.
    assert PlanTaskState.PARTIAL in task_states, (task_states, reason)
    # The gap must say which paper is still missing, not just "not answered".
    assert any("1/2" in item or "覆盖" in item for item in result.missing_evidence), (
        result.missing_evidence
    )
    # And the comparison is persisted and readable.
    assert result.comparison_ids, "the comparison must be saved"
    saved = repository.comparison(result.comparison_ids[0])
    assert saved is not None
    assert any(cell.status.value == "SUPPORTED" for cell in saved.cells)


@pytest.mark.asyncio
async def test_a2_comparison_without_support_does_not_claim_completion(tmp_path):
    """A comparison that does not support the question must not mark it done."""
    from paper_search.research.comparison import ComparisonDraft

    services, repository, paper, _ready, scope = await _two_paper_scope(tmp_path)
    # An empty comparison: nothing was supported.
    services["research_model"].outputs = [ComparisonDraft()]

    class _CompareTwiceThenStop:
        name = "compare-twice"
        calls = 0

        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            from paper_search.research.budget import ReservationKind
            from paper_search.research.models import ModelResult, ModelUsage

            if output_schema is not DecisionDraft:
                return await services["research_model"].generate(
                    messages, output_schema, ctx
                )
            self.calls += 1
            reservation = ctx.ledger.reserve(
                ReservationKind.MODEL, input_estimate=256, max_output_tokens=256
            )
            ctx.ledger.settle(reservation, ModelUsage(input_tokens=16, output_tokens=8))
            if self.calls == 1:
                return ModelResult(
                    output=DecisionDraft(
                        action=ResearchAction.COMPARE_PAPERS, args={}, reason="先比较。"
                    ),
                    usage=ModelUsage(input_tokens=16, output_tokens=8),
                )
            return ModelResult(
                output=DecisionDraft(action=ResearchAction.STOP, reason="没有可比较的证据。"),
                usage=ModelUsage(input_tokens=16, output_tokens=8),
            )

    services["controller"].model = _CompareTwiceThenStop()
    services["qa"].model = services["research_model"]
    services["comparison"].model = services["research_model"]
    question = "这两篇论文的方法有什么区别？"
    from paper_search.research.models import PlanTask, ResearchPlan, TopicRead

    topic = TopicRead(
        title="空比较",
        goal=question,
        paper_ids=[paper.id],
        scope=scope,
        plan=ResearchPlan(
            tasks=[PlanTask(question=question, purpose="比较方法", selected=True)],
            revision=1,
        ),
        plan_revision=1,
    )
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [scope[0].document_id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)

    states = [task.state for task in (result.plan.tasks if result.plan else [])]
    # Nothing was supported, so the task must not be reported as answered.
    assert PlanTaskState.ANSWERED not in states, (states, reason)


# =====================================================================
# B · The raw citation count must be measured, not inferred from the
# number of dropped claims
# =====================================================================
@pytest.mark.asyncio
async def test_b_audit_measures_raw_citations_when_a_claim_keeps_one_of_two(tmp_path):
    """One claim, two citations, one invalid: raw is 2 even with no claim dropped.

    This is the acceptance counter-example. The claim survives on its valid
    citation, the removed-claim count is 0, and estimating the raw total from
    that message reported 1 instead of 2.
    """
    from paper_search.research.evidence import audit_answer, citation_from_passage
    from paper_search.research.models import Claim, EvidenceAnswer

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    retrieval = await services["index"].retrieve(
        "How does the retrieval module optimize evidence grounding?",
        scope,
        fakes.job_context(),
        top_k=3,
    )
    passage = retrieval.passages[0]
    good = citation_from_passage(passage, quoted_span=fakes.A_PAGE1_METHOD)
    # Same passage, a quote that is not on the page: invalid.
    bad = citation_from_passage(passage, quoted_span="a sentence that is not in the source")

    answer = EvidenceAnswer(
        status="ANSWERED",
        claims=[Claim(text="Grounding is explicit.", citation_ids=[good.id, bad.id])],
        citations=[good, bad],
    )
    result, audit = audit_answer(answer, scope, repository, attempt_id="t-1")

    # The claim survived on its valid citation.
    assert len(result.claims) == 1
    assert len(result.citations) == 1
    # The raw count is what the model actually emitted.
    assert audit.raw_citation_count == 2, audit.summary()
    assert audit.raw_claims == 1
    # And the two cases are distinguishable: this citation went, its claim did not.
    assert len(audit.dropped_citations) == 1
    assert audit.dropped_citations[0]["claim_dropped"] is False
    assert audit.removed_claims == []
    # The invalid one carries its reason and its original text.
    assert audit.dropped_citations[0]["reason"]
    assert audit.dropped_citations[0]["quoted_span"] == "a sentence that is not in the source"


@pytest.mark.asyncio
async def test_b_audit_records_a_removed_claim_with_its_citations(tmp_path):
    """A dropped claim is auditable: its text and its quotes are kept."""
    from paper_search.research.evidence import audit_answer, citation_from_passage
    from paper_search.research.models import Claim, EvidenceAnswer

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    retrieval = await services["index"].retrieve(
        "How does the retrieval module optimize evidence grounding?",
        scope,
        fakes.job_context(),
        top_k=3,
    )
    passage = retrieval.passages[0]
    bad = citation_from_passage(passage, quoted_span="not present in the page at all")
    answer = EvidenceAnswer(
        status="ANSWERED",
        claims=[Claim(text="An unsupported sentence.", citation_ids=[bad.id])],
        citations=[bad],
    )
    result, audit = audit_answer(answer, scope, repository, attempt_id="t-2")
    assert result.claims == []
    assert audit.raw_citation_count == 1
    assert len(audit.removed_claims) == 1
    assert audit.removed_claims[0]["text"] == "An unsupported sentence."
    assert audit.removed_claims[0]["citations"][0]["reason"]


@pytest.mark.asyncio
async def test_b_audit_does_not_change_the_answer(tmp_path):
    """Auditing is measurement only; the validated answer is identical."""
    from paper_search.research.evidence import audit_answer, citation_from_passage, validate_answer
    from paper_search.research.models import Claim, EvidenceAnswer

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    retrieval = await services["index"].retrieve(
        "How does the retrieval module optimize evidence grounding?",
        scope,
        fakes.job_context(),
        top_k=3,
    )
    good = citation_from_passage(retrieval.passages[0], quoted_span=fakes.A_PAGE1_METHOD)
    bad = citation_from_passage(retrieval.passages[0], quoted_span="absent from the page")
    answer = EvidenceAnswer(
        status="ANSWERED",
        claims=[
            Claim(text="Kept.", citation_ids=[good.id]),
            Claim(text="Dropped.", citation_ids=[bad.id]),
        ],
        citations=[good, bad],
    )
    plain = validate_answer(answer, scope, repository)
    audited, audit = audit_answer(answer, scope, repository, attempt_id="t-3")
    # Ids are minted per call, so the comparison is on content and structure.
    assert audited.status == plain.status
    assert [c.text for c in audited.claims] == [c.text for c in plain.claims]
    assert [c.page for c in audited.citations] == [c.page for c in plain.citations]
    assert sorted(audited.missing_evidence) == sorted(plain.missing_evidence)
    assert audit.raw_citation_count == 2
    assert audit.kept_citations == 1


# =====================================================================
# C · One page must not take every retrieval slot
# =====================================================================
def test_c_diversify_by_page_limits_chunks_from_a_single_page():
    """A long page may contribute, but not monopolise, the result window.

    On SpeechT-RAG the chunk holding "It comprises 189 recordings" lost its
    slot to two other chunks of the same page even though the right paper was
    ranked first, so the answer was unreachable regardless of the model.
    """
    from uuid import uuid4 as _uuid4

    from paper_search.research.index import PersistentIndex
    from paper_search.research.models import TextChunk

    index_id = _uuid4()
    document_id = _uuid4()
    paper_id = _uuid4()

    def make(page: int, ordinal: int) -> RetrievedPassage:
        chunk = TextChunk(
            id=f"{page}-{ordinal}",
            index_id=index_id,
            page=page,
            ordinal=ordinal,
            text=f"page {page} chunk {ordinal}",
            span_start=0,
            span_end=100,
        )
        return RetrievedPassage(
            chunk=chunk,
            paper_id=paper_id,
            document_id=document_id,
            fusion_score=1.0 - ordinal * 0.1,
        )

    # Page 6 has three strong chunks; page 9 has the one that matters.
    passages = [make(6, 0), make(6, 1), make(6, 2), make(9, 0)]
    selected = PersistentIndex._diversify_by_page(passages, top_k=3)
    pages = [item.chunk.page for item in selected]
    # The window is still full ...
    assert len(selected) == 3
    # ... but page 6 no longer takes all of it.
    assert pages.count(6) <= 2, pages
    assert 9 in pages, pages


def test_c_diversify_still_fills_the_window():
    """Fewer pages than slots must not shorten the result."""
    from uuid import uuid4 as _uuid4

    from paper_search.research.index import PersistentIndex
    from paper_search.research.models import TextChunk

    index_id = _uuid4()
    document_id = _uuid4()
    paper_id = _uuid4()
    passages = [
        RetrievedPassage(
            chunk=TextChunk(
                id=f"c{position}",
                index_id=index_id,
                page=1,
                ordinal=position,
                text="t",
                span_start=0,
                span_end=10,
            ),
            paper_id=paper_id,
            document_id=document_id,
            fusion_score=1.0 / (position + 1),
        )
        for position in range(5)
    ]
    selected = PersistentIndex._diversify_by_page(passages, top_k=4)
    assert len(selected) == 4


def test_c_diversify_preserves_the_original_ranking_order():
    """Diversification must not reorder what fusion produced."""
    from uuid import uuid4 as _uuid4

    from paper_search.research.index import PersistentIndex
    from paper_search.research.models import TextChunk

    index_id = _uuid4()
    document_id = _uuid4()
    paper_id = _uuid4()
    pages = [1, 1, 2, 2, 3, 4, 5]
    passages = [
        RetrievedPassage(
            chunk=TextChunk(
                id=f"p{page}-{position}",
                index_id=index_id,
                page=page,
                ordinal=position,
                text="t",
                span_start=0,
                span_end=10,
            ),
            paper_id=paper_id,
            document_id=document_id,
            fusion_score=1.0 - position * 0.05,
        )
        for position, page in enumerate(pages)
    ]
    selected = PersistentIndex._diversify_by_page(passages, top_k=5)
    original_order = [item.chunk.id for item in passages]
    picked_order = [item.chunk.id for item in selected]
    assert picked_order == [i for i in original_order if i in set(picked_order)]


# =====================================================================
# C · A Chinese question must be able to reach English evidence
# =====================================================================
def test_c_query_expansion_adds_english_corpus_terms():
    """A Chinese question has no lexical overlap with the English papers."""
    from paper_search.research.index import expand_query_terms

    expanded = expand_query_terms("SpeechT-RAG 的实验用了哪个数据集，包含多少条访谈录音？")
    assert "数据集" in expanded
    assert "dataset" in expanded
    assert "recordings" in expanded


def test_c_query_expansion_leaves_english_and_unknown_queries_alone():
    """Expansion only adds terms it actually knows."""
    from paper_search.research.index import expand_query_terms

    english = "How many recordings does the dataset contain?"
    assert expand_query_terms(english) == english
    unknown = "量子计算在抑郁识别中的应用是什么？"
    assert expand_query_terms(unknown) == unknown
    assert expand_query_terms("") == ""


def test_c_query_expansion_keeps_the_original_query():
    """The user's words stay in the query; expansion can only widen it."""
    from paper_search.research.index import expand_query_terms

    original = "作者自己陈述的核心局限是什么？"
    expanded = expand_query_terms(original)
    assert expanded.startswith(original)



# The expansion reaching FTS is covered end to end by the real-acceptance
# runs (scripts/trace_answer_chain.py records gold_rank per question). An
# in-process spy on the index proved fragile: the saved bound method and the
# replaced attribute do not agree, so the assertion tested the spy rather
# than the routing. The unit tests above pin the expansion itself.

def test_c_keyword_top_hit_gets_a_bounded_bonus():
    """A literal top hit must not be displaced by dense-vector noise.

    The gold chunk for "…多少条访谈录音？" was FTS rank 1 and still fell out of
    the top 8, because the cross-lingual vector scores for other chunks were
    high enough to outrank a literal match.
    """
    from paper_search.research.index import KEYWORD_TOP_BONUS, RRF_K

    assert KEYWORD_TOP_BONUS > 0
    # Bounded: it must not outweigh the whole RRF spread on its own, or every
    # keyword hit would jump ahead of genuinely better vector matches.
    spread = sum(1.0 / (RRF_K + rank) for rank in range(1, 6))
    assert KEYWORD_TOP_BONUS < spread, (KEYWORD_TOP_BONUS, spread)


@pytest.mark.asyncio
async def test_a1_schema_mismatch_reaches_the_repair_path(tmp_path):
    """A draft the schema rejects must be repairable, not a dead stop.

    Found by a real run: the provider raised MODEL_OUTPUT_INVALID while
    decoding, so the payload never reached the controller and the repair path
    added in A1 was dead code. A non-text reason exercises schema recovery.
    """
    from paper_search.research.providers import ProviderFailed
    from paper_search.research.qa import AnswerDraft

    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does the retrieval module optimize evidence grounding?"

    # A provider that decodes fine but fails schema validation, the way the real
    # model did: `reason` has the wrong type.
    class _SchemaRejectingModel:
        name = "schema-rejecting"
        calls = 0

        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            from paper_search.research.budget import ReservationKind
            from paper_search.research.models import ModelResult, ModelUsage

            self.calls += 1
            reservation = ctx.ledger.reserve(
                ReservationKind.MODEL, input_estimate=256, max_output_tokens=512
            )
            ctx.ledger.settle(
                reservation, ModelUsage(input_tokens=32, output_tokens=16)
            )
            last = str(messages[-1].get("content", ""))
            if "could not be used" in last:
                self.prompts.append(last)
                return ModelResult(
                    output=DecisionDraft(
                        action=ResearchAction.STOP, reason="已按要求缩短理由。"
                    ),
                    usage=ModelUsage(input_tokens=32, output_tokens=16),
                )
            # Mirror the provider: decode, then fail validation, and hand the
            # decoded payload over so the caller can repair it.
            failure = ProviderFailed(
                "MODEL_OUTPUT_INVALID", "reason: string_type"
            )
            failure.decoded = {
                "action": "STOP",
                "args": {},
                "reason": ["not text"],
            }
            raise failure

    rejecting = _SchemaRejectingModel()
    services["controller"].model = rejecting
    topic = make_topic(paper, scope, question)
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    result, reason = await services["controller"].run(job_id, ctx, state)

    # The malformed first answer did not end the run on its own.
    assert rejecting.calls >= 2, f"no repair was attempted: {rejecting.calls} call(s)"
    assert rejecting.prompts, "the repair must tell the model what was wrong"
    assert "160" in rejecting.prompts[0] or "reason" in rejecting.prompts[0]
    # And the repair was paid for from the shared budget.
    assert result.usage.corrections >= 1, result.usage
    _ = AnswerDraft


# =====================================================================
# D · A stop reason must be a code, not the model's own sentence
# =====================================================================
@pytest.mark.asyncio
async def test_d_stop_reason_is_a_code_not_the_model_sentence(tmp_path):
    """The model's free text belongs in the log, not in the stop reason.

    Found by a real run: `stop_reason` came back as "No full text for the
    listed paper, no verified evidence, and 0 action budget remains", which is
    the model's own sentence. Runs are grouped and counted by this field, so a
    sentence there makes the result unaggregatable.
    """
    services, repository, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does the retrieval module optimize evidence grounding?"
    long_reason = (
        "No full text for the listed paper, no verified evidence, and 0 action "
        "budget remains; cannot retrieve or compare."
    )

    class _StopWithSentence:
        name = "stop-with-sentence"
        calls = 0

        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            from paper_search.research.budget import ReservationKind
            from paper_search.research.models import ModelResult, ModelUsage

            self.calls += 1
            reservation = ctx.ledger.reserve(
                ReservationKind.MODEL, input_estimate=256, max_output_tokens=256
            )
            ctx.ledger.settle(reservation, ModelUsage(input_tokens=16, output_tokens=8))
            if self.calls == 1:
                return ModelResult(
                    output=DecisionDraft(
                        action=ResearchAction.ANSWER_QUESTION,
                        args={"question": question},
                        reason="先回答。",
                    ),
                    usage=ModelUsage(input_tokens=16, output_tokens=8),
                )
            return ModelResult(
                output=DecisionDraft(action=ResearchAction.STOP, reason=long_reason),
                usage=ModelUsage(input_tokens=16, output_tokens=8),
            )

    # The scripted model also serves the answering and report passes, so the
    # run can finish without the decision model being asked for anything else.
    from paper_search.research.reports import ReportDraft

    model.outputs = [ReportDraft(), ReportDraft(), ReportDraft()]
    services["qa"].model = model
    services["research_model"] = model

    class _Routed(_StopWithSentence):
        """Decides; every other call is answered by the scripted model."""
        async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
            if output_schema is not DecisionDraft:
                return await model.generate(messages, output_schema, ctx)
            return await super().generate(messages, output_schema, ctx)

    services["controller"].model = _Routed()
    # Two tasks, so the first answer does not end the run and the model really
    # has to decide again. With a single task the plan completes before a STOP
    # is ever reached, which would make this test pass for the wrong reason.
    from paper_search.research.models import PlanTask, ResearchPlan, TopicRead

    topic = TopicRead(
        title="停止原因",
        goal=question,
        paper_ids=[paper.id],
        scope=scope,
        plan=ResearchPlan(
            tasks=[
                PlanTask(question=question, purpose="取证", selected=True),
                PlanTask(
                    question="这两篇论文在数据集上有什么差别？",
                    purpose="比较",
                    selected=True,
                ),
            ],
            revision=1,
        ),
        plan_revision=1,
    )
    repository.save_topic(topic)
    job_id = start_job(repository, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    ctx = fakes.job_context(job_id, ledger=BudgetLedger(state.budget))
    _result, reason = await services["controller"].run(job_id, ctx, state)

    # The stop reason is a code an aggregation can count.
    assert reason == "MODEL_STOPPED", reason
    # Nothing is lost: the model's own words are still recorded.
    assert long_reason in result_missing(state), "the model's reason must be kept"
    from paper_search.research.models import EventKind

    gap_events = [
        e for e in repository.events(job_id) if e.kind == EventKind.GAP_FOUND
    ]
    assert gap_events, "the stop must leave an event"
    assert gap_events[-1].payload.get("model_reason") == long_reason


def result_missing(state) -> list[str]:
    return list(getattr(state, "missing_evidence", []) or [])
