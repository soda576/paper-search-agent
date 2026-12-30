"""C3: controller + JobService persist TIME without signals or real services."""

import asyncio
import json

import httpx
import pytest

from paper_search.research.budget import BudgetExhausted
from paper_search.research.controller import build_initial_state
from paper_search.research.models import JobKind, JobState, PlanTask, PlanTaskState, ResearchBudget
from paper_search.research.providers import OpenAICompatibleEmbeddingProvider, OpenAICompatibleResearchModel
from tests.research import fakes
from tests.research.test_provider_deadlines import context
from tests.research.test_repair_regressions import indexed_scope, make_topic, scripted_answer, start_job


def chat(content):
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 3},
    })


def model(handler):
    return OpenAICompatibleResearchModel("https://offline.invalid", "fixture", None,
                                         transport=httpx.MockTransport(handler), max_output_tokens=128)


@pytest.mark.asyncio
async def test_virtual_clock_decision_timeout_is_budget_stop_with_no_report(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval optimize evidence grounding?")
    repo.save_topic(topic)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    clock = fakes.FakeClock()
    ctx = context(clock=clock)
    ctx.job_id = job_id

    def late(request):
        clock.advance(2)
        return chat({"action": "STOP", "reason": "late"})

    services["controller"].model = model(late)
    with pytest.raises(BudgetExhausted, match="TIME"):
        await services["controller"].run(job_id, ctx, state)
    saved = repo.load_state(job_id)
    assert saved.plan.tasks[0].state == PlanTaskState.PENDING
    assert any("时间" in gap for gap in saved.missing_evidence)
    assert saved.report_id is None
    assert saved.usage.model_calls == saved.usage.http_requests == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["decision", "answer", "embedding", "report", "after_answer"])
async def test_job_deadline_interrupts_request_and_persists_evidence_and_task_states(tmp_path, stage):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval optimize evidence grounding?")
    topic.plan.tasks.append(PlanTask(question="What are the limitations?"))
    repo.save_topic(topic)
    started = asyncio.Event()
    finished = asyncio.Event()

    async def hang(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    decisions = []

    async def decide(request):
        decisions.append(request)
        if stage == "decision" or (stage == "after_answer" and len(decisions) > 1):
            return await hang(request)
        action = "RETRIEVE_PASSAGES" if stage == "embedding" else "ANSWER_QUESTION"
        if stage == "report" and len(decisions) > 1:
            action = "STOP"
        return chat({"action": action, "args": {
            "query" if action == "RETRIEVE_PASSAGES" else "question": topic.plan.tasks[0].question,
        } if action != "STOP" else {}, "reason": "fixture"})

    services["controller"].model = model(decide)
    services["qa"].model = model(hang if stage == "answer" else lambda r: chat(
        scripted_answer(topic.plan.tasks[0].question).model_dump(mode="json")))
    services["reports"].model = model(hang)
    if stage == "embedding":
        services["index"].embeddings = OpenAICompatibleEmbeddingProvider(
            "https://offline.invalid", "fixture", None, dimension=64, transport=httpx.MockTransport(hang))
    jobs = services["jobs"]
    job = jobs.submit(JobKind.RESEARCH, {"topic_id": str(topic.id)},
                      budget=ResearchBudget(max_elapsed_ms=1000))
    await asyncio.wait_for(started.wait(), 0.5)
    await jobs.drain(timeout=2)
    await asyncio.sleep(0)  # allow JobService's completion callback to free its slot
    final = repo.job(job.id)
    assert final.state == JobState.BUDGET_EXHAUSTED
    assert final.stop_reason == "BUDGET_EXHAUSTED:TIME"
    assert finished.is_set() and jobs.get_running_job() is None
    saved = repo.load_state(job.id)
    assert all(t.state != PlanTaskState.RUNNING for t in saved.plan.tasks)
    assert saved.plan.tasks[1].state == PlanTaskState.PENDING
    assert saved.report_id is None and repo.latest_report_for_topic(topic.id) is None
    assert any("时间" in gap for gap in saved.missing_evidence)
    assert final.usage.corrections == final.usage.output_recoveries == 0
    if stage in ("after_answer", "report"):
        assert saved.plan.tasks[0].state == PlanTaskState.ANSWERED
        assert len(repo.answers_for_job(job.id)) == 1
        assert len(saved.answer_ids) == 1
    else:
        assert saved.plan.tasks[0].state == (PlanTaskState.PENDING if stage == "decision"
                                            else PlanTaskState.PARTIAL)
        assert not saved.answer_ids and not repo.answers_for_job(job.id)
    expected_calls = {"decision": 1, "answer": 2, "embedding": 2, "report": 4, "after_answer": 3}
    assert final.usage.model_calls == final.usage.http_requests == expected_calls[stage]
    events = repo.events(job.id, limit=100)
    assert events[-1].payload["stop_reason"] == "BUDGET_EXHAUSTED:TIME"
    assert not any(e.payload.get("action") == "DECISION_REPAIR" for e in events)
    # Reloading the isolated database must preserve the same terminal state.
    from paper_search.research.repository import ResearchRepository
    assert ResearchRepository(repo.path).job(job.id).state == JobState.BUDGET_EXHAUSTED


@pytest.mark.asyncio
async def test_user_cancel_of_inflight_decision_remains_cancelled(tmp_path):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval optimize evidence grounding?")
    repo.save_topic(topic)
    started, finished = asyncio.Event(), asyncio.Event()

    async def hang(request):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    services["controller"].model = model(hang)
    jobs = services["jobs"]
    job = jobs.submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await asyncio.wait_for(started.wait(), 0.5)
    jobs.cancel(job.id)
    await jobs.drain(timeout=1)
    await asyncio.sleep(0)
    final = repo.job(job.id)
    assert final.state == JobState.CANCELLED and final.stop_reason == "CANCELLED"
    assert finished.is_set() and jobs.get_running_job() is None
    assert final.usage.model_calls == final.usage.http_requests == 1
    assert final.usage.corrections == final.usage.output_recoveries == 0


@pytest.mark.asyncio
async def test_provider_read_timeout_is_not_time_budget_or_waiting_for_material(tmp_path):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval optimize evidence grounding?")
    repo.save_topic(topic)

    def fail(request):
        raise httpx.ReadTimeout("earlier provider timeout", request=request)

    services["controller"].model = model(fail)
    jobs = services["jobs"]
    job = jobs.submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await jobs.drain(timeout=1)
    final = repo.job(job.id)
    assert final.stop_reason == "MODEL:MODEL_REQUEST_FAILED"
    assert final.state not in (JobState.WAITING_INPUT, JobState.COMPLETED,
                               JobState.CANCELLED, JobState.BUDGET_EXHAUSTED)
    assert final.usage.model_calls == final.usage.http_requests == 1
