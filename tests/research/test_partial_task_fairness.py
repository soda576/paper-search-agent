"""Unfinished tasks rotate and report reserves never fund extra decisions."""

from uuid import uuid4

import pytest

from paper_search.research.budget import JobCancelled
from paper_search.research.controller import DecisionDraft, ResearchController
from paper_search.research.models import PlanTask, PlanTaskState, ResearchAction, ResearchBudget, ToolOutcome
from paper_search.research.reports import ReportService
from paper_search.research.repository import ResearchRepository
from tests.research.test_controller import (
    RecordingTools,
    ScriptedDecisionModel,
    make_ctx,
    make_state,
    make_topic,
)


def setup(tmp_path, actions=7):
    repo = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repo.migrate()
    topic = make_topic()
    topic.plan.tasks = [PlanTask(question=f"Question {i}") for i in range(3)]
    repo.save_topic(topic)
    state = make_state(repo, topic, ResearchBudget(max_actions=actions))
    return repo, state, make_ctx(state)


@pytest.mark.asyncio
async def test_multiple_partial_tasks_get_a_turn_and_budget_stops_before_decision(tmp_path):
    repo, state, ctx = setup(tmp_path)
    for task in state.plan.tasks:
        task.state = PlanTaskState.PARTIAL

    class FreshTools(RecordingTools):
        async def execute(self, decision, state, ctx):
            if decision.action != ResearchAction.WRITE_REPORT:
                self.outcomes.append(
                    ToolOutcome(status="OK", data={"passages": [{"chunk_id": str(uuid4())}]})
                )
            return await super().execute(decision, state, ctx)

    model = ScriptedDecisionModel(
        [DecisionDraft(action=ResearchAction.RETRIEVE_PASSAGES, args={"query": "neutral"}) for _ in range(12)]
    )
    tools = FreshTools([], ReportService(repo, None))
    run, stop = await ResearchController(repo, tools, model).run(state.job_id, ctx, state)
    events = repo.events(state.job_id)
    started = [e.payload["task_id"] for e in events if e.kind.value == "TOOL_STARTED"]
    assert set(started) == {str(t.id) for t in state.plan.tasks}
    assert len(model.observations) == 6
    assert stop == "BUDGET_EXHAUSTED:ACTION"
    assert all(t.state == PlanTaskState.PARTIAL for t in run.plan.tasks)
    assert run.usage.actions <= 7
    assert repo.load_state(state.job_id).task_turn_order == state.task_turn_order
    assert run.report_id is not None


@pytest.mark.asyncio
async def test_attempted_pending_is_partial_but_unattempted_stays_pending(tmp_path):
    repo, state, ctx = setup(tmp_path, actions=2)
    model = ScriptedDecisionModel(
        [DecisionDraft(action=ResearchAction.RETRIEVE_PASSAGES, args={"query": "neutral"}) for _ in range(3)]
    )
    tools = RecordingTools([ToolOutcome(status="NO_EVIDENCE")], ReportService(repo, None))
    run, stop = await ResearchController(repo, tools, model).run(state.job_id, ctx, state)
    assert len(model.observations) == 1
    assert stop == "BUDGET_EXHAUSTED:ACTION"
    assert [t.state for t in run.plan.tasks] == [
        PlanTaskState.PARTIAL,
        PlanTaskState.PENDING,
        PlanTaskState.PENDING,
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dimension, code", [("model_calls", "MODEL"), ("http_requests", "HTTP"), ("model_tokens", "TOKENS")]
)
async def test_no_paid_decision_at_zero_available_capacity(tmp_path, dimension, code):
    repo, state, ctx = setup(tmp_path)
    if dimension == "model_tokens":
        ctx.ledger.usage.input_tokens = ctx.ledger.budget.max_model_tokens
    else:
        setattr(ctx.ledger.usage, dimension, getattr(ctx.ledger.budget, f"max_{dimension}"))
    model = ScriptedDecisionModel([DecisionDraft(action=ResearchAction.STOP)])
    tools = RecordingTools([], ReportService(repo, None))
    _, stop = await ResearchController(repo, tools, model).run(state.job_id, ctx, state)
    assert not model.observations
    assert stop == f"BUDGET_EXHAUSTED:{code}"


@pytest.mark.asyncio
async def test_cancel_is_not_rewritten_as_budget_or_completion(tmp_path):
    repo, state, ctx = setup(tmp_path)
    ctx.cancel_requested = lambda: True
    with pytest.raises(JobCancelled):
        await ResearchController(repo, RecordingTools([]), None).run(state.job_id, ctx, state)
    assert all(t.state == PlanTaskState.PENDING for t in state.plan.tasks)
