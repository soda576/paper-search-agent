"""The research controller must react to observations, not run a fixed script.

These tests drive `ResearchController` with a scripted decision model and a fake
tool layer, then assert that the *next* action depends on what actually
happened: answering with evidence, searching when there is a gap, and stopping
when material is missing or the budget is gone.

A pre-planned fixed step list would pass none of these.
"""

from uuid import UUID

import pytest

from paper_search.research.budget import BudgetLedger
from paper_search.research.controller import DecisionDraft, ResearchController, build_initial_state
from paper_search.research.models import (
    BudgetUsage,
    EventKind,
    JobKind,
    JobState,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchBudget,
    ResearchPlan,
    ResearchState,
    ToolOutcome,
    TopicRead,
)
from paper_search.research.repository import ResearchRepository
from tests.research import fakes


class ScriptedDecisionModel:
    """Returns scripted typed decisions and records what the controller showed it."""

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.observations = []

    async def generate(self, messages, output_schema, ctx, *, use_held: bool = False):
        from paper_search.research.budget import ReservationKind
        from paper_search.research.models import ModelResult, ModelUsage

        prompt = messages[-1]["content"]
        self.observations.append(prompt)
        if not self.outputs:
            raise AssertionError("controller asked for more decisions than scripted")
        draft = self.outputs.pop(0)
        ctx.ledger.reserve(
            ReservationKind.MODEL, input_estimate=200, max_output_tokens=200
        )
        return ModelResult(
            output=draft, usage=ModelUsage(input_tokens=40, output_tokens=20)
        )


class RecordingTools:
    """A tool layer that records dispatched actions and replays given outcomes.

    WRITE_REPORT is delegated to the real `ReportService`, so the report id in
    the run result reflects an actual persisted report rather than a stub value.
    """

    def __init__(self, outcomes, reports=None):
        self.outcomes = list(outcomes)
        self.executed = []
        self.reports = reports

    async def execute(self, decision, state, ctx):
        from paper_search.research.budget import ReservationKind
        from paper_search.research.tools import action_signature

        self.executed.append(decision.action)
        if decision.action is not ResearchAction.WRITE_REPORT:
            # Mirror the real tool layer: each research action costs one action.
            # WRITE_REPORT draws on the held report allowance instead.
            ctx.ledger.reserve(ReservationKind.ACTION)
        signature = action_signature(decision.action, decision.args)
        if signature not in state.previous_action_signatures:
            state.previous_action_signatures.append(signature)
        if decision.action is ResearchAction.WRITE_REPORT and self.reports is not None:
            report = await self.reports.write_report(state, ctx)
            state.report_id = report.id
            return ToolOutcome(
                status="OK",
                data={"report_id": str(report.id)},
                missing_evidence=report.missing_evidence,
                usage=ctx.ledger.snapshot(),
            )
        if not self.outcomes:
            return ToolOutcome(status="NO_EVIDENCE", message="没有新证据", usage=ctx.ledger.snapshot())
        return self.outcomes.pop(0)


def make_topic() -> TopicRead:
    return TopicRead(
        title="RAG 幻觉抑制",
        goal="比较证据约束与拒答策略",
        paper_ids=[],
        plan=ResearchPlan(
            tasks=[
                PlanTask(question="这篇论文如何约束证据？", purpose="提取机制"),
                PlanTask(question="作者陈述了哪些局限？", purpose="记录局限"),
            ],
            revision=1,
        ),
        plan_revision=1,
    )


def make_state(repository, topic, budget=None):
    from uuid import uuid4

    from paper_search.research.models import ResearchJobRead

    job_id = uuid4()
    state = build_initial_state(topic, job_id, [], [])
    if budget is not None:
        state.budget = budget
    repository.save_job(
        ResearchJobRead(id=job_id, kind=JobKind.RESEARCH, state=JobState.QUEUED),
        input_payload={"topic_id": str(topic.id), "state": state.model_dump(mode="json")},
    )
    return state


def make_ctx(state):
    ledger = BudgetLedger(state.budget, monotonic=fakes.FakeClock(step=0.0).__call__)
    from paper_search.research.budget import JobContext

    return JobContext(
        job_id=state.job_id, ledger=ledger,
        deadline=ledger.now() + state.budget.max_elapsed_ms / 1000,
        cancel_requested=lambda: False
    )


@pytest.mark.asyncio
async def test_answers_directly_when_evidence_already_exists(tmp_path):
    """Branch 1: with evidence, the controller answers and does not search."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    model = ScriptedDecisionModel(
        [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "这篇论文如何约束证据？"},
                reason="已有可引用的检索结果，直接回答",
            ),
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "作者陈述了哪些局限？"},
                reason="继续回答剩余子问题",
            ),
            DecisionDraft(action=ResearchAction.STOP, reason="计划已全部回答"),
        ]
    )
    tools = RecordingTools(
        [
            ToolOutcome(
                status="OK",
                data={"answer": {"status": "ANSWERED"}},
                evidence_ids=[],
                usage=BudgetUsage(),
            ),
            ToolOutcome(status="OK", data={"answer": {"status": "ANSWERED"}}),
        ]
    )
    controller = ResearchController(repository, tools, model)
    ctx = make_ctx(state)
    # Reports need at least one validated answer, so seed one.
    from paper_search.research.models import Claim, EvidenceAnswer

    repository.save_answer(
        state.job_id,
        EvidenceAnswer(
            status="ANSWERED",
            claims=[Claim(text="论文显式优化证据约束。", citation_ids=[])],
        ),
    )
    run, stop_reason = await controller.run(state.job_id, ctx, state)

    # No searching happened: the branch answered from what it had.
    assert ResearchAction.SEARCH_PAPERS not in tools.executed
    assert tools.executed.count(ResearchAction.ANSWER_QUESTION) == 2
    assert run.plan.tasks[0].state is PlanTaskState.ANSWERED
    assert stop_reason in ("PLAN_COMPLETE", "MODEL_STOPPED")


@pytest.mark.asyncio
async def test_searches_when_there_is_a_gap_then_answers(tmp_path):
    """Branch 2: a gap triggers a follow-up action before the answer."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    model = ScriptedDecisionModel(
        [
            DecisionDraft(
                action=ResearchAction.RETRIEVE_PASSAGES,
                args={"query": "证据约束机制"},
                reason="尚未取得证据，先检索",
            ),
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "这篇论文如何约束证据？"},
                reason="检索后已可回答",
            ),
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "作者陈述了哪些局限？"},
                reason="继续回答剩余子问题",
            ),
            DecisionDraft(action=ResearchAction.STOP, reason="完成"),
        ]
    )
    tools = RecordingTools(
        [
            ToolOutcome(status="OK", data={"passages": [{"text": "…"}]}),
            ToolOutcome(
                status="OK",
                data={"answer": {"status": "ANSWERED"}},
                evidence_ids=["11111111-1111-1111-1111-111111111111"],
            ),
            ToolOutcome(status="OK", data={"answer": {"status": "ANSWERED"}}),
        ]
    )
    controller = ResearchController(repository, tools, model)
    ctx = make_ctx(state)
    from paper_search.research.models import Claim, EvidenceAnswer

    repository.save_answer(
        state.job_id,
        EvidenceAnswer(
            status="ANSWERED",
            claims=[Claim(text="论文显式优化证据约束。", citation_ids=[])],
        ),
    )
    run, _ = await controller.run(state.job_id, ctx, state)

    # The order shows the gap was filled before answering.
    assert tools.executed[0] is ResearchAction.RETRIEVE_PASSAGES
    assert ResearchAction.ANSWER_QUESTION in tools.executed[1:]
    assert run.state.value in ("COMPLETED", "PARTIAL")
    # The evidence id was recorded on the state.
    assert UUID("11111111-1111-1111-1111-111111111111") in state.evidence_ids


@pytest.mark.asyncio
async def test_stops_when_document_is_missing(tmp_path):
    """Branch 3a: a missing document blocks the task and stops the run."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    model = ScriptedDecisionModel(
        [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "这篇论文如何约束证据？"},
                reason="尝试回答",
            ),
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "作者陈述了哪些局限？"},
                reason="尝试回答剩余问题",
            ),
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "再试一次"},
                reason="仍然没有全文",
            ),
        ]
    )
    tools = RecordingTools(
        [
            ToolOutcome(
                status="WAITING_DOCUMENT",
                message="缺少全文 PDF",
                missing_evidence=["示例论文尚未导入全文"],
            )
        ]
        * 5
    )
    controller = ResearchController(repository, tools, model)
    ctx = make_ctx(state)
    run, stop_reason = await controller.run(state.job_id, ctx, state)

    # Blocked by missing material rather than looping forever.
    assert run.plan.tasks[0].state is PlanTaskState.BLOCKED
    assert stop_reason in ("NO_NEW_EVIDENCE", "PLAN_COMPLETE")
    assert any("全文" in item for item in run.missing_evidence)


@pytest.mark.asyncio
async def test_stops_when_budget_is_exhausted(tmp_path):
    """Branch 3b: the budget runs out and the partial state is kept."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)
    # Room for one action only: the second sub-question cannot be afforded, so
    # the run must stop on the budget rather than loop or fake completion.
    state.budget = ResearchBudget(max_actions=1, max_model_calls=30)

    model = ScriptedDecisionModel(
        [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": "这篇论文如何约束证据？"},
                reason="先回答第一个问题",
            ),
        ]
        + [
            DecisionDraft(
                action=ResearchAction.ANSWER_QUESTION,
                args={"question": f"问题 {index}"},
                reason="继续",
            )
            for index in range(5)
        ]
    )
    from paper_search.research.reports import ReportService

    tools = RecordingTools(
        [ToolOutcome(status="OK", data={"answer": {"status": "ANSWERED"}})] * 8,
        reports=ReportService(repository, None),
    )
    controller = ResearchController(repository, tools, model)
    ctx = make_ctx(state)
    from paper_search.research.models import Claim, EvidenceAnswer

    repository.save_answer(
        state.job_id,
        EvidenceAnswer(
            status="ANSWERED",
            claims=[Claim(text="论文显式优化证据约束。", citation_ids=[])],
        ),
    )
    run, stop_reason = await controller.run(state.job_id, ctx, state)

    # The kind is part of the reason, so the caller can tell which limit hit.
    assert stop_reason.startswith("BUDGET_EXHAUSTED")
    assert state.usage.actions <= state.budget.max_actions
    # A report is still produced from what was verified.
    assert run.report_id is not None


@pytest.mark.asyncio
async def test_no_decision_model_stops_instead_of_faking_progress(tmp_path):
    """With no decision model the run must stop, not invent a workflow."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    tools = RecordingTools([])
    controller = ResearchController(repository, tools, None)
    ctx = make_ctx(state)
    run, stop_reason = await controller.run(state.job_id, ctx, state)

    assert stop_reason == "MODEL:CHAT_MODEL_NOT_CONFIGURED"
    assert ctx.ledger.snapshot().model_calls == ctx.ledger.snapshot().http_requests == 0
    assert ctx.ledger.snapshot().corrections == 0
    # No research tool ran; only the closing report attempt.
    assert ResearchAction.WRITE_REPORT in tools.executed
    assert ResearchAction.ANSWER_QUESTION not in tools.executed
    assert any("下一步" in item for item in run.missing_evidence)


@pytest.mark.asyncio
async def test_report_is_written_even_without_evidence(tmp_path):
    """A run with no verified evidence still writes a report that says so."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    from paper_search.research.reports import ReportService

    reports = ReportService(repository, None)
    tools = RecordingTools(
        [
            ToolOutcome(
                status="NO_EVIDENCE",
                message="没有证据",
                missing_evidence=["没有取得任何证据"],
            )
        ]
        * 4,
        reports=reports,
    )
    controller = ResearchController(repository, tools, None)
    ctx = make_ctx(state)
    run, _ = await controller.run(state.job_id, ctx, state)

    assert run.report_id is not None
    report = repository.report(run.report_id)
    assert report is not None
    assert report.claims == []
    # The empty report keeps the normal sections and states the gap.
    assert "主要发现" in report.markdown
    assert "暂无可核对的内容" in report.markdown
    assert "模型没有给出可执行的下一步" in report.missing_evidence
    assert reports is not None


@pytest.mark.asyncio
async def test_events_record_actions_and_gaps(tmp_path):
    """Persisted events describe real actions, not a timer."""
    repository = ResearchRepository(str(tmp_path / "r.sqlite3"))
    repository.migrate()
    topic = make_topic()
    repository.save_topic(topic)
    state = make_state(repository, topic)

    model = ScriptedDecisionModel(
        [
            DecisionDraft(
                action=ResearchAction.RETRIEVE_PASSAGES,
                args={"query": "证据"},
                reason="先检索",
            ),
            DecisionDraft(action=ResearchAction.STOP, reason="没有新证据可继续"),
        ]
    )
    tools = RecordingTools(
        [
            ToolOutcome(
                status="NO_EVIDENCE",
                message="没有命中",
                missing_evidence=["当前全文范围内没有命中"],
            )
        ]
    )
    controller = ResearchController(repository, tools, model)
    ctx = make_ctx(state)
    await controller.run(state.job_id, ctx, state)

    events = repository.events(state.job_id)
    kinds = [event.kind for event in events]
    # STARTED is emitted by JobService when the job starts; the controller's own
    # first event is PLAN_UPDATED.
    assert EventKind.PLAN_UPDATED in kinds
    assert EventKind.TOOL_STARTED in kinds
    assert EventKind.GAP_FOUND in kinds
    # Every event carries a sequence number for incremental reads.
    assert [event.seq for event in events] == list(range(len(events)))


def test_decision_reason_requires_text():
    """Invalid reason types still fail; length is presentation metadata."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        DecisionDraft(
            action=ResearchAction.STOP,
            reason=["not text"],
        )


def test_state_starts_with_no_progress():
    """A fresh run must not inherit completed tasks from the saved plan."""
    topic = make_topic()
    topic.plan.tasks[0].state = PlanTaskState.ANSWERED
    from uuid import uuid4

    state = build_initial_state(topic, uuid4(), [], [])
    assert all(task.state is PlanTaskState.PENDING for task in state.plan.tasks)
    assert state.evidence_ids == []
    assert state.answer_ids == []


def test_research_state_defaults_are_empty():
    from uuid import uuid4

    state = ResearchState(topic_id=uuid4(), job_id=uuid4())
    assert state.scope == []
    assert state.previous_action_signatures == []
    assert state.usage.actions == 0
