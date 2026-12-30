"""C45 isolated scheduling witnesses; no provider, HTTP, or original DB writes."""

import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from paper_search.research.controller import DecisionDraft, ResearchController
from paper_search.research.evidence import validate_citation
from paper_search.research.models import (
    MAX_TOPIC_PAPERS,
    Citation,
    Claim,
    EvidenceAnswer,
    JobState,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchBudget,
    ResearchDecision,
)
from paper_search.research.reports import ReportService
from paper_search.research.tools import ResearchTools
from tests.research.test_c26_partial_correction import replay as replay
from tests.research.test_controller import ScriptedDecisionModel, make_ctx, make_state, make_topic


def witness(name, data):
    print(json.dumps({"witness": name, **data}, ensure_ascii=False))
    if directory := os.environ.get("C45_WITNESS_DIR"):
        Path(directory, name + ".json").write_text(json.dumps(data, ensure_ascii=False, indent=2))


@pytest.fixture
def exhausted(replay):
    repo, scope, passages, _ = replay
    topic = make_topic()
    topic.plan.tasks = [PlanTask(question="Describe the mechanism")]
    repo.save_topic(topic)
    state = make_state(repo, topic, ResearchBudget(max_actions=12))
    state.scope = scope
    task = state.plan.tasks[0]
    task.state = PlanTaskState.PARTIAL
    key = str(task.id)
    passage = passages[0]
    start = passage.chunk.span_start
    end = min(start + 100, passage.chunk.span_end)
    quote = repo.page(passage.document_id, passage.chunk.page).normalized_text[start:end]
    citation = Citation(paper_id=passage.paper_id, document_id=passage.document_id,
                        index_id=passage.chunk.index_id, page=passage.chunk.page,
                        chunk_id=passage.chunk.id, quoted_span=quote, span_start=start, span_end=end)
    assert validate_citation(citation, scope, repo)[0]
    good = Claim(text=quote, citation_ids=[citation.id])
    rejected = Claim(text="Rejected interpretation", citation_ids=[citation.id])
    prior = EvidenceAnswer(status="PARTIAL", question_id=task.id, claims=[good, rejected],
                           citations=[citation], missing_evidence=["Stale pre-review gap"])
    repo.save_answer(state.job_id, prior)
    state.answer_ids = [prior.id]
    state.evidence_ids = [citation.id]
    state.task_answer_attempts[key] = 2
    state.task_missing_evidence[key] = ["Current source gap"]
    state.missing_evidence = ["Current source gap"]
    state.task_completion_reviews[key] = {
        "complete": False, "missing_evidence": ["Current source gap"],
        "rejected_claim_ids": [str(rejected.id)], "verification_errors": [],
    }
    qa = SimpleNamespace(answer_with_correction=AsyncMock(side_effect=AssertionError("unexpected QA")))
    index = SimpleNamespace(retrieve=AsyncMock(side_effect=AssertionError("unexpected retrieval")))
    tools = ResearchTools(repo, None, index, qa, None, ReportService(repo, None))
    return repo, state, tools, prior


@pytest.mark.asyncio
async def test_exhaustion_is_terminal_without_replaying_answer_or_clearing_review(exhausted):
    repo, state, tools, prior = exhausted
    task = state.plan.tasks[0]
    ctx = make_ctx(state)
    controller = ResearchController(repo, tools, None)
    before = state.model_dump(mode="json")
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id)
    outcome = await tools.execute(decision, state, ctx)
    controller._record(state.job_id, decision, outcome, state)
    progressed = controller._apply_outcome(task, outcome, state)
    next_task = controller._next_task(state)
    witness("exhaustion", {"outcome": outcome.model_dump(mode="json"), "progressed": progressed,
                           "task_state": task.state.value,
                           "next_task": str(next_task.id) if next_task else None,
                           "before": before, "after": state.model_dump(mode="json")})
    assert task.state is PlanTaskState.BLOCKED
    assert next_task is None and not progressed
    assert outcome.error_code == "TASK_ANSWER_LIMIT"
    assert not outcome.data and not outcome.evidence_ids and not outcome.missing_evidence
    for field in ("task_completion_reviews", "task_missing_evidence", "missing_evidence",
                  "answer_ids", "evidence_ids", "answer_coverage", "task_answer_attempts"):
        assert state.model_dump(mode="json")[field] == before[field]
    assert not state.recent_observations[-1].answer_summary
    assert repo.answers_for_job(state.job_id) == [prior]
    tools.qa.answer_with_correction.assert_not_called()
    tools.index.retrieve.assert_not_called()
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("dry_prefix,other_task", [(0, False), (1, False), (0, True)])
async def test_controlled_loop_ends_and_continues_other_tasks(exhausted, dry_prefix, other_task):
    repo, state, tools, prior = exhausted
    task = state.plan.tasks[0]
    if other_task:
        other = PlanTask(question="Describe another available fact", state=PlanTaskState.PARTIAL)
        state.plan.tasks.append(other)
        # Both have already had a turn, as in the resumed partial-task path.
        state.task_action_counts = {str(task.id): 1, str(other.id): 1}
        state.task_turn_order = [str(task.id), str(other.id)]
        tools.qa.answer_with_correction.side_effect = None
        tools.qa.answer_with_correction.return_value = EvidenceAnswer(
            status="ANSWERED", question_id=other.id,
            claims=[prior.claims[0]], citations=prior.citations,
        )
    # Real IMPORT_DOCUMENT returns an ordinary FAILED before any external work.
    drafts = [DecisionDraft(action=ResearchAction.IMPORT_DOCUMENT,
                            args={"paper_id": str(uuid4())}) for _ in range(dry_prefix)]
    drafts.append(DecisionDraft(action=ResearchAction.ANSWER_QUESTION))
    if other_task:
        drafts.append(DecisionDraft(action=ResearchAction.ANSWER_QUESTION))
    model = ScriptedDecisionModel(drafts)
    ctx = make_ctx(state)
    run, stop = await ResearchController(repo, tools, model).run(state.job_id, ctx, state)
    report = repo.report(run.report_id)
    witness(f"loop-{dry_prefix}-{other_task}", {
        "run": run.model_dump(mode="json"), "report": report.model_dump(mode="json"),
        "observations": model.observations,
        "events": [e.model_dump(mode="json") for e in repo.events(state.job_id)],
    })
    assert stop == "PLAN_COMPLETE"
    assert task.state is PlanTaskState.BLOCKED
    assert all(t.state is not PlanTaskState.RUNNING for t in run.plan.tasks)
    assert run.state is (JobState.PARTIAL if other_task else JobState.WAITING_INPUT)
    assert len(model.observations) == dry_prefix + 1 + int(other_task)
    assert tools.qa.answer_with_correction.call_count == int(other_task)
    tools.index.retrieve.assert_not_called()
    # The existing ordinary FAILED recording clears its task gap before exhaustion;
    # its unchanged completion review still owns the factual gap in the report.
    assert state.task_missing_evidence[str(task.id)] == ([] if dry_prefix else ["Current source gap"])
    assert state.task_completion_reviews[str(task.id)]["missing_evidence"] == ["Current source gap"]
    assert "Current source gap" in report.missing_evidence
    assert report.claims and report.claims[0].text == prior.claims[0].text
    assert prior.claims[1].id not in {c.id for c in report.claims}
    assert all(validate_citation(c, state.scope, repo)[0] for c in report.citations)
    assert all(getattr(run.usage, field) == 0 for field in (
        "held_actions", "held_model_calls", "held_http_requests", "held_input_tokens", "held_output_tokens"))
    assert repo.load_state(state.job_id).plan == run.plan
    if other_task:
        assert other.state is PlanTaskState.ANSWERED
        assert tools.qa.answer_with_correction.call_args.kwargs["question_id"] == other.id


@pytest.mark.asyncio
async def test_one_attempt_keeps_the_supplement_available(exhausted):
    repo, state, tools, prior = exhausted
    task = state.plan.tasks[0]
    state.task_answer_attempts[str(task.id)] = 1
    controller = ResearchController(repo, tools, None)
    assert "Task answer attempts (used / remaining): 1 / 1" in controller._observation(state, task)
    tools.qa.answer_with_correction.side_effect = None
    tools.qa.answer_with_correction.return_value = EvidenceAnswer(
        status="PARTIAL", question_id=task.id, claims=[prior.claims[0]],
        citations=prior.citations, missing_evidence=["Current source gap"],
    )
    outcome = await tools.execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=task.id), state, make_ctx(state))
    assert outcome.status == "PARTIAL" and outcome.error_code is None
    assert state.task_answer_attempts[str(task.id)] == 2
    assert tools.qa.answer_with_correction.call_count == 1
    assert tools.qa.answer_with_correction.call_args.kwargs["phase"] == "correction"
    assert controller._next_task(state).id == task.id
    assert "Task answer attempts (used / remaining): 2 / 0" in controller._observation(state, task)


@pytest.mark.asyncio
async def test_real_ordinary_skip_is_not_blocked(exhausted):
    repo, state, tools, _ = exhausted
    task = state.plan.tasks[0]
    candidate = repo.index_owner(state.scope[0].index_id)[1]
    state.selected_paper_ids = [uuid4() for _ in range(MAX_TOPIC_PAPERS)]
    state.candidate_paper_ids = [candidate]
    outcome = await tools.execute(ResearchDecision(
        action=ResearchAction.IMPORT_DOCUMENT, task_id=task.id,
        args={"paper_id": str(candidate), "source_url": "https://offline.invalid/never-fetched"}),
        state, make_ctx(state))
    assert outcome.status == "SKIPPED" and outcome.error_code is None
    controller = ResearchController(repo, tools, None)
    assert not controller._apply_outcome(task, outcome, state)
    assert task.state is PlanTaskState.PENDING
    assert controller._next_task(state).id == task.id
