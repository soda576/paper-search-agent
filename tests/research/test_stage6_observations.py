"""Regressions identified by the single stage-six real trajectory."""
from uuid import uuid4

import pytest

from paper_search.research.controller import (
    MAX_OBSERVATION_PASSAGE_CHARS,
    DecisionDraft,
    build_initial_state,
    build_observation,
)
from paper_search.research.models import (
    DocumentScope,
    JobKind,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchDecision,
    ToolOutcome,
)
from paper_search.research.qa import AnswerDraft
from paper_search.research.tools import ToolArgumentError
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope, make_topic, start_job


@pytest.mark.asyncio
async def test_retrieval_observation_keeps_the_paper_identity_and_page(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "method")
    state = build_initial_state(topic, start_job(repo, topic), scope, [ready.id])
    result = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.RETRIEVE_PASSAGES, args={"query": "evidence grounding"},
    ), state, fakes.job_context(state.job_id))
    observation = build_observation(seq=0, action="RETRIEVE_PASSAGES", outcome=result)
    assert str(paper.id) in observation.passages[0]
    assert paper.candidate.title in observation.passages[0]
    assert "page=" in observation.passages[0]
    assert all(len(p) <= MAX_OBSERVATION_PASSAGE_CHARS for p in observation.passages)


@pytest.mark.asyncio
async def test_retrieval_can_target_one_paper_within_the_pinned_scope(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready_b = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    both = scope + [DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]
    topic = make_topic(paper, both, "datasets")
    topic.paper_ids.append(other.id)
    state = build_initial_state(topic, start_job(repo, topic), both, [ready.id, ready_b.id])
    result = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.RETRIEVE_PASSAGES,
        args={"query": "datasets NQ HotpotQA", "paper_id": str(other.id)},
    ), state, fakes.job_context(state.job_id))
    assert result.data["passages"]
    assert all(p["paper_id"] == str(other.id) for p in result.data["passages"])
    with pytest.raises(ToolArgumentError):
        await services["tools"].execute(ResearchDecision(
            action=ResearchAction.RETRIEVE_PASSAGES,
            args={"query": "datasets", "paper_id": str(uuid4())},
        ), state, fakes.job_context(state.job_id))


@pytest.mark.asyncio
async def test_retrieving_the_same_chunks_is_not_new_progress(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "method")
    state = build_initial_state(topic, start_job(repo, topic), scope, [ready.id])
    decision = ResearchDecision(action=ResearchAction.RETRIEVE_PASSAGES, args={"query": "evidence grounding"})
    results = []
    for _ in range(2):
        outcome = await services["tools"].execute(decision, state, fakes.job_context(state.job_id))
        results.append(services["controller"]._apply_outcome(state.plan.tasks[0], outcome, state))
    assert results == [True, False]
    assert state.plan.tasks[0].state != PlanTaskState.ANSWERED


@pytest.mark.asyncio
async def test_stalled_question_does_not_use_up_the_other_questions_budget(tmp_path, monkeypatch):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "Find additional method evidence")
    next_question = "How does retrieval work?"
    topic.plan.tasks.append(PlanTask(question=next_question))
    repo.save_topic(topic)
    services["reports"].model = None
    retrieved = (await services["index"].retrieve(next_question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(retrieved) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "Retrieval optimizes evidence grounding.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }])]

    async def decide(state, task, ctx):
        if task.question == next_question:
            return ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
                                    args={"question": task.question})
        return ResearchDecision(action=ResearchAction.RETRIEVE_PASSAGES, task_id=task.id,
                                args={"query": "evidence grounding"})

    monkeypatch.setattr(services["controller"], "_decide", decide)
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    assert result.plan.tasks[1].state == PlanTaskState.ANSWERED
    assert len(repo.answers_for_job(job.id)) == 1
    assert result.state != "COMPLETED"


@pytest.mark.asyncio
async def test_early_report_is_finalized_with_unanswered_questions_without_another_model_call(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does retrieval work?"
    topic = make_topic(paper, scope, question)
    topic.plan.tasks.append(PlanTask(question="What are the author's limitations?"))
    repo.save_topic(topic)
    services["reports"].model = None
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [
        DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
        AnswerDraft(claims=[{"text": "Retrieval optimizes evidence grounding.",
                            "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}]}]),
        DecisionDraft(action=ResearchAction.WRITE_REPORT), DecisionDraft(action=ResearchAction.STOP),
    ]
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    report = repo.report(result.report_id)
    assert any(topic.plan.tasks[1].question in gap for gap in report.missing_evidence)
    assert not any("未能生成研究报告" in gap for gap in result.missing_evidence)
    assert len(model.calls) == 4
    assert result.usage.actions == 2  # One QA action and the already-budgeted report action.


def test_comparison_completion_gaps_reach_the_next_decision():
    result = ToolOutcome(status="PARTIAL", data={"comparison": {
        "completion": {"complete": False, "missing_evidence": ["Missing each dataset's scale"]},
    }})
    observation = build_observation(seq=0, action="COMPARE_PAPERS", outcome=result)
    assert observation.comparison["completion"]["complete"] is False
    assert "scale" in observation.comparison["completion"]["missing_evidence"][0]


@pytest.mark.asyncio
async def test_report_review_receives_the_actual_questions_instead_of_inventing_research_demands(tmp_path):
    from paper_search.research.reports import ReportDraft

    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "How does retrieval work?"
    topic = make_topic(paper, scope, question)
    state = build_initial_state(topic, start_job(repo, topic), scope, [ready.id])
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "Retrieval optimizes evidence grounding.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }]), ReportDraft()]
    ctx = fakes.job_context(state.job_id)
    await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, args={"question": question},
    ), state, ctx)
    ctx.ledger.hold_report_allowance(2000, 3000, 2)
    await services["reports"].write_report(state, ctx)
    assert question in model.calls[-1][0]["content"]
