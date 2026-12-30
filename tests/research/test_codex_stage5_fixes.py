"""Regressions for the remaining stage-four product failures; isolated PDFs and models."""

import json
import socket
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.research.budget import BudgetExhausted, JobCancelled
from paper_search.research.comparison import ComparisonDraft
from paper_search.research.completion import CompletionReview
from paper_search.research.controller import DecisionDraft, build_initial_state
from paper_search.research.models import (
    ComparisonField,
    DocumentScope,
    EventKind,
    JobKind,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchDecision,
    ResearchPlan,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope, make_topic, start_job


@pytest.mark.asyncio
async def test_long_explanation_does_not_spend_a_format_correction(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval work?")
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    reason = "The indexed passages should be read before answering. " * 20

    def respond(request):
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
                "action": "RETRIEVE_PASSAGES", "args": {"query": "evidence grounding"},
                "reason": reason,
            })}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    services["controller"].model = OpenAICompatibleResearchModel(
        "https://fixture.test", "mock", None, transport=httpx.MockTransport(respond),
    )
    ctx = fakes.job_context(job_id)
    decision = await services["controller"]._decide(state, state.plan.tasks[0], ctx)
    assert decision is not None
    assert decision.action == ResearchAction.RETRIEVE_PASSAGES
    assert decision.reason == reason
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
    assert ctx.ledger.usage.corrections == 0


@pytest.mark.asyncio
async def test_budget_stop_finalizes_the_active_plan_task(tmp_path, monkeypatch):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "How does retrieval work?")
    repo.save_topic(topic)
    model.outputs = [DecisionDraft(action=ResearchAction.RETRIEVE_PASSAGES, args={"query": "method"})]

    async def exhausted(*args):
        raise BudgetExhausted("MODEL")

    monkeypatch.setattr(services["tools"], "_retrieve_passages", exhausted)
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    assert result.plan.tasks[0].state == PlanTaskState.PARTIAL
    assert repo.load_state(job.id).plan.tasks[0].state == PlanTaskState.PARTIAL
    assert result.state != "COMPLETED"
    assert any("预算" in gap for gap in result.missing_evidence)


@pytest.mark.asyncio
async def test_empty_report_describes_only_searchable_scope(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    missing = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    topic = make_topic(paper, scope, "Compare the two papers")
    topic.paper_ids.append(missing.id)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    services["tools"]._refresh_paper_state(state)
    report = await services["reports"].write_report(state, fakes.job_context(job_id))
    assert "基于 2 篇论文的全文证据" not in report.markdown
    assert "可检索全文：1" in report.markdown
    assert "缺少可检索全文：1" in report.markdown
    assert "没有取得可引用的证据" in report.markdown


@pytest.mark.asyncio
async def test_partial_comparison_does_not_skip_the_remaining_answer(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "Compare and explain")
    topic.plan = ResearchPlan(tasks=[
        PlanTask(question="Compare datasets and their scales", state=PlanTaskState.PARTIAL),
        PlanTask(question="Explain the method", state=PlanTaskState.ANSWERED),
    ])
    state = build_initial_state(topic, start_job(repo, topic), scope, [ready.id])
    state.plan.tasks[0].state = PlanTaskState.PARTIAL
    state.plan.tasks[1].state = PlanTaskState.ANSWERED
    assert services["controller"]._next_task(state) is state.plan.tasks[0]


@pytest.mark.asyncio
async def test_compound_comparison_receives_question_and_cannot_claim_missing_scales(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    paper_b = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    document = services["documents"].import_pdf(paper_b.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready_b = await services["documents"].ingest(document.id, fakes.job_context(), services["index"])
    both = scope + [DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]
    question = "比较两篇使用的数据集，并说明每项抑郁量表及数据集名称之间的关系。"
    topic = make_topic(paper, both, question)
    topic.paper_ids.append(paper_b.id)
    topic.plan.tasks[0].required_fields = [ComparisonField.DATASET]
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, both, [ready.id, ready_b.id])
    recalled = (await services["index"].retrieve(question + " the datasets or corpora used", both,
                                               fakes.job_context(), top_k=16)).passages
    cells = []
    for owner, value in [(paper.id, "NQ"), (paper_b.id, "HotpotQA")]:
        position = next(i for i, p in enumerate(recalled) if p.paper_id == owner and value in p.chunk.text)
        cells.append({"paper_id": owner, "field": "DATASET", "value": value,
                      "passage": position, "quote": recalled[position].chunk.text[:200]})
    model.outputs = [ComparisonDraft(cells=cells), CompletionReview(
        complete=False, missing_evidence=["量表配对及名称关系未回答"],
    )]
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.COMPARE_PAPERS, task_id=state.plan.tasks[0].id,
    ), state, fakes.job_context(job_id))
    services["controller"]._apply_outcome(state.plan.tasks[0], outcome, state)
    assert state.plan.tasks[0].state == PlanTaskState.PARTIAL
    assert question in model.calls[0][-1]["content"]
    assert any("量表" in gap for gap in state.missing_evidence)


@pytest.mark.asyncio
async def test_stopped_plan_with_no_evidence_is_not_completed(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "What medication was prescribed?")
    repo.save_topic(topic)
    model.outputs = [DecisionDraft(action=ResearchAction.STOP)]
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    assert result.state != "COMPLETED"
    assert result.plan.tasks[0].state != PlanTaskState.RUNNING
    assert any("没有取得可引用的证据" in gap for gap in result.missing_evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["budget", "cancel"])
async def test_review_failure_preserves_the_validated_answer(tmp_path, failure):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "Explain the method and its limitations"
    topic = make_topic(paper, scope, question)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "The retrieval module explicitly optimizes evidence grounding.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }])]
    generate = model.generate

    async def exhausted_review(messages, schema, ctx, **kwargs):
        if schema is CompletionReview:
            raise BudgetExhausted("MODEL") if failure == "budget" else JobCancelled()
        return await generate(messages, schema, ctx, **kwargs)

    model.generate = exhausted_review
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, args={"question": question})
    if failure == "cancel":
        with pytest.raises(JobCancelled):
            await services["tools"].execute(decision, state, fakes.job_context(job_id))
    else:
        outcome = await services["tools"].execute(decision, state, fakes.job_context(job_id))
        assert outcome.status == "PARTIAL"
        assert not outcome.missing_evidence
        review = outcome.data["answer"]["completion"]
        assert any("BUDGET" in error for error in review["verification_errors"])
    assert len(repo.answers_for_job(job_id)) == 1
    assert repo.answers_for_job(job_id)[0].citations


@pytest.mark.asyncio
async def test_repeating_a_partial_answer_is_not_new_progress(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "Explain the method and its limitations"
    topic = make_topic(paper, scope, question)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [item for _ in range(2) for item in (
        AnswerDraft(claims=[{"text": "Retrieval optimizes evidence grounding.",
                            "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}]}]),
        CompletionReview(missing_evidence=["作者局限没有证据"]),
    )]
    progress = []
    for _ in range(2):
        outcome = await services["tools"].execute(ResearchDecision(
            action=ResearchAction.ANSWER_QUESTION, task_id=state.plan.tasks[0].id,
            args={"question": question},
        ), state, fakes.job_context(job_id))
        progress.append(services["controller"]._apply_outcome(state.plan.tasks[0], outcome, state))
    assert progress == [True, False]


@pytest.mark.asyncio
async def test_completion_model_call_is_audited_separately_from_qa(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    question = "Explain the method and its limitations"
    topic = make_topic(paper, scope, question)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)

    def respond(request):
        body = json.loads(request.content)
        if '"title": "CompletionReview"' in body["messages"][0]["content"]:
            output = {"complete": False, "missing_evidence": ["No limitation evidence"], "claim_ids": []}
        else:
            output = {"claims": [{"text": "Retrieval optimizes evidence grounding.",
                                  "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}]}]}
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
        })

    services["qa"].model = OpenAICompatibleResearchModel(
        "https://fixture.test", "mock", None, transport=httpx.MockTransport(respond),
    )
    ctx = fakes.job_context(job_id)
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, args={"question": question},
    ), state, ctx)
    assert outcome.status == "PARTIAL"
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 2
    audits = [e for e in repo.events(job_id) if e.kind == EventKind.MODEL_ATTEMPT
              and e.payload.get("purpose") == "COMPLETION"]
    assert len(audits) == 1
    assert audits[0].payload["question"] == question
    assert len(repo.qa_audits(job_id=job_id, question_id=outcome.data["answer"]["question_id"])) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("early_stop", [True, False])
async def test_two_question_run_cannot_complete_with_an_unanswered_question(tmp_path, early_stop):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    questions = ["How does retrieval optimize evidence grounding?", "What does retrieval optimize?"]
    topic = make_topic(paper, scope, questions[0])
    topic.plan.tasks.append(PlanTask(question=questions[1]))
    repo.save_topic(topic)
    services["reports"].model = None  # Optional prose review is independent of plan completion.
    model.outputs = []
    for question in questions[:1] if early_stop else questions:
        recalled = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
        position = next(i for i, p in enumerate(recalled) if "evidence grounding" in p.chunk.text)
        model.outputs.extend([
            DecisionDraft(action=ResearchAction.ANSWER_QUESTION, args={"question": question}),
            AnswerDraft(claims=[{
                "text": "Retrieval optimizes evidence grounding.",
                "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
            }]),
        ])
    if early_stop:
        model.outputs.append(DecisionDraft(action=ResearchAction.STOP))
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)})
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    assert result.plan.tasks[0].state == PlanTaskState.ANSWERED
    report = repo.report(result.report_id)
    assert report.claims and report.citations
    if early_stop:
        assert result.state == "PARTIAL"
        assert any(questions[1] in gap for gap in report.missing_evidence)
    else:
        assert result.state == "COMPLETED"
        assert all(task.state == PlanTaskState.ANSWERED for task in result.plan.tasks)


@pytest.mark.asyncio
async def test_source_probe_uses_production_router_providers_without_network(tmp_path, monkeypatch):
    from paper_search import bootstrap
    from scripts import stage4_run_acceptance as probe

    payload = json.loads((Path(__file__).parents[1] / "fixtures/openalex.json").read_text())
    requested = []

    def respond(request):
        requested.append(request.url.host)
        if request.url.host == "api.openalex.org":
            return httpx.Response(200, json=payload)
        return httpx.Response(400, json={"error": "controlled unavailable source"})

    factory = bootstrap.build_default_service

    def isolated_service(settings):
        service = factory(settings)
        for provider in service.controller.providers.values():
            provider.transport = httpx.MockTransport(respond)
        return service

    def forbid_connection(*args, **kwargs):
        raise AssertionError("Source regression must not access the network")

    register = probe.register
    monkeypatch.setattr(socket.socket, "connect", forbid_connection)
    monkeypatch.setattr(bootstrap, "build_default_service", isolated_service)
    monkeypatch.setattr(probe, "OUT", tmp_path / "output")
    monkeypatch.setattr(probe, "assert_frozen", lambda: {"version": {"sha256": "fixture-only"}})
    monkeypatch.setattr(probe, "settings_for", lambda group: Settings(
        data_dir=tmp_path / "data", source_snapshot_mode="off", serper_api_key=None,
        selector_api_key=None, selector_base_url=None, selector_model=None,
        supervisor_model=None, crawler_model=None, selector_review_model=None,
        openalex_api_key="fixture-only", semantic_scholar_api_key="fixture-only",
    ))
    monkeypatch.setattr(probe, "register", lambda group, record: register(
        group, record, path=tmp_path / "attempts-fixture.jsonl",
    ))
    await probe.sources()
    result = json.loads(next((tmp_path / "output/sources").glob("*/run.json")).read_text())
    assert {"openalex", "semantic_scholar"}.issubset(result["providers"])
    assert "api.openalex.org" in requested
    assert result["outcome"] == "ok" and result["candidates"]
    assert "PROVIDER_NOT_CONFIGURED" not in json.dumps(result)


@pytest.mark.asyncio
async def test_answer_review_cannot_replace_the_original_task_with_a_simpler_question(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    original = "Explain the method and its limitations"
    shortened = "How does retrieval work?"
    topic = make_topic(paper, scope, original)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    passages = (await services["index"].retrieve(original, scope, fakes.job_context())).passages
    position = next(i for i, p in enumerate(passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "Retrieval optimizes evidence grounding.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }]), CompletionReview(missing_evidence=["Missing the author's limitations"])]
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=state.plan.tasks[0].id,
        args={"question": shortened},
    ), state, fakes.job_context(job_id))
    assert outcome.status == "PARTIAL"
    assert len(model.calls) == 2
    assert f"Question: {original}" in model.calls[0][-1]["content"]
    assert f"Question: {original}" in model.calls[-1][0]["content"]
