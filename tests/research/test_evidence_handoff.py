"""Failures at the existing agent/tool boundaries, with offline real services."""

import re

import pytest

from paper_search.research.comparison import CellDraft, ComparisonDraft
from paper_search.research.completion import CompletionReview
from paper_search.research.controller import build_initial_state, build_observation
from paper_search.research.evidence import quote_is_substring
from paper_search.research.models import (
    ComparisonField,
    ComparisonRead,
    DocumentScope,
    JobKind,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchBudget,
    ResearchDecision,
    RetrievalResult,
    RetrievalStatus,
    RetrievedPassage,
    ToolOutcome,
)
from paper_search.research.qa import AnswerDraft
from tests.research import fakes
from tests.research.test_repair_regressions import indexed_scope, make_topic, start_job


def state_for(repo, paper, ready, scope, question):
    topic = make_topic(paper, scope, question)
    return build_initial_state(topic, start_job(repo, topic), scope, [ready.id])


async def forbid_retrieval(*args, **kwargs):
    raise AssertionError("The tool discarded evidence and retrieved again")


@pytest.mark.asyncio
async def test_retrieved_evidence_survives_checkpoint_and_reaches_qa(tmp_path, monkeypatch):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "How does retrieval work?")
    task = state.plan.tasks[0]
    await services["tools"].execute(ResearchDecision(
        action=ResearchAction.RETRIEVE_PASSAGES, task_id=task.id,
        args={"query": "evidence grounding"},
    ), state, fakes.job_context(state.job_id))
    repo.save_state(state)
    state = repo.load_state(state.job_id)
    model.outputs = [AnswerDraft(claims=[{
        "text": "The module optimizes evidence grounding.",
        "citations": [{"passage": 0, "quote": fakes.A_PAGE1_METHOD}],
    }])]
    monkeypatch.setattr(services["index"], "retrieve", forbid_retrieval)
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
        args={"question": task.question},
    ), state, fakes.job_context(state.job_id))
    assert outcome.status == "OK"
    assert outcome.data["answer"]["citations"][0]["page"] == 1


@pytest.mark.asyncio
async def test_qa_uses_the_original_task_even_if_model_rewrites_question(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "How does retrieval work?")
    model.outputs = [AnswerDraft(), AnswerDraft()]
    await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=state.plan.tasks[0].id,
        args={"question": "What hardware did the authors use?"},
    ), state, fakes.job_context(state.job_id))
    prompt = model.calls[0][-1]["content"]
    assert "Question: How does retrieval work?" in prompt
    assert "Question: What hardware" not in prompt


@pytest.mark.asyncio
async def test_comparison_keeps_all_valid_facts_and_rejects_invalid_ones(tmp_path):
    services, repo, _, paper, _, scope = await indexed_scope(tmp_path)
    passages = (await services["index"].retrieve("evidence grounding NQ", scope,
                                               fakes.job_context())).passages
    method = next(i for i, p in enumerate(passages) if quote_is_substring(fakes.A_PAGE1_METHOD, p.chunk.text))
    result = next(i for i, p in enumerate(passages) if "41.2 EM" in p.chunk.text)
    first = CellDraft(field=ComparisonField.DATASET, paper_id=paper.id,
                      value="The method uses evidence grounding.", passage=method,
                      quote=fakes.A_PAGE1_METHOD)
    second = CellDraft(field=ComparisonField.DATASET, paper_id=paper.id,
                       value="Evaluation uses NQ.", passage=result, quote=fakes.A_PAGE2_RESULT)
    invalid = second.model_copy(update={"value": "Wrong fact", "quote": "never appears in paper"})
    cell = services["comparison"]._build_cell(
        ComparisonField.DATASET, paper.id, [first, first, invalid, second], passages,
    )
    assert [claim.text for claim in cell.claims] == [first.value, second.value]
    assert len(cell.citations) == 2
    assert all(claim.citation_ids for claim in cell.claims)


@pytest.mark.asyncio
async def test_comparison_consumes_both_papers_cached_evidence(tmp_path, monkeypatch):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready_b = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    both = scope + [DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]
    state = state_for(repo, paper, ready, both, "Which datasets were used?")
    state.selected_paper_ids.append(other.id)
    state.plan.tasks[0].required_fields = [ComparisonField.DATASET]
    task = state.plan.tasks[0]
    for paper_id in [paper.id, other.id]:
        await services["tools"].execute(ResearchDecision(
            action=ResearchAction.RETRIEVE_PASSAGES, task_id=task.id,
            args={"query": "datasets experiments NQ HotpotQA", "paper_id": str(paper_id)},
        ), state, fakes.job_context(state.job_id))

    async def draft(messages, ctx):
        blocks = re.findall(r"\[(\d+)\] paper=([^ ]+) page=\d+\n(.*?)(?=\n\n\[|\n\nPaper ids:)",
                            messages[0]["content"], re.S)
        cells = []
        for paper_id, quote, value in [(paper.id, fakes.A_PAGE2_RESULT, "NQ"),
                                       (other.id, fakes.B_PAGE2_RESULT, "HotpotQA")]:
            position = next(int(i) for i, pid, text in blocks
                            if pid == str(paper_id) and quote_is_substring(quote, text))
            cells.append(CellDraft(field=ComparisonField.DATASET, paper_id=paper_id,
                                   value=value, passage=position, quote=quote))
        return ComparisonDraft(cells=cells)

    monkeypatch.setattr(services["index"], "retrieve", forbid_retrieval)
    monkeypatch.setattr(services["comparison"], "_generate", draft)
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.COMPARE_PAPERS, task_id=task.id,
    ), state, fakes.job_context(state.job_id))
    assert outcome.data["comparison"]["supported_count"] == 2


@pytest.mark.asyncio
async def test_neighboring_chunk_supplies_definition_with_valid_citation(tmp_path):
    services, repo, model, paper, _, _ = await indexed_scope(tmp_path)
    quote = "gamma controls precision while alpha and beta control shape and scale."
    text = "Background evidence. " * 62 + "delta predicts the score. " + quote + " Further details." * 30
    pdf = fakes.write_pdf([fakes._wrap(text)])
    imported = services["documents"].import_pdf(paper.id, pdf, "definitions.pdf")
    ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    scope = [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    chunks = repo.chunks_for_index(ready.active_index_id)
    assert quote not in chunks[0].text and quote in chunks[1].text
    retrieval = RetrievalResult(query="parameters", scope=scope, status=RetrievalStatus.EVIDENCE_FOUND,
                                passages=[RetrievedPassage(chunk=chunks[0], paper_id=paper.id,
                                                           document_id=ready.id, fusion_score=1)])
    model.outputs = [AnswerDraft(claims=[{
        "text": "The parameters have distinct precision and variance roles.",
        "citations": [{"passage": 1, "quote": quote}],
    }])]
    answer = await services["qa"].answer("What are the parameter roles?", scope,
                                        fakes.job_context(), retrieval=retrieval)
    assert answer.status == "ANSWERED"
    assert answer.citations[0].chunk_id == chunks[1].id
    assert answer.citations[0].quoted_span == quote


@pytest.mark.asyncio
async def test_switching_tasks_hides_the_previous_tasks_gaps_and_observations(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain gamma")
    task = state.plan.tasks[0]
    state.plan.tasks.append(PlanTask(question="Which training model was used?"))
    services["controller"]._record(state.job_id, ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
    ), ToolOutcome(status="PARTIAL", data={"answer": {"claims": [{"text": "OLD_GAMMA_FACT"}]}},
                   missing_evidence=["OLD_GAMMA_GAP"]), state)
    prompt = services["controller"]._observation(state, state.plan.tasks[1])
    assert "OLD_GAMMA_GAP" not in prompt
    assert "OLD_GAMMA_FACT" not in prompt


@pytest.mark.asyncio
async def test_resolved_gap_is_not_kept_as_a_permanent_report_failure(tmp_path):
    services, repo, _, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "Explain the parameters")
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=state.plan.tasks[0].id)
    services["controller"]._record(state.job_id, decision, ToolOutcome(
        status="PARTIAL", data={"answer": {}}, missing_evidence=["Missing parameter roles"],
    ), state)
    services["controller"]._record(state.job_id, decision, ToolOutcome(
        status="OK", data={"answer": {"status": "ANSWERED"}},
    ), state)
    assert "Missing parameter roles" not in state.missing_evidence


@pytest.mark.asyncio
async def test_fresh_but_unhelpful_retrieval_does_not_starve_later_tasks(tmp_path, monkeypatch):
    services, repo, model, paper, _, scope = await indexed_scope(tmp_path)
    topic = make_topic(paper, scope, "A difficult first question")
    topic.plan.tasks.extend([PlanTask(question="How does retrieval work?"),
                             PlanTask(question="What benchmark was evaluated?")])
    repo.save_topic(topic)
    services["reports"].model = None
    original_generate = model.generate

    async def generate(messages, schema, ctx, **kwargs):
        assert schema is AnswerDraft
        prompt = messages[-1]["content"]
        quote = (fakes.A_PAGE1_METHOD if "Question: How does retrieval work?" in prompt
                 else fakes.A_PAGE2_RESULT)
        blocks = re.findall(r"\[(\d+)\] paper=[^ ]+ page=\d+\n(.*?)(?=\n\n\[|\n\nAnswer with)", prompt, re.S)
        position = next(int(i) for i, text in blocks if quote_is_substring(quote, text))
        model.outputs.append(AnswerDraft(claims=[{"text": quote,
                                                  "citations": [{"passage": position, "quote": quote}]}]))
        return await original_generate(messages, schema, ctx, **kwargs)

    model.generate = generate
    counter = 0

    async def decide(state, task, ctx):
        if task.id == topic.plan.tasks[0].id:
            return ResearchDecision(action=ResearchAction.RETRIEVE_PASSAGES, task_id=task.id,
                                    args={"query": "new topic"})
        return ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
                                args={"question": task.question})

    async def retrieve(decision, state, ctx):
        nonlocal counter
        counter += 1
        return ToolOutcome(status="OK", data={"passages": [{"chunk_id": f"fresh-{counter}"}]})

    monkeypatch.setattr(services["controller"], "_decide", decide)
    monkeypatch.setattr(services["tools"], "_retrieve_passages", retrieve)
    job = services["jobs"].submit(JobKind.RESEARCH, {"topic_id": str(topic.id)},
                                  budget=ResearchBudget(max_actions=12))
    await services["jobs"].drain()
    _, result = services["jobs"].result(job.id)
    assert [task.state for task in result.plan.tasks[1:]] == [PlanTaskState.ANSWERED] * 2
    assert result.usage.actions <= 12
    assert len(model.calls) == 2


@pytest.mark.asyncio
async def test_bounded_supplement_preserves_prior_claims_and_resolves_report_gaps(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "Explain the method and the benchmark result."
    state = state_for(repo, paper, ready, scope, question)
    task = state.plan.tasks[0]
    task.required_fields = [ComparisonField.METHOD, ComparisonField.RESULT]
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
                                args={"question": question})
    passages = (await services["index"].retrieve(question, scope, fakes.job_context())).passages
    method = next(i for i, p in enumerate(passages) if quote_is_substring(fakes.A_PAGE1_METHOD, p.chunk.text))
    result = next(i for i, p in enumerate(passages) if "41.2 EM" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{"text": "Grounded retrieval.",
                                         "citations": [{"passage": method, "quote": fakes.A_PAGE1_METHOD}]}]),
                     CompletionReview(missing_evidence=["Missing benchmark result"]),
                     AnswerDraft(claims=[{"text": "NQ reaches 41.2 EM.",
                                         "citations": [{"passage": result, "quote": fakes.A_PAGE2_RESULT}]}])]

    # The final review must see both generations; returning true without that
    # condition would let a test hide the same real-world incompleteness.
    original_generate = model.generate

    async def generate(messages, schema, ctx, **kwargs):
        if schema is CompletionReview and not model.outputs:
            content = messages[0]["content"]
            assert "Grounded retrieval." in content and "NQ reaches 41.2 EM." in content
            import json
            evidence = json.loads(content.split("Evidence:\n", 1)[1])
            context = json.loads(content.split("Locked source context:\n", 1)[1].split("\nEvidence:", 1)[0])
            model.outputs.append(CompletionReview(
                complete=True, claim_ids=[x["id"] for x in evidence],
                claim_reviews=[{"claim_id": x["id"], "supported": True,
                                "context_chunk_ids": [c["chunk_id"] for c in context
                                                      if c["chunk_id"] in
                                                      {s["chunk_id"] for s in x["sources"]}]}
                               for x in evidence],
            ))
        return await original_generate(messages, schema, ctx, **kwargs)

    model.generate = generate
    ctx = fakes.job_context(state.job_id)
    first = await services["tools"].execute(decision, state, ctx)
    services["controller"]._record(state.job_id, decision, first, state)
    services["controller"]._apply_outcome(task, first, state)
    repo.save_state(state)
    state = repo.load_state(state.job_id)
    second = await services["tools"].execute(decision, state, ctx)
    services["controller"]._record(state.job_id, decision, second, state)
    services["controller"]._apply_outcome(state.plan.tasks[0], second, state)
    assert second.status == "OK"
    assert len(second.data["answer"]["claims"]) == 2
    assert ctx.ledger.snapshot().corrections == 1
    assert "Missing benchmark result" in model.calls[-2][-1]["content"]
    report = await services["reports"].write_report(state, ctx, review=False)
    assert len(report.claims) == 2
    assert "Missing benchmark result" not in report.missing_evidence


@pytest.mark.asyncio
async def test_answered_task_does_not_inherit_an_earlier_comparison_gap(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    state = state_for(repo, paper, ready, scope, "How does retrieval work?")
    task = state.plan.tasks[0]
    comparison = ComparisonRead(topic_id=state.topic_id, scope=scope, task_id=task.id,
                                missing_evidence=["Missing method explanation"])
    repo.save_comparison(comparison)
    state.comparison_ids.append(comparison.id)
    recalled = await services["index"].retrieve(task.question, scope, fakes.job_context())
    position = next(i for i, p in enumerate(recalled.passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "Grounded retrieval.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }])]
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=task.id, args={"question": task.question},
    ), state, fakes.job_context(state.job_id))
    services["controller"]._apply_outcome(task, outcome, state)
    assert task.state == PlanTaskState.ANSWERED
    report = await services["reports"].write_report(state, fakes.job_context(state.job_id), review=False)
    assert "Missing method explanation" not in report.missing_evidence


@pytest.mark.asyncio
async def test_only_one_supplement_is_allowed_and_exhaustion_preserves_answer(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    question = "Explain the method and its limitations"
    state = state_for(repo, paper, ready, scope, question)
    task = state.plan.tasks[0]
    recalled = await services["index"].retrieve(question, scope, fakes.job_context())
    position = next(i for i, p in enumerate(recalled.passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [item for _ in range(2) for item in (
        AnswerDraft(claims=[{"text": "Grounded retrieval.",
                            "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}]}]),
        CompletionReview(missing_evidence=["Missing author limitations"]),
    )]
    ctx = fakes.job_context(state.job_id)
    decision = ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
                                args={"question": question})
    for _ in range(2):
        outcome = await services["tools"].execute(decision, state, ctx)
        assert outcome.status == "PARTIAL"
    retained = repo.answers_for_job(state.job_id)
    assert len(retained) == 2
    assert all(a.claims and a.citations for a in retained)
    calls_before = list(model.calls)
    third = await services["tools"].execute(decision, state, ctx)
    assert third.status == "SKIPPED" and third.error_code == "TASK_ANSWER_LIMIT"
    assert not third.data and not third.evidence_ids and not third.missing_evidence
    assert repo.answers_for_job(state.job_id) == retained
    assert model.calls == calls_before
    assert len(model.calls) == 4
    assert ctx.ledger.snapshot().corrections == 1


@pytest.mark.asyncio
async def test_cached_chunk_outside_the_pinned_scope_is_never_used(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready_b = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    state = state_for(repo, paper, ready, scope, "How does retrieval work?")
    task = state.plan.tasks[0]
    state.task_passage_ids[str(task.id)] = [c.id for c in repo.chunks_for_index(ready_b.active_index_id)]
    recalled = await services["index"].retrieve(task.question, scope, fakes.job_context())
    position = next(i for i, p in enumerate(recalled.passages) if "evidence grounding" in p.chunk.text)
    model.outputs = [AnswerDraft(claims=[{
        "text": "Grounded retrieval.",
        "citations": [{"passage": position, "quote": fakes.A_PAGE1_METHOD}],
    }])]
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.ANSWER_QUESTION, task_id=task.id, args={"question": task.question},
    ), state, fakes.job_context(state.job_id))
    assert outcome.status == "OK"
    assert str(other.id) not in model.calls[0][-1]["content"]
    assert all(c["document_id"] == str(ready.id) for c in outcome.data["answer"]["citations"])


@pytest.mark.asyncio
async def test_comparison_review_gaps_are_owned_by_the_task_for_followup(tmp_path):
    services, repo, model, paper, ready, scope = await indexed_scope(tmp_path)
    other = repo.register_paper(fakes.fixture_papers()["b"], ["doi:10.1000/b"])
    imported = services["documents"].import_pdf(other.id, fakes.fixture_pdf("b.pdf"), "b.pdf")
    ready_b = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    both = scope + [DocumentScope(document_id=ready_b.id, index_id=ready_b.active_index_id)]
    question = "Compare datasets and explain each scale."
    state = state_for(repo, paper, ready, both, question)
    task = state.plan.tasks[0]
    task.required_fields = [ComparisonField.DATASET]
    recalled = await services["index"].retrieve(question + " the datasets or corpora used", both,
                                               fakes.job_context(), top_k=16)
    cells = []
    for owner, value in [(paper.id, "NQ"), (other.id, "HotpotQA")]:
        position = next(i for i, p in enumerate(recalled.passages)
                        if p.paper_id == owner and value in p.chunk.text)
        cells.append(CellDraft(paper_id=owner, field=ComparisonField.DATASET, value=value,
                               passage=position, quote=recalled.passages[position].chunk.text[:200]))
    model.outputs = [ComparisonDraft(cells=cells),
                     CompletionReview(missing_evidence=["Missing each dataset's scale"])]
    decision = ResearchDecision(action=ResearchAction.COMPARE_PAPERS, task_id=task.id)
    outcome = await services["tools"].execute(decision, state, fakes.job_context(state.job_id))
    services["controller"]._record(state.job_id, decision, outcome, state)
    assert "Missing each dataset's scale" in state.task_missing_evidence.get(str(task.id), [])


def test_decision_observation_keeps_the_definition_beyond_the_old_excerpt_limit():
    text = "Background context. " * 35 + "gamma controls precision; alpha and beta control shape and scale."
    outcome = ToolOutcome(status="OK", data={"passages": [{
        "paper_id": "paper-a", "paper_title": "Parameter definitions", "page": 5, "text": text,
    }]})
    observation = build_observation(seq=0, action="RETRIEVE_PASSAGES", outcome=outcome)
    assert "alpha and beta control shape and scale" in observation.passages[0]


@pytest.mark.asyncio
async def test_retrieval_adapter_does_not_cut_off_a_late_definition(tmp_path):
    services, repo, _, paper, _, _ = await indexed_scope(tmp_path)
    quote = "gamma controls precision while alpha and beta control shape and scale."
    text = "Background context. " * 40 + quote + " More discussion." * 10
    imported = services["documents"].import_pdf(paper.id, fakes.write_pdf([fakes._wrap(text)]), "late.pdf")
    ready = await services["documents"].ingest(imported.id, fakes.job_context(), services["index"])
    scope = [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    state = state_for(repo, paper, ready, scope, "Explain the parameters")
    outcome = await services["tools"].execute(ResearchDecision(
        action=ResearchAction.RETRIEVE_PASSAGES, task_id=state.plan.tasks[0].id,
        args={"query": "precision shape scale"},
    ), state, fakes.job_context(state.job_id))
    observation = build_observation(seq=0, action="RETRIEVE_PASSAGES", outcome=outcome)
    assert any(quote_is_substring(quote, passage) for passage in observation.passages)
