"""C22 offline QA producer/consumer contract, using immutable C19 text replay."""
import json

# Imported pytest fixtures intentionally share their names with test arguments.
# ruff: noqa: F811
import os
from pathlib import Path
from uuid import uuid4

import httpx
import pytest

from paper_search.research.models import (
    JobKind,
    JobState,
    PlanTask,
    ResearchAction,
    ResearchDecision,
    ResearchJobRead,
    ResearchPlan,
    ResearchState,
    RetrievalResult,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.qa import AnswerDraft, QAService
from paper_search.research.reports import ReportService
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.test_c20_quote_contract import (  # noqa: F401
    LockedIndex,
    assert_cover,
    neutral,
    offline,
    replay,
)


async def answer(
    replay, refs, text="Cedar uses the described components and evaluation setting.",
    *, agent=False, expected_calls=1,
):
    repo, scope, original, _ = replay
    # Put C19's method sources inside the actual eight-passage QA prompt.
    passages = [original[11], original[0], *original[1:7]]
    calls = []
    raw = {"claims": [{"text": text, "citations": refs}]}

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        content = "\n".join(m["content"] for m in body["messages"])
        if len(calls) == 1:
            from tests.research.fakes import quote_catalog
            sources = [entry for _, entry in quote_catalog(content).values()]
            assert {source["passage"] for source in sources} == set(range(len(passages)))
            for source in sources:
                chunk = passages[source["passage"]].chunk
                assert source["text"] == chunk.text[
                    source["span_start"] - chunk.span_start : source["span_end"] - chunk.span_start
                ]
        else:
            assert 'Quote selection options:' in content
        output = raw
        if len(calls) > 1:
            options = json.loads(body['messages'][-1]['content'].split('Quote selection options:\n')[1]
                                 .split('\nOriginal AnswerDraft:')[0])
            output = {'choices': ['@quote:invalid-scripted-selection' for _ in options['references']]}
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps(output)}}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}})

    model = OpenAICompatibleResearchModel("https://offline.invalid", "fixture", None,
                                          transport=httpx.MockTransport(respond))
    ctx = fakes.job_context()
    repo.save_job(ResearchJobRead(id=ctx.job_id, kind=JobKind.RESEARCH, state=JobState.RUNNING),
                  input_payload={})
    qa = QAService(repo, LockedIndex(), model)
    if agent:
        from paper_search.research.tools import ResearchTools

        task = PlanTask(question="Explain the mechanism")
        state = ResearchState(topic_id=uuid4(), job_id=ctx.job_id, scope=scope,
                              plan=ResearchPlan(tasks=[task]))
        tools = ResearchTools(repo, None, qa.index, qa, None, ReportService(repo))
        tools._remember_passages(state, task, [p.chunk.id for p in passages])
        outcome = await tools._answer_question(
            ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id), state, ctx,
        )
        assert outcome.status == "OK"
        result = repo.answers_for_job(ctx.job_id)[0]
    else:
        result = await qa.answer_with_correction(
            "Explain the mechanism", scope, ctx,
            retrieval=RetrievalResult(
                query="locked", passages=passages, scope=scope, status="EVIDENCE_FOUND",
            ),
        )
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == expected_calls
    audit = repo.qa_audits(job_id=ctx.job_id, question_id=result.question_id)[0]
    assert audit["raw_response"] == AnswerDraft.model_validate(raw).model_dump(mode="json")
    return result, audit, ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("agent", [False, True])
async def test_c19_method_survives_qa_storage_report_export(replay, agent):
    repo, scope, _, data = replay
    raw = data["raw_claims"][0]
    refs = [{**ref, "passage": i} for i, ref in enumerate(raw["citations"])]
    result, audit, ctx = await answer(replay, refs, raw["text"], agent=agent)
    assert result.status == "ANSWERED" and result.failure is None
    assert len(result.claims) == 1 and len(result.claims[0].citation_ids) == 3
    assert_cover(result.citations[:2], refs[0]["quote"], scope, repo)
    assert result.citations[2].quoted_span == refs[1]["quote"]
    assert audit["kept_claims"] == 1 and audit["kept_citations"] == 2  # original ref denominator
    assert all(r["valid"] and r["kept"] for r in audit["raw_citations"])
    if not agent:
        repo.save_answer(ctx.job_id, result)
    reopened = ResearchRepository(repo.path)
    assert reopened.answers_for_job(ctx.job_id) == [result]
    state = ResearchState(topic_id=uuid4(), job_id=ctx.job_id, scope=scope)
    report = await ReportService(reopened).write_report(state, ctx, review=False)
    assert report.claims == result.claims and report.citations == result.citations
    assert raw["text"] in report.markdown
    assert reopened.report(report.id) == report
    for citation in result.citations:
        assert citation.quoted_span in report.markdown
    if os.environ.get("C22_EVIDENCE_DIR"):
        name = "agent-qa-replay-evidence.json" if agent else "qa-replay-evidence.json"
        (Path(os.environ["C22_EVIDENCE_DIR"]) / name).write_text(json.dumps({
            "answer": result.model_dump(mode="json"), "audit": audit,
            "persisted_report": report.model_dump(mode="json"), "usage": ctx.ledger.snapshot().model_dump(),
        }, ensure_ascii=False, indent=2) + "\n")


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [600, 601, 607, 738, 1201])
async def test_neutral_qa_full_contiguous_coverage(replay, length):
    quote = ("Cedar sensor reports stable measurements.\n" * 40)[:length]
    neutral(replay, quote)
    result, audit, _ = await answer(replay, [{"passage": 0, "quote": quote}])
    assert result.status == "ANSWERED" and result.failure is None
    assert_cover(result.citations, quote, replay[1], replay[0])
    assert audit["kept_citations"] == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["bad_second", "out_of_range", "changed", "scope", "identity", "page"])
async def test_qa_rejects_entire_claim_when_one_required_ref_is_invalid(replay, mode):
    repo, scope, passages, data = replay
    quote = data["raw_claims"][0]["citations"][0]["quote"]
    refs = [{"passage": 0, "quote": quote}, {"passage": 1, "quote": passages[0].chunk.text[:100]}]
    if mode == "bad_second":
        refs[1]["quote"] = "This necessary second source was fabricated."
    elif mode == "out_of_range":
        refs[1]["passage"] = 8
    elif mode == "changed":
        refs[0]["quote"] = quote[:650] + "X" + quote[651:]
    elif mode == "scope":
        scope[:] = [s for s in scope if s.index_id != passages[11].chunk.index_id]
    elif mode == "identity":
        passages[11] = passages[11].model_copy(update={"paper_id": uuid4()})
    elif mode == "page":
        with repo.transaction() as conn:
            conn.execute("UPDATE document_pages SET normalized_text='changed' WHERE document_id=? AND page=?",
                         (str(passages[11].document_id), passages[11].chunk.page))
    result, audit, _ = await answer(
        replay, refs, expected_calls=2 if mode in ("bad_second", "changed") else 1,
    )
    assert not result.claims and not result.citations
    assert result.failure.category == "MODEL"
    assert result.failure.code == "CITATION_VALIDATION_FAILED"
    assert audit["kept_claims"] == audit["kept_citations"] == 0
    assert not any(r["kept"] for r in audit["raw_citations"])
