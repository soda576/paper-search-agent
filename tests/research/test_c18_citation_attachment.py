"""C18: bind reviewed cross-page support to the persisted claim, offline only."""

import json
import os
import socket
from pathlib import Path

import httpx
import pytest
import pytest_asyncio

from paper_search.research.controller import build_initial_state
from paper_search.research.models import (
    AnswerRequirement,
    Claim,
    DocumentScope,
    ResearchAction,
    ResearchDecision,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.test_repair_regressions import build_real_stack, make_topic, start_job

BODY = "Implementation uses Juniper-A as the base model."
EXPERIMENT = "Stability experiments use Juniper-B as the base model."
UNRELATED = "The control experiment uses Willow-C for calibration."
CONTRAST = "Implementation uses Juniper-A, whereas stability experiments use Juniper-B."


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C18 forbids external sockets")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


@pytest_asyncio.fixture
async def neutral_stack(tmp_path):
    services, repo, _ = build_real_stack(tmp_path)
    candidate = fakes.fixture_papers()["a"]
    paper = repo.register_paper(candidate, [f"doi:{candidate.doi}"])
    pdf = fakes.write_pdf([["Overview"], [BODY], ["Methods"], [EXPERIMENT], [UNRELATED]])
    document = services["documents"].import_pdf(paper.id, pdf, "neutral.pdf")
    ready = await services["documents"].ingest(document.id, fakes.job_context(), services["index"])
    scope = [DocumentScope(document_id=ready.id, index_id=ready.active_index_id)]
    topic = make_topic(paper, scope, "Distinguish implementation and stability experiment bases")
    repo.save_topic(topic)
    job_id = start_job(repo, topic)
    state = build_initial_state(topic, job_id, scope, [ready.id])
    task = state.plan.tasks[0]
    chunks = {c.page: c for c in repo.chunks_for_index(ready.active_index_id)}
    services["tools"]._remember_passages(state, task, [chunks[p].id for p in [2, 4, 5]])
    return services, repo, state, task, chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["exact", "short_quote", "missing_quote", "rejected", "unknown_chunk"])
async def test_reviewed_cross_page_claim_survives_storage_report_and_export(tmp_path, neutral_stack, mode):
    services, repo, state, task, chunks = neutral_stack
    job_id = state.job_id
    calls = []

    def respond(request):
        body = json.loads(request.content)
        schema = json.loads(body["messages"][0]["content"].split("\n", 1)[1])["title"]
        prompt = body["messages"][-1]["content"]
        calls.append(schema)
        if schema == "AnswerDraft":
            # Provider passage ordinals are deliberately read from the actual prompt.
            import re

            positions = {int(page): int(pos) for pos, page in re.findall(
                r"\[(\d+)\] paper=[^ ]+ page=(\d+)", prompt
            )}
            claims = [{"text": CONTRAST, "citations": [{"passage": positions[2], "quote": BODY}]}]
            if mode != "missing_quote":
                claims.append({"text": EXPERIMENT, "citations": [{
                    "passage": positions[4], "quote": "Juniper-B" if mode == "short_quote" else EXPERIMENT,
                }]})
            claims.append({"text": UNRELATED, "citations": [{"passage": positions[5], "quote": UNRELATED}]})
            output = {"claims": claims}
        elif schema == "_SourceBindingClaim":
            assert mode == "short_quote"
            # An incomplete local binding response must preserve pending status.
            output = {}
        else:
            assert schema == "CompletionReview"
            context = json.loads(prompt.split("Locked source context:\n")[1].split("\nEvidence:")[0])
            evidence = json.loads(prompt.split("\nEvidence:\n")[1])
            assert any(c["text"] == BODY and c["page"] == 2 for c in context)
            assert any(c["text"] == EXPERIMENT and c["page"] == 4 for c in context)
            output = {"complete": True, "claim_ids": [c["id"] for c in evidence], "claim_reviews": []}
            for claim in evidence:
                ids = ([chunks[2].id, chunks[4].id] if claim["text"] == CONTRAST
                       else [chunks[4 if claim["text"] == EXPERIMENT else 5].id])
                if mode == "unknown_chunk" and claim["text"] == CONTRAST:
                    ids.append("outside-locked-context")
                output["claim_reviews"].append({
                    "claim_id": claim["id"], "supported": mode != "rejected" or claim["text"] != CONTRAST,
                    "context_chunk_ids": ids,
                    "reason": ("Original setting contradicts claim" if mode == "rejected"
                               else "The two locked settings support the contrast"),
                })
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 30},
        })

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    services["qa"].model = model
    ctx = fakes.job_context(job_id)
    outcome = await services["tools"]._answer_question(
        ResearchDecision(action=ResearchAction.ANSWER_QUESTION, task_id=task.id), state, ctx,
    )
    assert calls == (["AnswerDraft", "CompletionReview"]
                     + (["_SourceBindingClaim"] if mode == "short_quote" else []))
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == len(calls)
    reopened = ResearchRepository(repo.path)
    answer = reopened.answers_for_job(job_id)[0]
    contrast = next(c for c in answer.claims if c.text == CONTRAST)
    refs = {str(c.id): c for c in answer.citations}
    if mode == "exact":
        assert {refs[str(ref)].page for ref in contrast.citation_ids} == {2, 4}
        assert len(contrast.citation_ids) == 2
        assert answer.completion["complete"] and outcome.status == "OK"
    elif mode == "rejected":
        assert str(contrast.id) in answer.completion["rejected_claim_ids"]
    else:
        assert str(contrast.id) in answer.completion["unverified_claim_ids"]
        assert answer.completion["missing_evidence"] == []
        assert "不是事实缺口" in outcome.message
    report = await services["reports"].write_report(state, ctx, review=False)
    stored = reopened.report(report.id)
    if mode == "exact":
        report_claim = next(c for c in stored.claims if c.text == CONTRAST)
        assert report_claim.citation_ids == contrast.citation_ids
        positions = {c.id: i for i, c in enumerate(stored.citations, 1)}
        marks = "".join(f"[{positions[ref]}]" for ref in contrast.citation_ids)
        assert f"{CONTRAST} {marks}" in stored.markdown
    else:
        assert CONTRAST not in {c.text for c in stored.claims}
        if mode != "rejected":
            assert f"核验待完成声明（非事实缺口）：{CONTRAST}" in stored.markdown
    from paper_search.api import create_app
    from paper_search.bootstrap import build_default_service
    from paper_search.config import Settings

    app = create_app(build_default_service(Settings(data_dir=tmp_path / "default")), research=services)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://offline.local"
    ) as client:
        export = await client.get(f"/api/v1/research/reports/{report.id}/export")
    assert export.status_code == 200 and export.text == stored.markdown
    assert calls == (["AnswerDraft", "CompletionReview"]
                     + (["_SourceBindingClaim"] if mode == "short_quote" else []))
    if os.environ.get("C18_EVIDENCE_DIR") and mode in {"exact", "short_quote"}:
        target = Path(os.environ["C18_EVIDENCE_DIR"]) / f"{mode}-evidence.json"
        target.write_text(json.dumps({
            "answer": answer.model_dump(mode="json"), "report": stored.model_dump(mode="json"),
            "export": export.text, "provider_schemas": calls, "usage": ctx.ledger.snapshot().model_dump(),
            "qa_audit": reopened.qa_audit(answer.attempt_id),
        }, ensure_ascii=False, indent=2))


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["paper_id", "document_id", "index_id", "chunk_id", "page",
                                   "span_start", "span_end", "quoted_span", "source_kind"])
async def test_mismatched_existing_quote_is_pending_without_creating_retrieval_gap(neutral_stack, field):
    from uuid import uuid4

    from paper_search.research.evidence import citation_from_passage
    from paper_search.research.models import SourceKind

    services, _, state, task, chunks = neutral_stack
    retrieval = services["tools"]._cached_retrieval(state, task)
    passages = {p.chunk.page: p for p in retrieval.passages}
    body = citation_from_passage(passages[2], quoted_span=BODY)
    experiment = citation_from_passage(passages[4], quoted_span=EXPERIMENT)
    wrong = {"paper_id": uuid4(), "document_id": uuid4(), "index_id": uuid4(),
             "chunk_id": "not-the-locked-chunk", "page": 5, "span_start": -1,
             "span_end": len(EXPERIMENT) + 1, "quoted_span": "A quote absent from the page",
             "source_kind": SourceKind.PAGE_IMAGE}
    experiment = experiment.model_copy(update={field: wrong[field]})
    claim = Claim(text=CONTRAST, citation_ids=[body.id])
    task.answer_requirements = [AnswerRequirement(
        id="contrast", description="Distinguish implementation and stability bases",
        paper_ids=[body.paper_id],
    )]

    def respond(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        assert BODY in prompt and EXPERIMENT in prompt
        output = {
            "complete": True, "claim_ids": [str(claim.id)],
            "claim_reviews": [{"claim_id": str(claim.id), "supported": True,
                               "context_chunk_ids": [chunks[2].id, chunks[4].id]}],
            "requirements": [{
                "requirement_id": "contrast", "complete": True, "supported": True,
                "claim_ids": [str(claim.id)],
                "items": [{"subject": "Implementation", "target": "Juniper-A"}],
                "witnesses": [{"item_index": 0, "claim_id": str(claim.id),
                               "answer_quote": CONTRAST, "relation": "uses"}],
            }],
        }
        return httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(output)}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 20},
        })

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid", "fixture", None, transport=httpx.MockTransport(respond)
    )
    ctx = fakes.job_context(state.job_id)
    review = await services["tools"]._review_completion(
        task.question, [claim], [body, experiment], model, ctx, task, state,
    )
    assert review.unverified_claim_ids == [str(claim.id)]
    assert not review.complete and not review.requirements[0].complete
    assert review.missing_evidence == review.requirements[0].missing_evidence == []
    assert review.claim_ids == []
    assert review.requirements[0].verification_errors
    assert claim.citation_ids == [body.id]
    assert ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests == 1
