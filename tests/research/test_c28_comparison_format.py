"""Offline C28: saved C27 values/refs reconstructed, never original wire replay."""

import copy
import json
import socket
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from paper_search.research.comparison import ComparisonService
from paper_search.research.evidence import validate_citation
from paper_search.research.models import (
    ComparisonField,
    DocumentScope,
    JobKind,
    JobState,
    ResearchJobRead,
    RetrievalResult,
    RetrievedPassage,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay

FIXTURE = Path(__file__).parent / "fixtures/c28-comparison-replay.json"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C28 forbids external sockets/DNS")

    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)


@pytest.fixture
def replay(tmp_path):
    data = load_replay(FIXTURE)
    repo = ResearchRepository(str(tmp_path / "research.sqlite3"))
    repo.migrate()
    with repo.transaction() as conn:
        for table, rows in data["tables"].items():
            for row in rows:
                keys = list(row)
                conn.execute(
                    f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                    list(row.values()),
                )
    scope = [DocumentScope.model_validate(s) for s in data["scope"]]
    passages = []
    for chunk_id in data["chunk_ids"]:
        chunk = repo.chunk(chunk_id)
        document_id, paper_id = repo.index_owner(chunk.index_id)
        passages.append(
            RetrievedPassage(chunk=chunk, document_id=document_id, paper_id=paper_id, fusion_score=1)
        )
    return repo, scope, passages, data


class Index:
    def __init__(self, scope, passages):
        self.scope, self.passages = scope, passages
        self.queries = []

    async def retrieve(self, query, scope, ctx, **kwargs):
        self.queries.append(query)
        return RetrievalResult(query=query, scope=scope, status="EVIDENCE_FOUND", passages=self.passages)

    def expand_context(self, retrieval, limit, **kwargs):
        assert limit == 16
        return retrieval


def setup(replay, *, neutral=False, outputs=None):
    repo, scope, passages, data = replay
    first = copy.deepcopy(data["draft"])
    if neutral:
        cell = first["cells"][0]
        position = cell["references"][1]["passage"]
        p = passages[position]
        text = "Cedar consists of a sensor and a calibration module."
        with repo.transaction() as conn:
            conn.execute(
                "UPDATE document_pages SET normalized_text=? WHERE document_id=? AND page=?",
                (text, str(p.document_id), p.chunk.page),
            )
            conn.execute(
                "UPDATE chunks SET text=?,span_start=0,span_end=? WHERE id=?", (text, len(text), p.chunk.id)
            )
        p.chunk = repo.chunk(p.chunk.id)
        cell["value"] = "Cedar combines a sensor with calibration."
        cell["references"] = [{"passage": position, "quote": text.replace("consists of", "consists")}]
    second = copy.deepcopy(first)
    ref = second["cells"][0]["references"][-1]
    ref["quote"] = passages[ref["passage"]].chunk.text if neutral else data["difference"]["actual_source"]
    scripted = [first, second] if outputs is None else outputs(first, second)
    calls = []

    def respond(request):
        calls.append(json.loads(request.content))
        assert len(calls) <= len(scripted), "unexpected extra model call"
        raw = scripted[len(calls) - 1]
        if isinstance(raw, int):
            return httpx.Response(raw, json={"error": {"message": "offline failure"}})
        truncated = raw == "truncated"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length" if truncated else "stop",
                        "message": {"content": "{" if truncated else json.dumps(raw)},
                    }
                ],
                "usage": {"prompt_tokens": 20, "completion_tokens": 20},
            },
        )

    model = OpenAICompatibleResearchModel(
        "https://offline.invalid",
        "fixture",
        None,
        transport=httpx.MockTransport(respond),
        max_output_tokens=512,
    )
    return ComparisonService(repo, Index(scope, passages), model), calls, first, second


async def run(replay, service, ctx=None):
    repo, scope, _, _ = replay
    ctx = ctx or fakes.job_context()
    repo.save_job(
        ResearchJobRead(id=ctx.job_id, kind=JobKind.COMPARE, state=JobState.RUNNING), input_payload={}
    )
    result = await service.compare(scope, [ComparisonField.METHOD], ctx)
    repo.save_comparison(result)
    assert ResearchRepository(repo.path).comparison(result.id) == result
    for cell in result.cells:
        assert all(validate_citation(c, scope, repo)[0] for c in cell.citations)
    return result, ctx


@pytest.mark.asyncio
@pytest.mark.parametrize("neutral", [False, True])
async def test_quote_only_correction(replay, tmp_path, neutral):
    service, calls, first, second = setup(replay, neutral=neutral)
    result, ctx = await run(replay, service)
    cell = next(c for c in result.cells if str(c.paper_id) == first["cells"][0]["paper_id"])
    assert cell.status == "SUPPORTED"
    assert cell.value == first["cells"][0]["value"]
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert len(service.index.queries) == 1
    assert not result.completion.get("verification_errors")
    if not neutral:
        assert len(cell.citations) >= 3  # Long first required quote is split, second is retained.
    events = replay[0].events(ctx.job_id)
    (tmp_path / "witness.json").write_text(
        json.dumps(
            {
                "result": result.model_dump(mode="json"),
                "events": [e.model_dump(mode="json") for e in events],
                "requests": calls,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("neutral", [False, True])
@pytest.mark.parametrize("change", ["value", "paper", "field", "passage", "count", "settings", "still_bad"])
async def test_correction_rejects_changes_and_bad_quotes(replay, change, neutral):
    def outputs(first, second):
        cell = second["cells"][0]
        if change == "value":
            cell["value"] += " invented fact"
        elif change == "paper":
            cell["paper_id"] = str(next(p.paper_id for p in replay[2] if str(p.paper_id) != cell["paper_id"]))
        elif change == "field":
            cell["field"] = "RESULT"
        elif change == "passage":
            cell["references"][-1]["passage"] = (cell["references"][-1]["passage"] + 1) % len(replay[2])
        elif change == "count":
            cell["references"].pop()
        elif change == "settings":
            second["settings"] = [{"paper_id": cell["paper_id"], "dataset": "invented"}]
        else:
            cell["references"][-1]["quote"] = "Still absent from the supplied passage."
        return [first, second]

    service, calls, first, _ = setup(replay, neutral=neutral, outputs=outputs)
    result, _ = await run(replay, service)
    cell = next(c for c in result.cells if str(c.paper_id) == first["cells"][0]["paper_id"])
    assert not cell.claims and result.completion["verification_errors"]
    assert not any(first["cells"][0]["paper_id"] in gap for gap in result.missing_evidence)
    assert len(calls) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["valid", "missing", "not_reported", "foreign", "illegal"])
async def test_normal_and_ineligible_drafts_stay_one_call(replay, mode):
    def outputs(first, second):
        cell = second["cells"][0]
        if mode in ("missing", "not_reported"):
            cell.update(value=None, references=[], reported=mode != "not_reported")
        elif mode == "foreign":
            cell["references"][-1]["passage"] = next(
                i for i, p in enumerate(replay[2]) if str(p.paper_id) != cell["paper_id"]
            )
        elif mode == "illegal":
            cell["references"][-1]["passage"] = 999
        return [second]

    service, calls, first, _ = setup(replay, outputs=outputs)
    result, _ = await run(replay, service)
    assert len(calls) == 1 and not result.completion.get("verification_errors")
    cell = next(c for c in result.cells if str(c.paper_id) == first["cells"][0]["paper_id"])
    assert (cell.status == "SUPPORTED") == (mode == "valid")
    if mode != "valid":
        assert any(first["cells"][0]["paper_id"] in gap for gap in result.missing_evidence)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["initial_truncated", "correction_truncated", "service"])
async def test_two_calls_total_without_extra_recovery(replay, mode):
    def outputs(first, second):
        return (
            ["truncated", first]
            if mode == "initial_truncated"
            else [first, "truncated" if mode == "correction_truncated" else 503]
        )

    service, calls, _, _ = setup(replay, outputs=outputs)
    result, ctx = await run(replay, service)
    assert len(calls) == ctx.ledger.usage.model_calls == 2
    assert ctx.ledger.usage.corrections == 0
    assert ctx.ledger.usage.output_recoveries == (1 if mode == "initial_truncated" else 0)
    assert result.completion["verification_errors"]
    if mode == "initial_truncated":
        assert calls[1]["max_tokens"] == 2 * calls[0]["max_tokens"]
    else:
        assert calls[1]["max_tokens"] == calls[0]["max_tokens"]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["budget", "cancel"])
async def test_budget_cancel_stop_without_loop(replay, mode):
    from paper_search.research.budget import BudgetExhausted, BudgetLedger, JobCancelled
    from paper_search.research.models import ResearchBudget

    service, calls, _, _ = setup(replay)
    ctx = (
        fakes.job_context(ledger=BudgetLedger(ResearchBudget(max_model_calls=1)))
        if mode == "budget"
        else fakes.job_context(cancel=lambda: bool(calls))
    )
    with pytest.raises(BudgetExhausted if mode == "budget" else JobCancelled):
        await run(replay, service, ctx)
    assert len(calls) == 1


@pytest.mark.parametrize("failed", [False, True])
def test_api_jobs_persist_comparison_and_original_audit(replay, tmp_path, failed):
    from tests.research.test_research_api import build_client, wait_for

    outputs = (lambda first, second: [first, 503]) if failed else None
    service, calls, first, second = setup(replay, outputs=outputs)
    repo, scope, _, _ = replay
    client, research = build_client(tmp_path, model=service.model)
    research["index"].retrieve = service.index.retrieve
    research["index"].expand_context = service.index.expand_context
    with client:
        response = client.post(
            "/api/v1/research/comparisons",
            json={"scope": [s.model_dump(mode="json") for s in scope], "fields": ["METHOD"]},
        )
        assert response.status_code == 202
        job = wait_for(client, response.json()["job"]["id"])
        assert job["state"] == "COMPLETED"
        result = client.get(f"/api/v1/research/jobs/{job['id']}/result").json()["result"]
        assert repo.comparison(UUID(result["id"])).model_dump(mode="json") == result
        assert client.get(f"/api/v1/research/comparisons/{result['id']}").json() == result
        events = [e.model_dump(mode="json") for e in repo.events(UUID(job["id"]))]
        audit = next(e["payload"] for e in events if e["payload"].get("action") == "COMPARISON_AUDIT")
        assert audit["comparison_draft"]["cells"][0]["value"] == first["cells"][0]["value"]
        assert audit["raw_response"]["claims"][0]["citations"] == first["cells"][0]["references"]
        assert audit["raw_citation_count"] == 2
        assert bool(result["completion"].get("verification_errors")) == failed
        assert len(calls) == 2
        (tmp_path / "api-witness.json").write_text(
            json.dumps(
                {"job": job, "result": result, "events": events, "requests": calls},
                ensure_ascii=False,
                indent=2,
            )
        )


@pytest.mark.asyncio
async def test_tools_report_keep_format_pending_out_of_search_gaps(replay):
    from uuid import uuid4

    from paper_search.research.models import (
        PlanTask,
        ResearchAction,
        ResearchDecision,
        ResearchPlan,
        ResearchState,
    )
    from paper_search.research.reports import ReportService
    from paper_search.research.tools import ResearchTools

    def outputs(first, second):
        # The other paper genuinely has no reported author limitation.
        first["cells"].append(
            {
                "paper_id": str(replay[2][0].paper_id),
                "field": "AUTHOR_LIMITATION",
                "value": None,
                "reported": False,
            }
        )
        return [first, 503]

    service, calls, first, _ = setup(replay, outputs=outputs)
    repo, scope, _, _ = replay
    ctx = fakes.job_context()
    repo.save_job(
        ResearchJobRead(id=ctx.job_id, kind=JobKind.RESEARCH, state=JobState.RUNNING), input_payload={}
    )
    task = PlanTask(
        question="Compare methods and author limitations",
        required_fields=[ComparisonField.METHOD, ComparisonField.AUTHOR_LIMITATION],
    )
    state = ResearchState(topic_id=uuid4(), job_id=ctx.job_id, scope=scope, plan=ResearchPlan(tasks=[task]))
    reports = ReportService(repo)
    tools = ResearchTools(repo, None, service.index, None, service, reports)

    async def forbidden_review(*args, **kwargs):
        raise AssertionError("format pending must not generate completeness/fact gaps")

    tools._review_completion = forbidden_review
    outcome = await tools._compare_papers(
        ResearchDecision(action=ResearchAction.COMPARE_PAPERS, task_id=task.id), state, ctx
    )
    assert outcome.data["comparison"]["completion"]["verification_errors"]
    assert "不是事实缺口" in outcome.message
    assert not any(
        first["cells"][0]["paper_id"] in gap and "METHOD" in gap for gap in outcome.missing_evidence
    )
    assert any("AUTHOR_LIMITATION" in gap for gap in outcome.missing_evidence)
    assert len(calls) == 2 and len(service.index.queries) == 1
    from paper_search.research.controller import comparison_progress

    progress = comparison_progress(
        outcome.data["comparison"], task.question, required_fields=task.required_fields
    )
    assert not progress.complete
    assert progress.gaps == outcome.missing_evidence
    assert state.task_completion_reviews[str(task.id)]["verification_errors"]
    _, _, gaps = reports._collect_evidence(state)
    assert any("核验待完成（非事实缺口）" in gap for gap in gaps)


@pytest.mark.asyncio
async def test_mixed_illegal_draft_is_not_sent_for_correction(replay):
    def outputs(first, second):
        extra = copy.deepcopy(first["cells"][0])
        extra["references"][-1]["passage"] = 999
        first["cells"].append(extra)
        return [first]

    service, calls, _, _ = setup(replay, outputs=outputs)
    result, _ = await run(replay, service)
    assert len(calls) == 1
    assert result.completion["verification_errors"]


@pytest.mark.asyncio
async def test_long_quote_with_changed_source_does_not_correct(replay):
    service, calls, first, _ = setup(replay)
    p = replay[2][first["cells"][0]["references"][0]["passage"]]
    p.chunk = p.chunk.model_copy(update={"text": p.chunk.text + " changed source"})
    result, _ = await run(replay, service)
    assert len(calls) == 1
    assert not any(cell.claims for cell in result.cells)
