"""Offline replay of the C19 comparison producer/consumer quote contract."""

import json
import os
import socket
from pathlib import Path
from uuid import UUID

import httpx
import pytest

from paper_search.research.comparison import ComparisonService
from paper_search.research.evidence import (
    MAX_COMPARISON_QUOTE_CITATIONS,
    MAX_QUOTE_CHARS,
    MIN_QUOTE_CHARS,
    validate_citation,
)
from paper_search.research.models import (
    ComparisonField,
    ComparisonRead,
    DocumentScope,
    JobKind,
    JobState,
    ResearchJobRead,
    RetrievalResult,
    RetrievalStatus,
    RetrievedPassage,
)
from paper_search.research.providers import OpenAICompatibleResearchModel
from paper_search.research.repository import ResearchRepository
from tests.research import fakes
from tests.research.replay import load_replay

FIXTURE = Path(__file__).parent / "fixtures/c20-comparison-replay.json"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("PAPER_SEARCH_TEST_DATA_DIR", str(tmp_path / "api-default"))

    def forbidden(*args, **kwargs):
        raise AssertionError("C20 forbids external sockets")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)


@pytest.fixture
def replay(tmp_path):
    data = load_replay(FIXTURE)
    repo = ResearchRepository(str(tmp_path / "research.sqlite3"))
    repo.migrate()
    with repo.transaction() as conn:
        for table, rows in data["tables"].items():
            for row in rows:
                keys = list(row)
                conn.execute(f"INSERT INTO {table} ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                             [row[k] for k in keys])
    scope = [DocumentScope.model_validate(s) for s in data["scope"]]
    passages = []
    for chunk_id in data["chunk_ids"]:
        chunk = repo.chunk(chunk_id)
        document_id, paper_id = repo.index_owner(chunk.index_id)
        passages.append(RetrievedPassage(chunk=chunk, document_id=document_id,
                                        paper_id=paper_id, fusion_score=1))
    return repo, scope, passages, data


class LockedIndex:
    def expand_context(self, retrieval, *args, **kwargs):
        return retrieval


async def compare(replay, cells, *, scope=None, relationships=()):
    repo, pinned, passages, _ = replay
    calls = []

    def respond(request):
        body = json.loads(request.content)
        calls.append(body)
        assert all(p.chunk.text in "\n".join(m["content"] for m in body["messages"]) for p in passages)
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"cells": cells, "relationships": list(relationships)})}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 20}})

    model = OpenAICompatibleResearchModel("https://offline.invalid", "fixture", None,
                                          transport=httpx.MockTransport(respond))
    ctx = fakes.job_context()
    repo.save_job(ResearchJobRead(id=ctx.job_id, kind=JobKind.RESEARCH, state=JobState.RUNNING),
                  input_payload={})
    result = await ComparisonService(repo, LockedIndex(), model).compare(
        pinned if scope is None else scope, [ComparisonField.METHOD], ctx,
        retrieval=RetrievalResult(query="locked", passages=passages, scope=pinned,
                                  status=RetrievalStatus.EVIDENCE_FOUND),
    )
    assert len(calls) == ctx.ledger.usage.model_calls == ctx.ledger.usage.http_requests
    assert 1 <= len(calls) <= 2
    audit = next(e.payload for e in repo.events(ctx.job_id) if e.payload.get("action") == "COMPARISON_AUDIT")
    assert audit["retained_citations"] == sum(len(c.citations) for c in result.cells) + len(
        result.relationship_citations)
    if any(c.claims for c in result.cells) or result.relationship_claims:
        assert all(r["valid"] and r["kept"] for r in audit["raw_citations"])
    elif any(not r["valid"] for r in audit["raw_citations"]):
        assert not any(r["kept"] for r in audit["raw_citations"])
    return result


def cell(passage, refs, value="Cedar uses the described components and evaluation setting."):
    return {"field": "METHOD", "paper_id": str(passage.paper_id), "value": value,
            "references": refs}


def assert_cover(citations, quote, scope, repo):
    assert "".join(c.quoted_span for c in citations) == quote
    for c in citations:
        assert MIN_QUOTE_CHARS <= len("".join(c.quoted_span.split()))
        assert len(c.quoted_span) <= MAX_QUOTE_CHARS == 600
        assert validate_citation(c, scope, repo)[0] is not None
        assert repo.page(c.document_id, c.page).normalized_text[c.span_start:c.span_end] == c.quoted_span
    assert all(a.span_end == b.span_start for a, b in zip(citations, citations[1:], strict=False))
    assert len({(c.paper_id, c.document_id, c.index_id, c.chunk_id, c.page) for c in citations}) == 1


@pytest.mark.asyncio
async def test_c19_raw_claims_full_replay_and_persisted_serialization(replay):
    repo, scope, passages, data = replay
    raw = data["raw_claims"]
    cells = [cell(passages[c["citations"][0]["passage"]], c["citations"], c["text"])
             for c in raw if c["citations"]]
    cells.append(cell(passages[1], [], raw[3]["text"]))
    result = await compare(replay, cells)
    method = next(c for c in result.cells if c.paper_id == passages[11].paper_id)
    assert raw[0]["text"] in method.value
    claim = next(c for c in method.claims if c.text == raw[0]["text"])
    refs = [c for c in method.citations if c.id in claim.citation_ids]
    assert len(refs) == 3  # 738 -> 600 + 138; second 255-character ref is preserved.
    assert_cover(refs[:2], raw[0]["citations"][0]["quote"], scope, repo)
    assert refs[2].quoted_span == raw[0]["citations"][1]["quote"]
    repo.save_comparison(result)
    reopened = ResearchRepository(repo.path).comparison(result.id)
    wire = ComparisonRead.model_validate_json(reopened.model_dump_json())
    assert wire == result
    for c in wire.cells:
        for ref in c.citations:
            assert validate_citation(ref, scope, repo)[0] is not None
    with repo.connect() as conn:
        row = conn.execute("SELECT payload_json FROM research_events WHERE kind='TOOL_COMPLETED'").fetchone()
    audit = json.loads(row[0])
    assert audit["raw_response"]["claims"] == raw
    assert audit["raw_citation_count"] == 5
    long_ref = next(r for r in audit["raw_citations"] if len(r["quote"]) == 738)
    assert long_ref["valid"] and long_ref["kept"] and not long_ref["reason"]
    if os.environ.get("C20_EVIDENCE_DIR"):
        (Path(os.environ["C20_EVIDENCE_DIR"]) / "replay-evidence.json").write_text(json.dumps({
            "comparison": wire.model_dump(mode="json"), "audit": audit,
        }, ensure_ascii=False, indent=2) + "\n")


def neutral(replay, quote):
    repo, _, passages, _ = replay
    p = passages[11]
    text = "Neutral header\n" + quote + "\nNeutral footer"
    chunk = p.chunk.model_copy(update={"text": text, "span_start": 0, "span_end": len(text), "page": 3})
    with repo.transaction() as conn:
        conn.execute("UPDATE chunks SET text=?,span_start=0,span_end=?,page=3 WHERE id=?",
                     (text, len(text), chunk.id))
        conn.execute("UPDATE document_pages SET normalized_text=?,raw_text=? WHERE document_id=? AND page=3",
                     (text, text, str(p.document_id)))
    passages[11] = p.model_copy(update={"chunk": chunk})
    return passages[11]


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [600, 601, 607, 738, 1201])
async def test_neutral_boundaries_and_original_newlines(replay, length):
    quote = ("Cedar sensor reports stable measurements.\n" * 40)[:length]
    p = neutral(replay, quote)
    result = await compare(replay, [cell(p, [{"passage": 11, "quote": quote}])])
    supported = next(c for c in result.cells if c.paper_id == p.paper_id)
    assert_cover(supported.citations, quote, replay[1], replay[0])
    assert len(supported.citations) == (length + 599) // 600


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["changed", "deleted", "missing_scope", "identity", "page", "missing_page",
                                  "cross_scope", "bad_second", "duplicate", "changed_chunk"])
async def test_long_quote_invalid_source_rejects_whole_composite_claim(replay, mode):
    quote = "Cedar components:\n" + "".join(f"calibration {i:03d}; " for i in range(60))
    p = neutral(replay, quote)
    repo, scope, passages, _ = replay
    refs = [{"passage": 11, "quote": quote}, {"passage": 0, "quote": passages[0].chunk.text[:100]}]
    if mode == "changed":
        refs[0]["quote"] = quote[:650] + "X" + quote[651:]
    elif mode == "deleted":
        refs[0]["quote"] = quote[:650] + quote[651:]
    elif mode == "missing_scope":
        scope = [s.model_copy(update={"document_id": UUID(int=8)}) if s.index_id == p.chunk.index_id else s
                 for s in scope]
    elif mode == "identity":
        passages[11] = p.model_copy(update={"document_id": passages[1].document_id})
    elif mode == "page":
        passages[11] = p.model_copy(update={"chunk": p.chunk.model_copy(update={"page": 4})})
    elif mode == "missing_page":
        with repo.transaction() as conn:
            conn.execute("DELETE FROM document_pages WHERE document_id=? AND page=3", (str(p.document_id),))
    elif mode == "cross_scope":
        refs[1] = {"passage": 1, "quote": passages[1].chunk.text[:100]}
    elif mode == "bad_second":
        refs[1]["quote"] = "This supporting reference was fabricated."
    elif mode == "duplicate":
        neutral(replay, quote + "\n" + quote)
    elif mode == "changed_chunk":
        passages[11] = p.model_copy(update={
            "chunk": p.chunk.model_copy(update={"text": p.chunk.text + " changed"}),
        })
    result = await compare(replay, [cell(p, refs)], scope=scope)
    assert not any(c.claims for c in result.cells)


@pytest.mark.asyncio
async def test_cross_paper_relation_preserves_every_expanded_reference(replay):
    repo, scope, passages, _ = replay
    quote = "Cedar mechanism:\n" + "".join(f"stage {i:03d}; " for i in range(75))
    p = neutral(replay, quote)
    other = passages[1]
    refs = [{"passage": 11, "quote": quote}, {"passage": 1, "quote": other.chunk.text[:150]}]
    relation = {"text": "Cedar and Birch describe distinct mechanisms.",
                "paper_ids": [str(p.paper_id), str(other.paper_id)], "citations": refs}
    result = await compare(replay, [], relationships=[relation])
    assert len(result.relationship_claims) == 1
    assert len(result.relationship_citations) == 3
    assert_cover(result.relationship_citations[:2], quote, scope, repo)
    refs[1]["quote"] = "A fabricated second source rejects the full relation."
    rejected = await compare(replay, [], relationships=[relation])
    assert not rejected.relationship_claims and not rejected.relationship_citations


@pytest.mark.asyncio
@pytest.mark.parametrize("quote", ["Cedar evidence." + " " * 1300 + "End evidence.", " " * 1250])
async def test_whitespace_heavy_long_quote_rejects_without_partial_support(replay, quote):
    p = neutral(replay, quote)
    result = await compare(replay, [cell(p, [{"passage": 11, "quote": quote}])])
    assert not any(c.claims or c.citations for c in result.cells)


@pytest.mark.asyncio
async def test_expansion_limit_rejects_whole_claim(replay):
    quote = ("Cedar mechanism " + "".join(f"stage {i:03d}; " for i in range(600)))[
        :MAX_COMPARISON_QUOTE_CITATIONS * MAX_QUOTE_CHARS + 1]
    p = neutral(replay, quote)
    result = await compare(replay, [cell(p, [{"passage": 11, "quote": quote}])])
    assert not any(c.claims or c.citations for c in result.cells)
