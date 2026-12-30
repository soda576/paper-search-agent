"""C14: real replay of repeated-name witnesses and high-route evidence loss."""

import json
import socket
from pathlib import Path
from uuid import uuid4

import pytest

from paper_search.research.index import PersistentIndex
from paper_search.research.models import AnswerRequirement, Citation, Claim, ResearchState, TextChunk
from tests.research import fakes
from tests.research.historical_repository import historical_repository
from tests.research.replay import load_replay
from tests.research.test_relation_witnesses import check, source
from tests.research.test_witness_contract import review_payload

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "artifacts/codex-c11-candidate-20261015/real/execution-01"


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("C14 tests forbid network")

    monkeypatch.setattr(socket.socket, "connect", forbidden)


@pytest.mark.asyncio
@pytest.mark.parametrize("quote", ["wide", "short"])
async def test_c12_aligned_inventory_wide_and_short_quotes_are_equivalent(quote):
    r = load_replay(RUN / "run.json")
    task = r["state"]["plan"]["tasks"][0]
    answer = next(a for a in r["answers"] if a["question_id"] == task["id"])
    raw = next(
        e["payload"]
        for e in r["events"]
        if e["kind"] == "MODEL_ATTEMPT"
        and e["payload"].get("purpose") == "COMPLETION"
        and e["payload"].get("task_id") == task["id"]
    )
    payload = json.loads(raw["response"]["choices"][0]["message"]["content"])
    check = next(c for c in payload["requirements"] if c["requirement_id"] == "mllm-datasets")
    check["complete"] = True
    check["verification_errors"] = []
    check["items"] = [{"subject": "CMDC", "target": "PHQ-9"}, {"subject": "E-DAIC-WOZ", "target": "PHQ-8"}]
    if quote == "short":
        check["witnesses"][0]["answer_quote"] = "CMDC 使用 PHQ-9 量表"
    review = await review_payload(
        [Claim.model_validate(c) for c in answer["claims"]],
        [Citation.model_validate(c) for c in answer["citations"]],
        [AnswerRequirement.model_validate(q) for q in task["answer_requirements"]],
        payload,
    )
    assert next(c for c in review.requirements if c.requirement_id == "mllm-datasets").complete


def test_c12_high_vector_candidate_is_not_displaced_by_page_round_robin(tmp_path):
    r = load_replay(RUN / "run.json")
    repo = historical_repository(tmp_path, RUN)
    state = ResearchState.model_validate(r["state"])
    trace = next(e["payload"] for e in r["events"] if e["seq"] == 5)
    candidates = trace["candidates"]
    keyword = [
        c["chunk_id"]
        for c in sorted(candidates, key=lambda c: c["keyword_rank"] or 1000)
        if c["keyword_rank"]
    ]
    vector = [
        c["chunk_id"] for c in sorted(candidates, key=lambda c: c["vector_rank"] or 1000) if c["vector_rank"]
    ]
    index = PersistentIndex(repo, None, parser_version="offline")
    result = index._fuse(
        query=trace["query"],
        scope=[state.scope[0]],
        keyword_order=keyword,
        vector_order=vector,
        vector_scores={c["chunk_id"]: c["vector_score"] for c in candidates if c["vector_score"] is not None},
        top_k=8,
    )
    assert len(result.passages) == 8
    assert any(p.chunk.id.startswith("522d26") for p in result.passages)
    assert len({p.chunk.page for p in result.passages}) >= 3


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [False, True])
async def test_repeated_city_names_preserve_direct_pairings(bad):
    text = "Oslo and Bergen are stations. Oslo uses red; Bergen uses blue"
    citation = source(uuid4(), text)
    claim = Claim(text=text, citation_ids=[citation.id])
    items = [{"subject": "Oslo", "target": "red"}, {"subject": "Bergen", "target": "blue"}]
    witnesses = [
        {
            "item_index": i,
            "claim_id": str(claim.id),
            "answer_quote": text,
            "relation": "uses",
            "mapping": "DIRECT",
            "subject_quote": item["subject"],
            "target_quote": ("blue" if i == 0 else "red") if bad else item["target"],
            "relation_quote": "uses",
        }
        for i, item in enumerate(items)
    ]
    result = await check([claim], [citation], items, witnesses)
    assert result.complete is not bad


@pytest.mark.asyncio
async def test_original_c12_inventory_mismatch_remains_pending():
    run = load_replay(RUN / "run.json")
    task = run["state"]["plan"]["tasks"][0]
    answer = next(a for a in run["answers"] if a["question_id"] == task["id"])
    raw = next(
        e["payload"]
        for e in run["events"]
        if e["kind"] == "MODEL_ATTEMPT"
        and e["payload"].get("purpose") == "COMPLETION"
        and e["payload"].get("task_id") == task["id"]
    )
    payload = json.loads(raw["response"]["choices"][0]["message"]["content"])
    result = await review_payload(
        [Claim.model_validate(c) for c in answer["claims"]],
        [Citation.model_validate(c) for c in answer["citations"]],
        [AnswerRequirement.model_validate(q) for q in task["answer_requirements"]],
        payload,
    )
    assert not next(c for c in result.requirements if c.requirement_id == "mllm-datasets").complete


@pytest.mark.asyncio
@pytest.mark.parametrize("top_k", [1, 4, 8])
async def test_route_selection_stays_bounded_and_scoped(tmp_path, top_k):
    from tests.research.test_rag_chain import build_stack, ingest_paper

    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    hits = await index.retrieve("benchmark", scope, fakes.job_context())
    ids = [p.chunk.id for p in hits.passages]
    result = index._fuse(
        query="benchmark",
        scope=scope,
        keyword_order=ids,
        vector_order=list(reversed(ids)),
        vector_scores={},
        top_k=top_k,
    )
    assert len(result.passages) <= top_k
    assert all(p.document_id == ready.id for p in result.passages)
    assert len({p.chunk.id for p in result.passages}) == len(result.passages)


@pytest.mark.asyncio
async def test_route_leaders_on_same_page_survive_many_other_pages(tmp_path):
    from tests.research.test_rag_chain import build_stack, ingest_paper

    repository, service, index = build_stack(tmp_path)
    _, _, ready = await ingest_paper(repository, service, index, tmp_path)
    scope = repository.active_scope([ready.id])
    chunks = [
        TextChunk(
            id=f"city-{i}",
            index_id=ready.active_index_id,
            page=1 if i < 3 else i,
            ordinal=i,
            text=f"Station {i} uses a corresponding signal",
            span_start=0,
            span_end=40,
        )
        for i in range(12)
    ]
    repository.store_chunks(ready.active_index_id, chunks)
    ids = [c.id for c in chunks]
    result = index._fuse(
        query="station signals",
        scope=scope,
        keyword_order=ids,
        vector_order=[ids[1], ids[2], *ids[3:], ids[0]],
        vector_scores={},
        top_k=8,
    )
    assert {ids[0], ids[1], ids[2]} <= {p.chunk.id for p in result.passages}
    assert len(result.passages) == 8
    assert len({p.chunk.page for p in result.passages}) >= 3
