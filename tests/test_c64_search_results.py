"""C64 persistence/API checks using controlled offline candidate metadata."""

from uuid import UUID, uuid4

import httpx
import pytest

from paper_search.models import CreateSearch, SearchRead, SearchStatus
from paper_search.repository import SearchRepository
from tests.c64_search_fixture import build_fixture
from tests.ranking.test_p15_final_ranker import _candidates


@pytest.mark.asyncio
async def test_full_pool_survives_reopen_and_extra_is_used_by_summary_library_and_research(tmp_path):
    app = build_fixture(tmp_path)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
        response = await client.post("/api/v1/searches", json={
            "query": "graph attention", "top_k": 20, "competition_mode": True,
        })
        assert response.status_code == 201, response.text
        search_id = response.json()["id"]
        result = (await client.get(f"/api/v1/searches/{search_id}/results")).json()
        assert len(result["items"]) == 20
        assert len(result["additional_items"]) == 80
        extra = result["additional_items"][-1]
        assert extra["ranking_score"] is None
        assert app.state.controlled_ranker.calls == 1
        reopened = SearchRepository(str(tmp_path / "controlled.sqlite3"))
        assert len(reopened.all_results(UUID(search_id))) == 100
        assert reopened.candidate(UUID(search_id), UUID(extra["id"])).model_dump(mode="json") == extra
        history = (await client.get("/api/v1/searches")).json()
        assert history[0]["result_count"] == 20
        summary_url = f"/api/v1/searches/{search_id}/summaries"
        assert (await client.get(summary_url)).json()["items"] == []
        generated = await client.post(summary_url, json={"paper_ids": [extra["id"]]})
        assert generated.status_code == 200, generated.text
        assert extra["title"] in generated.json()["items"][0]["summary"]
        cached = (await client.get(summary_url, params={"paper_id": extra["id"]})).json()
        assert cached["items"][0]["cached"] is True
        saved = await client.post("/api/v1/library/papers", json={
            "search_id": search_id, "paper_id": extra["id"],
        })
        assert saved.status_code == 201, saved.text
        assert saved.json()["paper"] == extra
        registered = await client.post("/api/v1/research/papers", json={
            "search_id": search_id, "paper_id": extra["id"],
        })
        assert registered.status_code == 201, registered.text
        assert registered.json()["candidate"] == extra
        read_paper = app.state.research["catalog"].resolve(UUID(registered.json()["id"]))
        assert read_paper.candidate.title == extra["title"]
        restored = (await client.get(f"/api/v1/searches/{search_id}/results")).json()
        assert restored == result


def test_old_stored_ten_plus_ten_and_records_without_trace_are_read_only(tmp_path):
    app = build_fixture(tmp_path)
    repository = app.state.search_service.repository
    old = SearchRead(
        id=uuid4(), query="old graph attention", top_k=30, status=SearchStatus.COMPLETED,
        provider_summary={}, created_at="2026-08-11T00:00:00Z",
        execution_trace={"p15r_final_ranker": {"policy": "p23_fixed_top10",
            "additional_candidates": [p.model_dump(mode="json") for p in _candidates()[10:]]}},
    )
    repository.save(old, _candidates()[:10])
    stored = repository.get(old.id).model_dump_json()
    result = app.state.search_service.results(old.id)
    assert len(result.items) == len(result.additional_items) == 10
    assert len(repository.all_results(old.id)) == 20
    assert repository.get(old.id).model_dump_json() == stored
    legacy = old.model_copy(update={"id": uuid4(), "execution_trace": None})
    repository.save(legacy, _candidates()[:3])
    assert len(repository.all_results(legacy.id)) == 3
    assert app.state.search_service.results(legacy.id).additional_items == []


@pytest.mark.asyncio
async def test_fallback_progress_reports_no_model_rank_and_keeps_results_usable(tmp_path):
    app = build_fixture(tmp_path)
    service = app.state.search_service
    service.p15_final_ranker.client = None
    progress = []
    search = await service.search(
        CreateSearch(query="graph attention", top_k=20, competition_mode=True),
        progress=lambda *event: progress.append(event),
    )
    assert search.status is SearchStatus.COMPLETED
    final_stage = [event for event in progress if event[0] == "flash_ranker"][-1]
    assert "模型精排未完成" in final_stage[2]
    assert len(service.results(search.id).additional_items) == 80
