import asyncio
import json
from uuid import UUID

import httpx
import pytest

from paper_search.citations.desktop import DesktopCitations, citation_request
from paper_search.citations.models import RelationType
from paper_search.config import Settings
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
from paper_search.planning.planner import QueryPlanner
from tests.ranking.test_pre_ranker import candidate

pytestmark = pytest.mark.asyncio


def seed(i):
    return candidate(title=f"Study {i}").model_copy(
        update={
            "id": UUID(int=i),
            "doi": f"10.1000/{i}",
            "openalex_id": f"W{i}",
        }
    )


def batch(handler, direction=RelationType.REFERENCES):
    transport = httpx.MockTransport(handler)
    settings = Settings()
    return DesktopCitations(
        [SemanticScholarSource(settings, transport=transport), OpenAlexSource(settings, transport=transport)],
        direction,
    )


async def test_batch_maps_by_identity_and_only_retries_gaps():
    async def handler(req):
        if req.method == "POST":
            assert len(json.loads(req.content)["ids"]) == 3
            return httpx.Response(
                200,
                json=[
                    {
                        "externalIds": {"DOI": "10.1000/2"},
                        "title": "Study 2",
                        "year": 2024,
                        "references": [{"paperId": "abc", "title": "Correct", "url": "https://test.org"}],
                    },
                    None,
                    {"externalIds": {"DOI": "10.1000/3"}, "title": "Wrong", "references": []},
                ],
            )
        assert req.url.params["filter"] in {"cited_by:W1", "cited_by:W3"}
        if req.url.params["filter"].endswith("3"):
            await asyncio.sleep(5)
        return httpx.Response(200, json={"results": []})

    job = batch(handler)
    await job.fetch([seed(1), seed(2), seed(3)], timeout=0.3)
    assert job.results[seed(2).id][0].title == "Correct"
    assert job.results[seed(1).id] == []
    assert seed(3).id not in job.results
    assert any(r["status"] == "timeout" for r in job.requests)


async def test_throttle_switches_source_once():
    async def handler(req):
        if req.method == "POST":
            return httpx.Response(429, headers={"Retry-After": "30"})
        assert req.url.params["filter"] == "cited_by:W1"
        return httpx.Response(200, json={"results": [{"title": "Prior", "id": "https://openalex.org/W9"}]})

    job = batch(handler)
    await job.fetch([seed(1)])
    assert [r["status"] for r in job.requests] == ["429", "200"]
    assert job.results[seed(1).id][0].title == "Prior"


async def test_direction_and_cancel():
    assert citation_request("引用了《Study A》的论文") == ("Study A", RelationType.CITED_BY)
    assert citation_request("references of Study A") == ("Study A", RelationType.REFERENCES)
    assert citation_request("《Study A》的参考文献") == ("Study A", RelationType.REFERENCES)
    entered = asyncio.Event()

    async def handler(req):
        assert req.url.params["filter"] == "cites:W1"
        entered.set()
        await asyncio.sleep(10)

    job = batch(handler, RelationType.CITED_BY)
    task = asyncio.create_task(job.fetch([seed(1)]))
    await asyncio.wait_for(entered.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not job.results and len(job.requests) == 1


@pytest.mark.parametrize(
    "query,key,kind",
    [
        ("papers that cite Graph Networks", "cites:W1", "CITED_BY"),
        ("references of Graph Networks", "cited_by:W1", "REFERENCES"),
    ],
)
async def test_desktop_only_serves_proven_neighbors(query, key, kind):
    from paper_search.literature.search_service import SearchService
    from paper_search.models import CreateSearch
    from paper_search.repository import SearchRepository

    async def handler(req):
        condition = req.url.params["filter"]
        if condition.startswith("title.search:"):
            rows = [
                {"title": "Graph Networks", "id": "https://openalex.org/W1"},
                {"title": "Graph Networks and Trees", "id": "https://openalex.org/W2"},
            ]
        else:
            assert condition == key
            rows = [
                {"title": "A connected work", "id": "https://openalex.org/W3"},
                {"title": "Graph Networks", "id": "https://openalex.org/W1"},
            ]
        return httpx.Response(200, json={"results": rows})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    service = SearchService(SearchRepository(":memory:"), [source], planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query=query, desktop_mode="deep"))
    output = service.results(result.id)
    assert [p.title for p in output.items] == ["A connected work"]
    assert not output.additional_items
    (edge,) = result.execution_trace["citation_relations"]
    assert edge["relation_type"] == kind
    assert edge["related_id"] == str(output.items[0].id)
    assert result.execution_trace["desktop_search"]["citation_top10"] == 1


async def test_citation_no_seed_never_substitutes_similar_titles():
    from paper_search.literature.search_service import SearchService
    from paper_search.models import CreateSearch, SearchStatus
    from paper_search.repository import SearchRepository

    async def handler(req):
        assert req.url.params["filter"].startswith("title.search:")
        return httpx.Response(200, json={"results": [{"id": "W7", "title": "A different paper"}]})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    service = SearchService(SearchRepository(":memory:"), [source], planner=QueryPlanner(reference_year=2026))
    result = await service.search(CreateSearch(query="references of Missing Paper", desktop_mode="balanced"))
    assert result.status == SearchStatus.FAILED
    assert result.execution_trace["citation_failures"] == ["seed_not_found"]
    assert not service.results(result.id).items


async def test_cooldown_applies_to_following_requests():
    from paper_search.orchestration.budget import AsyncRateGate

    delays = []

    async def sleep(seconds):
        delays.append(seconds)

    gate = AsyncRateGate(2, monotonic=lambda: 100, sleep=sleep)
    await gate.wait()
    gate.defer(12)
    await gate.wait()
    assert delays == [12]


async def test_reject_unknown_year_with_requested_date_and_ignore_stale_seed():
    from paper_search.literature.sources import SourcePaper
    from paper_search.orchestration.models import SearchExecution, StopReason
    from tests.ranking.test_pre_ranker import intent_for

    job = DesktopCitations([], RelationType.CITED_BY)
    execution = SearchExecution(
        candidates=(seed(1),), rounds=(), api_calls=1, elapsed_ms=1, stop_reason=StopReason.COMPLETE
    )
    job.results = {
        seed(i).id: [
            SourcePaper(
                "openalex",
                f"W{j}",
                f"Title {j}",
                (),
                year,
                None,
                None,
                None,
                f"https://openalex.org/W{j}",
                openalex_id=f"W{j}",
            )
            for j, year in entries
        ]
        for i, entries in [(1, [(3, None), (4, 2018), (5, 2025)]), (2, [(6, 2017)])]
    }
    result = job.merge(execution, [seed(1)], intent_for("before 2020", year_to=2019), explicit=True)
    assert [p.title for p in result.candidates] == ["Title 4"]
    assert {r.seed_id for r in result.citation_relations} == {seed(1).id}


async def test_batch_without_openalex_uses_remaining_time_for_unresolved_identifier():
    seen = []

    async def handler(req):
        seen.append(json.loads(req.content)["ids"])
        if len(seen) == 1:
            return httpx.Response(200, json=[None])
        return httpx.Response(
            200,
            json=[
                {"externalIds": {"DOI": "10.1000/1"}, "title": "Study 1", "references": []},
            ],
        )

    source = SemanticScholarSource(Settings(), transport=httpx.MockTransport(handler))
    job = DesktopCitations([source], RelationType.REFERENCES)
    await job.fetch([seed(1).model_copy(update={"arxiv_id": "2210.12345"})])
    assert seen == [["ARXIV:2210.12345"], ["DOI:10.1000/1"]]
    assert job.results[seed(1).id] == []


async def test_slow_reference_batch_leaves_time_for_verified_fallback():
    stopped = asyncio.Event()

    async def handler(req):
        if req.method == "POST":
            try:
                await asyncio.sleep(2)
            finally:
                stopped.set()
        assert req.url.params["filter"] == "cited_by:W1"
        return httpx.Response(200, json={"results": [{"title": "Prior", "id": "https://openalex.org/W9"}]})

    job = batch(handler)
    await job.fetch([seed(1)], timeout=0.35)
    assert job.results[seed(1).id][0].title == "Prior"
    assert stopped.is_set()
    assert [r["status"] for r in job.requests] == ["cancelled", "200"]


async def test_successful_batch_does_not_duplicate_requests():
    async def handler(req):
        assert req.method == "POST"
        return httpx.Response(200, json=[{
            "externalIds": {"DOI": "10.1000/1"}, "title": "Study 1", "year": 2024,
            "references": [{"title": "Correct", "paperId": "ref", "url": "https://test.org"}],
        }])

    job = batch(handler)
    await job.fetch([seed(1)])
    assert job.results[seed(1).id][0].title == "Correct"
    assert len(job.requests) == 1
