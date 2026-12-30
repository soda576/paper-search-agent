import json
from datetime import date

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.serper import SerperSource
from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSourceError,
    SourcePaper,
)
from paper_search.orchestration.budget import ApiCallLedger


class Hydrator:
    async def lookup_ids(self, arxiv_ids, *, ledger=None):
        assert arxiv_ids == ("2309.04564",)
        assert ledger is not None
        await ledger.reserve()
        return [
            SourcePaper(
                provider="arxiv",
                provider_work_id="2309.04564",
                title="A Reliable Paper",
                authors=("Researcher",),
                year=2023,
                venue=None,
                abstract="Hydrated abstract evidence",
                doi=None,
                arxiv_id="2309.04564",
                source_url="https://arxiv.org/abs/2309.04564",
            )
        ]


class FailingHydrator:
    async def lookup_ids(self, arxiv_ids, *, ledger=None):
        raise LiteratureSourceError(
            "SOURCE_UNAVAILABLE",
            "arXiv hydration failed",
        )


@pytest.mark.asyncio
async def test_quick_web_search_requests_one_page_without_blocking_on_hydration() -> None:
    requests = []

    def handler(request):
        payload = json.loads(request.content)
        requests.append(payload)
        return httpx.Response(200, json={"organic": [
            {"title": "A Reliable Paper", "link": "https://arxiv.org/abs/2309.04564v2", "snippet": "2023"},
            {"title": "ACL paper", "link": "https://aclanthology.org/2024.acl-long.10/"},
            *[{"title": "Nonacademic", "link": "https://example.com/news"}] * 6,
        ]})

    source = SerperSource(
        Settings(serper_api_key="test-key", serper_max_pages=5),
        transport=httpx.MockTransport(handler), hydrator=Hydrator(),
    )
    ledger = ApiCallLedger(max_calls=4)
    results = await source.search(LiteratureQuery("a paper", limit=8, quick_web=True), ledger=ledger)
    assert len(requests) == ledger.used == 1
    assert "site:aclanthology.org" in requests[0]["q"]
    assert [paper.title for paper in results] == ["A Reliable Paper", "ACL paper"]
    assert results[0].arxiv_id == "2309.04564" and results[0].year is None


@pytest.mark.asyncio
async def test_serper_uses_academic_sites_and_normalizes_stable_ids() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["X-API-KEY"] == "serper-secret"
        payload = json.loads(request.content)
        assert "site:arxiv.org" in payload["q"]
        assert "before:2024-10-01" in payload["q"]
        assert payload["num"] == 10
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": "A Reliable Paper",
                        "link": "https://arxiv.org/abs/2309.04564v2",
                        "snippet": "Published in 2023.",
                    },
                    {
                        "title": "Publisher Paper",
                        "link": "https://doi.org/10.1000/EXAMPLE",
                    },
                    {
                        "title": "Untrusted Result",
                        "link": "https://example.com/paper",
                    },
                ]
            },
        )

    source = SerperSource(
        Settings(serper_api_key="serper-secret"),
        transport=httpx.MockTransport(handler),
    )
    papers = await source.search(
        LiteratureQuery(
            query="data pruning",
            published_before=date(2024, 10, 1),
            limit=100,
        ),
        ledger=ApiCallLedger(max_calls=1),
    )

    assert len(papers) == 2
    assert papers[0].arxiv_id == "2309.04564"
    assert papers[0].year == 2023
    assert papers[0].abstract is None
    assert papers[1].doi == "10.1000/example"


@pytest.mark.asyncio
async def test_serper_hydrates_arxiv_hits_in_one_batch() -> None:
    source = SerperSource(
        Settings(serper_api_key="serper-secret"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "organic": [
                        {
                            "title": "A Reliable Paper",
                            "link": "https://arxiv.org/abs/2309.04564",
                        }
                    ]
                },
            )
        ),
        hydrator=Hydrator(),
    )
    ledger = ApiCallLedger(2)

    papers = await source.search(
        LiteratureQuery(query="data pruning"),
        ledger=ledger,
    )

    assert len(papers) == 2
    assert papers[1].abstract == "Hydrated abstract evidence"
    assert ledger.used == 2


@pytest.mark.asyncio
async def test_serper_keeps_search_hits_when_optional_hydration_fails() -> None:
    source = SerperSource(
        Settings(serper_api_key="serper-secret"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "organic": [
                        {
                            "title": "A Reliable Paper",
                            "link": "https://arxiv.org/abs/2309.04564",
                        }
                    ]
                },
            )
        ),
        hydrator=FailingHydrator(),
    )

    papers = await source.search(
        LiteratureQuery(query="data pruning"),
        ledger=ApiCallLedger(2),
    )

    assert len(papers) == 1
    assert papers[0].arxiv_id == "2309.04564"
    assert papers[0].abstract is None


@pytest.mark.asyncio
async def test_serper_paginates_until_requested_limit() -> None:
    requested_pages = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requested_pages.append((payload["page"], payload["num"]))
        if payload["page"] == 1:
            return httpx.Response(
                200,
                json={
                    "organic": [
                        {
                            "title": f"Paper {index}",
                            "link": f"https://arxiv.org/abs/2301.{index:05d}",
                        }
                        for index in range(10)
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": f"Paper {index}",
                        "link": f"https://arxiv.org/abs/2302.{index:05d}",
                    }
                    for index in range(5)
                ]
            },
        )

    source = SerperSource(
        Settings(
            serper_api_key="serper-secret",
            serper_max_pages=5,
        ),
        transport=httpx.MockTransport(handler),
    )
    ledger = ApiCallLedger(5)

    papers = await source.search(
        LiteratureQuery(query="multimodal learning", limit=15),
        ledger=ledger,
    )

    assert requested_pages == [(1, 10), (2, 5)]
    assert len(papers) == 15
    assert ledger.used == 2


@pytest.mark.asyncio
async def test_serper_returns_completed_pages_when_budget_is_exhausted() -> None:
    requested_pages = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        requested_pages.append(payload["page"])
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": f"Paper {index}",
                        "link": f"https://arxiv.org/abs/2301.{index:05d}",
                    }
                    for index in range(10)
                ]
            },
        )

    source = SerperSource(
        Settings(
            serper_api_key="serper-secret",
            serper_max_pages=5,
        ),
        transport=httpx.MockTransport(handler),
    )

    papers = await source.search(
        LiteratureQuery(query="multimodal learning", limit=30),
        ledger=ApiCallLedger(1),
    )

    assert requested_pages == [1]
    assert len(papers) == 10


@pytest.mark.asyncio
async def test_serper_retries_one_transient_connection_failure() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("temporary failure", request=request)
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": "Recovered Paper",
                        "link": "https://arxiv.org/abs/2309.04564",
                    }
                ]
            },
        )

    source = SerperSource(
        Settings(serper_api_key="serper-secret"),
        transport=httpx.MockTransport(handler),
    )

    papers = await source.search(
        LiteratureQuery(query="multimodal learning"),
        ledger=ApiCallLedger(1),
    )

    assert attempts == 2
    assert len(papers) == 1


@pytest.mark.asyncio
async def test_serper_keeps_completed_pages_when_a_later_page_fails() -> None:
    attempts_by_page: dict[int, int] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        page = json.loads(request.content)["page"]
        attempts_by_page[page] = attempts_by_page.get(page, 0) + 1
        if page == 2:
            raise httpx.ConnectError("later page failed", request=request)
        return httpx.Response(
            200,
            json={
                "organic": [
                    {
                        "title": f"Paper {index}",
                        "link": f"https://arxiv.org/abs/2301.{index:05d}",
                    }
                    for index in range(10)
                ]
            },
        )

    source = SerperSource(
        Settings(serper_api_key="serper-secret", serper_max_pages=5),
        transport=httpx.MockTransport(handler),
    )

    papers = await source.search(
        LiteratureQuery(query="multimodal learning", limit=30),
        ledger=ApiCallLedger(5),
    )

    assert attempts_by_page == {1: 1, 2: 2}
    assert len(papers) == 10


@pytest.mark.asyncio
async def test_serper_reports_rate_limit_without_leaking_key() -> None:
    source = SerperSource(
        Settings(serper_api_key="serper-secret"),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(429, json={"message": "limited"})
        ),
    )

    with pytest.raises(
        LiteratureSourceError,
        match="SOURCE_RATE_LIMITED",
    ):
        await source.search(LiteratureQuery(query="graph attention"))


def test_serper_requires_explicit_key() -> None:
    with pytest.raises(ValueError, match="SERPER_API_KEY"):
        SerperSource(Settings(serper_api_key=None))
