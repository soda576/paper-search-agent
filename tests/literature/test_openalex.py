import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.mark.asyncio
async def test_openalex_preserves_abstract_and_landing_url() -> None:
    payload = json.loads((FIXTURES / "openalex.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search"] == "multimodal depression"
        return httpx.Response(200, json=payload)

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    papers = await source.search(LiteratureQuery(query="multimodal depression", limit=10))

    assert papers[0].provider == "openalex"
    assert papers[0].provider_work_id == "W123"
    assert papers[0].openalex_id == "W123"
    assert papers[0].abstract == "Speech and text evidence"
    assert papers[0].landing_url == "https://example.org/oa"
    assert not hasattr(papers[0], "pdf_url")
    assert papers[0].license == "cc-by"


@pytest.mark.asyncio
async def test_openalex_removes_wildcard_punctuation_from_natural_language_query() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search"] == "Which papers use sparse attention"
        return httpx.Response(200, json={"results": []})

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))

    await source.search(LiteratureQuery(query="Which papers use sparse attention?*"))


@pytest.mark.asyncio
async def test_openalex_sends_optional_api_key() -> None:
    api_key = "openalex-test-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["api_key"] == api_key
        return httpx.Response(200, json={"results": []})

    source = OpenAlexSource(
        Settings(openalex_api_key=api_key),
        transport=httpx.MockTransport(handler),
    )

    await source.search(LiteratureQuery(query="graph attention"))


@pytest.mark.asyncio
async def test_openalex_maps_internal_journal_type_to_article_filter() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["filter"] == "type:article"
        return httpx.Response(200, json={"results": []})

    await OpenAlexSource(
        Settings(), transport=httpx.MockTransport(handler)
    ).search(
        LiteratureQuery(
            query="multimodal emotion recognition",
            publication_types=("journal",),
        )
    )


@pytest.mark.asyncio
async def test_openalex_uses_exact_evaluation_publication_cutoff() -> None:
    seen_filter = None

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen_filter
        seen_filter = request.url.params["filter"]
        return httpx.Response(200, json={"results": []})

    await OpenAlexSource(
        Settings(), transport=httpx.MockTransport(handler)
    ).search(
        LiteratureQuery(
            query="data pruning",
            year_to=2024,
            published_before=date(2024, 10, 1),
        )
    )

    assert seen_filter == "to_publication_date:2024-10-01"


@pytest.mark.asyncio
async def test_openalex_title_match_uses_title_filter_and_citation_sort() -> None:
    payload = json.loads((FIXTURES / "openalex.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert "search" not in request.url.params
        assert request.url.params["filter"] == "title.search:Graph Attention Networks"
        assert request.url.params["sort"] == "cited_by_count:desc"
        return httpx.Response(200, json=payload)

    source = OpenAlexSource(Settings(), transport=httpx.MockTransport(handler))
    await source.search(LiteratureQuery(query="Graph Attention Networks", title_match=True))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("location", "expected"),
    [
        (
            {
                "id": "pmh:oai:arXiv.org:1710.10903",
                "landing_page_url": "http://arxiv.org/abs/1710.10903",
            },
            "1710.10903",
        ),
        (
            {
                "id": "other",
                "landing_page_url": "https://arxiv.org/pdf/1706.03762v7.pdf",
            },
            "1706.03762",
        ),
        (
            {
                "id": "doi:10.48550/arxiv.1810.04805",
                "landing_page_url": "https://doi.org/10.48550/arxiv.1810.04805",
            },
            "1810.04805",
        ),
    ],
)
async def test_openalex_recovers_arxiv_id_from_location(
    location: dict[str, str],
    expected: str,
) -> None:
    payload = json.loads((FIXTURES / "openalex.json").read_text())
    payload["results"][0]["locations"] = [location]
    source = OpenAlexSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )

    paper = (await source.search(LiteratureQuery(query="graph attention")))[0]

    assert paper.arxiv_id == expected


@pytest.mark.asyncio
async def test_openalex_does_not_treat_non_arxiv_pdf_path_as_arxiv_id() -> None:
    payload = json.loads((FIXTURES / "openalex.json").read_text())
    payload["results"][0]["locations"] = [
        {
            "id": "publisher:main",
            "landing_page_url": "https://example.org/article/pdf/main",
        }
    ]
    source = OpenAlexSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )

    paper = (await source.search(LiteratureQuery(query="graph attention")))[0]

    assert paper.arxiv_id is None


@pytest.mark.asyncio
async def test_openalex_normalizes_work_url_with_trailing_slash() -> None:
    payload = json.loads((FIXTURES / "openalex.json").read_text())
    payload["results"][0]["id"] = "https://openalex.org/works/W123/"

    source = OpenAlexSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )
    paper = (await source.search(LiteratureQuery(query="multimodal depression")))[0]

    assert (paper.provider_work_id, paper.openalex_id) == ("W123", "W123")


@pytest.mark.asyncio
async def test_openalex_retry_reserves_each_http_attempt() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500 if attempts == 1 else 200, json={"results": []})

    ledger = ApiCallLedger(max_calls=2)
    await OpenAlexSource(Settings(), transport=httpx.MockTransport(handler)).search(
        LiteratureQuery(query="graph attention"), ledger=ledger
    )

    assert attempts == ledger.used == 2


@pytest.mark.asyncio
async def test_openalex_does_not_retry_after_budget_is_exhausted() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"results": []})

    with pytest.raises(LiteratureSourceError, match="API_BUDGET_EXHAUSTED") as raised:
        await OpenAlexSource(Settings(), transport=httpx.MockTransport(handler)).search(
            LiteratureQuery(query="graph attention"), ledger=ApiCallLedger(max_calls=1)
        )

    assert attempts == 1
    assert raised.value.code == "API_BUDGET_EXHAUSTED"
