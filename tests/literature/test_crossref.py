import json
from datetime import date
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.crossref import CrossrefSource
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger

FIXTURES = Path(__file__).parents[1] / "fixtures"


@pytest.mark.asyncio
async def test_crossref_preserves_provider_identity_and_doi() -> None:
    payload = json.loads((FIXTURES / "crossref.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["query.bibliographic"] == "multimodal depression"
        return httpx.Response(200, json=payload)

    source = CrossrefSource(Settings(), transport=httpx.MockTransport(handler))
    papers = await source.search(LiteratureQuery(query="multimodal depression", limit=10))

    assert papers[0].provider == "crossref"
    assert papers[0].provider_work_id == "10.1000/EXAMPLE"
    assert papers[0].doi == "10.1000/example"
    assert papers[0].source_url == "https://doi.org/10.1000/example"
    assert papers[0].abstract == "Speech and text are fused for depression detection."
    assert papers[0].license == "cc-by"


@pytest.mark.asyncio
async def test_crossref_receives_explicit_author_and_venue_queries() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["query.container-title"] == "Neurocomputing"
        assert request.url.params["query.author"] == "Ada Lovelace"
        assert request.url.params["filter"] == "type:journal-article"
        return httpx.Response(200, json={"message": {"items": []}})

    await CrossrefSource(
        Settings(), transport=httpx.MockTransport(handler)
    ).search(
        LiteratureQuery(
            query="multimodal emotion recognition",
            authors=("Ada Lovelace",),
            venues=("Neurocomputing",),
            publication_types=("journal",),
        )
    )


@pytest.mark.asyncio
async def test_crossref_uses_exact_evaluation_publication_cutoff() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["filter"] == "until-pub-date:2024-10-01"
        return httpx.Response(200, json={"message": {"items": []}})

    await CrossrefSource(
        Settings(), transport=httpx.MockTransport(handler)
    ).search(
        LiteratureQuery(
            query="data pruning",
            year_to=2024,
            published_before=date(2024, 10, 1),
        )
    )


@pytest.mark.asyncio
async def test_crossref_retries_one_server_error() -> None:
    payload = json.loads((FIXTURES / "crossref.json").read_text())
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503 if attempts == 1 else 200, json={} if attempts == 1 else payload)

    source = CrossrefSource(Settings(), transport=httpx.MockTransport(handler))
    await source.search(LiteratureQuery(query="multimodal depression"))

    assert attempts == 2


@pytest.mark.asyncio
async def test_crossref_retry_reserves_each_http_attempt() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500 if attempts == 1 else 200, json={"message": {"items": []}})

    ledger = ApiCallLedger(max_calls=2)
    await CrossrefSource(Settings(), transport=httpx.MockTransport(handler)).search(
        LiteratureQuery(query="graph attention"), ledger=ledger
    )

    assert attempts == ledger.used == 2


@pytest.mark.asyncio
async def test_crossref_does_not_retry_after_budget_is_exhausted() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, json={"message": {"items": []}})

    with pytest.raises(LiteratureSourceError, match="API_BUDGET_EXHAUSTED") as raised:
        await CrossrefSource(Settings(), transport=httpx.MockTransport(handler)).search(
            LiteratureQuery(query="graph attention"), ledger=ApiCallLedger(max_calls=1)
        )

    assert attempts == 1
    assert raised.value.code == "API_BUDGET_EXHAUSTED"
