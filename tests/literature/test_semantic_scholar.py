import json
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.semantic_scholar import SemanticScholarSource
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger, AsyncRateGate

FIXTURES = Path(__file__).parents[1] / "fixtures"
FIELDS = (
    "paperId,corpusId,externalIds,title,authors,year,venue,abstract,url,"
    "openAccessPdf,citationCount,publicationVenue"
)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


def test_authenticated_semantic_scholar_uses_conservative_rate_gate() -> None:
    source = SemanticScholarSource(
        Settings(semantic_scholar_api_key="test-secret")
    )

    assert source.rate_gate.min_interval_seconds == 2.0


@pytest.mark.asyncio
async def test_semantic_scholar_normalizes_stable_ids() -> None:
    payload = json.loads((FIXTURES / "semantic_scholar.json").read_text())

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["query"] == "graph attention"
        assert request.url.params["limit"] == "100"
        assert request.url.params["fields"] == FIELDS
        return httpx.Response(200, json=payload)

    ledger = ApiCallLedger(1)
    papers = await SemanticScholarSource(Settings(), transport=httpx.MockTransport(handler)).search(
        LiteratureQuery(query="graph attention", limit=120), ledger=ledger
    )

    assert papers[0].provider == "semantic_scholar"
    assert papers[0].provider_work_id == "CorpusID:123"
    assert papers[0].doi == "10.1000/example"
    assert papers[0].arxiv_id == "1710.10903"
    assert papers[0].authors == ("Petar Velickovic", "Guillem Cucurull")
    assert papers[0].abstract == "Graph attention networks learn over graph-structured data."
    assert papers[0].source_url == "https://www.semanticscholar.org/paper/PAPER_ID"
    assert papers[0].landing_url == "https://arxiv.org/pdf/1710.10903"
    assert papers[0].citation_count == 321
    assert ledger.used == 1


@pytest.mark.asyncio
async def test_semantic_scholar_title_match_uses_single_match_endpoint() -> None:
    payload = json.loads((FIXTURES / "semantic_scholar.json").read_text())["data"][0]

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith("/paper/search/match")
        assert request.url.params["query"] == "Graph Attention Networks"
        assert "limit" not in request.url.params
        return httpx.Response(200, json=payload)

    source = SemanticScholarSource(Settings(), transport=httpx.MockTransport(handler))
    papers = await source.search(
        LiteratureQuery(query="Graph Attention Networks", title_match=True)
    )

    assert [paper.arxiv_id for paper in papers] == ["1710.10903"]


@pytest.mark.asyncio
async def test_semantic_scholar_missing_title_match_returns_empty() -> None:
    source = SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(lambda _: httpx.Response(404, json={"error": "not found"})),
    )

    papers = await source.search(LiteratureQuery(query="No such title", title_match=True))

    assert papers == []


@pytest.mark.asyncio
async def test_semantic_scholar_keeps_missing_optional_metadata_missing() -> None:
    payload = json.loads((FIXTURES / "semantic_scholar.json").read_text())

    source = SemanticScholarSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=payload))
    )
    paper = (await source.search(LiteratureQuery(query="graph attention")))[1]

    assert paper.provider_work_id == "MISSING_OPTIONALS"
    assert paper.authors == ()
    assert paper.year is None
    assert paper.venue is None
    assert paper.abstract is None
    assert paper.doi is None
    assert paper.arxiv_id is None
    assert paper.landing_url is None


@pytest.mark.asyncio
async def test_semantic_scholar_retries_one_rate_limit_and_reserves_each_attempt() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429 if attempts == 1 else 200, json={"data": []})

    ledger = ApiCallLedger(max_calls=2)
    await SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0.0),
        retry_backoff_seconds=0.0,
    ).search(LiteratureQuery(query="graph attention"), ledger=ledger)

    assert attempts == ledger.used == 2


@pytest.mark.asyncio
async def test_authenticated_semantic_scholar_allows_third_bounded_attempt() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429 if attempts < 3 else 200,
            json={"data": []},
        )

    ledger = ApiCallLedger(max_calls=3)
    await SemanticScholarSource(
        Settings(semantic_scholar_api_key="test-secret"),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0.0),
        retry_backoff_seconds=0.0,
    ).search(LiteratureQuery(query="graph attention"), ledger=ledger)

    assert attempts == ledger.used == 3


@pytest.mark.asyncio
async def test_semantic_scholar_backs_off_after_rate_limits() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            429 if attempts < 3 else 200,
            json={"data": []},
        )

    async def record_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    await SemanticScholarSource(
        Settings(semantic_scholar_api_key="test-secret"),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(0.0),
        retry_backoff_seconds=2.0,
        sleep=record_sleep,
    ).search(LiteratureQuery(query="graph attention"))

    assert sleeps == [2.0, 4.0]


@pytest.mark.asyncio
async def test_semantic_scholar_does_not_retry_after_budget_is_exhausted() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, json={"data": []})

    with pytest.raises(LiteratureSourceError, match="API_BUDGET_EXHAUSTED") as raised:
        await SemanticScholarSource(
            Settings(),
            transport=httpx.MockTransport(handler),
            rate_gate=AsyncRateGate(0.0),
            retry_backoff_seconds=0.0,
        ).search(LiteratureQuery(query="graph attention"), ledger=ApiCallLedger(max_calls=1))

    assert attempts == 1
    assert raised.value.code == "API_BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_semantic_scholar_replaces_query_hyphens_and_sends_optional_api_key() -> None:
    api_key = "test-secret"

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["query"] == "in context learning"
        assert request.headers["x-api-key"] == api_key
        return httpx.Response(200, json={"data": []})

    await SemanticScholarSource(
        Settings(semantic_scholar_api_key=api_key), transport=httpx.MockTransport(handler)
    ).search(LiteratureQuery(query="in-context learning"))


@pytest.mark.asyncio
async def test_semantic_scholar_key_spaces_requests_at_one_per_second() -> None:
    clock = FakeClock()
    gate = AsyncRateGate(1.0, monotonic=clock.monotonic, sleep=clock.sleep)
    starts: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        return httpx.Response(200, json={"data": []})

    source = SemanticScholarSource(
        Settings(semantic_scholar_api_key="test-secret"),
        transport=httpx.MockTransport(handler),
        rate_gate=gate,
    )
    await source.search(LiteratureQuery(query="graph attention"))
    await source.search(LiteratureQuery(query="transformer"))

    assert starts == [0.0, 1.0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        pytest.param(b"not-json", id="invalid_json"),
        pytest.param(b"[]", id="top_level_not_object"),
        pytest.param(b"{}", id="missing_data"),
        pytest.param(b'{"data": {}}', id="data_not_list"),
    ],
)
async def test_semantic_scholar_rejects_malformed_success_responses(body: bytes) -> None:
    source = SemanticScholarSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="graph attention"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_semantic_scholar_classifies_embedded_rate_limit() -> None:
    source = SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={"code": "429", "message": "Too Many Requests"},
            )
        ),
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="graph attention"))

    assert raised.value.code == "SOURCE_UNAVAILABLE"


@pytest.mark.asyncio
async def test_semantic_scholar_accepts_zero_result_payload_without_data() -> None:
    source = SemanticScholarSource(
        Settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={"total": 0, "offset": 0},
            )
        ),
    )

    assert await source.search(LiteratureQuery(query="no matching paper")) == []
