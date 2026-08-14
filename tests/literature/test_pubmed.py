import asyncio
import json
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.pubmed import PubMedSource
from paper_search.literature.sources import LiteratureQuery, LiteratureSourceError
from paper_search.orchestration.budget import ApiCallLedger, AsyncRateGate

FIXTURES = Path(__file__).parents[1] / "fixtures"


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


class BlockingFakeClock(FakeClock):
    def __init__(self) -> None:
        super().__init__()
        self.sleep_started = asyncio.Event()
        self.release_sleep = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        self.sleep_started.set()
        await self.release_sleep.wait()
        self.now += seconds


def _fixture(name: str) -> dict[str, object]:
    return json.loads((FIXTURES / name).read_text())


@pytest.mark.asyncio
async def test_pubmed_search_normalizes_esearch_and_esummary_metadata() -> None:
    esearch = _fixture("pubmed_esearch.json")
    esummary = _fixture("pubmed_esummary.json")

    def handler(request: httpx.Request) -> httpx.Response:
        common = {
            "db": "pubmed",
            "retmode": "json",
            "tool": "test-tool",
            "email": "test@example.com",
            "api_key": "test-key",
        }
        for name, value in common.items():
            assert request.url.params[name] == value
        if request.url.path.endswith("esearch.fcgi"):
            assert request.url.params["retmax"] == "100"
            assert request.url.params["term"] == "clinical depression"
            return httpx.Response(200, json=esearch)
        assert request.url.path.endswith("esummary.fcgi")
        assert request.url.params["id"] == "12345678"
        return httpx.Response(200, json=esummary)

    settings = Settings(ncbi_tool="test-tool", ncbi_email="test@example.com", ncbi_api_key="test-key")
    ledger = ApiCallLedger(2)
    papers = await PubMedSource(
        settings, transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    ).search(LiteratureQuery(query="clinical depression", limit=120), ledger=ledger)

    assert ledger.used == 2
    assert len(papers) == 1
    assert papers[0].provider == "pubmed"
    assert papers[0].provider_work_id == "12345678"
    assert papers[0].pmid == "12345678"
    assert papers[0].doi == "10.1000/example.pubmed"
    assert papers[0].title == "Clinical depression treatment outcomes"
    assert papers[0].authors == ("Alice Example", "Bob Johnson")
    assert papers[0].year == 2024
    assert papers[0].venue == "J Example Med"
    assert papers[0].abstract is None
    assert papers[0].source_url == "https://pubmed.ncbi.nlm.nih.gov/12345678/"


@pytest.mark.asyncio
async def test_pubmed_does_not_send_esummary_after_esearch_exhausts_budget() -> None:
    esearch = _fixture("pubmed_esearch.json")
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        return httpx.Response(200, json=esearch)

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"), ledger=ApiCallLedger(1))

    assert raised.value.code == "API_BUDGET_EXHAUSTED"
    assert paths == ["/entrez/eutils/esearch.fcgi"]


@pytest.mark.asyncio
async def test_pubmed_returns_empty_after_esearch_without_ids() -> None:
    requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    ledger = ApiCallLedger(2)
    papers = await PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    ).search(LiteratureQuery(query="clinical depression"), ledger=ledger)

    assert papers == []
    assert requests == ledger.used == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ncbi_api_key", "minimum_interval"),
    [(None, 1 / 3), ("test-key", 0.1)],
)
async def test_pubmed_spaces_serial_request_starts_with_configured_rate_limit(
    ncbi_api_key: str | None, minimum_interval: float
) -> None:
    clock = FakeClock()
    starts: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json={"esearchresult": {"idlist": []}})
        raise AssertionError("empty ESearch results must not request ESummary")

    source = PubMedSource(
        Settings(ncbi_api_key=ncbi_api_key),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(minimum_interval, monotonic=clock.monotonic, sleep=clock.sleep),
    )
    await source.search(LiteratureQuery(query="first"))
    await source.search(LiteratureQuery(query="second"))

    assert starts[1] - starts[0] >= minimum_interval


@pytest.mark.asyncio
async def test_pubmed_spaces_concurrent_same_instance_request_starts() -> None:
    clock = BlockingFakeClock()
    starts: list[float] = []
    first_outbound = asyncio.Event()
    release_first = asyncio.Event()

    async def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        if len(starts) == 1:
            first_outbound.set()
            await release_first.wait()
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    source = PubMedSource(
        Settings(),
        transport=httpx.MockTransport(handler),
        rate_gate=AsyncRateGate(1 / 3, monotonic=clock.monotonic, sleep=clock.sleep),
    )
    first = asyncio.create_task(source.search(LiteratureQuery(query="first")))
    await first_outbound.wait()
    second = asyncio.create_task(source.search(LiteratureQuery(query="second")))
    await clock.sleep_started.wait()

    assert not first.done()
    clock.release_sleep.set()
    release_first.set()
    await asyncio.gather(first, second)

    assert starts[1] - starts[0] >= 1 / 3


@pytest.mark.asyncio
async def test_pubmed_cancellation_during_rate_wait_does_not_reserve_budget() -> None:
    outbound_requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal outbound_requests
        outbound_requests += 1
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    source = PubMedSource(Settings(), transport=httpx.MockTransport(handler))
    await source.search(LiteratureQuery(query="first"), ledger=ApiCallLedger(1))
    second_ledger = ApiCallLedger(1)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(source.search(LiteratureQuery(query="second"), ledger=second_ledger), 0.01)

    assert second_ledger.used == 0
    assert outbound_requests == 1


@pytest.mark.asyncio
async def test_pubmed_budget_rejection_does_not_start_rate_limit_window() -> None:
    clock = FakeClock()
    starts: list[float] = []
    exhausted_ledger = ApiCallLedger(1)
    await exhausted_ledger.reserve()

    def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        return httpx.Response(200, json={"esearchresult": {"idlist": []}})

    gate = AsyncRateGate(1 / 3, monotonic=clock.monotonic, sleep=clock.sleep)
    source = PubMedSource(Settings(), transport=httpx.MockTransport(handler), rate_gate=gate)
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="first"), ledger=exhausted_ledger)

    assert raised.value.code == "API_BUDGET_EXHAUSTED"
    await source.search(LiteratureQuery(query="second"), ledger=ApiCallLedger(1))
    assert starts == [0.0]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"not-json", b"[]", b"{}", b'{"esearchresult": []}'])
async def test_pubmed_rejects_malformed_esearch_responses(body: bytes) -> None:
    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_key", ["ERROR", "Error", "error"])
async def test_pubmed_rejects_esearch_error_envelopes(error_key: str) -> None:
    source = PubMedSource(
        Settings(),
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"esearchresult": {"idlist": [], error_key: "bad"}})
        ),
        rate_gate=AsyncRateGate(0.0),
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_pubmed_rejects_malformed_esummary_responses() -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(200, content=b"[]")

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
@pytest.mark.parametrize("error_key", ["ERROR", "Error", "error"])
async def test_pubmed_rejects_esummary_error_envelope(error_key: str) -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(200, json={"result": {"uids": [], error_key: "bad"}})

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_pubmed_keeps_missing_optional_esummary_metadata_missing() -> None:
    esearch = _fixture("pubmed_esearch.json")
    esummary = {
        "result": {
            "uids": ["12345678"],
            "12345678": {
                "uid": "12345678",
                "title": "Sparse PubMed record",
                "pubdate": "in press",
            },
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=esearch if request.url.path.endswith("esearch.fcgi") else esummary
        )

    paper = (
        await PubMedSource(
            Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
        ).search(LiteratureQuery(query="clinical depression"))
    )[0]

    assert paper.authors == ()
    assert paper.doi is None
    assert paper.year is None
    assert paper.venue is None


@pytest.mark.asyncio
async def test_pubmed_rejects_esummary_with_non_string_uids() -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(200, json={"result": {"uids": [12345678]}})

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_pubmed_rejects_esummary_without_a_record_for_each_uid() -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(200, json={"result": {"uids": ["12345678"]}})

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
@pytest.mark.parametrize("record_uid", [12345678, "87654321"])
async def test_pubmed_rejects_esummary_record_with_invalid_or_mismatched_uid(
    record_uid: int | str,
) -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(
            200,
            json={
                "result": {
                    "uids": ["12345678"],
                    "12345678": {"uid": record_uid, "title": "Wrong record"},
                }
            },
        )

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_pubmed_rejects_esummary_record_without_uid() -> None:
    esearch = _fixture("pubmed_esearch.json")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("esearch.fcgi"):
            return httpx.Response(200, json=esearch)
        return httpx.Response(
            200,
            json={
                "result": {
                    "uids": ["12345678"],
                    "12345678": {"title": "Record without UID"},
                }
            },
        )

    source = PubMedSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="clinical depression"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"
