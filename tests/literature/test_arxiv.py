import asyncio
from datetime import date
from pathlib import Path

import httpx
import pytest

from paper_search.config import Settings
from paper_search.literature.providers.arxiv import ArxivSource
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


@pytest.mark.asyncio
async def test_arxiv_normalizes_atom_entry() -> None:
    payload = (FIXTURES / "arxiv.xml").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == "all:attention is all you need"
        assert request.url.params["start"] == "0"
        assert request.url.params["max_results"] == "100"
        assert request.url.params["sortBy"] == "relevance"
        return httpx.Response(200, content=payload)

    ledger = ApiCallLedger(1)
    papers = await ArxivSource(Settings(), transport=httpx.MockTransport(handler)).search(
        LiteratureQuery(query="attention is all you need", limit=120), ledger=ledger
    )

    assert papers[0].provider == "arxiv"
    assert papers[0].provider_work_id == "1706.03762"
    assert papers[0].arxiv_id == "1706.03762"
    assert papers[0].doi == "10.48550/arxiv.1706.03762"
    assert papers[0].authors == ("Ashish Vaswani", "Noam Shazeer")
    assert papers[0].source_url == "https://arxiv.org/abs/1706.03762"
    assert papers[0].abstract.startswith("The dominant sequence")
    assert papers[0].venue == "NeurIPS 2017"
    assert papers[0].year == 2017
    assert ledger.used == 1


@pytest.mark.asyncio
async def test_arxiv_uses_valid_lower_bound_for_cutoff_filter() -> None:
    payload = (FIXTURES / "arxiv.xml").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["search_query"] == (
            "all:attention AND submittedDate:[199001010000 TO 202412310000]"
        )
        return httpx.Response(200, content=payload)

    await ArxivSource(
        Settings(),
        transport=httpx.MockTransport(handler),
    ).search(
        LiteratureQuery(
            query="attention",
            published_before=date(2024, 12, 31),
        )
    )


@pytest.mark.asyncio
async def test_arxiv_normalizes_versioned_id_without_changing_source_url() -> None:
    payload = (FIXTURES / "arxiv.xml").read_bytes()
    source = ArxivSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, content=payload))
    )

    paper = (await source.search(LiteratureQuery(query="attention")))[1]

    assert paper.provider_work_id == "1234.56789"
    assert paper.arxiv_id == "1234.56789"
    assert paper.source_url == "https://arxiv.org/abs/1234.56789v3"
    assert paper.doi is None
    assert paper.authors == ()
    assert paper.abstract is None


@pytest.mark.asyncio
async def test_arxiv_batch_lookup_hydrates_serper_ids() -> None:
    payload = (FIXTURES / "arxiv.xml").read_bytes()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["id_list"] == "1706.03762,1234.56789"
        assert request.url.params["max_results"] == "2"
        return httpx.Response(200, content=payload)

    papers = await ArxivSource(
        Settings(),
        transport=httpx.MockTransport(handler),
    ).lookup_ids(
        ("1706.03762", "1234.56789"),
        ledger=ApiCallLedger(1),
    )

    assert [paper.arxiv_id for paper in papers] == [
        "1706.03762",
        "1234.56789",
    ]
    assert papers[0].abstract is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"<feed", b"<entry />"])
async def test_arxiv_rejects_malformed_xml_or_invalid_envelope(body: bytes) -> None:
    source = ArxivSource(
        Settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body))
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="attention"))

    assert raised.value.code == "INVALID_PROVIDER_RESPONSE"


@pytest.mark.asyncio
async def test_arxiv_spaces_request_starts_with_injected_clock() -> None:
    clock = FakeClock()
    gate = AsyncRateGate(3.0, monotonic=clock.monotonic, sleep=clock.sleep)
    starts: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom" />')

    source = ArxivSource(Settings(), transport=httpx.MockTransport(handler), rate_gate=gate)
    await source.search(LiteratureQuery(query="attention"))
    await source.search(LiteratureQuery(query="transformer"))

    assert starts[1] - starts[0] >= 3.0


@pytest.mark.asyncio
async def test_arxiv_spaces_concurrent_search_request_starts_with_injected_clock() -> None:
    clock = BlockingFakeClock()
    gate = AsyncRateGate(3.0, monotonic=clock.monotonic, sleep=clock.sleep)
    starts: list[float] = []
    first_outbound = asyncio.Event()
    release_first = asyncio.Event()

    async def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        if len(starts) == 1:
            first_outbound.set()
            await release_first.wait()
        return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom" />')

    source = ArxivSource(Settings(), transport=httpx.MockTransport(handler), rate_gate=gate)
    first = asyncio.create_task(source.search(LiteratureQuery(query="attention")))
    await first_outbound.wait()
    second = asyncio.create_task(source.search(LiteratureQuery(query="transformer")))
    await clock.sleep_started.wait()

    assert not first.done()
    clock.release_sleep.set()
    release_first.set()
    await asyncio.gather(first, second)

    assert starts[1] - starts[0] >= 3.0


@pytest.mark.asyncio
async def test_arxiv_cancellation_during_rate_wait_does_not_reserve_new_ledger() -> None:
    outbound_requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal outbound_requests
        outbound_requests += 1
        return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom" />')

    source = ArxivSource(Settings(), transport=httpx.MockTransport(handler))
    await source.search(LiteratureQuery(query="attention"), ledger=ApiCallLedger(1))
    second_ledger = ApiCallLedger(1)

    with pytest.raises(TimeoutError):
        await asyncio.wait_for(
            source.search(LiteratureQuery(query="transformer"), ledger=second_ledger), timeout=0.01
        )

    assert second_ledger.used == 0
    assert outbound_requests == 1


@pytest.mark.asyncio
async def test_arxiv_budget_exhaustion_does_not_send_a_request() -> None:
    outbound_requests = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal outbound_requests
        outbound_requests += 1
        return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom" />')

    source = ArxivSource(Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0))

    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="attention"), ledger=ApiCallLedger(0))

    assert raised.value.code == "API_BUDGET_EXHAUSTED"
    assert outbound_requests == 0


@pytest.mark.asyncio
async def test_arxiv_budget_rejection_does_not_start_rate_limit_window() -> None:
    clock = FakeClock()
    gate = AsyncRateGate(3.0, monotonic=clock.monotonic, sleep=clock.sleep)
    starts: list[float] = []
    exhausted_ledger = ApiCallLedger(1)
    await exhausted_ledger.reserve()

    def handler(_: httpx.Request) -> httpx.Response:
        starts.append(clock.monotonic())
        return httpx.Response(200, content=b'<feed xmlns="http://www.w3.org/2005/Atom" />')

    source = ArxivSource(Settings(), transport=httpx.MockTransport(handler), rate_gate=gate)
    with pytest.raises(LiteratureSourceError) as raised:
        await source.search(LiteratureQuery(query="attention"), ledger=exhausted_ledger)
    assert raised.value.code == "API_BUDGET_EXHAUSTED"
    assert starts == []

    await source.search(LiteratureQuery(query="transformer"), ledger=ApiCallLedger(1))

    assert starts == [0.0]


@pytest.mark.asyncio
async def test_arxiv_retries_one_server_error_and_reserves_each_request() -> None:
    attempts = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(
            500 if attempts == 1 else 200,
            content=b'<feed xmlns="http://www.w3.org/2005/Atom" />',
        )

    ledger = ApiCallLedger(2)
    source = ArxivSource(
        Settings(), transport=httpx.MockTransport(handler), rate_gate=AsyncRateGate(0.0)
    )
    await source.search(LiteratureQuery(query="attention"), ledger=ledger)

    assert attempts == ledger.used == 2
