"""C3: real provider boundaries must enforce the job's absolute deadline offline."""

import asyncio
from uuid import uuid4

import httpx
import pytest

from paper_search.research.budget import BudgetExhausted, BudgetLedger, JobCancelled, JobContext
from paper_search.research.models import ResearchBudget, ResearchDecision
from paper_search.research.providers import (
    OpenAICompatibleEmbeddingProvider,
    OpenAICompatibleResearchModel,
    ProviderFailed,
)
from tests.research.fakes import FakeClock


def context(*, clock=None, seconds=None):
    ledger = BudgetLedger(ResearchBudget(max_elapsed_ms=1000), **({"monotonic": clock} if clock else {}))
    return JobContext(uuid4(), ledger, ledger.now() + (seconds if seconds is not None else 1))


def response(kind, *, truncated=False):
    body = {"data": [{"index": 0, "embedding": [1.0, 0.0]}]} if kind == "embedding" else {
        "choices": [{"finish_reason": "length" if truncated else "stop",
                     "message": {"content": '{"action":"STOP","reason":"fixture"}'}}],
    }
    return httpx.Response(200, json={**body, "usage": {"prompt_tokens": 11, "completion_tokens": 3}})


def provider(kind, transport):
    if kind == "embedding":
        return OpenAICompatibleEmbeddingProvider("https://offline.invalid", "fixture", None,
                                                dimension=2, transport=transport, batch_size=1)
    return OpenAICompatibleResearchModel("https://offline.invalid", "fixture", None,
                                         transport=transport, max_output_tokens=128)


async def invoke(kind, adapter, ctx):
    if kind == "embedding":
        return await adapter.embed(["query"], ctx)
    return await adapter.generate([{"role": "user", "content": "query"}], ResearchDecision, ctx)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
@pytest.mark.parametrize("late", [False, True])
async def test_response_arrival_checks_deadline_and_settles_received_usage(kind, late):
    """Late valid output must not escape; usage already received must not become an estimate."""
    clock = FakeClock()
    ctx = context(clock=clock)
    attempts = []
    ctx.model_attempt_observer = attempts.append

    def respond(request):
        clock.advance(2 if late else 0.5)
        return response(kind)

    adapter = provider(kind, httpx.MockTransport(respond))
    if late:
        with pytest.raises(BudgetExhausted, match="TIME"):
            await invoke(kind, adapter, ctx)
    else:
        result = await invoke(kind, adapter, ctx)
        assert (result.vectors == [[1.0, 0.0]]) if kind == "embedding" else result.output.action == "STOP"
    usage = ctx.ledger.snapshot()
    assert (usage.model_calls, usage.http_requests, usage.input_tokens, usage.output_tokens) == (1, 1, 11, 3)
    assert not usage.token_usage_estimated
    assert usage.corrections == usage.output_recoveries == 0
    if kind == "chat" and late:
        assert attempts[0]["failure"]["category"] == "BUDGET"
        assert attempts[0]["failure"]["code"] == "BUDGET_EXHAUSTED:TIME"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
async def test_hung_request_is_cancelled_by_job_deadline_without_background_work(kind):
    """A per-stage HTTP timeout must not permit an indefinitely waiting request."""
    finished = asyncio.Event()

    async def wait_forever(request):
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    ctx = context(seconds=0.04)
    with pytest.raises(BudgetExhausted, match="TIME"):
        await asyncio.wait_for(invoke(kind, provider(kind, httpx.MockTransport(wait_forever)), ctx), 0.5)
    assert finished.is_set()
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 1
    assert usage.token_usage_estimated
    assert usage.corrections == usage.output_recoveries == 0
    assert ctx.ledger.breakdown()["model_calls"]["reserved"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
@pytest.mark.parametrize("failure", ["http", "cancel"])
async def test_earlier_provider_timeout_and_user_cancel_are_not_job_time(kind, failure):
    async def fail(request):
        if failure == "http":
            raise httpx.ReadTimeout("provider timeout before job deadline", request=request)
        raise asyncio.CancelledError()

    ctx = context()
    expected = ProviderFailed if failure == "http" else asyncio.CancelledError
    with pytest.raises(expected) as raised:
        await invoke(kind, provider(kind, httpx.MockTransport(fail)), ctx)
    if failure == "http":
        assert raised.value.code == ("MODEL_REQUEST_FAILED" if kind == "chat" else "EMBEDDING_REQUEST_FAILED")
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 1
    assert usage.token_usage_estimated
    assert usage.corrections == usage.output_recoveries == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
@pytest.mark.parametrize("blocked", ["time", "cancel", "http_budget"])
async def test_request_blocked_before_send_does_not_consume_model_or_http(kind, blocked):
    def forbidden(request):
        pytest.fail("a blocked request reached the HTTP boundary")

    clock = FakeClock()
    ctx = context(clock=clock)
    if blocked == "time":
        clock.advance(2)
    elif blocked == "cancel":
        ctx.cancel_requested = lambda: True
    else:
        ctx.ledger.usage.http_requests = ctx.ledger.budget.max_http_requests
    before = ctx.ledger.snapshot()
    with pytest.raises(JobCancelled if blocked == "cancel" else BudgetExhausted):
        await invoke(kind, provider(kind, httpx.MockTransport(forbidden)), ctx)
    after = ctx.ledger.snapshot()
    assert (after.model_calls, after.http_requests, after.input_tokens, after.output_tokens) == (
        before.model_calls, before.http_requests, before.input_tokens, before.output_tokens)
    assert ctx.ledger.breakdown()["model_calls"]["reserved"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("late_response", ["truncated", "malformed", "http_error"])
async def test_expired_chat_response_cannot_start_output_recovery(late_response):
    clock = FakeClock()
    ctx = context(clock=clock)

    def respond(request):
        clock.advance(2)
        if late_response == "malformed":
            return httpx.Response(200, content=b"bad JSON")
        if late_response == "http_error":
            return httpx.Response(503, json={"error": "unavailable"})
        return response("chat", truncated=True)

    with pytest.raises(BudgetExhausted, match="TIME"):
        await invoke("chat", provider("chat", httpx.MockTransport(respond)), ctx)
    assert ctx.ledger.snapshot().model_calls == ctx.ledger.snapshot().http_requests == 1
    assert ctx.ledger.snapshot().output_recoveries == 0


@pytest.mark.asyncio
async def test_later_embedding_batch_gets_only_remaining_job_time():
    clock = FakeClock()
    ctx = context(clock=clock)
    finished = asyncio.Event()
    sends = []

    async def respond(request):
        sends.append(request)
        if len(sends) == 1:
            clock.advance(0.97)
            return response("embedding")
        try:
            await asyncio.Event().wait()
        finally:
            finished.set()

    adapter = provider("embedding", httpx.MockTransport(respond))
    with pytest.raises(BudgetExhausted, match="TIME"):
        await asyncio.wait_for(adapter.embed(["one", "two", "never"], ctx), 0.5)
    assert finished.is_set()
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 2
    assert usage.input_tokens > 11 and usage.output_tokens == 3
    assert usage.token_usage_estimated


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
async def test_deadline_does_not_close_the_injected_shared_transport(kind):
    class SharedTransport(httpx.MockTransport):
        closes = 0

        async def aclose(self):
            self.closes += 1

    clock = FakeClock()
    ctx = context(clock=clock)

    def respond(request):
        clock.advance(2)
        return response(kind)

    transport = SharedTransport(respond)
    with pytest.raises(BudgetExhausted, match="TIME"):
        await invoke(kind, provider(kind, transport), ctx)
    assert transport.closes == 0
    # The pool remains usable for another independent job.
    assert await invoke(kind, provider(kind, transport), context()) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
async def test_http_timeout_arriving_after_job_deadline_is_time(kind):
    """A late HTTP exception must not hide the earlier absolute job deadline."""
    clock = FakeClock()
    ctx = context(clock=clock)

    def fail_late(request):
        clock.advance(2)
        raise httpx.ReadTimeout("late transport timeout", request=request)

    with pytest.raises(BudgetExhausted, match="TIME"):
        await invoke(kind, provider(kind, httpx.MockTransport(fail_late)), ctx)
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 1
    assert usage.token_usage_estimated


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["chat", "embedding"])
async def test_deadline_closes_response_body_stream_once(kind):
    class WaitingBody(httpx.AsyncByteStream):
        closes = 0
        stopped = False

        async def __aiter__(self):
            try:
                yield b" "
                await asyncio.Event().wait()
            finally:
                self.stopped = True

        async def aclose(self):
            self.closes += 1

    body = WaitingBody()
    transport = httpx.MockTransport(lambda r: httpx.Response(200, stream=body))
    ctx = context(seconds=0.04)
    with pytest.raises(BudgetExhausted, match="TIME"):
        await asyncio.wait_for(invoke(kind, provider(kind, transport), ctx), 0.5)
    assert body.stopped and body.closes == 1
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 1
    assert usage.token_usage_estimated


@pytest.mark.asyncio
async def test_second_embedding_batch_late_response_settles_both_real_usages():
    clock = FakeClock()
    ctx = context(clock=clock)

    def respond(request):
        clock.advance(0.6)
        return response("embedding")

    adapter = provider("embedding", httpx.MockTransport(respond))
    with pytest.raises(BudgetExhausted, match="TIME"):
        await adapter.embed(["one", "two", "never"], ctx)
    usage = ctx.ledger.snapshot()
    assert (usage.model_calls, usage.http_requests, usage.input_tokens, usage.output_tokens) == (2, 2, 22, 6)
    assert not usage.token_usage_estimated


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"[]", b"bad JSON"])
async def test_late_embedding_bad_body_cannot_mask_job_time(body):
    clock = FakeClock()
    ctx = context(clock=clock)

    def respond(request):
        clock.advance(2)
        return httpx.Response(200, content=body)

    with pytest.raises(BudgetExhausted, match="TIME"):
        await invoke("embedding", provider("embedding", httpx.MockTransport(respond)), ctx)
    usage = ctx.ledger.snapshot()
    assert usage.model_calls == usage.http_requests == 1
    assert usage.token_usage_estimated


@pytest.mark.asyncio
async def test_cancel_observed_on_response_arrival_is_audited_and_settled_once():
    ctx = context()
    attempts = []
    ctx.model_attempt_observer = attempts.append

    def respond(request):
        ctx.cancel_requested = lambda: True
        return response("chat")

    with pytest.raises(JobCancelled):
        await invoke("chat", provider("chat", httpx.MockTransport(respond)), ctx)
    assert attempts[0]["failure"] == {"category": "CANCELLED", "code": "CANCELLED"}
    usage = ctx.ledger.snapshot()
    assert (usage.model_calls, usage.http_requests, usage.input_tokens, usage.output_tokens) == (1, 1, 11, 3)
    assert not usage.token_usage_estimated
