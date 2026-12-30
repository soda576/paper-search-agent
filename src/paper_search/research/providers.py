"""Embedding and chat model adapters for research jobs.

Follows the existing project's provider conventions: explicit configuration,
injectable transport, and a typed error code on failure. Requests are metered
through the job's `BudgetLedger` before and after they leave the process, so a
provider retry can never bypass the budget.
"""

import asyncio
import json
from contextlib import contextmanager
from typing import Protocol
from uuid import uuid4

import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from paper_search.research.budget import (
    BudgetExhausted,
    BudgetLedger,
    JobCancelled,
    JobContext,
    ReservationKind,
)
from paper_search.research.models import (
    EmbeddingBatch,
    ModelResult,
    ModelUsage,
)


class ProviderUnavailable(RuntimeError):
    """No usable configuration for this capability."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ProviderFailed(RuntimeError):
    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(code)
        self.code = code
        self.detail = detail
        # The decoded payload, when the failure was a schema mismatch. A caller
        # that can repair the output needs to see what the model actually wrote.
        self.decoded: object | None = None
        self.recovery_used = False


def estimate_tokens(text: str) -> int:
    """Conservative input estimate: ~1.6 characters per token for mixed text."""
    return max(1, int(len(text) / 1.6) + 1)


class BudgetedAsyncTransport(httpx.AsyncBaseTransport):
    """Wraps an inner transport and charges one HTTP request per real send.

    Counting happens here, at the point a request actually leaves the process,
    so retries and failed attempts are charged too: the request happened and its
    cost is real. A request is refused *before* it is sent when the job has no
    HTTP budget left.

    The wrapper does not own the inner transport: closing the wrapper is a no-op
    so that short-lived clients cannot shut down the shared connection pool.
    """

    def __init__(
        self, inner: httpx.AsyncBaseTransport, ledger: BudgetLedger, *, use_held: bool = False,
    ) -> None:
        self._inner = inner
        self._ledger = ledger
        self._use_held = use_held
        self.sends = 0

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Reserve first: an over-budget request must never reach the network.
        reservation = self._ledger.reserve(ReservationKind.HTTP, use_held=self._use_held)
        self.sends += 1
        try:
            return await self._inner.handle_async_request(request)
        finally:
            self._ledger.settle(reservation)

    async def aclose(self) -> None:
        # Intentionally not closing the shared inner transport.
        return None

    async def __aenter__(self) -> "BudgetedAsyncTransport":
        return self

    async def __aexit__(self, *args: object) -> None:
        return None


def bind_ledger(
    transport: httpx.AsyncBaseTransport | None,
    ctx: JobContext | None,
) -> httpx.AsyncBaseTransport | None:
    """Wrap `transport` so this job's real HTTP sends are charged to its ledger.

    Returns None when there is nothing to wrap, which lets callers pass the
    result straight to `httpx.AsyncClient(transport=...)`.
    """
    if ctx is None:
        return transport
    if isinstance(transport, BudgetedAsyncTransport):
        return transport
    inner = transport or httpx.AsyncHTTPTransport()
    return BudgetedAsyncTransport(inner, ctx.ledger)


@contextmanager
def charge_sources_to_ledger(sources, ctx: JobContext | None):
    """Charge every real HTTP send of `sources` to this job's ledger.

    The academic providers own their own `transport` attribute and retry inside
    `search()`, so counting only at the adapter boundary misses the retries and
    the ledger stays at zero while requests leave the process. Swapping the
    transport for the duration of the call puts the counter at the actual send
    site, which is the only place that sees every attempt.

    The swap is reverted on exit, so the standalone search workflow keeps its
    original behaviour and a research job never changes global state.
    """
    if ctx is None:
        yield
        return
    restore: list[tuple[object, object]] = []
    seen: set[int] = set()
    for source in sources:
        if source is None or not hasattr(source, "transport"):
            continue
        if id(source) in seen:
            # The citation provider reuses the search source object.
            continue
        seen.add(id(source))
        restore.append((source, source.transport))
        source.transport = bind_ledger(source.transport, ctx)
    try:
        yield
    finally:
        for source, original in restore:
            source.transport = original


def _reject_truncated_output(payload: dict, max_output_tokens: int) -> None:
    """Fail loudly when the model ran out of output budget before answering.

    A reasoning model bills its internal thinking against `max_tokens`. When the
    budget is exhausted the provider sets ``finish_reason == "length"``, and the
    result comes in two shapes:

    * ``content`` empty — nothing was written at all;
    * ``content`` non-empty but cut mid-string — a JSON object that is
      syntactically incomplete, so decoding fails with a parse error.

    The second shape is the more common one on long passages, and reporting it
    as `MODEL_OUTPUT_NOT_JSON` hides the real cause: the answer was never
    finished, it is not malformed. `finish_reason == "length"` therefore always
    means truncation, whatever `content` contains.
    """
    choices = payload.get("choices") or []
    if not choices:
        return
    if choices[0].get("finish_reason") != "length":
        return
    usage = payload.get("usage") or {}
    completion = usage.get("completion_tokens")
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
    message = choices[0].get("message") or {}
    produced = len(message.get("content") or "")
    detail = (
        f"输出被截断：max_tokens={max_output_tokens}"
        f" completion_tokens={completion}"
        f" reasoning_tokens={reasoning}"
    )
    if produced:
        detail += f"（已生成 {produced} 字符但未闭合，JSON 不完整）"
    else:
        detail += "（推理模型把输出预算耗尽在思考阶段，未生成正文）"
    raise ProviderFailed("MODEL_OUTPUT_TRUNCATED", detail)


def _decode_structured(payload: dict, schema: type[BaseModel]) -> BaseModel:
    """Accept either a tool-call envelope or a plain JSON object."""
    choices = payload.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    content = message.get("content")
    if not content:
        for call in message.get("tool_calls") or []:
            function = call.get("function", {})
            arguments = function.get("arguments")
            if arguments:
                content = arguments
                break
    if content is None and payload.get("structured_output"):
        content = payload["structured_output"]
    if isinstance(content, dict):
        data = content
    elif isinstance(content, str):
        text = content.strip()
        if text.startswith("```"):
            text = text.strip("`")
            text = text.split("\n", 1)[-1] if "\n" in text else text
        try:
            data = json.loads(text)
        except json.JSONDecodeError as error:
            raise ProviderFailed("MODEL_OUTPUT_NOT_JSON", str(error)) from error
    else:
        raise ProviderFailed("MODEL_OUTPUT_EMPTY")
    try:
        return schema.model_validate(data)
    except ValidationError as error:
        # The model produced JSON of the right shape but with a field the
        # schema rejects — a reason over its limit, an action outside the enum,
        # `args` as a string. That is repairable by telling the model what was
        # wrong, so the decoded payload travels with the error instead of being
        # discarded here. Raising without it made every such case look like an
        # opaque provider failure and skipped the controller's repair path
        # entirely.
        failure = ProviderFailed("MODEL_OUTPUT_INVALID", str(error))
        failure.decoded = data
        raise failure from error


def _usage_from(payload: dict, fallback_input: int, fallback_output: int) -> ModelUsage:
    usage = payload.get("usage") or {}
    if not usage:
        # No usage block: keep the conservative reservation and mark it estimated.
        return ModelUsage(
            input_tokens=fallback_input, output_tokens=fallback_output, estimated=True
        )
    return ModelUsage(
        input_tokens=int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
        output_tokens=int(usage.get("completion_tokens") or usage.get("output_tokens") or 0),
        estimated=False,
    )


class EmbeddingProvider(Protocol):
    name: str
    dimension: int

    async def embed(self, texts: list[str], ctx: JobContext) -> EmbeddingBatch: ...


class ResearchModel(Protocol):
    name: str

    async def generate(
        self, messages: list[dict], output_schema: type[BaseModel], ctx: JobContext
    ) -> ModelResult: ...


class OpenAICompatibleEmbeddingProvider:
    """Calls an OpenAI-compatible /embeddings endpoint over the shared transport."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        *,
        dimension: int,
        transport: httpx.AsyncBaseTransport | None = None,
        batch_size: int = 32,
        timeout_seconds: float = 60.0,
    ) -> None:
        if not base_url or not model:
            raise ProviderUnavailable("EMBEDDING_NOT_CONFIGURED")
        self.base_url = base_url.rstrip("/")
        self.name = model
        self.dimension = dimension
        self._api_key = api_key
        self._transport = transport
        self._batch_size = max(1, batch_size)
        self._timeout = timeout_seconds

    def fingerprint(self) -> str:
        """Identity of the embedding configuration, used to version indices."""
        return f"{self.name}@{self.dimension}#{self.base_url}"

    async def embed(self, texts: list[str], ctx: JobContext) -> EmbeddingBatch:
        if not texts:
            return EmbeddingBatch(vectors=[], model=self.name, dimension=self.dimension)
        vectors: list[list[float]] = []
        input_tokens = 0
        output_tokens = 0
        estimated = False
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            ctx.check_cancelled()
            payload = await self._post(batch, ctx)
            data = payload.get("data") or []
            ordered = sorted(data, key=lambda item: item.get("index", 0))
            for item in ordered:
                vector = item.get("embedding")
                if not isinstance(vector, list) or not vector:
                    raise ProviderFailed("EMBEDDING_MALFORMED")
                vectors.append([float(value) for value in vector])
            usage = _usage_from(payload, sum(estimate_tokens(text) for text in batch), 0)
            input_tokens += usage.input_tokens
            output_tokens += usage.output_tokens
            estimated = estimated or usage.estimated
        dimension = len(vectors[0]) if vectors else self.dimension
        if any(len(vector) != dimension for vector in vectors):
            raise ProviderFailed("EMBEDDING_DIMENSION_MISMATCH")
        return EmbeddingBatch(
            vectors=vectors,
            model=self.name,
            dimension=dimension,
            usage=ModelUsage(
                input_tokens=input_tokens, output_tokens=output_tokens, estimated=estimated
            ),
        )

    async def _post(self, batch: list[str], ctx: JobContext) -> dict:
        ctx.require_time()
        body = {"model": self.name, "input": batch}
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        prompt_chars = sum(len(text) for text in batch)
        reservation = ctx.ledger.reserve(
            ReservationKind.MODEL, input_estimate=estimate_tokens("x" * prompt_chars)
        )
        # A model reservation is consumed only when its HTTP request actually leaves.
        transport = bind_ledger(self._transport, ctx)
        client = httpx.AsyncClient(
            transport=transport, timeout=self._timeout, base_url=self.base_url,
        )
        usage = ModelUsage(input_tokens=reservation.input_tokens, estimated=True)
        try:
            try:
                async with ctx.time_limit():
                    response = await client.post("/embeddings", json=body, headers=headers)
            except httpx.HTTPError as error:
                ctx.require_time()
                raise ProviderFailed("EMBEDDING_REQUEST_FAILED", str(error)) from error
            try:
                payload = response.json()
            except ValueError as error:
                ctx.require_time()
                if response.status_code >= 400:
                    raise ProviderFailed("EMBEDDING_HTTP_ERROR", f"HTTP {response.status_code}") from error
                raise ProviderFailed("EMBEDDING_BAD_JSON") from error
            if isinstance(payload, dict):
                usage = _usage_from(payload, reservation.input_tokens, 0)
            ctx.require_time()
            if response.status_code >= 400:
                raise ProviderFailed("EMBEDDING_HTTP_ERROR", f"HTTP {response.status_code}")
            return payload
        finally:
            await client.aclose()
            if transport.sends:
                ctx.ledger.settle(reservation, usage)
            else:
                ctx.ledger.release(reservation)


class OpenAICompatibleResearchModel:
    """Structured chat completion against an OpenAI-compatible endpoint.

    Reuses the same request/transport conventions as the existing summary and
    selector providers; only the structured-output contract differs.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout_seconds: float = 90.0,
        max_output_tokens: int = 8000,
    ) -> None:
        if not base_url or not model:
            raise ProviderUnavailable("CHAT_MODEL_NOT_CONFIGURED")
        self.base_url = base_url.rstrip("/")
        self.name = model
        self._api_key = api_key
        self._transport = transport
        self._timeout = timeout_seconds
        self._max_output_tokens = max_output_tokens
        # A truncated completion is retried once with a doubled budget; this
        # cap stops the retry from growing without bound.
        self._max_output_tokens_hard_cap = max_output_tokens * 4

    async def generate(
        self,
        messages: list[dict],
        output_schema: type[BaseModel],
        ctx: JobContext,
        *,
        use_held: bool = False,
    ) -> ModelResult:
        """Send the prompt, retrying once with a larger budget if truncated.

        A reasoning model can exhaust `max_tokens` on a long, noisy context and
        return a half-written JSON object. That is recoverable by asking for
        more room, so it is retried once before being reported as a failure —
        otherwise a truncation silently becomes a refusal.

        `use_held` marks the report's own call, which is paid out of the
        allowance held at run start. Without it the reservation was checked
        against the regular budget and a long run could not produce a report
        even though its reserve was untouched.
        """
        try:
            return await self._generate_once(messages, output_schema, ctx, use_held=use_held)
        except ProviderFailed as error:
            if error.code != "MODEL_OUTPUT_TRUNCATED" or not ctx.allow_output_recovery:
                raise
            ctx.require_time()
            # The retry budget is per request: raising the instance-wide limit
            # would make every later call in the process more expensive.
            budget = min(self._max_output_tokens * 2, self._max_output_tokens_hard_cap)
            if budget <= self._max_output_tokens:
                raise
            before = ctx.ledger.snapshot().model_calls
            try:
                return await self._generate_once(
                    messages, output_schema, ctx, use_held=use_held, max_output_tokens=budget
                )
            except ProviderFailed as retry_error:
                retry_error.recovery_used = True
                raise
            finally:
                if ctx.ledger.snapshot().model_calls > before:
                    # Formatting recovery is bounded per generation and still
                    # pays the normal model/HTTP/token costs. It must not use
                    # the semantic correction allowance shared by the tasks.
                    ctx.ledger.usage.output_recoveries += 1

    async def _generate_once(
        self,
        messages: list[dict],
        output_schema: type[BaseModel],
        ctx: JobContext,
        *,
        use_held: bool = False,
        max_output_tokens: int | None = None,
    ) -> ModelResult:
        ctx.require_time()
        output_limit = max_output_tokens or self._max_output_tokens
        schema = output_schema.model_json_schema()
        instruction = (
            "Answer strictly with a single JSON object matching this JSON schema. "
            "Do not wrap it in prose.\n" + json.dumps(schema, ensure_ascii=False)
        )
        body_messages = [{"role": "system", "content": instruction}, *messages]
        request_body = {
            "model": self.name, "messages": body_messages, "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        if httpx.URL(self.base_url).host == "api.deepseek.com" and self.name.startswith("deepseek"):
            # DeepSeek defaults to high-effort thinking, which counts against
            # max_tokens. Keep bounded reasoning for decisions; extraction
            # from supplied evidence needs the budget for its visible JSON.
            if ctx.structured_generation:
                request_body["thinking"] = {"type": "disabled"}
            else:
                request_body["reasoning_effort"] = "low"
        prompt_chars = sum(len(str(item.get("content", ""))) for item in body_messages)
        input_estimate = estimate_tokens("x" * prompt_chars)
        if use_held:
            # The report is paid from its own reserve. Asking for the regular
            # output ceiling there would exceed the hold and fail the call, so
            # the request is fitted to what was actually reserved.
            headroom = ctx.ledger.usage.held_input_tokens + ctx.ledger.usage.held_output_tokens
            output_limit = max(1, min(output_limit, headroom - input_estimate))
        reservation = ctx.ledger.reserve(
            ReservationKind.MODEL,
            input_estimate=input_estimate,
            max_output_tokens=output_limit,
            use_held=use_held,
        )
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        transport = BudgetedAsyncTransport(
            self._transport or httpx.AsyncHTTPTransport(), ctx.ledger, use_held=use_held,
        )
        client = httpx.AsyncClient(transport=transport, timeout=self._timeout, base_url=self.base_url)
        record = {"attempt_id": str(uuid4()), "response": None, "output": None, "failure": None}
        usage = _usage_from({}, reservation.input_tokens, output_limit)
        request_body["max_tokens"] = output_limit
        try:
            try:
                async with ctx.time_limit():
                    response = await client.post(
                        "/chat/completions",
                        json=request_body,
                        headers=headers,
                    )
            except httpx.HTTPError as error:
                ctx.require_time()
                raise ProviderFailed("MODEL_REQUEST_FAILED", str(error)) from error
            record["http_status"] = response.status_code
            record["response"] = response.text
            try:
                payload = response.json()
            except ValueError as error:
                ctx.require_time()
                if response.status_code >= 400:
                    raise ProviderFailed("MODEL_HTTP_ERROR", f"HTTP {response.status_code}") from error
                raise ProviderFailed("MODEL_BAD_JSON") from error
            record["response"] = payload
            if isinstance(payload, dict):
                usage = _usage_from(payload, reservation.input_tokens, output_limit)
            ctx.require_time()
            if response.status_code >= 400:
                raise ProviderFailed("MODEL_HTTP_ERROR", f"HTTP {response.status_code}")
            if not isinstance(payload, dict):
                raise ProviderFailed("MODEL_BAD_JSON", "响应外层必须是对象")
            _reject_truncated_output(payload, output_limit)
            output = _decode_structured(payload, output_schema)
            record["output"] = output
            return ModelResult(output=output, usage=usage)
        except ProviderFailed as error:
            record["failure"] = {"category": "MODEL", "code": error.code, "detail": error.detail}
            raise
        except BudgetExhausted as error:
            record["failure"] = {"category": "BUDGET", "code": str(error)}
            raise
        except (asyncio.CancelledError, JobCancelled):
            record["failure"] = {"category": "CANCELLED", "code": "CANCELLED"}
            raise
        finally:
            await client.aclose()
            if transport.sends:
                ctx.ledger.settle(reservation, usage)
                record["usage"] = usage.model_dump(mode="json")
                if ctx.model_attempt_observer:
                    ctx.model_attempt_observer(record)
            else:
                ctx.ledger.release(reservation)


class HashingEmbeddingProvider:
    """Deterministic offline embedding used only by tests and explicit demos.

    Adapted from `HashingEmbeddingBackend` in the Typed Agentic RAG snapshot. It is
    never selected automatically: `build_embedding_provider` returns
    ProviderUnavailable when no real embedding is configured.
    """

    name = "hashing-test-only"

    def __init__(self, dimension: int = 256) -> None:
        if dimension < 32:
            raise ValueError("dimension must be at least 32")
        self.dimension = dimension

    def fingerprint(self) -> str:
        return f"hashing-test-only@{self.dimension}"

    def _vector(self, text: str) -> list[float]:
        import hashlib
        import re

        # Latin words plus individual CJK characters: a Chinese-only query must
        # still produce a usable vector rather than a zero row.
        tokens = re.findall(r"[a-z0-9]+|[一-鿿]", text.casefold())
        vector = [0.0] * self.dimension
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            position = int.from_bytes(digest, "big") % self.dimension
            vector[position] += 1.0 if digest[0] & 1 else -1.0
        norm = float(np.linalg.norm(vector))
        return [value / norm for value in vector] if norm else vector

    async def embed(self, texts: list[str], ctx: JobContext) -> EmbeddingBatch:
        ctx.check_cancelled()
        vectors = [self._vector(text) for text in texts]
        return EmbeddingBatch(
            vectors=vectors,
            model=self.name,
            dimension=self.dimension,
            usage=ModelUsage(
                input_tokens=sum(estimate_tokens(text) for text in texts),
                output_tokens=0,
                estimated=True,
            ),
        )


def normalize_vectors(vectors: list[list[float]]) -> np.ndarray:
    """Row-normalise to unit length, rejecting NaN and zero rows.

    Adapted from `_normalize_rows` in the Typed Agentic RAG snapshot; this version
    raises instead of silently emitting a zero row.
    """
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim != 2 or array.shape[0] == 0:
        raise ProviderFailed("EMBEDDING_MALFORMED")
    if not np.isfinite(array).all():
        raise ProviderFailed("EMBEDDING_NOT_FINITE")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    if (norms == 0).any():
        raise ProviderFailed("EMBEDDING_ZERO_VECTOR")
    return array / norms


def build_embedding_provider(
    base_url: str | None,
    model: str | None,
    api_key: str | None,
    dimension: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> EmbeddingProvider:
    """Return a real embedding provider, or refuse.

    There is deliberately no fallback to a hashing backend: without a configured
    embedding service the answer is "capability unavailable", not a fake semantic
    index.
    """
    if not base_url or not model:
        raise ProviderUnavailable("EMBEDDING_NOT_CONFIGURED")
    return OpenAICompatibleEmbeddingProvider(
        base_url, model, api_key, dimension=dimension, transport=transport
    )


def build_research_model(
    base_url: str | None,
    model: str | None,
    api_key: str | None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ResearchModel:
    if not base_url or not model:
        raise ProviderUnavailable("CHAT_MODEL_NOT_CONFIGURED")
    return OpenAICompatibleResearchModel(base_url, model, api_key, transport=transport)


def embedding_dimension_for(
    base_url: str | None,
    model: str | None,
    configured: int | None = None,
) -> int:
    """Resolve the embedding dimension.

    `configured` comes from the loaded settings, which is where a value saved
    through the settings panel ends up. The environment variable is only a
    fallback for direct `env`-based launches. Reading only `os.environ` here
    silently ignored a dimension saved at runtime and produced a wrong-width
    index, which then failed as `EMBEDDING_DIMENSION_MISMATCH`.
    """
    import os

    if configured and configured > 0:
        return int(configured)
    raw = os.getenv("RESEARCH_EMBEDDING_DIMENSION", "").strip()
    if raw.isdigit() and int(raw) > 0:
        return int(raw)
    return 1536 if model and "large" in model.lower() else 768


__all__ = [
    "BudgetedAsyncTransport",
    "EmbeddingProvider",
    "HashingEmbeddingProvider",
    "ModelUsage",
    "OpenAICompatibleEmbeddingProvider",
    "OpenAICompatibleResearchModel",
    "ProviderFailed",
    "ProviderUnavailable",
    "ResearchModel",
    "build_embedding_provider",
    "build_research_model",
    "embedding_dimension_for",
    "estimate_tokens",
    "normalize_vectors",
]
