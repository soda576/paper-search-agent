"""Compact, no-fallback Flash Ranker for the frozen P15R runtime.

The request builder does not accept benchmark labels, answer titles, or a scorer.
Legacy Judge prompt/schema constants remain only to preserve the frozen P15R
configuration fingerprint used by the completed evaluation manifest.
"""

import asyncio
import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import httpx
from pydantic import BaseModel, Field

from paper_search.evaluation.p14_config import P14_FLASH_MODEL
from paper_search.evaluation.p14_dedup import DeduplicatedCandidatePool, FusedCandidate
from paper_search.providers import response_model_matches

P15_RANKER_SCHEMA_VERSION = "p15-ranker-response-v1"
P15_JUDGE_SCHEMA_VERSION = "p15-judge-response-v3"
P15_ABSTRACT_CHAR_LIMIT = 1_200


class P15CompactError(RuntimeError):
    """A model protocol failure which must never silently fall back."""

    def __init__(
        self,
        code: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
        actual_model: str | None = None,
        finish_reason: str | None = None,
        http_status: int | None = None,
        usage_known: bool = True,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.elapsed_ms = elapsed_ms
        self.actual_model = actual_model
        self.finish_reason = finish_reason
        self.http_status = http_status
        self.usage_known = usage_known


class P15Configuration(BaseModel):
    schema_version: str = "p15r-compact-v1"
    model: str = P14_FLASH_MODEL
    temperature: int = 0
    thinking_type: str = "disabled"
    ranker_candidate_limit: int = Field(default=20, ge=20, le=20)
    ranker_max_output_tokens: int = Field(default=2_000, ge=1, le=2_000)
    judge_candidate_limit: int = Field(default=8, ge=8, le=8)
    judge_batch_size: int = Field(default=4, ge=4, le=4)
    judge_max_batches: int = Field(default=2, ge=2, le=2)
    judge_max_output_tokens: int = Field(default=2_000, ge=1, le=2_000)
    request_timeout_seconds: float = Field(default=240.0, ge=1.0, le=240.0)
    case_timeout_seconds: float = Field(default=600.0, ge=1.0, le=600.0)

    @property
    def fingerprint(self) -> str:
        return _sha256(
            {
                "configuration": self.model_dump(mode="json"),
                "ranker_prompt_sha256": prompt_sha256(ranker_system_prompt()),
                "judge_prompt_sha256": prompt_sha256(judge_system_prompt()),
                "ranker_schema": P15_RANKER_SCHEMA_VERSION,
                "judge_schema": P15_JUDGE_SCHEMA_VERSION,
            }
        )


class P15ModelTrace(BaseModel):
    model: str
    actual_model: str
    finish_reason: str | None = None
    prompt_tokens: int = Field(ge=0)
    completion_tokens: int = Field(ge=0)
    elapsed_ms: int = Field(ge=0)
    reasoning_content_present: bool = False
    usage_known: bool = True

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class P15RankerRecord(BaseModel):
    schema_version: str = P15_RANKER_SCHEMA_VERSION
    case_id: str
    source_snapshot_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    configuration_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    candidate_ids: tuple[UUID, ...] = Field(min_length=20, max_length=20)
    ranked_candidate_ids: tuple[UUID, ...] = Field(min_length=20, max_length=20)
    scores: dict[UUID, int]
    trace: P15ModelTrace


def ranker_system_prompt() -> str:
    return (
        "Rank academic candidates for the query. Return JSON only, exactly "
        '{"r":[["candidate_id",integer_score_0_to_100],...]}. Include each '
        "input candidate_id exactly once. Do not add prose, explanations, or fields."
    )


def judge_system_prompt() -> str:
    """Return the legacy Judge prompt used only by the frozen identity hash."""

    return (
        "Judge each candidate against the supplied criteria. Return JSON only, "
        'exactly {"r":[["candidate_id","H|P|V|X",integer_score_0_to_100,'
        '[["criterion_id","S|P|C","A|M"],...]],...]}. Include each input '
        "candidate_id exactly once. Omit unknown criteria. Do not add prose, "
        "explanations, or fields."
    )


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()


def ranker_input(pool: DeduplicatedCandidatePool) -> dict[str, object]:
    selected = pool.candidates[:20]
    if len(selected) != 20:
        raise ValueError("P15 Ranker requires the frozen E3-derived Top-20")
    return {
        "query": pool.intent.original_query,
        "candidates": [_candidate_payload(item) for item in selected],
    }


def _candidate_payload(item: FusedCandidate) -> dict[str, object]:
    candidate = item.candidate
    return {
        "candidate_id": str(candidate.id),
        "title_aliases": item.title_aliases,
        "abstract": candidate.abstract[:P15_ABSTRACT_CHAR_LIMIT] if candidate.abstract else None,
        "year": candidate.year,
        "venue": candidate.venue,
    }


@dataclass(frozen=True)
class P15CompactClient:
    base_url: str
    api_key: str
    configuration: P15Configuration
    transport: httpx.AsyncBaseTransport | None = None

    async def rank(self, pool: DeduplicatedCandidatePool) -> P15RankerRecord:
        payload = ranker_input(pool)
        body, trace = await self._request(
            system=ranker_system_prompt(),
            payload=payload,
            max_output_tokens=self.configuration.ranker_max_output_tokens,
        )
        expected = tuple(item.candidate.id for item in pool.candidates[:20])
        scores = _parse_ranker(body, expected)
        ranks = tuple(
            sorted(expected, key=lambda candidate_id: (-scores[candidate_id], expected.index(candidate_id)))
        )
        return P15RankerRecord(
            case_id=pool.case_id,
            source_snapshot_sha256=pool.source_snapshot_sha256,
            configuration_fingerprint=self.configuration.fingerprint,
            candidate_ids=expected,
            ranked_candidate_ids=ranks,
            scores=scores,
            trace=trace,
        )

    async def _request(
        self,
        *,
        system: str,
        payload: dict[str, object],
        max_output_tokens: int,
    ) -> tuple[dict[str, Any], P15ModelTrace]:
        started = time.monotonic()
        request = {
            "model": self.configuration.model,
            "temperature": self.configuration.temperature,
            "max_tokens": max_output_tokens,
            "thinking": {"type": self.configuration.thinking_type},
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        try:
            async with asyncio.timeout(self.configuration.request_timeout_seconds):
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.configuration.request_timeout_seconds,
                ) as client:
                    response = await client.post(
                        f"{self.base_url.rstrip('/')}/chat/completions",
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json=request,
                    )
                    if response.status_code == 401:
                        raise P15CompactError("P15_SELECTOR_AUTH_FAILED")
                    if response.status_code == 403:
                        raise P15CompactError("P15_SELECTOR_ACCESS_DENIED")
                    if response.status_code in {408, 425, 429}:
                        raise P15CompactError(
                            "P15_SELECTOR_TRANSIENT_HTTP",
                            http_status=response.status_code,
                        )
                    if 500 <= response.status_code <= 599:
                        raise P15CompactError(
                            "P15_SELECTOR_TRANSIENT_HTTP",
                            http_status=response.status_code,
                        )
                    response.raise_for_status()
                    body = response.json()
        except P15CompactError:
            raise
        except TimeoutError as error:
            raise P15CompactError("P15_SELECTOR_TIMEOUT") from error
        except (httpx.HTTPError, ValueError) as error:
            raise P15CompactError("P15_SELECTOR_REQUEST_FAILED") from error
        if not isinstance(body, dict) or not response_model_matches(
            self.configuration.model, body.get("model"), self.base_url
        ):
            raise P15CompactError("P15_SELECTOR_MODEL_MISMATCH")
        try:
            choice = body["choices"][0]
            message = choice["message"]
            content = message["content"]
            finish_reason = choice.get("finish_reason")
            if finish_reason == "length":
                raise P15CompactError(
                    "P15_SELECTOR_OUTPUT_TRUNCATED",
                    prompt_tokens=_token(body.get("usage") or {}, "prompt_tokens"),
                    completion_tokens=_token(body.get("usage") or {}, "completion_tokens"),
                    elapsed_ms=int((time.monotonic() - started) * 1000),
                    actual_model=body["model"],
                    finish_reason=finish_reason,
                )
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise ValueError("P15 response must be a JSON object")
        except P15CompactError:
            raise
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as error:
            raise P15CompactError(
                "P15_SELECTOR_OUTPUT_INVALID",
                prompt_tokens=_token(body.get("usage") or {}, "prompt_tokens"),
                completion_tokens=_token(body.get("usage") or {}, "completion_tokens"),
                elapsed_ms=int((time.monotonic() - started) * 1000),
                actual_model=body.get("model"),
                finish_reason=finish_reason,
            ) from error
        usage = body.get("usage") or {}
        usage_known = (
            isinstance(usage, dict)
            and "prompt_tokens" in usage
            and "completion_tokens" in usage
        )
        trace = P15ModelTrace(
            model=self.configuration.model,
            actual_model=body["model"],
            finish_reason=finish_reason,
            prompt_tokens=_token(usage, "prompt_tokens"),
            completion_tokens=_token(usage, "completion_tokens"),
            elapsed_ms=int((time.monotonic() - started) * 1000),
            reasoning_content_present=bool(message.get("reasoning_content")),
            usage_known=usage_known,
        )
        if "reasoning_content" in message:
            raise P15CompactError(
                "P15_SELECTOR_REASONING_ENABLED",
                prompt_tokens=trace.prompt_tokens,
                completion_tokens=trace.completion_tokens,
                elapsed_ms=trace.elapsed_ms,
                actual_model=trace.actual_model,
                finish_reason=trace.finish_reason,
            )
        if trace.total_tokens <= 0:
                raise P15CompactError(
                    "P15_SELECTOR_ZERO_TOKENS",
                    prompt_tokens=trace.prompt_tokens,
                    completion_tokens=trace.completion_tokens,
                    elapsed_ms=trace.elapsed_ms,
                    actual_model=trace.actual_model,
                    finish_reason=trace.finish_reason,
                    usage_known=usage_known,
                )
        return parsed, trace


def validate_ranker_record(
    record: P15RankerRecord,
    pool: DeduplicatedCandidatePool,
    configuration: P15Configuration,
    *, base_url: str = "",
) -> None:
    expected = tuple(item.candidate.id for item in pool.candidates[:20])
    if record.source_snapshot_sha256 != pool.source_snapshot_sha256:
        raise ValueError("P15 Ranker source snapshot SHA mismatch")
    if record.configuration_fingerprint != configuration.fingerprint:
        raise ValueError("P15 Ranker configuration fingerprint mismatch")
    if record.candidate_ids != expected or set(record.ranked_candidate_ids) != set(expected):
        raise ValueError("P15 Ranker candidate IDs mismatch")
    if (
        not response_model_matches(configuration.model, record.trace.actual_model, base_url)
        or record.trace.reasoning_content_present
        or record.trace.total_tokens <= 0
    ):
        raise ValueError("P15 Ranker model trace is invalid")


def _parse_ranker(body: dict[str, Any], expected: tuple[UUID, ...]) -> dict[UUID, int]:
    rows = body.get("r")
    if not isinstance(rows, list):
        raise P15CompactError("P15_RANKER_SCHEMA_INVALID")
    scores: dict[UUID, int] = {}
    try:
        for row in rows:
            if not isinstance(row, list) or len(row) != 2 or type(row[1]) is not int:
                raise ValueError
            candidate_id = UUID(row[0])
            if not 0 <= row[1] <= 100 or candidate_id in scores:
                raise ValueError
            scores[candidate_id] = row[1]
    except (TypeError, ValueError) as error:
        raise P15CompactError("P15_RANKER_SCHEMA_INVALID") from error
    if set(scores) != set(expected) or len(scores) != len(expected):
        raise P15CompactError("P15_RANKER_ID_SET_INVALID")
    return scores


def _token(usage: object, key: str) -> int:
    if not isinstance(usage, dict):
        return 0
    try:
        return max(0, int(usage.get(key) or 0))
    except (TypeError, ValueError):
        return 0


def _sha256(payload: dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
