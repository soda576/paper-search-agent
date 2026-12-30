import asyncio
import hashlib
import json
import re
import time
from collections.abc import Sequence

import httpx
from pydantic import BaseModel, ValidationError

from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.planning.models import CriterionKind, ParsedSearchIntent
from paper_search.providers import response_model_matches
from paper_search.verification.models import (
    CriterionJudgement,
    CriterionVerdict,
    RelevanceBand,
    VerificationResult,
)

SELECTOR_ABSTRACT_CHAR_LIMIT = 2_000
SELECTOR_RESPONSE_SCHEMA_VERSION = "selector-response-v1"
SELECTOR_RESPONSE_SCHEMA_V2 = "selector-response-v2"


class SelectorProviderError(RuntimeError):
    def __init__(
        self,
        code: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
        diagnostic: str | None = None,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.elapsed_ms = elapsed_ms
        self.diagnostic = diagnostic


class SelectorBatchResult(BaseModel):
    results: tuple[VerificationResult, ...]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class _WireJudgement(BaseModel):
    criterion_id: str
    kind: CriterionKind | None = None
    value: str | None = None
    verdict: CriterionVerdict
    reason: str
    evidence_level: str


class _WireResult(BaseModel):
    candidate_id: str
    band: RelevanceBand
    score: float
    judgements: tuple[_WireJudgement, ...] = ()
    reasons: tuple[str, ...] = ()


class _StructuredResponse(BaseModel):
    results: tuple[_WireResult, ...]


class _WireJudgementV2(BaseModel):
    criterion_id: str
    verdict: CriterionVerdict
    evidence_level: str


class _WireResultV2(BaseModel):
    candidate_id: str
    band: RelevanceBand
    score: float
    judgements: tuple[_WireJudgementV2, ...] = ()


class _StructuredResponseV2(BaseModel):
    results: tuple[_WireResultV2, ...]


class OpenAICompatibleSelectorProvider:
    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        abstract_char_limit: int = SELECTOR_ABSTRACT_CHAR_LIMIT,
        response_schema_version: str = SELECTOR_RESPONSE_SCHEMA_VERSION,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.abstract_char_limit = abstract_char_limit
        if response_schema_version not in {
            SELECTOR_RESPONSE_SCHEMA_VERSION,
            SELECTOR_RESPONSE_SCHEMA_V2,
        }:
            raise ValueError("unsupported selector response schema version")
        self.response_schema_version = response_schema_version
        self.transport = transport

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"model={self.model!r}, api_key=<redacted>)"
        )

    async def select(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        *,
        max_output_tokens: int,
    ) -> SelectorBatchResult:
        started = time.monotonic()
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {
                    "role": "system",
                    "content": self._system_prompt_for_schema(),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        self._selector_input(intent, candidates),
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        if self.model == "deepseek-v4-flash":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["enable_thinking"] = False
        try:
            async with asyncio.timeout(self.timeout_seconds):
                async with httpx.AsyncClient(
                    transport=self.transport,
                    timeout=self.timeout_seconds,
                ) as client:
                    response = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={"Authorization": f"Bearer {self._api_key}"},
                        json=payload,
                    )
                    if response.is_error:
                        raise SelectorProviderError(
                            self._classify_http_error(response)
                        )
                    response.raise_for_status()
                    body = response.json()
        except SelectorProviderError:
            raise
        except TimeoutError as error:
            raise SelectorProviderError(
                "SELECTOR_TIMEOUT",
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        except (httpx.HTTPError, ValueError) as error:
            raise SelectorProviderError("SELECTOR_REQUEST_FAILED") from error
        usage = body.get("usage") or {} if isinstance(body, dict) else {}
        prompt_tokens = self._safe_token_count(usage, "prompt_tokens")
        completion_tokens = self._safe_token_count(usage, "completion_tokens")
        finish_reason = None
        try:
            choice = body["choices"][0]
            finish_reason = choice.get("finish_reason")
            message = choice["message"]
            if self.model == "deepseek-v4-flash":
                if not response_model_matches(
                    self.model, body.get("model"), self.base_url
                ):
                    raise SelectorProviderError(
                        "SELECTOR_MODEL_MISMATCH",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if "reasoning_content" in message:
                    raise SelectorProviderError(
                        "SELECTOR_REASONING_ENABLED",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if prompt_tokens + completion_tokens <= 0:
                    raise SelectorProviderError(
                        "SELECTOR_ZERO_TOKENS",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
            content = message["content"]
            if not isinstance(content, str):
                raise ValueError("selector content must be a string")
            normalized = content.strip()
            if normalized.startswith("```") and normalized.endswith("```"):
                normalized = normalized[3:-3].strip()
                if normalized.casefold().startswith("json"):
                    normalized = normalized[4:].strip()
            structured = json.loads(normalized)
            if isinstance(structured, dict) and isinstance(
                structured.get("results"), list
            ):
                for item in structured["results"]:
                    self._normalize_result(item)
            if self.response_schema_version == SELECTOR_RESPONSE_SCHEMA_V2:
                parsed = _StructuredResponseV2.model_validate(structured)
                results = self._canonicalize_v2_results(intent, parsed)
            else:
                parsed = _StructuredResponse.model_validate(structured)
                results = self._canonicalize_results(intent, parsed)
        except (KeyError, TypeError, ValueError, ValidationError) as error:
            diagnostic = type(error).__name__
            if isinstance(error, ValidationError):
                diagnostic = ",".join(
                    ".".join(str(part) for part in item["loc"]) + ":" + item["type"]
                    for item in error.errors(include_url=False, include_input=False)[:8]
                )
            raise SelectorProviderError(
                (
                    "SELECTOR_OUTPUT_TRUNCATED"
                    if finish_reason == "length"
                    else "SELECTOR_OUTPUT_INVALID"
                ),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
                diagnostic=diagnostic,
            ) from error
        return SelectorBatchResult(
            results=results,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=int((time.monotonic() - started) * 1000),
        )

    @staticmethod
    def _normalize_result(item: object) -> None:
        if not isinstance(item, dict):
            return
        if isinstance(item.get("reasons"), str):
            item["reasons"] = [item["reasons"]]
        if isinstance(item.get("band"), str):
            item["band"] = item["band"].strip().upper().replace("-", "_")
        judgements = item.get("judgements")
        if not isinstance(judgements, list):
            return
        normalized_judgements = []
        for judgement in judgements:
            if not isinstance(judgement, dict):
                continue
            verdict = judgement.get("verdict")
            if not isinstance(verdict, str):
                continue
            verdict = verdict.strip().upper().replace("-", "_").replace(" ", "_")
            if verdict in {"UNKNOWN", "UNSUPPORTED", "NOT_SUPPORTED", "NO_SUPPORT"}:
                continue
            if verdict not in {"SUPPORT", "PARTIAL_SUPPORT", "CONTRADICT"}:
                continue
            judgement["verdict"] = verdict
            for field in ("kind", "evidence_level"):
                if isinstance(judgement.get(field), str):
                    judgement[field] = judgement[field].strip().upper()
            normalized_judgements.append(judgement)
        item["judgements"] = normalized_judgements

    @staticmethod
    def _safe_token_count(usage: object, key: str) -> int:
        if not isinstance(usage, dict):
            return 0
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _canonicalize_results(
        intent: ParsedSearchIntent,
        parsed: _StructuredResponse,
    ) -> tuple[VerificationResult, ...]:
        criteria = {
            criterion.criterion_id: criterion
            for criterion in intent.verification_criteria
        }
        results: list[VerificationResult] = []
        for item in parsed.results:
            judgements = []
            for judgement in item.judgements:
                criterion = criteria.get(judgement.criterion_id)
                if criterion is None:
                    continue
                evidence_level = judgement.evidence_level.strip().upper()
                if evidence_level not in {"METADATA", "ABSTRACT"}:
                    continue
                judgements.append(
                    CriterionJudgement(
                        criterion_id=criterion.criterion_id,
                        kind=criterion.kind,
                        value=criterion.value,
                        verdict=judgement.verdict,
                        reason=judgement.reason,
                        evidence_level=evidence_level,
                    )
                )
            results.append(
                VerificationResult(
                    candidate_id=item.candidate_id,
                    band=item.band,
                    score=item.score,
                    judgements=tuple(judgements),
                    reasons=item.reasons,
                )
            )
        return tuple(results)

    @staticmethod
    def _canonicalize_v2_results(
        intent: ParsedSearchIntent,
        parsed: _StructuredResponseV2,
    ) -> tuple[VerificationResult, ...]:
        criteria = {
            criterion.criterion_id: criterion
            for criterion in intent.verification_criteria
        }
        results: list[VerificationResult] = []
        for item in parsed.results:
            judgements = []
            for judgement in item.judgements:
                criterion = criteria.get(judgement.criterion_id)
                if criterion is None:
                    continue
                evidence_level = judgement.evidence_level.strip().upper()
                if evidence_level not in {"METADATA", "ABSTRACT"}:
                    continue
                judgements.append(
                    CriterionJudgement(
                        criterion_id=criterion.criterion_id,
                        kind=criterion.kind,
                        value=criterion.value,
                        verdict=judgement.verdict,
                        reason=(
                            f"compact v2 {judgement.verdict.value.lower()} "
                            f"from {evidence_level.lower()}"
                        ),
                        evidence_level=evidence_level,
                    )
                )
            results.append(
                VerificationResult(
                    candidate_id=item.candidate_id,
                    band=item.band,
                    score=item.score,
                    judgements=tuple(judgements),
                    reasons=("compact v2 selector result",),
                )
            )
        return tuple(results)

    @staticmethod
    def _classify_http_error(response: httpx.Response) -> str:
        try:
            body = response.json()
            provider_code = body.get("code") if isinstance(body, dict) else None
        except ValueError:
            provider_code = None
        if provider_code == "AllocationQuota.FreeTierOnly":
            return "SELECTOR_FREE_QUOTA_EXHAUSTED"
        if provider_code in {"Arrearage", "CommodityNotPurchased"}:
            return "SELECTOR_BILLING_UNAVAILABLE"
        if provider_code in {
            "Throttling.RateQuota",
            "Throttling.BurstRate",
            "limit_requests",
        }:
            return "SELECTOR_RATE_LIMITED"
        if provider_code in {"Throttling.AllocationQuota", "insufficient_quota"}:
            return "SELECTOR_TOKEN_RATE_LIMITED"
        if response.status_code == 401:
            return "SELECTOR_AUTH_FAILED"
        if response.status_code == 403:
            return "SELECTOR_ACCESS_DENIED"
        if response.status_code == 429:
            return "SELECTOR_RATE_LIMITED"
        return "SELECTOR_REQUEST_FAILED"

    def _selector_input(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
    ) -> dict[str, object]:
        return {
            "query": intent.original_query,
            "criteria": [
                {
                    "criterion_id": criterion.criterion_id,
                    "kind": criterion.kind,
                    "value": criterion.value,
                    "required": criterion.required,
                }
                for criterion in intent.verification_criteria
            ],
            "candidates": [
                {
                    "candidate_id": str(candidate.id),
                    "title": candidate.title,
                    "abstract": (
                        candidate.abstract[: self.abstract_char_limit]
                        if candidate.abstract
                        else None
                    ),
                    "year": candidate.year,
                    "venue": candidate.venue,
                    **(
                        {}
                        if self.response_schema_version
                        == SELECTOR_RESPONSE_SCHEMA_V2
                        else {
                            "evidence_snippets": self._evidence_snippets(
                                intent,
                                candidate,
                            )
                        }
                    ),
                }
                for candidate in candidates
            ],
        }

    def _evidence_snippets(
        self,
        intent: ParsedSearchIntent,
        candidate: PaperCandidate,
    ) -> tuple[str, ...]:
        if not candidate.abstract:
            return ()
        abstract = candidate.abstract[: self.abstract_char_limit]
        sentences = [
            sentence.strip()
            for sentence in re.split(
                r"(?<=[.!?。！？])\s+",
                abstract,
            )
            if sentence.strip()
        ]
        if not sentences:
            return (abstract,)
        criteria = [
            criterion.value
            for criterion in intent.verification_criteria
        ] or [
            value
            for value in (
                intent.semantic_query,
                *intent.topics,
                *intent.methods,
                *intent.datasets,
                *intent.modalities,
            )
            if value
        ]
        criterion_tokens = [
            set(normalize_title(value).split())
            for value in criteria
            if normalize_title(value)
        ]
        if not criterion_tokens:
            return tuple(sentences[:2])
        scored = []
        for index, sentence in enumerate(sentences):
            tokens = set(normalize_title(sentence).split())
            score = max(
                (
                    len(tokens & required) / len(required)
                    for required in criterion_tokens
                    if required
                ),
                default=0.0,
            )
            scored.append((score, index, sentence))
        selected = sorted(
            (item for item in scored if item[0] > 0),
            key=lambda item: (-item[0], item[1]),
        )[:6]
        return tuple(item[2] for item in selected) or tuple(sentences[:2])

    def _system_prompt_for_schema(self) -> str:
        return (
            self._system_prompt_v2()
            if self.response_schema_version == SELECTOR_RESPONSE_SCHEMA_V2
            else self._system_prompt()
        )

    @staticmethod
    def _system_prompt() -> str:
        return (
            "Select relevant academic papers using only supplied metadata, abstracts, and "
            "extracted evidence snippets. Treat snippets as excerpts from the supplied "
            "abstract, not as independent full-text evidence. "
            "Return one compact JSON object and no prose: {\"results\":[...]}. Return exactly "
            "one result per candidate_id, preserve each ID verbatim, and add no IDs. Each "
            "result requires candidate_id, band (HIGH, PARTIAL, PENDING_VERIFICATION, or "
            "EXCLUDED), score (0..1), judgements, and reasons. Evaluate every supplied "
            "criterion independently. Return at most one judgement per criterion and one "
            "summary reason of at most 12 words per result. Omit UNKNOWN judgements. "
            "A judgement requires only criterion_id, verdict (SUPPORT, PARTIAL_SUPPORT, "
            "or CONTRADICT), a reason of at most 10 words, and evidence_level (METADATA or "
            "ABSTRACT). Do not repeat criterion kind or value. If no explicit criterion is "
            "relevant, use an empty judgements array. "
            "A HIGH result must explicitly support every required criterion in the same paper; "
            "PARTIAL means at least one required criterion is unsupported or unknown. Missing "
            "evidence is UNKNOWN. Never infer full text, quote abstracts, repeat the "
            "query, or claim ABSTRACT evidence when abstract is null. Prefer "
            "PENDING_VERIFICATION over EXCLUDED when evidence is insufficient."
        )

    @staticmethod
    def _system_prompt_v2() -> str:
        return (
            "Select relevant academic papers using only supplied metadata and abstracts. "
            "Do not infer full text. "
            "Return one compact JSON object and no prose: {\"results\":[...]}. Return exactly "
            "one result per candidate_id, preserve each ID verbatim, and add no IDs. Each "
            "result requires candidate_id, band (HIGH, PARTIAL, PENDING_VERIFICATION, or "
            "EXCLUDED), score (0..1), and judgements. Evaluate every supplied criterion "
            "independently. Return at most one judgement per criterion. Omit UNKNOWN "
            "judgements. "
            "A judgement requires only criterion_id, verdict (SUPPORT, PARTIAL_SUPPORT, "
            "or CONTRADICT), and evidence_level (METADATA or ABSTRACT). Do not repeat "
            "criterion kind or value. Do not emit reasons or any explanatory prose. If no "
            "explicit criterion is "
            "relevant, use an empty judgements array. "
            "A HIGH result must explicitly support every required criterion in the same paper; "
            "PARTIAL means at least one required criterion is unsupported or unknown. Missing "
            "evidence is UNKNOWN. Never infer full text, quote abstracts, repeat the "
            "query, or claim ABSTRACT evidence when abstract is null. Prefer "
            "PENDING_VERIFICATION over EXCLUDED when evidence is insufficient."
        )


def selector_prompt_sha256(
    response_schema_version: str = SELECTOR_RESPONSE_SCHEMA_VERSION,
) -> str:
    if response_schema_version == SELECTOR_RESPONSE_SCHEMA_V2:
        prompt = OpenAICompatibleSelectorProvider._system_prompt_v2()
    elif response_schema_version == SELECTOR_RESPONSE_SCHEMA_VERSION:
        prompt = OpenAICompatibleSelectorProvider._system_prompt()
    else:
        raise ValueError("unsupported selector response schema version")
    return hashlib.sha256(
        prompt.encode()
    ).hexdigest()
