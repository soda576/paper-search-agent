import json
import time
from collections.abc import Sequence
from enum import StrEnum
from typing import Protocol
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, ValidationError, model_validator

from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent
from paper_search.providers import response_model_matches

CRAWLER_ABSTRACT_CHAR_LIMIT = 1_000


class CrawlerAction(StrEnum):
    SEARCH = "SEARCH"
    EXPAND = "EXPAND"
    STOP = "STOP"


class CrawlerQueryType(StrEnum):
    TITLE = "TITLE"
    TOPIC = "TOPIC"
    METHOD = "METHOD"
    APPLICATION = "APPLICATION"
    LIMITATION = "LIMITATION"


class CrawlerGoal(BaseModel):
    target_criterion_ids: tuple[str, ...] = Field(default=(), max_length=12)
    instruction: str | None = Field(default=None, min_length=2, max_length=300)


class CrawlerDecision(BaseModel):
    action: CrawlerAction
    query: str | None = Field(default=None, min_length=2, max_length=300)
    query_type: CrawlerQueryType | None = None
    seed_ids: tuple[UUID, ...] = Field(default=(), max_length=5)
    reason: str = Field(min_length=2, max_length=120)

    @model_validator(mode="after")
    def validate_action_arguments(self) -> "CrawlerDecision":
        if self.action is CrawlerAction.SEARCH:
            if self.query is None or self.seed_ids:
                raise ValueError("SEARCH requires query and forbids seed_ids")
        elif self.action is CrawlerAction.EXPAND:
            if self.query is not None or self.query_type is not None or not self.seed_ids:
                raise ValueError("EXPAND requires seed_ids and forbids query")
        elif self.query is not None or self.query_type is not None or self.seed_ids:
            raise ValueError("STOP forbids query and seed_ids")
        return self


class CrawlerProviderError(RuntimeError):
    def __init__(
        self,
        code: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> None:
        super().__init__(code)
        self.code = code
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.elapsed_ms = elapsed_ms


class CrawlerProviderResult(BaseModel):
    decision: CrawlerDecision
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_ms: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class CrawlerProvider(Protocol):
    name: str
    model: str

    async def decide(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision],
        *,
        max_output_tokens: int,
        goal: CrawlerGoal | None = None,
    ) -> CrawlerProviderResult: ...


class OpenAICompatibleCrawlerProvider:
    name = "openai_compatible"

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = api_key
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.transport = transport

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(base_url={self.base_url!r}, "
            f"model={self.model!r}, api_key=<redacted>)"
        )

    async def decide(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision],
        *,
        max_output_tokens: int,
        goal: CrawlerGoal | None = None,
    ) -> CrawlerProviderResult:
        started = time.monotonic()
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_tokens": max_output_tokens,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": self._system_prompt()},
                {
                    "role": "user",
                    "content": json.dumps(
                        self._crawler_input(intent, candidates, history, goal),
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
                    raise CrawlerProviderError(self._classify_http_error(response))
                response.raise_for_status()
                body = response.json()
        except CrawlerProviderError:
            raise
        except (httpx.HTTPError, ValueError) as error:
            raise CrawlerProviderError("CRAWLER_REQUEST_FAILED") from error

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
                    raise CrawlerProviderError(
                        "CRAWLER_MODEL_MISMATCH",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if "reasoning_content" in message:
                    raise CrawlerProviderError(
                        "CRAWLER_REASONING_ENABLED",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if prompt_tokens + completion_tokens <= 0:
                    raise CrawlerProviderError(
                        "CRAWLER_ZERO_TOKENS",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
            content = message["content"]
        except (KeyError, TypeError) as error:
            raise CrawlerProviderError(
                (
                    "CRAWLER_OUTPUT_TRUNCATED"
                    if finish_reason == "length"
                    else "CRAWLER_OUTPUT_INVALID"
                ),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        try:
            decision = self._parse_decision(content)
        except json.JSONDecodeError as error:
            code = "CRAWLER_OUTPUT_JSON_INVALID"
            if finish_reason == "length":
                code = "CRAWLER_OUTPUT_TRUNCATED"
            raise CrawlerProviderError(
                code,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        except ValidationError as error:
            first = error.errors()[0]
            location = "_".join(str(part).upper() for part in first["loc"])
            error_type = str(first["type"]).upper()
            raise CrawlerProviderError(
                f"CRAWLER_OUTPUT_SCHEMA_{location}_{error_type}",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        except (TypeError, ValueError) as error:
            raise CrawlerProviderError(
                "CRAWLER_OUTPUT_INVALID",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        return CrawlerProviderResult(
            decision=decision,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=int((time.monotonic() - started) * 1000),
        )

    @staticmethod
    def _parse_decision(content: object) -> CrawlerDecision:
        if not isinstance(content, str):
            raise ValueError("crawler content must be a string")
        normalized = content.strip()
        if normalized.startswith("```") and normalized.endswith("```"):
            normalized = normalized[3:-3].strip()
            if normalized.casefold().startswith("json"):
                normalized = normalized[4:].strip()
        payload = json.loads(normalized)
        if not isinstance(payload, dict):
            raise ValueError("crawler output must be an object")
        if set(payload) == {"decision"} and isinstance(payload["decision"], dict):
            payload = payload["decision"]
        payload.setdefault("query", None)
        payload.setdefault("seed_ids", [])
        if payload["seed_ids"] is None:
            payload["seed_ids"] = []
        if isinstance(payload.get("action"), str):
            payload["action"] = payload["action"].upper()
        if isinstance(payload.get("query_type"), str):
            payload["query_type"] = payload["query_type"].upper()
        if payload.get("action") == CrawlerAction.SEARCH:
            payload["seed_ids"] = []
        elif payload.get("action") == CrawlerAction.EXPAND:
            payload["query"] = None
            payload["query_type"] = None
        elif payload.get("action") == CrawlerAction.STOP:
            payload["query"] = None
            payload["query_type"] = None
            payload["seed_ids"] = []
        if isinstance(payload.get("reason"), str):
            payload["reason"] = payload["reason"][:120]
        return CrawlerDecision.model_validate(payload)

    @staticmethod
    def _crawler_input(
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision],
        goal: CrawlerGoal | None = None,
    ) -> dict[str, object]:
        return {
            "query": intent.original_query,
            "constraints": {
                "topics": intent.topics,
                "methods": intent.methods,
                "datasets": intent.datasets,
                "modalities": intent.modalities,
                "authors": intent.authors,
                "venues": intent.venues,
                "year_from": intent.year_from,
                "year_to": intent.year_to,
                "publication_types": intent.publication_types,
                "exclusions": intent.exclusions,
            },
            "candidates": [
                {
                    "candidate_id": str(candidate.id),
                    "title": candidate.title,
                    "abstract": (
                        candidate.abstract[:CRAWLER_ABSTRACT_CHAR_LIMIT]
                        if candidate.abstract
                        else None
                    ),
                    "year": candidate.year,
                }
                for candidate in candidates
            ],
            "history": [decision.model_dump(mode="json") for decision in history],
            "supervisor_goal": (
                goal.model_dump(mode="json") if goal is not None else None
            ),
        }

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are a bounded academic-retrieval Crawler. Decide exactly one next action "
            "using only the supplied query, constraints, candidates, and history. Return one "
            "JSON object and no prose. Allowed schemas: "
            '{"action":"SEARCH","query":"...","query_type":'
            '"TITLE|TOPIC|METHOD|APPLICATION|LIMITATION",'
            '"seed_ids":[],"reason":"..."}, '
            '{"action":"EXPAND","query":null,"seed_ids":["candidate UUID"],"reason":"..."}, '
            'or {"action":"STOP","query":null,"seed_ids":[],"reason":"..."}. '
            "SEARCH must be one concise bibliographic query and must not repeat the original "
            "query or history. A request phrased as finding the singular paper that introduced "
            "or demonstrated a distinctive method describes one landmark paper. For that "
            "request, SEARCH must use query_type TITLE and the likely canonical English title "
            "or its most distinctive "
            "title phrase; this is allowed as a retrieval hypothesis but is not evidence that "
            "the paper exists or matches. For a broad multi-paper request, use query_type TOPIC "
            "and only two to six "
            "of the rarest high-information English terms. Do not include years, repeat "
            "structured filters, copy every condition, write a full sentence, or add an "
            "explanation. Prefer one rare phrase over a checklist of methods and datasets. "
            "When relevant candidate abstracts are available, evolve queries from their "
            "explicit evidence. Use METHOD for an unseen technical approach, APPLICATION for "
            "an unseen task or use case, and LIMITATION for an unmet requirement or adjacent "
            "direction. Across successive SEARCH actions, prefer an unused one of METHOD, "
            "APPLICATION, and LIMITATION; never infer a limitation not stated in the supplied "
            "evidence. "
            "EXPAND may use only supplied candidate IDs and at most five seeds. "
            "STOP when results already cover the request, evidence is insufficient, or no "
            "safe non-duplicate action exists. Never invent papers, identifiers, authors, or "
            "facts. Missing abstracts are unknown, not negative evidence. An exclusion is a "
            "hard constraint. Candidate count alone never proves coverage. Use STOP only "
            "when supplied candidates visibly contain a strong match for the requested "
            "paper or conditions; when the canonical topic or title is absent, prefer a "
            "focused SEARCH. Keep reason under 20 words. Examples: Chinese topic with an "
            "English method -> SEARCH the "
            "English method plus topic; English query missing a dataset -> SEARCH topic plus "
            "dataset; mixed Chinese-English query -> keep useful English technical terms; "
            "a relevant ResNet or GAN paper must not be rejected because its title lacks the "
            "acronym; missing abstract -> do not claim irrelevance; explicit exclusion -> "
            "never search for or expand an excluded method. When supervisor_goal is supplied, "
            "generate the concrete retrieval action that addresses its target criteria; treat "
            "its instruction as a search objective, not as evidence or an immutable query."
        )

    @staticmethod
    def _safe_token_count(usage: object, key: str) -> int:
        if not isinstance(usage, dict):
            return 0
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _classify_http_error(response: httpx.Response) -> str:
        if response.status_code == 401:
            return "CRAWLER_AUTH_FAILED"
        if response.status_code == 403:
            return "CRAWLER_ACCESS_DENIED"
        if response.status_code == 429:
            return "CRAWLER_RATE_LIMITED"
        return "CRAWLER_REQUEST_FAILED"


class CrawlerLimits(BaseModel):
    max_candidates: int = Field(default=20, ge=1, le=50)
    max_decisions: int = Field(default=12, ge=1, le=30)
    max_total_tokens: int = Field(default=64_000, ge=100, le=500_000)
    max_output_tokens: int = Field(default=1_500, ge=100, le=8_000)


class CrawlerTrace(BaseModel):
    status: str
    provider: str
    model: str
    decision_number: int
    action: CrawlerAction
    query: str | None = None
    seed_ids: tuple[UUID, ...] = ()
    reason: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_ms: int
    fallback_reason: str | None = None


class CrawlerOutcome(BaseModel):
    decision: CrawlerDecision
    trace: CrawlerTrace


class BoundedCrawler:
    def __init__(
        self,
        provider: CrawlerProvider,
        *,
        limits: CrawlerLimits | None = None,
    ) -> None:
        self.provider = provider
        self.limits = limits or CrawlerLimits()

    async def decide(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision] = (),
        *,
        goal: CrawlerGoal | None = None,
    ) -> CrawlerOutcome:
        decision_number = len(history) + 1
        if decision_number > self.limits.max_decisions:
            return self._fallback(decision_number, "CRAWLER_DECISION_BUDGET")
        selected = list(candidates[: self.limits.max_candidates])
        estimated_prompt_tokens = self._estimate_prompt_tokens(
            intent,
            selected,
            history,
            goal,
        )
        if estimated_prompt_tokens + 100 > self.limits.max_total_tokens:
            return self._fallback(decision_number, "CRAWLER_TOKEN_BUDGET")
        try:
            provider_arguments = {
                "max_output_tokens": min(
                    self.limits.max_output_tokens,
                    self.limits.max_total_tokens - estimated_prompt_tokens,
                )
            }
            if goal is not None:
                provider_arguments["goal"] = goal
            result = await self.provider.decide(
                intent,
                selected,
                history,
                **provider_arguments,
            )
        except CrawlerProviderError as error:
            return self._fallback(
                decision_number,
                error.code,
                prompt_tokens=error.prompt_tokens,
                completion_tokens=error.completion_tokens,
                elapsed_ms=error.elapsed_ms,
            )
        if result.total_tokens > self.limits.max_total_tokens:
            return self._fallback(
                decision_number,
                "CRAWLER_TOKEN_BUDGET_EXCEEDED",
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                elapsed_ms=result.elapsed_ms,
            )
        invalid_reason = self._invalid_decision(result.decision, intent, selected, history)
        if invalid_reason is not None:
            return self._fallback(
                decision_number,
                invalid_reason,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                elapsed_ms=result.elapsed_ms,
            )
        return CrawlerOutcome(
            decision=result.decision,
            trace=CrawlerTrace(
                status="completed",
                provider=self.provider.name,
                model=self.provider.model,
                decision_number=decision_number,
                action=result.decision.action,
                query=result.decision.query,
                seed_ids=result.decision.seed_ids,
                reason=result.decision.reason,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                total_tokens=result.total_tokens,
                elapsed_ms=result.elapsed_ms,
            ),
        )

    def _fallback(
        self,
        decision_number: int,
        reason: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> CrawlerOutcome:
        decision = CrawlerDecision(
            action=CrawlerAction.STOP,
            reason="Crawler stopped safely",
        )
        return CrawlerOutcome(
            decision=decision,
            trace=CrawlerTrace(
                status="fallback",
                provider=self.provider.name,
                model=self.provider.model,
                decision_number=decision_number,
                action=CrawlerAction.STOP,
                reason=decision.reason,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                elapsed_ms=elapsed_ms,
                fallback_reason=reason,
            ),
        )

    @staticmethod
    def _invalid_decision(
        decision: CrawlerDecision,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision],
    ) -> str | None:
        if decision.action is CrawlerAction.SEARCH:
            normalized = " ".join((decision.query or "").casefold().split())
            used_queries = {
                " ".join(text.casefold().split())
                for text in (
                    intent.original_query,
                    *(item.query for item in history if item.query is not None),
                )
            }
            if normalized in used_queries:
                return "CRAWLER_DUPLICATE_QUERY"
        if decision.action is CrawlerAction.EXPAND:
            candidate_ids = {candidate.id for candidate in candidates}
            if any(seed_id not in candidate_ids for seed_id in decision.seed_ids):
                return "CRAWLER_UNKNOWN_SEED"
        return None

    @staticmethod
    def _estimate_prompt_tokens(
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        history: Sequence[CrawlerDecision],
        goal: CrawlerGoal | None = None,
    ) -> int:
        character_count = len(intent.original_query)
        character_count += sum(
            len(candidate.title)
            + min(len(candidate.abstract or ""), CRAWLER_ABSTRACT_CHAR_LIMIT)
            for candidate in candidates
        )
        character_count += sum(len(item.query or "") + len(item.reason) for item in history)
        if goal is not None:
            character_count += len(goal.instruction or "")
            character_count += sum(len(value) for value in goal.target_criterion_ids)
        return 350 + character_count // 3
