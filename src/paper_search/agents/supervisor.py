import json
import time
from enum import StrEnum
from typing import Protocol, Self
from uuid import UUID

import httpx
from pydantic import BaseModel, Field, ValidationError, model_validator

from paper_search.planning.models import ParsedSearchIntent, QueryPurpose
from paper_search.providers import response_model_matches
from paper_search.verification.models import CriterionVerdict


class SupervisorAction(StrEnum):
    REPLAN = "REPLAN"
    SEARCH = "SEARCH"
    EXPAND = "EXPAND"
    VERIFY = "VERIFY"
    STOP = "STOP"


class CriterionCoverage(BaseModel):
    criterion_id: str = Field(pattern=r"^c\d+$")
    verdict: CriterionVerdict
    supporting_candidate_count: int = Field(default=0, ge=0)


class AgentSearchState(BaseModel):
    intent: ParsedSearchIntent
    candidate_ids: tuple[UUID, ...] = ()
    unverified_candidate_ids: tuple[UUID, ...] = ()
    joint_match_candidate_ids: tuple[UUID, ...] = ()
    coverage: tuple[CriterionCoverage, ...] = ()
    searched_queries: tuple[str, ...] = ()
    round_count: int = Field(default=0, ge=0)
    api_calls: int = Field(default=0, ge=0)
    model_tokens: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)
    max_rounds: int = Field(default=4, ge=1, le=50)
    max_api_calls: int = Field(default=20, ge=1, le=500)
    max_model_tokens: int = Field(default=12_000, ge=0, le=1_000_000)
    max_elapsed_ms: int = Field(default=60_000, ge=100, le=3_600_000)
    marginal_yield: float | None = Field(default=None, ge=0.0, le=1.0)
    provider_failures: tuple[str, ...] = ()
    previous_actions: tuple[SupervisorAction, ...] = ()

    @property
    def remaining_rounds(self) -> int:
        return max(0, self.max_rounds - self.round_count)

    @property
    def remaining_api_calls(self) -> int:
        return max(0, self.max_api_calls - self.api_calls)

    @property
    def remaining_model_tokens(self) -> int:
        return max(0, self.max_model_tokens - self.model_tokens)

    @property
    def remaining_elapsed_ms(self) -> int:
        return max(0, self.max_elapsed_ms - self.elapsed_ms)

    @property
    def budget_exhausted(self) -> bool:
        return (
            self.remaining_rounds == 0
            or self.remaining_api_calls == 0
            or self.remaining_model_tokens == 0
            or self.remaining_elapsed_ms == 0
        )


class SupervisorDecision(BaseModel):
    action: SupervisorAction
    target_criterion_ids: tuple[str, ...] = Field(default=(), max_length=12)
    query: str | None = Field(default=None, min_length=2, max_length=300)
    query_purpose: QueryPurpose | None = None
    seed_ids: tuple[UUID, ...] = Field(default=(), max_length=5)
    candidate_ids: tuple[UUID, ...] = Field(default=(), max_length=100)
    reason: str = Field(min_length=2, max_length=160)

    @model_validator(mode="after")
    def validate_action_arguments(self) -> Self:
        if self.action in {SupervisorAction.REPLAN, SupervisorAction.SEARCH}:
            if (
                (self.query is None and not self.target_criterion_ids)
                or self.seed_ids
                or self.candidate_ids
            ):
                raise ValueError(
                    "REPLAN/SEARCH require a target or instruction and forbid candidate IDs"
                )
        elif self.action is SupervisorAction.EXPAND:
            if self.query is not None or not self.seed_ids or self.candidate_ids:
                raise ValueError("EXPAND requires seed_ids only")
        elif self.action is SupervisorAction.VERIFY:
            if self.query is not None or self.seed_ids or not self.candidate_ids:
                raise ValueError("VERIFY requires candidate_ids only")
        elif self.query is not None or self.seed_ids or self.candidate_ids:
            raise ValueError("STOP forbids query and candidate IDs")
        return self


class SupervisorProviderError(RuntimeError):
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


class SupervisorProviderResult(BaseModel):
    decision: SupervisorDecision
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    elapsed_ms: int = Field(default=0, ge=0)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class SupervisorProvider(Protocol):
    name: str
    model: str

    async def decide(
        self,
        state: AgentSearchState,
        *,
        max_output_tokens: int,
    ) -> SupervisorProviderResult: ...


class OpenAICompatibleSupervisorProvider:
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
        state: AgentSearchState,
        *,
        max_output_tokens: int,
    ) -> SupervisorProviderResult:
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
                        self._supervisor_input(state),
                        ensure_ascii=False,
                    ),
                },
            ],
        }
        if self.model == "deepseek-v4-flash":
            payload["thinking"] = {"type": "disabled"}
        else:
            payload["enable_thinking"] = False
        prompt_tokens = 0
        completion_tokens = 0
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
                response.raise_for_status()
                body = response.json()
            usage = body.get("usage") if isinstance(body, dict) else {}
            prompt_tokens = self._token_count(usage, "prompt_tokens")
            completion_tokens = self._token_count(usage, "completion_tokens")
            choice = body["choices"][0]
            message = choice["message"]
            if self.model == "deepseek-v4-flash":
                if not response_model_matches(
                    self.model, body.get("model"), self.base_url
                ):
                    raise SupervisorProviderError(
                        "SUPERVISOR_MODEL_MISMATCH",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if "reasoning_content" in message:
                    raise SupervisorProviderError(
                        "SUPERVISOR_REASONING_ENABLED",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
                if prompt_tokens + completion_tokens <= 0:
                    raise SupervisorProviderError(
                        "SUPERVISOR_ZERO_TOKENS",
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        elapsed_ms=int((time.monotonic() - started) * 1000),
                    )
            content = message["content"]
            decision = self._parse_decision(content, state)
            self._validate_decision(state, decision)
        except httpx.HTTPStatusError as error:
            raise SupervisorProviderError(
                self._classify_http_error(error.response),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        except httpx.HTTPError as error:
            raise SupervisorProviderError(
                "SUPERVISOR_REQUEST_FAILED",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        except (KeyError, TypeError, ValueError, ValidationError) as error:
            raise SupervisorProviderError(
                "SUPERVISOR_OUTPUT_INVALID",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=int((time.monotonic() - started) * 1000),
            ) from error
        return SupervisorProviderResult(
            decision=decision,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=int((time.monotonic() - started) * 1000),
        )

    @staticmethod
    def _supervisor_input(state: AgentSearchState) -> dict[str, object]:
        return {
            "query": state.intent.original_query,
            "intent": {
                "task_type": state.intent.task_type,
                "topics": state.intent.topics,
                "methods": state.intent.methods,
                "datasets": state.intent.datasets,
                "modalities": state.intent.modalities,
                "authors": state.intent.authors,
                "venues": state.intent.venues,
                "year_from": state.intent.year_from,
                "year_to": state.intent.year_to,
                "publication_types": state.intent.publication_types,
                "exclusions": state.intent.exclusions,
            },
            "coverage": [
                item.model_dump(mode="json")
                for item in state.coverage
            ],
            "candidate_ids": [str(value) for value in state.candidate_ids],
            "unverified_candidate_ids": [
                str(value) for value in state.unverified_candidate_ids
            ],
            "joint_match_candidate_ids": [
                str(value) for value in state.joint_match_candidate_ids
            ],
            "searched_queries": state.searched_queries,
            "marginal_yield": state.marginal_yield,
            "provider_failures": state.provider_failures,
            "previous_actions": state.previous_actions,
            "remaining_budget": {
                "rounds": state.remaining_rounds,
                "api_calls": state.remaining_api_calls,
                "model_tokens": state.remaining_model_tokens,
                "elapsed_ms": state.remaining_elapsed_ms,
            },
        }

    @staticmethod
    def _parse_decision(
        content: object,
        state: AgentSearchState,
    ) -> SupervisorDecision:
        if not isinstance(content, str):
            raise ValueError("supervisor content must be a string")
        normalized = content.strip()
        if normalized.startswith("```") and normalized.endswith("```"):
            normalized = normalized[3:-3].strip()
            if normalized.casefold().startswith("json"):
                normalized = normalized[4:].strip()
        payload = json.loads(normalized)
        if isinstance(payload, dict) and isinstance(payload.get("decision"), dict):
            payload = payload["decision"]
        if not isinstance(payload, dict):
            raise ValueError("supervisor output must be an object")
        if payload.get("query") is None and isinstance(
            payload.get("search_instruction"), str
        ):
            payload["query"] = payload["search_instruction"]
        if isinstance(payload.get("action"), str):
            payload["action"] = payload["action"].upper()
        if isinstance(payload.get("query_purpose"), str):
            payload["query_purpose"] = payload["query_purpose"].upper()
        for field in ("target_criterion_ids", "seed_ids", "candidate_ids"):
            if payload.get(field) is None:
                payload[field] = []
        criterion_aliases = {
            " ".join(value.casefold().split()): criterion.criterion_id
            for criterion in state.intent.verification_criteria
            for value in (criterion.criterion_id, criterion.value)
        }
        payload["target_criterion_ids"] = list(
            dict.fromkeys(
                criterion_aliases[normalized]
                for value in payload["target_criterion_ids"]
                if isinstance(value, str)
                and (
                    normalized := " ".join(value.casefold().split())
                ) in criterion_aliases
            )
        )
        payload.setdefault("query", None)
        payload.setdefault("query_purpose", None)
        if isinstance(payload.get("reason"), str):
            payload["reason"] = payload["reason"][:160]
        return SupervisorDecision.model_validate(payload)

    @staticmethod
    def _validate_decision(
        state: AgentSearchState,
        decision: SupervisorDecision,
    ) -> None:
        criterion_ids = {
            criterion.criterion_id
            for criterion in state.intent.verification_criteria
        }
        if not set(decision.target_criterion_ids) <= criterion_ids:
            raise ValueError("unknown target criterion")
        candidate_ids = set(state.candidate_ids)
        if not set(decision.seed_ids) <= candidate_ids:
            raise ValueError("unknown expansion seed")
        if not set(decision.candidate_ids) <= candidate_ids:
            raise ValueError("unknown verification candidate")
        if (
            decision.action in {
                SupervisorAction.REPLAN,
                SupervisorAction.SEARCH,
                SupervisorAction.EXPAND,
            }
            and state.budget_exhausted
        ):
            raise ValueError("decision exceeds budget")
        if decision.query is not None:
            normalized = " ".join(decision.query.casefold().split())
            previous = {
                " ".join(query.casefold().split())
                for query in (
                    state.intent.original_query,
                    *state.searched_queries,
                )
            }
            if normalized in previous:
                raise ValueError("duplicate supervisor query")

    @staticmethod
    def _system_prompt() -> str:
        return (
            "You are the sole Supervisor of a bounded academic-search workflow. "
            "Return exactly one JSON decision and no prose. Allowed actions are REPLAN, "
            "SEARCH, EXPAND, VERIFY, and STOP. Use only supplied constraints, coverage, "
            "candidate IDs, query history, failures, and remaining budget. REPLAN or SEARCH "
            "must identify uncovered target criteria and may include a concise search "
            "instruction for the Crawler; it does not execute the query itself. EXPAND requires "
            "one to five supplied candidate IDs. VERIFY requires supplied unverified candidate "
            "IDs, including candidates needing boundary or conflict review. STOP carries no "
            "query or IDs. target_criterion_ids may contain only supplied "
            "criterion IDs. Explicit year, venue, author, publication type, and exclusion "
            "constraints are immutable. Prefer VERIFY when promising candidates lack evidence; "
            "prefer SEARCH for uncovered semantic conditions; prefer EXPAND only from a strong "
            "seed. Criterion-level coverage from different papers is not a valid joint match. "
            "Do not STOP for sufficient coverage unless joint_match_candidate_ids is non-empty; "
            "otherwise SEARCH, EXPAND, or VERIFY while budget remains. STOP when at least one "
            "joint match exists, marginal yield is low, or no safe action remains. Never invent "
            "papers, identifiers, evidence, or constraints. Keep reason "
            "under 24 words."
        )

    @staticmethod
    def _token_count(usage: object, key: str) -> int:
        if not isinstance(usage, dict):
            return 0
        try:
            return max(0, int(usage.get(key) or 0))
        except (TypeError, ValueError):
            return 0

    @staticmethod
    def _classify_http_error(response: httpx.Response) -> str:
        if response.status_code == 401:
            return "SUPERVISOR_AUTH_FAILED"
        if response.status_code == 403:
            return "SUPERVISOR_ACCESS_DENIED"
        if response.status_code == 429:
            return "SUPERVISOR_RATE_LIMITED"
        return "SUPERVISOR_REQUEST_FAILED"


class BoundedSupervisor:
    def __init__(
        self,
        provider: SupervisorProvider,
        *,
        max_output_tokens: int = 2_000,
        max_attempts: int = 2,
    ) -> None:
        self.provider = provider
        self.max_output_tokens = max_output_tokens
        self.max_attempts = max_attempts

    async def decide(self, state: AgentSearchState) -> SupervisorProviderResult:
        if state.budget_exhausted:
            return self._fallback("budget exhausted")
        prompt_tokens = 0
        completion_tokens = 0
        elapsed_ms = 0
        for attempt in range(self.max_attempts):
            try:
                result = await self.provider.decide(
                    state,
                    max_output_tokens=self.max_output_tokens,
                )
            except SupervisorProviderError as error:
                prompt_tokens += error.prompt_tokens
                completion_tokens += error.completion_tokens
                elapsed_ms += error.elapsed_ms
                if (
                    attempt + 1 < self.max_attempts
                    and self._retryable(error.code)
                ):
                    continue
                return self._handle_error(
                    state,
                    error.code,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    elapsed_ms=elapsed_ms,
                )
            result = result.model_copy(
                update={
                    "prompt_tokens": prompt_tokens + result.prompt_tokens,
                    "completion_tokens": (
                        completion_tokens + result.completion_tokens
                    ),
                    "elapsed_ms": elapsed_ms + result.elapsed_ms,
                }
            )
            if (
                result.decision.action is SupervisorAction.STOP
                and not state.joint_match_candidate_ids
            ):
                return self._continue_search(
                    state,
                    "continue search because no joint match exists",
                    prompt_tokens=result.prompt_tokens,
                    completion_tokens=result.completion_tokens,
                    elapsed_ms=result.elapsed_ms,
                )
            if (
                result.decision.action is SupervisorAction.STOP
                and state.joint_match_candidate_ids
                and SupervisorAction.VERIFY not in state.previous_actions
            ):
                return result.model_copy(
                    update={
                        "decision": SupervisorDecision(
                            action=SupervisorAction.VERIFY,
                            candidate_ids=state.joint_match_candidate_ids[:100],
                            reason="strong-model boundary review before stop",
                        )
                    }
                )
            return result
        raise AssertionError("supervisor attempt loop did not return")

    def _handle_error(
        self,
        state: AgentSearchState,
        code: str,
        *,
        prompt_tokens: int,
        completion_tokens: int,
        elapsed_ms: int,
    ) -> SupervisorProviderResult:
        if state.unverified_candidate_ids:
            return SupervisorProviderResult(
                decision=SupervisorDecision(
                    action=SupervisorAction.VERIFY,
                    candidate_ids=state.unverified_candidate_ids[:100],
                    reason=f"safe verification fallback: {code}"[:160],
                ),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=elapsed_ms,
            )
        if not state.joint_match_candidate_ids:
            return self._continue_search(
                state,
                f"continue search after {code}",
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=elapsed_ms,
            )
        return self._fallback(
            code,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _retryable(code: str) -> bool:
        return code in {
            "SUPERVISOR_OUTPUT_INVALID",
            "SUPERVISOR_RATE_LIMITED",
            "SUPERVISOR_REQUEST_FAILED",
        }

    @staticmethod
    def _continue_search(
        state: AgentSearchState,
        reason: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> SupervisorProviderResult:
        covered = {
            item.criterion_id
            for item in state.coverage
            if item.verdict is CriterionVerdict.SUPPORT
        }
        target_ids = tuple(
            criterion.criterion_id
            for criterion in state.intent.verification_criteria
            if criterion.criterion_id not in covered
        )
        if not target_ids:
            target_ids = tuple(
                criterion.criterion_id
                for criterion in state.intent.verification_criteria
            )
        query = None
        query_purpose = None
        if not target_ids:
            generated = next(
                (
                    item
                    for item in state.intent.generated_queries
                    if item.text not in state.searched_queries
                ),
                state.intent.generated_queries[0],
            )
            query = generated.text
            query_purpose = generated.purpose
        return SupervisorProviderResult(
            decision=SupervisorDecision(
                action=SupervisorAction.SEARCH,
                target_criterion_ids=target_ids[:12],
                query=query,
                query_purpose=query_purpose,
                reason=reason[:160],
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
        )

    @staticmethod
    def _fallback(
        reason: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> SupervisorProviderResult:
        return SupervisorProviderResult(
            decision=SupervisorDecision(
                action=SupervisorAction.STOP,
                reason=f"safe stop: {reason}"[:160],
            ),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            elapsed_ms=elapsed_ms,
        )
