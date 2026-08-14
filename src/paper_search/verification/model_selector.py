from collections.abc import Sequence
from typing import Literal, Protocol
from uuid import UUID

from pydantic import BaseModel, Field

from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.planning.models import (
    CriterionKind,
    ParsedSearchIntent,
    QueryPurpose,
)
from paper_search.verification.models import (
    CriterionVerdict,
    RelevanceBand,
    VerificationResult,
)
from paper_search.verification.provider import (
    SELECTOR_ABSTRACT_CHAR_LIMIT,
    SelectorBatchResult,
    SelectorProviderError,
)
from paper_search.verification.verifier import DeterministicVerifier


class SelectorProvider(Protocol):
    name: str
    model: str

    async def select(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        *,
        max_output_tokens: int,
    ) -> SelectorBatchResult: ...


class SelectorLimits(BaseModel):
    max_candidates: int = Field(default=8, ge=1, le=1_000)
    batch_size: int = Field(default=4, ge=1, le=20)
    max_batches: int = Field(default=2, ge=1, le=100)
    max_total_tokens: int = Field(default=8_000, ge=100, le=1_000_000)
    max_batch_output_tokens: int = Field(default=3_000, ge=100, le=8_000)
    max_attempts_per_batch: int = Field(default=2, ge=1, le=3)


class ModelVerificationTrace(BaseModel):
    status: Literal["completed", "partial_fallback"]
    provider: str
    model: str
    candidate_count: int
    batch_count: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    elapsed_ms: int
    fallback_count: int
    fallback_reasons: tuple[str, ...] = ()
    fallback_diagnostics: tuple[str, ...] = ()


class SelectionOutcome(BaseModel):
    results: dict[UUID, VerificationResult]
    trace: ModelVerificationTrace


class BoundedModelSelector:
    def __init__(
        self,
        provider: SelectorProvider,
        *,
        limits: SelectorLimits | None = None,
        fallback: DeterministicVerifier | None = None,
    ) -> None:
        self.provider = provider
        self.limits = limits or SelectorLimits()
        self.fallback = fallback or DeterministicVerifier()

    async def select(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
    ) -> SelectionOutcome:
        selected = list(candidates[: self.limits.max_candidates])
        batches = [
            selected[index : index + self.limits.batch_size]
            for index in range(0, len(selected), self.limits.batch_size)
        ][: self.limits.max_batches]
        results: dict[UUID, VerificationResult] = {}
        prompt_tokens = 0
        completion_tokens = 0
        elapsed_ms = 0
        fallback_count = 0
        fallback_reasons: list[str] = []
        fallback_diagnostics: list[str] = []
        for batch in batches:
            estimated_prompt_tokens = self._estimate_prompt_tokens(intent, batch)
            for attempt in range(self.limits.max_attempts_per_batch):
                remaining = (
                    self.limits.max_total_tokens
                    - prompt_tokens
                    - completion_tokens
                )
                if remaining - estimated_prompt_tokens < 100:
                    self._fallback_batch(intent, batch, results)
                    fallback_count += len(batch)
                    fallback_reasons.append("MODEL_TOKEN_BUDGET")
                    break
                try:
                    response = await self.provider.select(
                        intent,
                        batch,
                        max_output_tokens=min(
                            self.limits.max_batch_output_tokens,
                            remaining - estimated_prompt_tokens,
                        ),
                    )
                except SelectorProviderError as error:
                    prompt_tokens += error.prompt_tokens
                    completion_tokens += error.completion_tokens
                    elapsed_ms += error.elapsed_ms
                    if (
                        attempt + 1 < self.limits.max_attempts_per_batch
                        and self._retryable(error.code)
                    ):
                        continue
                    self._fallback_batch(intent, batch, results)
                    fallback_count += len(batch)
                    fallback_reasons.append(error.code)
                    if error.diagnostic:
                        fallback_diagnostics.append(error.diagnostic)
                    break
                prompt_tokens += response.prompt_tokens
                completion_tokens += response.completion_tokens
                elapsed_ms += response.elapsed_ms
                if prompt_tokens + completion_tokens > self.limits.max_total_tokens:
                    self._fallback_batch(intent, batch, results)
                    fallback_count += len(batch)
                    fallback_reasons.append("MODEL_TOKEN_BUDGET_EXCEEDED")
                    break
                try:
                    invalid_candidate_ids = self._validate_batch(
                        intent,
                        batch,
                        response,
                    )
                except ValueError:
                    if attempt + 1 < self.limits.max_attempts_per_batch:
                        continue
                    self._fallback_batch(intent, batch, results)
                    fallback_count += len(batch)
                    fallback_reasons.append("SELECTOR_VALIDATION_FAILED")
                    break
                by_id = {candidate.id: candidate for candidate in batch}
                for result in response.results:
                    if result.candidate_id in invalid_candidate_ids:
                        candidate = by_id[result.candidate_id]
                        results[candidate.id] = self.fallback.verify(
                            intent,
                            candidate,
                        )
                        fallback_count += 1
                        fallback_reasons.append(
                            "SELECTOR_CANDIDATE_VALIDATION_FAILED"
                        )
                        continue
                    results[result.candidate_id] = result
                break
        return SelectionOutcome(
            results=results,
            trace=ModelVerificationTrace(
                status="completed" if fallback_count == 0 else "partial_fallback",
                provider=self.provider.name,
                model=self.provider.model,
                candidate_count=len(selected),
                batch_count=len(batches),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
                elapsed_ms=elapsed_ms,
                fallback_count=fallback_count,
                fallback_reasons=tuple(dict.fromkeys(fallback_reasons)),
                fallback_diagnostics=tuple(dict.fromkeys(fallback_diagnostics)),
            ),
        )

    def _validate_batch(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        response: SelectorBatchResult,
    ) -> set[UUID]:
        expected = {candidate.id for candidate in candidates}
        returned = [result.candidate_id for result in response.results]
        if len(returned) != len(expected) or set(returned) != expected:
            raise ValueError("selector candidate IDs do not match request")
        by_id = {candidate.id: candidate for candidate in candidates}
        invalid_candidate_ids: set[UUID] = set()
        textual_kinds = {
            CriterionKind.TOPIC,
            CriterionKind.METHOD,
            CriterionKind.DATASET,
            CriterionKind.MODALITY,
        }
        hard_metadata_kinds = {
            CriterionKind.YEAR,
            CriterionKind.AUTHOR,
            CriterionKind.VENUE,
            CriterionKind.PUBLICATION_TYPE,
            CriterionKind.EXCLUSION,
        }
        expected_criteria = {
            criterion.criterion_id: criterion
            for criterion in intent.verification_criteria
        }
        exact_titles = {
            normalize_title(query.text)
            for query in intent.generated_queries
            if query.purpose is QueryPurpose.TITLE
        }
        for result in response.results:
            candidate = by_id[result.candidate_id]
            deterministic = self.fallback.verify(intent, candidate)
            if any(
                (
                    judgement.criterion_id not in expected_criteria
                    or judgement.kind
                    is not expected_criteria[judgement.criterion_id].kind
                    or judgement.value
                    != expected_criteria[judgement.criterion_id].value
                )
                for judgement in result.judgements
            ):
                invalid_candidate_ids.add(result.candidate_id)
            if (
                result.band is RelevanceBand.EXCLUDED
                and normalize_title(candidate.title) in exact_titles
            ):
                invalid_candidate_ids.add(result.candidate_id)
            if any(
                judgement.kind in hard_metadata_kinds
                and judgement.verdict is CriterionVerdict.CONTRADICT
                for judgement in deterministic.judgements
            ):
                invalid_candidate_ids.add(result.candidate_id)
            if candidate.abstract is not None:
                continue
            supported = [
                judgement
                for judgement in result.judgements
                if judgement.verdict
                in {CriterionVerdict.SUPPORT, CriterionVerdict.PARTIAL_SUPPORT}
            ]
            if any(
                judgement.kind in textual_kinds
                and judgement.evidence_level == "ABSTRACT"
                for judgement in supported
            ):
                invalid_candidate_ids.add(result.candidate_id)
            if result.band in {"HIGH", "PARTIAL"} and not supported:
                invalid_candidate_ids.add(result.candidate_id)
        return invalid_candidate_ids

    def _fallback_batch(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        results: dict[UUID, VerificationResult],
    ) -> None:
        results.update(
            {
                candidate.id: self.fallback.verify(intent, candidate)
                for candidate in candidates
            }
        )

    @staticmethod
    def _retryable(code: str) -> bool:
        return code in {
            "SELECTOR_OUTPUT_INVALID",
            "SELECTOR_OUTPUT_TRUNCATED",
            "SELECTOR_RATE_LIMITED",
            "SELECTOR_REQUEST_FAILED",
            "SELECTOR_TOKEN_RATE_LIMITED",
        }

    def _estimate_prompt_tokens(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
    ) -> int:
        abstract_char_limit = getattr(
            self.provider,
            "abstract_char_limit",
            SELECTOR_ABSTRACT_CHAR_LIMIT,
        )
        characters = len(intent.original_query)
        characters += sum(
            len(candidate.title)
            + min(len(candidate.abstract or ""), abstract_char_limit)
            for candidate in candidates
        )
        characters += sum(
            len(criterion.value) + len(criterion.kind)
            for criterion in intent.verification_criteria
        )
        return 700 + characters // 3
