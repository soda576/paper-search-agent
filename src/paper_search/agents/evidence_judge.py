import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from paper_search.graph.store import QueryGraphStore
from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.orchestration.enums import PoolType
from paper_search.orchestration.models import SearchState
from paper_search.planning.models import CriterionKind, ParsedSearchIntent
from paper_search.verification.model_selector import BoundedModelSelector
from paper_search.verification.models import (
    CriterionDecision,
    CriterionJudgement,
    CriterionVerdict,
    EvidenceLocation,
    JudgeOutcome,
    JudgeTrace,
    PaperEvidenceDecision,
    RelevanceBand,
    VerificationResult,
)
from paper_search.verification.verifier import DeterministicVerifier


class JudgeLimits(BaseModel):
    max_candidates: int = Field(default=1_000, ge=1, le=1_000)
    max_model_tokens: int = Field(default=600_000, ge=0, le=1_000_000)


class EvidenceJudge:
    def __init__(
        self,
        selector: BoundedModelSelector | None = None,
        *,
        fallback: DeterministicVerifier | None = None,
        limits: JudgeLimits | None = None,
    ) -> None:
        self.selector = selector
        self.fallback = fallback or DeterministicVerifier()
        self.limits = limits or JudgeLimits()

    async def judge(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
    ) -> JudgeOutcome:
        selected = list(candidates[: self.limits.max_candidates])
        deterministic_results = {
            candidate.id: self.fallback.verify(intent, candidate)
            for candidate in selected
        }
        results = deterministic_results.copy()
        batch_count = 0
        prompt_tokens = 0
        completion_tokens = 0
        elapsed_ms = 0
        fallback_count = 0
        fallback_reasons: list[str] = []
        provider_name: str | None = None
        model_name: str | None = None
        if self.selector is not None and self.limits.max_model_tokens > 0:
            chunk_size = self.selector.limits.max_candidates
            for offset in range(0, len(selected), chunk_size):
                chunk = selected[offset : offset + chunk_size]
                if prompt_tokens + completion_tokens >= self.limits.max_model_tokens:
                    fallback_count += len(chunk)
                    fallback_reasons.append("JUDGE_MODEL_TOKEN_BUDGET")
                    continue
                outcome = await self.selector.select(intent, chunk)
                if provider_name is None:
                    provider_name = outcome.trace.provider
                    model_name = outcome.trace.model
                elif (
                    provider_name != outcome.trace.provider
                    or model_name != outcome.trace.model
                ):
                    raise RuntimeError("Evidence Judge selector trace changed provider or model")
                results.update(outcome.results)
                batch_count += outcome.trace.batch_count
                prompt_tokens += outcome.trace.prompt_tokens
                completion_tokens += outcome.trace.completion_tokens
                elapsed_ms += outcome.trace.elapsed_ms
                fallback_count += outcome.trace.fallback_count
                fallback_reasons.extend(outcome.trace.fallback_reasons)
        decisions = tuple(
            self._paper_decision(
                intent, candidate, results[candidate.id], deterministic_results[candidate.id]
            )
            for candidate in selected
        )
        return JudgeOutcome(
            decisions=decisions,
            related_pool=tuple(
                decision.paper_id
                for decision in decisions
                if decision.pool is PoolType.RELATED
            ),
            review_pool=tuple(
                decision.paper_id
                for decision in decisions
                if decision.pool is PoolType.REVIEW
            ),
            rejected_pool=tuple(
                decision.paper_id
                for decision in decisions
                if decision.pool is PoolType.REJECTED
            ),
            trace=JudgeTrace(
                mode=(
                    "model_with_fallback"
                    if self.selector is not None
                    else "deterministic"
                ),
                candidate_count=len(selected),
                batch_count=batch_count,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                elapsed_ms=elapsed_ms,
                fallback_count=fallback_count,
                fallback_reasons=tuple(dict.fromkeys(fallback_reasons)),
                provider=provider_name,
                model=model_name,
            ),
        )

    def _paper_decision(
        self,
        intent: ParsedSearchIntent,
        candidate: PaperCandidate,
        result: VerificationResult,
        deterministic: VerificationResult,
    ) -> PaperEvidenceDecision:
        model_by_id = {
            judgement.criterion_id: judgement
            for judgement in result.judgements
        }
        deterministic_by_id = {
            judgement.criterion_id: judgement
            for judgement in deterministic.judgements
        }
        criterion_decisions = tuple(
            self._criterion_decision(
                criterion.kind,
                candidate,
                model_by_id.get(criterion.criterion_id)
                or deterministic_by_id[criterion.criterion_id],
                result.score,
            )
            for criterion in intent.verification_criteria
        )
        required_ids = {
            criterion.criterion_id
            for criterion in intent.verification_criteria
            if criterion.required
        }
        required = [
            decision
            for decision in criterion_decisions
            if decision.criterion_id in required_ids
        ]
        if any(
            decision.status is CriterionVerdict.CONTRADICT
            for decision in required
        ):
            pool = PoolType.REJECTED
        elif required and all(
            decision.status is CriterionVerdict.SUPPORT
            for decision in required
        ):
            pool = PoolType.RELATED
        elif not required and result.band is RelevanceBand.HIGH:
            pool = PoolType.RELATED
        elif not required and result.band is RelevanceBand.EXCLUDED:
            pool = PoolType.REJECTED
        else:
            pool = PoolType.REVIEW
        unresolved = tuple(
            decision.reason
            for decision in criterion_decisions
            if decision.status
            in {CriterionVerdict.UNKNOWN, CriterionVerdict.PARTIAL_SUPPORT}
        )
        return PaperEvidenceDecision(
            paper_id=candidate.id,
            criterion_decisions=criterion_decisions,
            pool=pool,
            joint_required_match=(
                bool(required)
                and all(
                    decision.status is CriterionVerdict.SUPPORT
                    for decision in required
                )
            ),
            unresolved_reasons=unresolved,
        )

    def _criterion_decision(
        self,
        kind: CriterionKind,
        candidate: PaperCandidate,
        judgement: CriterionJudgement,
        score: float,
    ) -> CriterionDecision:
        evidence_text, location = self._evidence(kind, candidate, judgement)
        status = judgement.verdict
        if (
            status
            in {CriterionVerdict.SUPPORT, CriterionVerdict.PARTIAL_SUPPORT}
            and not evidence_text
        ):
            status = CriterionVerdict.UNKNOWN
        confidence = {
            CriterionVerdict.SUPPORT: score,
            CriterionVerdict.PARTIAL_SUPPORT: min(score, 0.7),
            CriterionVerdict.UNKNOWN: min(score, 0.4),
            CriterionVerdict.CONTRADICT: max(0.5, 1.0 - score),
        }[status]
        return CriterionDecision(
            criterion_id=judgement.criterion_id,
            status=status,
            evidence_level=judgement.evidence_level,
            evidence_text=evidence_text,
            evidence_location=location,
            confidence=confidence,
            reason=judgement.reason,
        )

    @staticmethod
    def _evidence(
        kind: CriterionKind,
        candidate: PaperCandidate,
        judgement: CriterionJudgement,
    ) -> tuple[str | None, EvidenceLocation]:
        if judgement.evidence_level == "ABSTRACT":
            if not candidate.abstract:
                return None, EvidenceLocation.ABSTRACT
            sentences = [
                item.strip()
                for item in re.split(
                    r"(?<=[.!?。！？])\s+",
                    candidate.abstract,
                )
                if item.strip()
            ]
            expected = set(normalize_title(judgement.value).split())
            best = max(
                sentences or [candidate.abstract],
                key=lambda item: len(
                    expected.intersection(normalize_title(item).split())
                ),
            )
            return best[:2_000], EvidenceLocation.ABSTRACT
        if kind in {
            CriterionKind.TOPIC,
            CriterionKind.METHOD,
            CriterionKind.DATASET,
            CriterionKind.MODALITY,
            CriterionKind.EXCLUSION,
        }:
            return candidate.title, EvidenceLocation.TITLE
        metadata = {
            CriterionKind.AUTHOR: ", ".join(candidate.authors),
            CriterionKind.VENUE: candidate.venue,
            CriterionKind.YEAR: str(candidate.year) if candidate.year else None,
            CriterionKind.CITATION_COUNT: (
                str(candidate.citation_count)
                if candidate.citation_count is not None
                else None
            ),
            CriterionKind.PUBLICATION_TYPE: candidate.venue,
            CriterionKind.QUALITY: candidate.venue,
        }.get(kind)
        return metadata, EvidenceLocation.METADATA

    @staticmethod
    def apply_to_state(
        state: SearchState,
        outcome: JudgeOutcome,
    ) -> SearchState:
        graph = QueryGraphStore.from_payload(state.query_time_graph)
        graph.record_judgement(outcome)
        assignments = {
            str(decision.paper_id): decision.pool
            for decision in outcome.decisions
        }
        coverage: dict[str, bool] = {}
        for decision in outcome.decisions:
            for criterion in decision.criterion_decisions:
                coverage[criterion.criterion_id] = (
                    coverage.get(criterion.criterion_id, False)
                    or criterion.status is CriterionVerdict.SUPPORT
                )
        return state.model_copy(
            update={
                "coverage_matrix": coverage,
                "related_pool": outcome.related_pool,
                "review_pool": outcome.review_pool,
                "rejected_pool": outcome.rejected_pool,
                "pool_assignments": assignments,
                "query_time_graph": graph.payload(),
            },
            deep=True,
        )
