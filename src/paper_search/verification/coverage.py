from collections.abc import Mapping, Sequence
from uuid import UUID

from paper_search.agents.supervisor import CriterionCoverage
from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent
from paper_search.verification.models import (
    CriterionVerdict,
    VerificationResult,
)


def build_coverage_matrix(
    intent: ParsedSearchIntent,
    candidates: Sequence[PaperCandidate],
    verifications: Mapping[UUID, VerificationResult],
) -> tuple[CriterionCoverage, ...]:
    candidate_ids = {candidate.id for candidate in candidates}
    relevant_results = [
        result
        for candidate_id, result in verifications.items()
        if candidate_id in candidate_ids
    ]
    coverage: list[CriterionCoverage] = []
    for criterion in intent.verification_criteria:
        verdicts = [
            judgement.verdict
            for result in relevant_results
            for judgement in result.judgements
            if judgement.criterion_id == criterion.criterion_id
        ]
        supporting_count = sum(
            verdict in {
                CriterionVerdict.SUPPORT,
                CriterionVerdict.PARTIAL_SUPPORT,
            }
            for verdict in verdicts
        )
        coverage.append(
            CriterionCoverage(
                criterion_id=criterion.criterion_id,
                verdict=_aggregate_verdict(verdicts),
                supporting_candidate_count=supporting_count,
            )
        )
    return tuple(coverage)


def jointly_supported_candidate_ids(
    intent: ParsedSearchIntent,
    candidates: Sequence[PaperCandidate],
    verifications: Mapping[UUID, VerificationResult],
) -> tuple[UUID, ...]:
    required_ids = {
        criterion.criterion_id
        for criterion in intent.verification_criteria
        if criterion.required
    }
    if not required_ids:
        return tuple(
            candidate.id
            for candidate in candidates
            if (
                candidate.id in verifications
                and verifications[candidate.id].band == "HIGH"
            )
        )
    matches: list[UUID] = []
    for candidate in candidates:
        result = verifications.get(candidate.id)
        if result is None:
            continue
        verdicts = {
            judgement.criterion_id: judgement.verdict
            for judgement in result.judgements
            if judgement.criterion_id in required_ids
        }
        if all(
            verdicts.get(criterion_id) is CriterionVerdict.SUPPORT
            for criterion_id in required_ids
        ):
            matches.append(candidate.id)
    return tuple(matches)


def _aggregate_verdict(
    verdicts: Sequence[CriterionVerdict],
) -> CriterionVerdict:
    if CriterionVerdict.SUPPORT in verdicts:
        return CriterionVerdict.SUPPORT
    if CriterionVerdict.PARTIAL_SUPPORT in verdicts:
        return CriterionVerdict.PARTIAL_SUPPORT
    if not verdicts or CriterionVerdict.UNKNOWN in verdicts:
        return CriterionVerdict.UNKNOWN
    return CriterionVerdict.CONTRADICT
