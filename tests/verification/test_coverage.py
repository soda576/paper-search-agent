from uuid import uuid4

from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.coverage import (
    build_coverage_matrix,
    jointly_supported_candidate_ids,
)
from paper_search.verification.models import (
    CriterionJudgement,
    CriterionVerdict,
    RelevanceBand,
    VerificationResult,
)
from tests.ranking.test_pre_ranker import candidate


def make_intent() -> ParsedSearchIntent:
    query = "multimodal emotion recognition"
    return ParsedSearchIntent(
        original_query=query,
        verification_criteria=(
            VerificationCriterion(
                criterion_id="c0",
                kind=CriterionKind.TOPIC,
                value=query,
            ),
            VerificationCriterion(
                criterion_id="c1",
                kind=CriterionKind.DATASET,
                value="MELD",
            ),
        ),
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
    )


def judgement(
    criterion_id: str,
    kind: CriterionKind,
    value: str,
    verdict: CriterionVerdict,
) -> CriterionJudgement:
    return CriterionJudgement(
        criterion_id=criterion_id,
        kind=kind,
        value=value,
        verdict=verdict,
        reason="fixture evidence",
        evidence_level="ABSTRACT",
    )


def test_coverage_aggregates_support_and_unknown_by_criterion() -> None:
    first = candidate(candidate_id=str(uuid4()))
    second = candidate(candidate_id=str(uuid4()))
    results = {
        first.id: VerificationResult(
            candidate_id=first.id,
            band=RelevanceBand.HIGH,
            score=0.9,
            judgements=(
                judgement(
                    "c0",
                    CriterionKind.TOPIC,
                    "multimodal emotion recognition",
                    CriterionVerdict.SUPPORT,
                ),
                judgement(
                    "c1",
                    CriterionKind.DATASET,
                    "MELD",
                    CriterionVerdict.UNKNOWN,
                ),
            ),
        ),
        second.id: VerificationResult(
            candidate_id=second.id,
            band=RelevanceBand.PARTIAL,
            score=0.6,
            judgements=(
                judgement(
                    "c0",
                    CriterionKind.TOPIC,
                    "multimodal emotion recognition",
                    CriterionVerdict.PARTIAL_SUPPORT,
                ),
            ),
        ),
    }

    coverage = build_coverage_matrix(make_intent(), [first, second], results)

    assert coverage[0].verdict is CriterionVerdict.SUPPORT
    assert coverage[0].supporting_candidate_count == 2
    assert coverage[1].verdict is CriterionVerdict.UNKNOWN
    assert coverage[1].supporting_candidate_count == 0


def test_coverage_ignores_verification_for_candidate_outside_pool() -> None:
    visible = candidate(candidate_id=str(uuid4()))
    outside_id = uuid4()
    results = {
        outside_id: VerificationResult(
            candidate_id=outside_id,
            band=RelevanceBand.HIGH,
            score=1.0,
            judgements=(
                judgement(
                    "c0",
                    CriterionKind.TOPIC,
                    "multimodal emotion recognition",
                    CriterionVerdict.SUPPORT,
                ),
            ),
        )
    }

    coverage = build_coverage_matrix(make_intent(), [visible], results)

    assert coverage[0].verdict is CriterionVerdict.UNKNOWN


def test_joint_match_requires_all_criteria_on_the_same_candidate() -> None:
    first = candidate(candidate_id=str(uuid4()))
    second = candidate(candidate_id=str(uuid4()))
    results = {
        first.id: VerificationResult(
            candidate_id=first.id,
            band=RelevanceBand.PARTIAL,
            score=0.6,
            judgements=(
                judgement(
                    "c0",
                    CriterionKind.TOPIC,
                    "multimodal emotion recognition",
                    CriterionVerdict.SUPPORT,
                ),
            ),
        ),
        second.id: VerificationResult(
            candidate_id=second.id,
            band=RelevanceBand.PARTIAL,
            score=0.6,
            judgements=(
                judgement(
                    "c1",
                    CriterionKind.DATASET,
                    "MELD",
                    CriterionVerdict.SUPPORT,
                ),
            ),
        ),
    }

    matches = jointly_supported_candidate_ids(
        make_intent(),
        [first, second],
        results,
    )

    assert matches == ()


def test_joint_match_rejects_partial_support_for_required_criterion() -> None:
    paper = candidate(candidate_id=str(uuid4()))
    intent = make_intent().model_copy(
        update={"verification_criteria": make_intent().verification_criteria[:1]}
    )
    results = {
        paper.id: VerificationResult(
            candidate_id=paper.id,
            band=RelevanceBand.PARTIAL,
            score=0.6,
            judgements=(
                judgement(
                    "c0",
                    CriterionKind.TOPIC,
                    "multimodal emotion recognition",
                    CriterionVerdict.PARTIAL_SUPPORT,
                ),
            ),
        )
    }

    assert jointly_supported_candidate_ids(intent, [paper], results) == ()
