from paper_search.planning.models import (
    CriterionKind,
    VerificationCriterion,
)
from paper_search.ranking.evidence_reranker import EvidenceReranker
from paper_search.ranking.pre_ranker import PreRanker
from paper_search.verification.models import RelevanceBand
from paper_search.verification.verifier import DeterministicVerifier
from tests.ranking.test_pre_ranker import candidate, intent_for


def test_year_contradiction_is_ranked_after_matching_candidate() -> None:
    intent = intent_for("graph attention", year_from=2023, year_to=2025).model_copy(
        update={
            "verification_criteria": (
                VerificationCriterion(
                    criterion_id="c0",
                    kind=CriterionKind.YEAR,
                    value="2023:2025",
                ),
            )
        }
    )
    matching = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Related work",
        year=2024,
    )
    contradicted = candidate(
        candidate_id="00000000-0000-0000-0000-000000000001",
        title="Graph Attention",
        year=2020,
    )
    pre_ranked = PreRanker().rank(intent, [contradicted, matching])

    ranked = EvidenceReranker(DeterministicVerifier()).rank(intent, pre_ranked)

    assert ranked[0].id == matching.id
    assert ranked[0].relevance_band is RelevanceBand.HIGH
    assert ranked[-1].id == contradicted.id
    assert ranked[-1].relevance_band is RelevanceBand.EXCLUDED
    assert ranked[0].ranking_score is not None
    assert ranked[0].match_reasons


def test_no_explicit_criteria_uses_title_and_abstract_evidence() -> None:
    intent = intent_for("graph attention networks")
    exact = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Graph Attention Networks",
    )
    unrelated = candidate(
        candidate_id="00000000-0000-0000-0000-000000000001",
        title="Unrelated scholarly work",
        abstract="No shared terms",
    )

    ranked = EvidenceReranker(DeterministicVerifier()).rank(
        intent,
        PreRanker().rank(intent, [unrelated, exact]),
    )

    assert ranked[0].id == exact.id
    assert ranked[0].relevance_band is RelevanceBand.HIGH
    assert ranked[-1].relevance_band is RelevanceBand.PENDING_VERIFICATION
