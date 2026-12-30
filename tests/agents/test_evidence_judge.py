import pytest

from paper_search.agents.evidence_judge import EvidenceJudge
from paper_search.orchestration.enums import PoolType
from paper_search.orchestration.models import SearchState
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)
from paper_search.verification.models import (
    CriterionJudgement,
    CriterionVerdict,
)
from paper_search.verification.verifier import DeterministicVerifier
from tests.ranking.test_pre_ranker import candidate

pytestmark = pytest.mark.asyncio


def intent() -> ParsedSearchIntent:
    query = "multimodal emotion recognition on MELD after 2022"
    return ParsedSearchIntent(
        original_query=query,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text=query,
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
        ),
        verification_criteria=(
            VerificationCriterion(
                criterion_id="c0",
                kind=CriterionKind.TOPIC,
                value="multimodal emotion recognition",
            ),
            VerificationCriterion(
                criterion_id="c1",
                kind=CriterionKind.DATASET,
                value="MELD",
            ),
            VerificationCriterion(
                criterion_id="c2",
                kind=CriterionKind.YEAR,
                value="2023:",
            ),
        ),
    )


async def test_judge_assigns_one_pool_using_joint_required_evidence() -> None:
    related = candidate(
        candidate_id="00000000-0000-0000-0000-000000000001",
        title="Multimodal emotion recognition on MELD",
        abstract="We evaluate multimodal emotion recognition on MELD.",
        year=2024,
    )
    review = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Multimodal emotion recognition",
        abstract=None,
        year=None,
    )
    rejected = candidate(
        candidate_id="00000000-0000-0000-0000-000000000003",
        title="Multimodal emotion recognition on MELD",
        abstract="We evaluate multimodal emotion recognition on MELD.",
        year=2020,
    )

    outcome = await EvidenceJudge().judge(
        intent(),
        [related, review, rejected],
    )

    assert outcome.related_pool == (related.id,)
    assert outcome.review_pool == (review.id,)
    assert outcome.rejected_pool == (rejected.id,)
    assert {
        decision.paper_id for decision in outcome.decisions
    } == {related.id, review.id, rejected.id}
    assert outcome.decisions[0].joint_required_match


async def test_missing_abstract_is_unknown_and_never_contradict() -> None:
    paper = candidate(
        title="Multimodal emotion recognition",
        abstract=None,
        year=2024,
    )

    outcome = await EvidenceJudge().judge(intent(), [paper])
    by_id = {
        item.criterion_id: item
        for item in outcome.decisions[0].criterion_decisions
    }

    assert by_id["c1"].status is CriterionVerdict.UNKNOWN
    assert outcome.decisions[0].pool is PoolType.REVIEW


async def test_judge_reuses_deterministic_verification(monkeypatch) -> None:
    verifier = DeterministicVerifier()
    verify = verifier.verify
    calls = []

    def record(intent, paper):
        calls.append(paper.id)
        return verify(intent, paper)

    monkeypatch.setattr(verifier, "verify", record)
    paper = candidate(
        title="Multimodal emotion recognition",
        abstract="We evaluate the method on MELD.",
        year=2024,
    )

    outcome = await EvidenceJudge(fallback=verifier).judge(intent(), [paper])

    assert outcome.related_pool == (paper.id,)
    assert calls == [paper.id]


async def test_model_support_without_nonempty_metadata_is_downgraded() -> None:
    paper = candidate(
        title="BART by Lewis",
        abstract=None,
    ).model_copy(update={"authors": ()})
    judgement = CriterionJudgement(
        criterion_id="c0",
        kind=CriterionKind.AUTHOR,
        value="Lewis",
        verdict=CriterionVerdict.SUPPORT,
        reason="Author metadata includes Lewis",
        evidence_level="METADATA",
    )

    decision = EvidenceJudge()._criterion_decision(
        CriterionKind.AUTHOR,
        paper,
        judgement,
        0.9,
    )

    assert decision.status is CriterionVerdict.UNKNOWN
    assert decision.evidence_text == ""


async def test_judge_state_update_contains_pools_and_runtime_coverage_only() -> None:
    paper = candidate(
        title="Multimodal emotion recognition on MELD",
        abstract="We evaluate multimodal emotion recognition on MELD.",
        year=2024,
    )
    outcome = await EvidenceJudge().judge(intent(), [paper])

    updated = EvidenceJudge.apply_to_state(
        SearchState(original_query=intent().original_query),
        outcome,
    )

    assert updated.related_pool == (paper.id,)
    assert updated.pool_assignments[str(paper.id)] is PoolType.RELATED
    assert updated.coverage_matrix == {"c0": True, "c1": True, "c2": True}
    assert "gold" not in updated.model_dump_json().casefold()
