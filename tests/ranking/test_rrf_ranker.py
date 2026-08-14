import pytest

from paper_search.models import PaperProvenance
from paper_search.ranking.rrf_ranker import ReciprocalRankFusionRanker
from tests.ranking.test_pre_ranker import candidate, intent_for


def test_rrf_rewards_independent_source_channels() -> None:
    single = candidate(
        candidate_id="00000000-0000-0000-0000-000000000001",
        providers=("crossref",),
        query_ids=("q0",),
        ranks=(1,),
    )
    fused = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        providers=("openalex", "semantic_scholar"),
        query_ids=("q0",),
        ranks=(10, 10),
    )

    ranked = ReciprocalRankFusionRanker().rank(
        intent_for("graph attention"),
        [single, fused],
    )

    assert ranked[0].candidate.id == fused.id
    assert ranked[0].features["channel_count"] == 2


def test_rrf_treats_each_query_source_pair_as_a_channel() -> None:
    multi_query = candidate(
        providers=("openalex", "openalex"),
        query_ids=("q0", "q1"),
        ranks=(4, 8),
    )

    scored = ReciprocalRankFusionRanker(rank_constant=60).rank(
        intent_for("graph attention"),
        [multi_query],
    )[0]

    assert scored.features["rrf_raw"] == pytest.approx(1 / 64 + 1 / 68)
    assert scored.features["channel_count"] == 2
    assert scored.score == 1.0


def test_rrf_uses_only_best_rank_within_same_channel() -> None:
    duplicate_channel = candidate(providers=("openalex",), ranks=(7,))
    duplicate_channel.provenance.append(
        PaperProvenance(
            **duplicate_channel.provenance[0].model_dump(
                exclude={"provider_work_id", "provider_rank"}
            ),
            provider_work_id="second-record",
            provider_rank=3,
        )
    )

    scored = ReciprocalRankFusionRanker(rank_constant=60).rank(
        intent_for("graph attention"),
        [duplicate_channel],
    )[0]

    assert scored.features["rrf_raw"] == pytest.approx(1 / 63)
    assert scored.features["channel_count"] == 1
