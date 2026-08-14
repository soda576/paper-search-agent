import pytest

from paper_search.ranking.cross_encoder import CrossEncoderReranker
from paper_search.ranking.pre_ranker import ScoredCandidate
from tests.ranking.test_pre_ranker import candidate, intent_for


class FixedScorer:
    def __init__(self, scores):
        self.scores = scores
        self.calls = 0
        self.pairs = []

    def compute_score(self, pairs, *, normalize):
        self.calls += 1
        self.pairs.extend(pairs)
        assert normalize is True
        return self.scores[: len(pairs)]


def scored(candidate_id: str, title: str, initial_score: float):
    return ScoredCandidate(
        candidate=candidate(
            candidate_id=candidate_id,
            title=title,
        ),
        score=initial_score,
        features={"rrf_score": initial_score},
    )


@pytest.mark.asyncio
async def test_cross_encoder_reorders_and_truncates_rrf_candidates() -> None:
    scorer = FixedScorer([0.1, 0.9, 0.4])
    reranker = CrossEncoderReranker(
        scorer,
        max_candidates=3,
        output_limit=2,
    )
    candidates = [
        scored("00000000-0000-0000-0000-000000000001", "First", 1.0),
        scored("00000000-0000-0000-0000-000000000002", "Second", 0.8),
        scored("00000000-0000-0000-0000-000000000003", "Third", 0.6),
    ]

    ranked = await reranker.rerank(intent_for("semantic query"), candidates)

    assert [item.candidate.title for item in ranked] == ["Second", "Third"]
    assert ranked[0].features["rrf_score"] == 0.8
    assert ranked[0].features["cross_encoder_score"] == 0.9


@pytest.mark.asyncio
async def test_cross_encoder_caches_scores_for_unchanged_candidates() -> None:
    scorer = FixedScorer([0.7])
    reranker = CrossEncoderReranker(scorer)
    candidates = [
        scored("00000000-0000-0000-0000-000000000001", "First", 1.0)
    ]
    intent = intent_for("semantic query")

    await reranker.rerank(intent, candidates)
    await reranker.rerank(intent, candidates)

    assert scorer.calls == 1


@pytest.mark.asyncio
async def test_cross_encoder_rejects_incomplete_score_batch() -> None:
    reranker = CrossEncoderReranker(FixedScorer([]))
    candidates = [
        scored("00000000-0000-0000-0000-000000000001", "First", 1.0)
    ]

    with pytest.raises(ValueError, match="different number"):
        await reranker.rerank(intent_for("semantic query"), candidates)
