from collections.abc import Sequence

from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent
from paper_search.ranking.pre_ranker import ScoredCandidate


class ReciprocalRankFusionRanker:
    def __init__(self, *, rank_constant: int = 60) -> None:
        if rank_constant < 1:
            raise ValueError("rank_constant must be positive")
        self.rank_constant = rank_constant

    def rank(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        *,
        supplemental_queries: Sequence[str] = (),
    ) -> list[ScoredCandidate]:
        del intent, supplemental_queries
        raw_scores = [
            (candidate, self._raw_score(candidate))
            for candidate in candidates
        ]
        maximum = max((score for _, score in raw_scores), default=0.0)
        scored = [
            ScoredCandidate(
                candidate=candidate,
                score=raw_score / maximum if maximum else 0.0,
                features={
                    "rrf_raw": raw_score,
                    "rrf_score": raw_score / maximum if maximum else 0.0,
                    "channel_count": float(
                        len(self._best_rank_by_channel(candidate))
                    ),
                },
            )
            for candidate, raw_score in raw_scores
        ]
        return sorted(
            scored,
            key=lambda item: (-item.score, str(item.candidate.id)),
        )

    def _raw_score(self, candidate: PaperCandidate) -> float:
        return sum(
            1 / (self.rank_constant + rank)
            for rank in self._best_rank_by_channel(candidate).values()
        )

    @staticmethod
    def _best_rank_by_channel(
        candidate: PaperCandidate,
    ) -> dict[tuple[str, str], int]:
        ranks: dict[tuple[str, str], int] = {}
        for provenance in candidate.provenance:
            channel = (provenance.provider, provenance.query_id)
            ranks[channel] = min(
                provenance.provider_rank,
                ranks.get(channel, provenance.provider_rank),
            )
        return ranks
