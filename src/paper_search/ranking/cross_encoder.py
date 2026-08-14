import asyncio
from collections.abc import Sequence
from typing import Protocol

from paper_search.planning.models import ParsedSearchIntent
from paper_search.ranking.pre_ranker import ScoredCandidate


class PairScorer(Protocol):
    def compute_score(
        self,
        pairs: list[list[str]],
        *,
        normalize: bool,
    ) -> Sequence[float]: ...


class CrossEncoderReranker:
    def __init__(
        self,
        scorer: PairScorer,
        *,
        max_candidates: int = 500,
        output_limit: int = 100,
        abstract_char_limit: int = 4_000,
    ) -> None:
        if not 1 <= output_limit <= max_candidates:
            raise ValueError("output_limit must be within max_candidates")
        self.scorer = scorer
        self.max_candidates = max_candidates
        self.output_limit = output_limit
        self.abstract_char_limit = abstract_char_limit
        self._score_cache: dict[tuple[str, str, str], float] = {}

    async def rerank(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[ScoredCandidate],
    ) -> list[ScoredCandidate]:
        selected = list(candidates[: self.max_candidates])
        query = intent.original_query.strip()
        uncached: list[ScoredCandidate] = []
        uncached_pairs: list[list[str]] = []
        for item in selected:
            key = self._cache_key(query, item)
            if key in self._score_cache:
                continue
            uncached.append(item)
            uncached_pairs.append(
                [
                    query,
                    self._candidate_text(item),
                ]
            )
        if uncached_pairs:
            scores = list(
                await asyncio.to_thread(
                    self.scorer.compute_score,
                    uncached_pairs,
                    normalize=True,
                )
            )
            if len(scores) != len(uncached):
                raise ValueError(
                    "cross-encoder returned a different number of scores"
                )
            for item, score in zip(uncached, scores, strict=True):
                self._score_cache[self._cache_key(query, item)] = float(score)

        reranked = [
            item.model_copy(
                update={
                    "score": self._score_cache[
                        self._cache_key(query, item)
                    ],
                    "features": {
                        **item.features,
                        "cross_encoder_score": self._score_cache[
                            self._cache_key(query, item)
                        ],
                    },
                },
                deep=True,
            )
            for item in selected
        ]
        return sorted(
            reranked,
            key=lambda item: (-item.score, str(item.candidate.id)),
        )[: self.output_limit]

    def _candidate_text(self, item: ScoredCandidate) -> str:
        candidate = item.candidate
        abstract = (candidate.abstract or "")[: self.abstract_char_limit]
        metadata = " | ".join(
            value
            for value in (
                candidate.title,
                str(candidate.year) if candidate.year is not None else "",
                candidate.venue or "",
                abstract,
            )
            if value
        )
        return metadata

    @staticmethod
    def _cache_key(
        query: str,
        item: ScoredCandidate,
    ) -> tuple[str, str, str]:
        candidate = item.candidate
        return (
            query,
            str(candidate.id),
            f"{candidate.title}\n{candidate.abstract or ''}",
        )


class FlagEmbeddingScorer:
    def __init__(self, model_name: str, *, use_fp16: bool = False) -> None:
        try:
            from FlagEmbedding import FlagReranker
        except ImportError as error:
            raise RuntimeError(
                "FlagEmbedding is required for the configured semantic reranker"
            ) from error
        self.model = FlagReranker(model_name, use_fp16=use_fp16)

    def compute_score(
        self,
        pairs: list[list[str]],
        *,
        normalize: bool,
    ) -> Sequence[float]:
        scores = self.model.compute_score(pairs, normalize=normalize)
        if isinstance(scores, int | float):
            return [float(scores)]
        return [float(score) for score in scores]
