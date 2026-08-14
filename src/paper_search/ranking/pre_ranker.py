from collections.abc import Sequence

from pydantic import BaseModel

from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.planning.models import ParsedSearchIntent, QueryPurpose


class ScoredCandidate(BaseModel):
    candidate: PaperCandidate
    score: float
    features: dict[str, float]


class PreRanker:
    def rank(
        self,
        intent: ParsedSearchIntent,
        candidates: Sequence[PaperCandidate],
        *,
        supplemental_queries: Sequence[str] = (),
    ) -> list[ScoredCandidate]:
        scored = [
            self._score(
                intent,
                candidate,
                supplemental_queries=supplemental_queries,
            )
            for candidate in candidates
        ]
        return sorted(scored, key=lambda item: (-item.score, str(item.candidate.id)))

    def _score(
        self,
        intent: ParsedSearchIntent,
        candidate: PaperCandidate,
        *,
        supplemental_queries: Sequence[str] = (),
    ) -> ScoredCandidate:
        semantic_queries = tuple(
            dict.fromkeys(
                value
                for value in (
                    intent.semantic_query,
                    *intent.topics,
                    *intent.methods,
                    *intent.datasets,
                    *intent.modalities,
                    *(
                        query.text
                        for query in intent.generated_queries
                        if query.purpose is not QueryPurpose.PRIMARY
                    ),
                    *supplemental_queries,
                )
                if value
            )
        )
        query_token_sets = [
            set(normalize_title(query).split())
            for query in (semantic_queries or (intent.original_query,))
        ]
        title_tokens = set(normalize_title(candidate.title).split())
        evidence_tokens = set(
            normalize_title(f"{candidate.title} {candidate.abstract or ''}").split()
        )
        providers = {item.provider for item in candidate.provenance}
        queries = {item.query_id for item in candidate.provenance}
        best_rank = min((item.provider_rank for item in candidate.provenance), default=None)
        present = (
            candidate.doi is not None,
            bool(candidate.authors),
            candidate.venue is not None,
            candidate.abstract is not None,
        )
        features = {
            "provider_rr": 0.0 if best_rank is None else 1 / max(1, best_rank),
            "cross_source_hits": min(len(providers), 3) / 3,
            "cross_query_hits": min(len(queries), 3) / 3,
            "title_coverage": max(
                len(query_tokens & title_tokens) / max(1, len(query_tokens))
                for query_tokens in query_token_sets
            ),
            "evidence_coverage": max(
                len(query_tokens & evidence_tokens) / max(1, len(query_tokens))
                for query_tokens in query_token_sets
            ),
            "year_match": self._year_match(intent, candidate),
            "metadata_completeness": sum(present) / len(present),
        }
        score = (
            0.15 * features["provider_rr"]
            + 0.15 * features["cross_source_hits"]
            + 0.10 * features["cross_query_hits"]
            + 0.30 * features["title_coverage"]
            + 0.15 * features["evidence_coverage"]
            + 0.10 * features["year_match"]
            + 0.05 * features["metadata_completeness"]
        )
        return ScoredCandidate(candidate=candidate, score=score, features=features)

    @staticmethod
    def _year_match(intent: ParsedSearchIntent, candidate: PaperCandidate) -> float:
        if intent.year_from is None and intent.year_to is None:
            return 1.0
        if candidate.year is None:
            return 0.0
        if intent.year_from is not None and candidate.year < intent.year_from:
            return 0.0
        if intent.year_to is not None and candidate.year > intent.year_to:
            return 0.0
        return 1.0
