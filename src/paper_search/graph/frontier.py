from pydantic import BaseModel

from paper_search.citations.models import RelationType
from paper_search.graph.store import QueryGraphStore
from paper_search.literature.candidate_pool import normalize_title
from paper_search.models import PaperCandidate
from paper_search.orchestration.enums import PoolType
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    SearchState,
)


class FrontierSeed(BaseModel):
    candidate: PaperCandidate
    score: float
    reasons: tuple[str, ...]


class OneHopFrontier:
    def __init__(self, *, max_seeds: int = 3) -> None:
        self.max_seeds = max_seeds

    def rank(
        self,
        state: SearchState,
        candidates: tuple[PaperCandidate, ...],
    ) -> tuple[FrontierSeed, ...]:
        query_terms = set(
            normalize_title(state.original_query).split()
        ) - {
            "a",
            "an",
            "and",
            "are",
            "could",
            "in",
            "investigate",
            "investigates",
            "is",
            "of",
            "on",
            "papers",
            "paper",
            "research",
            "suggest",
            "that",
            "the",
            "to",
            "under",
            "use",
            "what",
            "which",
            "within",
            "you",
        }
        frequencies = {
            term: sum(
                term
                in set(
                    normalize_title(
                        f"{candidate.title} {candidate.abstract or ''}"
                    ).split()
                )
                for candidate in candidates
            )
            for term in query_terms
        }
        term_weights = {
            term: 1.0 / max(frequency, 1)
            for term, frequency in frequencies.items()
        }
        ranked = [
            (index, self._score(state, candidate, term_weights))
            for index, candidate in enumerate(candidates)
            if state.pool_assignments.get(str(candidate.id))
            is not PoolType.REJECTED
        ]
        return tuple(
            item
            for _, item in sorted(
                ranked,
                key=lambda indexed: (-indexed[1].score, indexed[0]),
            )[: self.max_seeds]
        )

    def propose(
        self,
        state: SearchState,
        candidates: tuple[PaperCandidate, ...],
    ) -> tuple[ActionSpec, ...]:
        store = QueryGraphStore.from_payload(state.query_time_graph)
        actions: list[ActionSpec] = []
        for seed in self.rank(state, candidates):
            for direction, action_type in (
                (RelationType.REFERENCES, ActionType.EXPAND_REFERENCES),
                (RelationType.CITED_BY, ActionType.EXPAND_CITED_BY),
            ):
                if store.was_expanded(
                    seed.candidate.id,
                    direction,
                    depth=1,
                ):
                    continue
                actions.append(
                    ActionSpec(
                        action_id=(
                            f"frontier-{seed.candidate.id}-"
                            f"{direction.value.casefold()}"
                        ),
                        proposed_by=AgentRole.QUERY_EVOLVER,
                        action_type=action_type,
                        seed_paper_ids=(seed.candidate.id,),
                        citation_direction=direction.value.casefold(),
                        graph_depth=1,
                        expected_utility=seed.score,
                        expected_cost=1.0,
                        proposal_reason="one-hop query-time graph frontier",
                    )
                )
        return tuple(actions)

    @staticmethod
    def _score(
        state: SearchState,
        candidate: PaperCandidate,
        term_weights: dict[str, float],
    ) -> FrontierSeed:
        pool = state.pool_assignments.get(str(candidate.id))
        score = {
            PoolType.RELATED: 3.0,
            PoolType.REVIEW: 2.0,
        }.get(pool, 1.0)
        reasons = [f"pool:{pool.value if pool is not None else 'unassigned'}"]
        source_count = len({item.provider for item in candidate.provenance})
        if source_count > 1:
            score += min(source_count, 3) * 0.25
            reasons.append("cross-source")
        if candidate.abstract:
            score += 0.5
            reasons.append("abstract")
        title_terms = set(normalize_title(candidate.title).split())
        abstract_terms = set(
            normalize_title(candidate.abstract or "").split()
        )
        relevance = sum(
            weight
            * (
                1.0
                if term in title_terms
                else 0.5 if term in abstract_terms else 0.0
            )
            for term, weight in term_weights.items()
        )
        if relevance:
            score += relevance * 3.0
            reasons.append(f"query-relevance:{relevance:.3f}")
        return FrontierSeed(
            candidate=candidate,
            score=score,
            reasons=tuple(reasons),
        )
