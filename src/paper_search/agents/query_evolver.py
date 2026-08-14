import re

from pydantic import BaseModel, Field

from paper_search.models import PaperCandidate
from paper_search.orchestration.gain_scheduler import GainScheduler
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    SearchState,
)
from paper_search.planning.models import (
    CriterionKind,
    ParsedSearchIntent,
    VerificationCriterion,
)


class EvolutionProposal(BaseModel):
    actions: tuple[ActionSpec, ...] = Field(max_length=8)
    uncovered_criterion_ids: tuple[str, ...]
    zero_gain_streak: int = Field(ge=0)


class AdaptiveQueryEvolver:
    def __init__(
        self,
        *,
        available_sources: tuple[str, ...] = (
            "openalex",
            "semantic_scholar",
            "crossref",
            "arxiv",
            "pubmed",
        ),
        max_actions: int = 8,
    ) -> None:
        self.available_sources = available_sources
        self.max_actions = max_actions

    def propose(
        self,
        intent: ParsedSearchIntent,
        state: SearchState,
        candidates: tuple[PaperCandidate, ...],
    ) -> EvolutionProposal:
        criteria = {
            criterion.criterion_id: criterion
            for criterion in intent.verification_criteria
        }
        uncovered = tuple(
            criterion_id
            for criterion_id, covered in state.coverage_matrix.items()
            if not bool(covered) and criterion_id in criteria
        )
        zero_gain_streak = self._zero_gain_streak(state)
        actions: list[ActionSpec] = []
        round_number = len(state.action_outcomes) + 1
        gaps = [criteria[criterion_id] for criterion_id in uncovered]
        if not gaps and not state.coverage_matrix and criteria:
            gaps = list(criteria.values())
            uncovered = tuple(criterion.criterion_id for criterion in gaps)
        for criterion in gaps:
            query_text = self._query_for(intent, criterion, candidates)
            action_type = self._action_type(criterion.kind)
            for source in self._sources_for(criterion.kind):
                action = ActionSpec(
                    action_id=f"evolve-{round_number}-{len(actions)}",
                    proposed_by=AgentRole.QUERY_EVOLVER,
                    action_type=action_type,
                    target_criterion_ids=(criterion.criterion_id,),
                    query_text=query_text,
                    channel=f"criterion:{criterion.criterion_id}:{source}",
                    source_names=(source,),
                    expected_utility=3.0,
                    expected_cost=1.0,
                    proposal_reason=(
                        f"address uncovered criterion {criterion.criterion_id}"
                    ),
                )
                if self._novel(action, state, actions, zero_gain_streak):
                    actions.append(action)
                if len(actions) >= self.max_actions:
                    break
            if len(actions) >= self.max_actions:
                break
        if not criteria and not state.related_pool:
            seed_queries = self._paper_driven_queries(intent, candidates)
            for seed_index, query_text in enumerate(seed_queries):
                for source in self.available_sources[:3]:
                    action = ActionSpec(
                        action_id=f"evolve-{round_number}-{len(actions)}",
                        proposed_by=AgentRole.QUERY_EVOLVER,
                        action_type=ActionType.SEARCH_TOPIC,
                        query_text=query_text,
                        channel=f"paper-driven:{seed_index}:{source}",
                        source_names=(source,),
                        expected_utility=1.0,
                        expected_cost=1.0,
                        proposal_reason=(
                            "explore a paper-driven query on a new channel"
                        ),
                    )
                    if self._novel(
                        action,
                        state,
                        actions,
                        zero_gain_streak,
                    ):
                        actions.append(action)
                    if len(actions) >= self.max_actions:
                        break
                if len(actions) >= self.max_actions:
                    break
        if not actions and gaps and candidates:
            action = ActionSpec(
                action_id=f"evolve-{round_number}-dimension-switch",
                proposed_by=AgentRole.QUERY_EVOLVER,
                action_type=ActionType.SEARCH_TOPIC,
                target_criterion_ids=(gaps[0].criterion_id,),
                query_text=candidates[0].title,
                channel="paper-driven:dimension-switch",
                source_names=(self.available_sources[0],),
                expected_utility=1.0,
                expected_cost=1.0,
                proposal_reason="switch dimension after consecutive zero gain",
            )
            if self._novel(action, state, actions, 0):
                actions.append(action)
        if not actions:
            actions.append(
                ActionSpec(
                    action_id=f"evolve-{round_number}-stop",
                    proposed_by=AgentRole.QUERY_EVOLVER,
                    action_type=ActionType.STOP_PROPOSAL,
                    proposal_reason="no safe non-duplicate gap action remains",
                )
            )
        return EvolutionProposal(
            actions=tuple(actions[: self.max_actions]),
            uncovered_criterion_ids=uncovered,
            zero_gain_streak=zero_gain_streak,
        )

    def _sources_for(self, kind: CriterionKind) -> tuple[str, ...]:
        preferences = {
            CriterionKind.METHOD: (
                "arxiv",
                "semantic_scholar",
                "openalex",
            ),
            CriterionKind.DATASET: (
                "semantic_scholar",
                "openalex",
                "crossref",
            ),
            CriterionKind.AUTHOR: (
                "crossref",
                "openalex",
                "semantic_scholar",
            ),
            CriterionKind.VENUE: (
                "crossref",
                "openalex",
                "semantic_scholar",
            ),
            CriterionKind.YEAR: (
                "openalex",
                "crossref",
                "semantic_scholar",
            ),
            CriterionKind.CITATION_COUNT: (
                "semantic_scholar",
                "openalex",
                "crossref",
            ),
        }.get(kind, ("semantic_scholar", "openalex", "arxiv"))
        selected = tuple(
            source for source in preferences if source in self.available_sources
        )
        return selected or self.available_sources[:2]

    @staticmethod
    def _action_type(kind: CriterionKind) -> ActionType:
        return {
            CriterionKind.METHOD: ActionType.SEARCH_METHOD,
            CriterionKind.DATASET: ActionType.SEARCH_DATASET,
            CriterionKind.EXCLUSION: ActionType.SEARCH_EXCLUSION,
            CriterionKind.VENUE: ActionType.SEARCH_VENUE,
            CriterionKind.AUTHOR: ActionType.SEARCH_AUTHOR,
        }.get(kind, ActionType.SEARCH_TOPIC)

    @staticmethod
    def _query_for(
        intent: ParsedSearchIntent,
        criterion: VerificationCriterion,
        candidates: tuple[PaperCandidate, ...],
    ) -> str:
        seed_terms = ""
        if candidates:
            seed = candidates[0]
            seed_terms = seed.title
        base = intent.semantic_query or intent.original_query
        values = [base, criterion.value]
        if seed_terms and criterion.value.casefold() not in seed_terms.casefold():
            values.append(seed_terms)
        return " ".join(dict.fromkeys(value.strip() for value in values if value))

    @staticmethod
    def _paper_driven_queries(
        intent: ParsedSearchIntent,
        candidates: tuple[PaperCandidate, ...],
    ) -> tuple[str, ...]:
        keyword_query = AdaptiveQueryEvolver._keyword_query(
            intent.semantic_query or intent.original_query
        )
        if not candidates:
            return (keyword_query,)
        query_tokens = set(intent.original_query.casefold().split())
        ranked = sorted(
            candidates,
            key=lambda candidate: (
                -len(
                    query_tokens.intersection(
                        f"{candidate.title} {candidate.abstract or ''}"
                        .casefold()
                        .split()
                    )
                ),
                str(candidate.id),
            ),
        )
        queries = [keyword_query]
        queries.extend(
            candidate.title
            for candidate in ranked
            if candidate.title.casefold() != keyword_query.casefold()
        )
        return tuple(dict.fromkeys(queries))[:3]

    @staticmethod
    def _keyword_query(query: str) -> str:
        stopwords = {
            "a",
            "an",
            "and",
            "are",
            "based",
            "could",
            "do",
            "does",
            "for",
            "in",
            "investigate",
            "investigates",
            "is",
            "of",
            "on",
            "papers",
            "paper",
            "please",
            "research",
            "suggest",
            "that",
            "the",
            "to",
            "under",
            "use",
            "uses",
            "what",
            "which",
            "with",
            "within",
            "you",
        }
        tokens = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", query)
        selected = [token for token in tokens if token.casefold() not in stopwords]
        return " ".join(selected) if len(selected) >= 3 else query

    @staticmethod
    def _zero_gain_streak(state: SearchState) -> int:
        streak = 0
        for outcome in reversed(state.action_outcomes):
            if GainScheduler.observed_score(outcome) > 0:
                break
            streak += 1
        return streak

    @staticmethod
    def _novel(
        action: ActionSpec,
        state: SearchState,
        pending: list[ActionSpec],
        zero_gain_streak: int,
    ) -> bool:
        if action.action_signature in state.visited_action_signatures:
            return False
        if any(
            action.action_signature == item.action_signature for item in pending
        ):
            return False
        previous_queries = [
            item.query_text
            for item in (*state.action_history, *pending)
            if item.query_text
        ]
        if any(
            AdaptiveQueryEvolver._token_jaccard(
                action.query_text or "",
                previous,
            )
            >= 0.9
            and action.source_names == item.source_names
            and action.target_criterion_ids == item.target_criterion_ids
            for previous, item in zip(
                previous_queries,
                [
                    item
                    for item in (*state.action_history, *pending)
                    if item.query_text
                ],
                strict=True,
            )
        ):
            return False
        if (
            zero_gain_streak >= 2
            and state.action_history
            and state.action_history[-1].channel is not None
            and action.action_type is state.action_history[-1].action_type
            and action.target_criterion_ids
            == state.action_history[-1].target_criterion_ids
        ):
            return False
        return True

    @staticmethod
    def _token_jaccard(left: str, right: str) -> float:
        left_tokens = set(left.casefold().split())
        right_tokens = set(right.casefold().split())
        return len(left_tokens & right_tokens) / max(
            1,
            len(left_tokens | right_tokens),
        )
