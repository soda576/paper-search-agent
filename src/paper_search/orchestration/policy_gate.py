from pydantic import BaseModel

from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    SearchState,
)


class PolicyDecision(BaseModel):
    action_id: str
    approved: bool
    reasons: tuple[str, ...] = ()


class ActionPolicyGate:
    def __init__(
        self,
        *,
        allowed_actions: frozenset[ActionType] | None = None,
        available_sources: frozenset[str] | None = None,
    ) -> None:
        self.allowed_actions = allowed_actions or frozenset(ActionType)
        self.available_sources = available_sources

    def evaluate(
        self,
        action: ActionSpec,
        state: SearchState,
    ) -> PolicyDecision:
        reasons: list[str] = []
        if action.action_type not in self.allowed_actions:
            reasons.append("ACTION_TYPE_NOT_ALLOWED")
        if action.action_signature in state.visited_action_signatures:
            reasons.append("DUPLICATE_ACTION_SIGNATURE")
        if self._duplicates_query_channel(action, state):
            reasons.append("DUPLICATE_QUERY_CHANNEL")
        known_criteria = self._criterion_ids(state)
        if any(
            criterion_id not in known_criteria
            for criterion_id in action.target_criterion_ids
        ):
            reasons.append("UNKNOWN_TARGET_CRITERION")
        if (
            self.available_sources is not None
            and any(
                source not in self.available_sources
                for source in action.source_names
            )
        ):
            reasons.append("SOURCE_NOT_AVAILABLE")
        if state.budget_state is not None and state.budget_state.exhausted:
            reasons.append("BUDGET_EXHAUSTED")
        if (
            action.action_type is ActionType.STOP_PROPOSAL
            and not state.stop_eligibility.eligible
        ):
            reasons.append("STOP_NOT_ELIGIBLE")
        if action.action_type.name.startswith("SEARCH_") and not action.query_text:
            reasons.append("SEARCH_QUERY_REQUIRED")
        if (
            action.action_type
            in {ActionType.EXPAND_REFERENCES, ActionType.EXPAND_CITED_BY}
            and not action.seed_paper_ids
        ):
            reasons.append("CITATION_SEED_REQUIRED")
        if (
            action.action_type
            in {ActionType.EXPAND_REFERENCES, ActionType.EXPAND_CITED_BY}
            and action.graph_depth != 1
        ):
            reasons.append("CITATION_DEPTH_NOT_ALLOWED")
        return PolicyDecision(
            action_id=action.action_id,
            approved=not reasons,
            reasons=tuple(reasons),
        )

    @staticmethod
    def _duplicates_query_channel(
        action: ActionSpec,
        state: SearchState,
    ) -> bool:
        if not action.query_text or not action.action_type.name.startswith("SEARCH_"):
            return False
        normalized = " ".join(action.query_text.casefold().split())
        sources = set(action.source_names)
        return any(
            previous.query_text is not None
            and " ".join(previous.query_text.casefold().split()) == normalized
            and (
                not sources
                or not previous.source_names
                or bool(sources.intersection(previous.source_names))
            )
            for previous in state.action_history
            if previous.action_type.name.startswith("SEARCH_")
        )

    @staticmethod
    def _criterion_ids(state: SearchState) -> set[str]:
        graph = state.constraint_graph or {}
        nodes = graph.get("nodes", ())
        ids = {
            str(node["criterion_id"])
            for node in nodes
            if isinstance(node, dict) and "criterion_id" in node
        }
        ids.update(state.immutable_constraints)
        return ids
