import json
from typing import Any

from pydantic import BaseModel, Field

from paper_search.models import AdaptiveTraceSummary, PaperCandidate
from paper_search.orchestration.models import AgentRole, SearchState
from paper_search.planning.models import ParsedSearchIntent


class ContextTrace(BaseModel):
    role: AgentRole
    schema_version: int = 1
    input_fields: tuple[str, ...]
    estimated_tokens: int = Field(ge=0)
    truncated_fields: tuple[str, ...] = ()
    missing_fields: tuple[str, ...] = ()
    parse_status: str = "compiled"


class CompiledAgentContext(BaseModel):
    role: AgentRole
    schema_version: int = 1
    payload: dict[str, Any]
    trace: ContextTrace


class ContextCompiler:
    def __init__(
        self,
        *,
        max_candidates: int = 20,
        max_abstract_chars: int = 3_000,
        recent_action_limit: int = 6,
    ) -> None:
        self.max_candidates = max_candidates
        self.max_abstract_chars = max_abstract_chars
        self.recent_action_limit = recent_action_limit

    def compile(
        self,
        role: AgentRole,
        intent: ParsedSearchIntent,
        state: SearchState,
        candidates: tuple[PaperCandidate, ...] = (),
    ) -> CompiledAgentContext:
        payload, truncated, missing = self._payload(
            role,
            intent,
            state,
            candidates,
        )
        encoded = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        trace = ContextTrace(
            role=role,
            input_fields=tuple(sorted(payload)),
            estimated_tokens=(len(encoded) + 3) // 4,
            truncated_fields=tuple(dict.fromkeys(truncated)),
            missing_fields=tuple(dict.fromkeys(missing)),
        )
        return CompiledAgentContext(
            role=role,
            payload=payload,
            trace=trace,
        )

    @staticmethod
    def summarize_state(
        state: SearchState,
        *,
        stage: str,
        enabled_roles: tuple[AgentRole, ...],
    ) -> AdaptiveTraceSummary:
        graph = state.query_time_graph
        return AdaptiveTraceSummary(
            stage=stage,
            enabled_roles=tuple(role.value for role in enabled_roles),
            action_count=len(state.action_history),
            pool_counts={
                "related": len(state.related_pool),
                "review": len(state.review_pool),
                "rejected": len(state.rejected_pool),
            },
            graph_node_count=len(graph.get("nodes", ())),
            graph_edge_count=len(graph.get("edges", ())),
            failure_count=sum(
                bool(outcome.failures) for outcome in state.action_outcomes
            ),
        )

    def _payload(
        self,
        role: AgentRole,
        intent: ParsedSearchIntent,
        state: SearchState,
        candidates: tuple[PaperCandidate, ...],
    ) -> tuple[dict[str, Any], list[str], list[str]]:
        base = {
            "original_query": intent.original_query,
            "immutable_constraints": list(state.immutable_constraints),
            "constraint_graph": state.constraint_graph or {},
        }
        truncated: list[str] = []
        missing: list[str] = []
        if not state.constraint_graph:
            missing.append("constraint_graph")
        if role is AgentRole.QUERY_ROUTER:
            return (
                {
                    **base,
                    "parsed_intent": self._intent_summary(intent),
                    "available_source_hints": (
                        (state.routing_plan or {}).get("source_hints", [])
                    ),
                },
                truncated,
                missing,
            )
        if role is AgentRole.EVIDENCE_JUDGE:
            return (
                {
                    **base,
                    "candidates": self._candidate_context(
                        candidates,
                        truncated,
                        include_abstract=True,
                    ),
                },
                truncated,
                missing,
            )
        if role is AgentRole.QUERY_EVOLVER:
            return (
                {
                    **base,
                    "coverage_matrix": state.coverage_matrix,
                    "recent_actions": [
                        action.model_dump(mode="json")
                        for action in state.action_history[
                            -self.recent_action_limit :
                        ]
                    ],
                    "recent_runtime_outcomes": [
                        outcome.model_dump(mode="json")
                        for outcome in state.action_outcomes[
                            -self.recent_action_limit :
                        ]
                    ],
                    "candidate_seeds": self._candidate_context(
                        candidates[:10],
                        truncated,
                        include_abstract=False,
                    ),
                },
                truncated,
                missing,
            )
        if role is AgentRole.BOUNDARY_CRITIC:
            boundary_ids = {
                str(item.get("candidate_id"))
                for item in state.boundary_reviews
                if item.get("candidate_id")
            }
            selected = tuple(
                candidate
                for candidate in candidates
                if str(candidate.id) in boundary_ids
                or state.pool_assignments.get(str(candidate.id))
                is not None
            )
            return (
                {
                    **base,
                    "boundary_reviews": list(state.boundary_reviews),
                    "pool_assignments": state.pool_assignments,
                    "candidates": self._candidate_context(
                        selected,
                        truncated,
                        include_abstract=True,
                    ),
                },
                truncated,
                missing,
            )
        if role is AgentRole.FINAL_RANKER:
            allowed_ids = set(state.related_pool) | set(state.review_pool)
            selected = tuple(
                candidate
                for candidate in candidates
                if candidate.id in allowed_ids
            )
            return (
                {
                    **base,
                    "related_pool": [
                        str(candidate_id)
                        for candidate_id in state.related_pool
                    ],
                    "review_pool": [
                        str(candidate_id)
                        for candidate_id in state.review_pool
                    ],
                    "candidates": self._candidate_context(
                        selected,
                        truncated,
                        include_abstract=False,
                    ),
                },
                truncated,
                missing,
            )
        return (
            {
                **base,
                "budget_state": (
                    state.budget_state.model_dump(mode="json")
                    if state.budget_state is not None
                    else None
                ),
                "stop_eligibility": state.stop_eligibility.model_dump(
                    mode="json"
                ),
                "pool_counts": {
                    "related": len(state.related_pool),
                    "review": len(state.review_pool),
                    "rejected": len(state.rejected_pool),
                },
            },
            truncated,
            missing,
        )

    def _candidate_context(
        self,
        candidates: tuple[PaperCandidate, ...],
        truncated: list[str],
        *,
        include_abstract: bool,
    ) -> list[dict[str, Any]]:
        if len(candidates) > self.max_candidates:
            truncated.append("candidates")
        output: list[dict[str, Any]] = []
        for candidate in candidates[: self.max_candidates]:
            item: dict[str, Any] = {
                "candidate_id": str(candidate.id),
                "title": candidate.title,
                "authors": list(candidate.authors),
                "year": candidate.year,
                "venue": candidate.venue,
                "evidence_level": candidate.evidence_level,
                "providers": sorted(
                    {entry.provider for entry in candidate.provenance}
                ),
                "criterion_judgements": [
                    judgement.model_dump(mode="json")
                    for judgement in candidate.criterion_judgements
                ],
            }
            if include_abstract:
                abstract = candidate.abstract
                if (
                    abstract is not None
                    and len(abstract) > self.max_abstract_chars
                ):
                    abstract = abstract[: self.max_abstract_chars]
                    truncated.append(f"candidate:{candidate.id}:abstract")
                item["abstract"] = abstract
            output.append(item)
        return output

    @staticmethod
    def _intent_summary(intent: ParsedSearchIntent) -> dict[str, Any]:
        return {
            "semantic_query": intent.semantic_query,
            "task_type": intent.task_type,
            "topics": list(intent.topics),
            "methods": list(intent.methods),
            "datasets": list(intent.datasets),
            "modalities": list(intent.modalities),
            "authors": list(intent.authors),
            "venues": list(intent.venues),
            "year_from": intent.year_from,
            "year_to": intent.year_to,
            "published_before": (
                intent.published_before.isoformat()
                if intent.published_before is not None
                else None
            ),
            "publication_types": list(intent.publication_types),
            "exclusions": list(intent.exclusions),
        }
