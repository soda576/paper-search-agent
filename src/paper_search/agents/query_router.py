from pydantic import BaseModel, Field

from paper_search.planning.constraint_graph import (
    ConstraintGraph,
    ConstraintRequirement,
)
from paper_search.planning.models import (
    CriterionKind,
    ParsedSearchIntent,
    QueryPurpose,
    QueryTaskType,
)

DEFAULT_ROUTER_SOURCES = (
    "openalex",
    "semantic_scholar",
    "crossref",
    "arxiv",
    "pubmed",
)


class QueryFacet(BaseModel):
    facet_id: str = Field(pattern=r"^f\d+$")
    query_text: str = Field(min_length=2, max_length=500)
    purpose: QueryPurpose
    target_criterion_ids: tuple[str, ...] = ()
    source_hints: tuple[str, ...] = ()


class InitialBudgetProfile(BaseModel):
    max_api_calls: int = Field(default=12, ge=1, le=500)
    max_rounds: int = Field(default=2, ge=1, le=50)
    max_elapsed_ms: int = Field(default=15_000, ge=100, le=3_600_000)
    max_model_tokens: int = Field(default=0, ge=0, le=1_000_000)


class RoutingPlan(BaseModel):
    query_type: QueryTaskType
    normalized_question: str = Field(min_length=2, max_length=1_000)
    constraint_graph: ConstraintGraph
    immutable_constraints: tuple[str, ...]
    soft_preferences: tuple[str, ...] = ()
    exclusions: tuple[str, ...] = ()
    initial_query_facets: tuple[QueryFacet, ...] = Field(
        min_length=6,
        max_length=12,
    )
    source_hints: tuple[str, ...] = ()
    initial_budget_profile: InitialBudgetProfile
    uncertainties: tuple[str, ...] = ()


class QueryRouter:
    def __init__(
        self,
        *,
        available_sources: tuple[str, ...] = DEFAULT_ROUTER_SOURCES,
    ) -> None:
        self.available_sources = available_sources

    def route(self, intent: ParsedSearchIntent) -> RoutingPlan:
        graph = ConstraintGraph.from_intent(intent)
        immutable = tuple(
            node.criterion_id for node in graph.nodes if node.immutable
        )
        exclusions = tuple(
            node.value
            for node in graph.nodes
            if node.requirement is ConstraintRequirement.EXCLUDED
        )
        return RoutingPlan(
            query_type=intent.task_type,
            normalized_question=" ".join(intent.original_query.split()),
            constraint_graph=graph,
            immutable_constraints=immutable,
            exclusions=exclusions,
            initial_query_facets=self._facets(intent),
            source_hints=self.available_sources,
            initial_budget_profile=InitialBudgetProfile(),
            uncertainties=(
                ("NO_STRUCTURED_CRITERIA",)
                if not graph.nodes
                else ()
            ),
        )

    def _facets(self, intent: ParsedSearchIntent) -> tuple[QueryFacet, ...]:
        facets: list[QueryFacet] = []
        for query in intent.generated_queries:
            target_ids = tuple(
                criterion.criterion_id
                for criterion in intent.verification_criteria
                if self._purpose_for_kind(criterion.kind) is query.purpose
            )
            facets.append(
                QueryFacet(
                    facet_id=f"f{len(facets)}",
                    query_text=query.text,
                    purpose=query.purpose,
                    target_criterion_ids=target_ids,
                )
            )
            if len(facets) == 12:
                return tuple(facets)
        for source in self.available_sources:
            if len(facets) >= 6:
                break
            facets.append(
                QueryFacet(
                    facet_id=f"f{len(facets)}",
                    query_text=intent.semantic_query or intent.original_query,
                    purpose=QueryPurpose.PRIMARY,
                    source_hints=(source,),
                )
            )
        while len(facets) < 6:
            facets.append(
                QueryFacet(
                    facet_id=f"f{len(facets)}",
                    query_text=intent.semantic_query or intent.original_query,
                    purpose=QueryPurpose.PRIMARY,
                )
            )
        return tuple(facets[:12])

    @staticmethod
    def _purpose_for_kind(kind: CriterionKind) -> QueryPurpose | None:
        return {
            CriterionKind.TOPIC: QueryPurpose.TOPIC,
            CriterionKind.METHOD: QueryPurpose.METHOD,
            CriterionKind.DATASET: QueryPurpose.DATASET,
        }.get(kind)
