from paper_search.agents.query_router import QueryRouter, RoutingPlan
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
    VerificationCriterion,
)


def test_query_router_builds_serializable_plan_without_candidate_context() -> None:
    intent = ParsedSearchIntent(
        original_query="graph learning papers excluding reviews",
        semantic_query="graph learning",
        task_type=QueryTaskType.PAPER_SET,
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="graph learning papers excluding reviews",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
            ),
            GeneratedQuery(
                query_id="q1",
                text="graph learning",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.TOPIC,
            ),
        ),
        verification_criteria=(
            VerificationCriterion(
                criterion_id="c0",
                kind=CriterionKind.TOPIC,
                value="graph learning",
            ),
            VerificationCriterion(
                criterion_id="c1",
                kind=CriterionKind.EXCLUSION,
                value="review",
            ),
        ),
    )

    plan = QueryRouter().route(intent)
    restored = RoutingPlan.model_validate_json(plan.model_dump_json())

    assert restored == plan
    assert restored.immutable_constraints == ("c0", "c1")
    assert restored.exclusions == ("review",)
    assert 6 <= len(restored.initial_query_facets) <= 12
    assert "candidate" not in restored.model_dump_json().casefold()
