from paper_search.planning.constraint_graph import (
    ConstraintGraph,
    ConstraintRequirement,
)
from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    QueryLanguage,
    QueryPurpose,
    VerificationCriterion,
)


def test_constraint_graph_preserves_required_and_excluded_criteria() -> None:
    intent = ParsedSearchIntent(
        original_query="graph learning excluding reviews",
        generated_queries=(
            GeneratedQuery(
                query_id="q0",
                text="graph learning excluding reviews",
                language=QueryLanguage.EN,
                purpose=QueryPurpose.PRIMARY,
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

    graph = ConstraintGraph.from_intent(intent)

    assert graph.nodes[0].requirement is ConstraintRequirement.REQUIRED
    assert graph.nodes[1].requirement is ConstraintRequirement.EXCLUDED
    assert all(node.immutable for node in graph.nodes)
