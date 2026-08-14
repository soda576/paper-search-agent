from typing import TYPE_CHECKING, Any

from paper_search.planning.models import (
    CriterionKind,
    GeneratedQuery,
    ParsedSearchIntent,
    PlanningWarning,
    QualityConstraint,
    QualitySystem,
    QueryLanguage,
    QueryPurpose,
    QueryTaskType,
    VerificationCriterion,
)

if TYPE_CHECKING:
    from paper_search.planning.planner import QueryPlanner

__all__ = [
    "CriterionKind",
    "GeneratedQuery",
    "ParsedSearchIntent",
    "PlanningWarning",
    "QualityConstraint",
    "QualitySystem",
    "QueryLanguage",
    "QueryPlanner",
    "QueryPurpose",
    "QueryTaskType",
    "VerificationCriterion",
]


def __getattr__(name: str) -> Any:
    if name == "QueryPlanner":
        from paper_search.planning.planner import QueryPlanner

        return QueryPlanner
    raise AttributeError(name)
