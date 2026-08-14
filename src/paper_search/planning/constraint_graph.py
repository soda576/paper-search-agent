from enum import StrEnum
from itertools import combinations
from typing import Self

from pydantic import BaseModel, Field, model_validator

from paper_search.planning.models import (
    CriterionKind,
    ParsedSearchIntent,
    VerificationCriterion,
)


class ConstraintRequirement(StrEnum):
    REQUIRED = "REQUIRED"
    OPTIONAL = "OPTIONAL"
    EXCLUDED = "EXCLUDED"


class ConstraintEdgeType(StrEnum):
    REQUIRED_WITH = "REQUIRED_WITH"
    OPTIONAL_WITH = "OPTIONAL_WITH"
    EXCLUDES = "EXCLUDES"


class ConstraintNode(BaseModel):
    criterion_id: str = Field(pattern=r"^c\d+$")
    kind: CriterionKind
    value: str = Field(min_length=1)
    requirement: ConstraintRequirement
    immutable: bool = True


class ConstraintEdge(BaseModel):
    source_criterion_id: str = Field(pattern=r"^c\d+$")
    target_criterion_id: str = Field(pattern=r"^c\d+$")
    edge_type: ConstraintEdgeType


class ConstraintGraph(BaseModel):
    nodes: tuple[ConstraintNode, ...] = ()
    edges: tuple[ConstraintEdge, ...] = ()

    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        node_ids = [node.criterion_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("constraint graph criterion IDs must be unique")
        for edge in self.edges:
            if (
                edge.source_criterion_id not in node_ids
                or edge.target_criterion_id not in node_ids
            ):
                raise ValueError("constraint graph edge references an unknown node")
        return self

    @classmethod
    def from_intent(cls, intent: ParsedSearchIntent) -> "ConstraintGraph":
        nodes = tuple(cls._node(criterion) for criterion in intent.verification_criteria)
        required_ids = tuple(
            node.criterion_id
            for node in nodes
            if node.requirement is ConstraintRequirement.REQUIRED
        )
        edges = tuple(
            ConstraintEdge(
                source_criterion_id=left,
                target_criterion_id=right,
                edge_type=ConstraintEdgeType.REQUIRED_WITH,
            )
            for left, right in combinations(required_ids, 2)
        )
        return cls(nodes=nodes, edges=edges)

    @staticmethod
    def _node(criterion: VerificationCriterion) -> ConstraintNode:
        if criterion.kind is CriterionKind.EXCLUSION:
            requirement = ConstraintRequirement.EXCLUDED
        elif criterion.required:
            requirement = ConstraintRequirement.REQUIRED
        else:
            requirement = ConstraintRequirement.OPTIONAL
        return ConstraintNode(
            criterion_id=criterion.criterion_id,
            kind=criterion.kind,
            value=criterion.value,
            requirement=requirement,
        )
