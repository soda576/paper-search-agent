from enum import StrEnum
from typing import Any, Literal, Self
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from paper_search.citations.models import RelationType


class GraphNodeType(StrEnum):
    CRITERION = "criterion"
    QUERY = "query"
    CHANNEL = "channel"
    PAPER = "paper"
    EVIDENCE = "evidence"
    VERSION_CLUSTER = "version_cluster"


class GraphEdgeType(StrEnum):
    RETRIEVED = "retrieved"
    RETURNED = "returned"
    CITES = "cites"
    CITED_BY = "cited_by"
    SUPPORTS = "supports"
    CONTRADICTS = "contradicts"
    VERSION_OF = "version_of"


class QueryGraphNode(BaseModel):
    node_id: str = Field(min_length=3, max_length=500)
    node_type: GraphNodeType
    entity_id: str = Field(min_length=1, max_length=400)
    attributes: dict[str, Any] = Field(default_factory=dict)


class QueryGraphEdge(BaseModel):
    source_node_id: str = Field(min_length=3, max_length=500)
    target_node_id: str = Field(min_length=3, max_length=500)
    edge_type: GraphEdgeType
    attributes: dict[str, Any] = Field(default_factory=dict)


class VisitedExpansion(BaseModel):
    seed_id: UUID
    direction: RelationType
    depth: Literal[1] = 1


class QueryTimeGraph(BaseModel):
    schema_version: Literal[1] = 1
    nodes: tuple[QueryGraphNode, ...] = ()
    edges: tuple[QueryGraphEdge, ...] = ()
    visited_expansions: tuple[VisitedExpansion, ...] = ()

    @model_validator(mode="after")
    def validate_graph(self) -> Self:
        node_ids = [node.node_id for node in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("query graph node IDs must be unique")
        node_id_set = set(node_ids)
        edge_keys = [
            (edge.source_node_id, edge.target_node_id, edge.edge_type)
            for edge in self.edges
        ]
        if len(edge_keys) != len(set(edge_keys)):
            raise ValueError("query graph edges must be unique")
        if any(
            edge.source_node_id not in node_id_set
            or edge.target_node_id not in node_id_set
            for edge in self.edges
        ):
            raise ValueError("query graph edge references an unknown node")
        expansion_keys = [
            (item.seed_id, item.direction, item.depth)
            for item in self.visited_expansions
        ]
        if len(expansion_keys) != len(set(expansion_keys)):
            raise ValueError("visited expansions must be unique")
        return self
