import hashlib
from collections.abc import Iterable
from typing import Any
from uuid import UUID

from paper_search.citations.models import PaperRelation, RelationType
from paper_search.graph.models import (
    GraphEdgeType,
    GraphNodeType,
    QueryGraphEdge,
    QueryGraphNode,
    QueryTimeGraph,
    VisitedExpansion,
)
from paper_search.orchestration.models import ActionSpec, ExecutorResult
from paper_search.verification.models import (
    CriterionVerdict,
    JudgeOutcome,
)


class QueryGraphStore:
    def __init__(self, graph: QueryTimeGraph | None = None) -> None:
        current = graph or QueryTimeGraph()
        self._nodes = {node.node_id: node for node in current.nodes}
        self._edges = {
            (edge.source_node_id, edge.target_node_id, edge.edge_type): edge
            for edge in current.edges
        }
        self._visited = {
            (item.seed_id, item.direction, item.depth): item
            for item in current.visited_expansions
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "QueryGraphStore":
        return cls(QueryTimeGraph.model_validate(payload) if payload else None)

    def add_node(
        self,
        node_type: GraphNodeType,
        entity_id: str | UUID,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> str:
        entity = str(entity_id)
        node_id = f"{node_type.value}:{entity}"
        existing = self._nodes.get(node_id)
        combined = dict(existing.attributes) if existing is not None else {}
        combined.update(attributes or {})
        self._nodes[node_id] = QueryGraphNode(
            node_id=node_id,
            node_type=node_type,
            entity_id=entity,
            attributes=combined,
        )
        return node_id

    def add_edge(
        self,
        source_node_id: str,
        target_node_id: str,
        edge_type: GraphEdgeType,
        *,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        if source_node_id not in self._nodes or target_node_id not in self._nodes:
            raise ValueError("query graph edge requires existing nodes")
        key = (source_node_id, target_node_id, edge_type)
        existing = self._edges.get(key)
        combined = dict(existing.attributes) if existing is not None else {}
        combined.update(attributes or {})
        self._edges[key] = QueryGraphEdge(
            source_node_id=source_node_id,
            target_node_id=target_node_id,
            edge_type=edge_type,
            attributes=combined,
        )

    def mark_expanded(
        self,
        seed_id: UUID,
        direction: RelationType,
        *,
        depth: int = 1,
    ) -> None:
        if depth != 1:
            raise ValueError("only one-hop citation expansion is enabled")
        item = VisitedExpansion(
            seed_id=seed_id,
            direction=direction,
            depth=1,
        )
        self._visited[(seed_id, direction, 1)] = item

    def was_expanded(
        self,
        seed_id: UUID,
        direction: RelationType,
        *,
        depth: int = 1,
    ) -> bool:
        return (seed_id, direction, depth) in self._visited

    def record_execution(
        self,
        action: ActionSpec,
        result: ExecutorResult,
    ) -> None:
        if action.query_text:
            query_id = self.add_node(
                GraphNodeType.QUERY,
                action.action_signature.value,
                attributes={"text": action.query_text},
            )
            channel_id = self.add_node(
                GraphNodeType.CHANNEL,
                action.channel or action.action_id,
            )
            execution_query_id = (
                f"q{int(action.action_signature.value[:12], 16)}"
            )
            for candidate in result.candidates:
                if not any(
                    item.query_id == execution_query_id
                    for item in candidate.provenance
                ):
                    continue
                paper_id = self.add_node(
                    GraphNodeType.PAPER,
                    candidate.id,
                    attributes={"title": candidate.title},
                )
                self.add_edge(query_id, paper_id, GraphEdgeType.RETRIEVED)
                self.add_edge(channel_id, paper_id, GraphEdgeType.RETURNED)
        for relation in result.relations:
            self.record_relation(relation)
        direction = {
            "references": RelationType.REFERENCES,
            "cited_by": RelationType.CITED_BY,
        }.get(action.citation_direction or "")
        if direction is not None:
            for seed_id in action.seed_paper_ids:
                self.mark_expanded(
                    seed_id,
                    direction,
                    depth=action.graph_depth,
                )

    def record_relation(self, relation: PaperRelation) -> None:
        seed = self.add_node(GraphNodeType.PAPER, relation.seed_id)
        related = self.add_node(GraphNodeType.PAPER, relation.related_id)
        attributes = {"provider": relation.provider}
        if relation.relation_type is RelationType.REFERENCES:
            self.add_edge(
                seed,
                related,
                GraphEdgeType.CITES,
                attributes=attributes,
            )
            self.add_edge(
                related,
                seed,
                GraphEdgeType.CITED_BY,
                attributes=attributes,
            )
        else:
            self.add_edge(
                related,
                seed,
                GraphEdgeType.CITES,
                attributes=attributes,
            )
            self.add_edge(
                seed,
                related,
                GraphEdgeType.CITED_BY,
                attributes=attributes,
            )

    def record_judgement(self, outcome: JudgeOutcome) -> None:
        for paper in outcome.decisions:
            paper_id = self.add_node(GraphNodeType.PAPER, paper.paper_id)
            for decision in paper.criterion_decisions:
                criterion_id = self.add_node(
                    GraphNodeType.CRITERION,
                    decision.criterion_id,
                )
                if decision.evidence_text:
                    digest = hashlib.sha256(
                        (
                            f"{paper.paper_id}:{decision.criterion_id}:"
                            f"{decision.evidence_text}"
                        ).encode()
                    ).hexdigest()
                    self.add_node(
                        GraphNodeType.EVIDENCE,
                        digest,
                        attributes={
                            "paper_id": str(paper.paper_id),
                            "criterion_id": decision.criterion_id,
                            "location": decision.evidence_location.value,
                        },
                    )
                if decision.status in {
                    CriterionVerdict.SUPPORT,
                    CriterionVerdict.PARTIAL_SUPPORT,
                }:
                    self.add_edge(
                        paper_id,
                        criterion_id,
                        GraphEdgeType.SUPPORTS,
                        attributes={"status": decision.status.value},
                    )
                elif decision.status is CriterionVerdict.CONTRADICT:
                    self.add_edge(
                        paper_id,
                        criterion_id,
                        GraphEdgeType.CONTRADICTS,
                    )

    def record_version(
        self,
        paper_id: UUID,
        version_id: UUID,
    ) -> None:
        paper = self.add_node(GraphNodeType.PAPER, paper_id)
        version = self.add_node(GraphNodeType.PAPER, version_id)
        self.add_edge(paper, version, GraphEdgeType.VERSION_OF)

    def graph(self) -> QueryTimeGraph:
        return QueryTimeGraph(
            nodes=tuple(self._ordered(self._nodes.values(), key="node_id")),
            edges=tuple(
                sorted(
                    self._edges.values(),
                    key=lambda item: (
                        item.source_node_id,
                        item.target_node_id,
                        item.edge_type.value,
                    ),
                )
            ),
            visited_expansions=tuple(
                sorted(
                    self._visited.values(),
                    key=lambda item: (
                        str(item.seed_id),
                        item.direction.value,
                        item.depth,
                    ),
                )
            ),
        )

    def payload(self) -> dict[str, Any]:
        return self.graph().model_dump(mode="json")

    @staticmethod
    def _ordered(
        items: Iterable[QueryGraphNode],
        *,
        key: str,
    ) -> list[QueryGraphNode]:
        return sorted(items, key=lambda item: str(getattr(item, key)))
