from uuid import uuid4

import pytest

from paper_search.citations.models import PaperRelation, RelationType
from paper_search.graph.models import GraphEdgeType, QueryTimeGraph
from paper_search.graph.store import QueryGraphStore


def test_graph_deduplicates_edges_and_round_trips() -> None:
    seed_id = uuid4()
    related_id = uuid4()
    relation = PaperRelation(
        seed_id=seed_id,
        related_id=related_id,
        relation_type=RelationType.REFERENCES,
        provider="semantic_scholar",
    )
    store = QueryGraphStore()

    store.record_relation(relation)
    store.record_relation(relation)
    store.mark_expanded(seed_id, RelationType.REFERENCES)
    restored = QueryTimeGraph.model_validate_json(
        store.graph().model_dump_json()
    )

    assert len(restored.nodes) == 2
    assert {edge.edge_type for edge in restored.edges} == {
        GraphEdgeType.CITES,
        GraphEdgeType.CITED_BY,
    }
    assert len(restored.edges) == 2
    assert len(restored.visited_expansions) == 1


def test_graph_distinguishes_directions_and_blocks_second_hop() -> None:
    seed_id = uuid4()
    store = QueryGraphStore()

    store.mark_expanded(seed_id, RelationType.REFERENCES)

    assert store.was_expanded(seed_id, RelationType.REFERENCES)
    assert not store.was_expanded(seed_id, RelationType.CITED_BY)
    with pytest.raises(ValueError, match="one-hop"):
        store.mark_expanded(seed_id, RelationType.REFERENCES, depth=2)


def test_graph_records_version_edge() -> None:
    store = QueryGraphStore()

    store.record_version(uuid4(), uuid4())

    assert store.graph().edges[0].edge_type is GraphEdgeType.VERSION_OF
