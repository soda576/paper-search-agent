from paper_search.citations.models import RelationType
from paper_search.graph.frontier import OneHopFrontier
from paper_search.graph.store import QueryGraphStore
from paper_search.orchestration.enums import PoolType
from paper_search.orchestration.models import ActionType, SearchState
from tests.ranking.test_pre_ranker import candidate


def test_frontier_proposes_each_unvisited_one_hop_direction() -> None:
    seed = candidate(providers=("semantic_scholar", "openalex"))
    state = SearchState(
        original_query="graph learning",
        pool_assignments={str(seed.id): PoolType.REVIEW},
    )
    frontier = OneHopFrontier(max_seeds=1)

    actions = frontier.propose(state, (seed,))

    assert {action.action_type for action in actions} == {
        ActionType.EXPAND_REFERENCES,
        ActionType.EXPAND_CITED_BY,
    }
    assert {action.graph_depth for action in actions} == {1}


def test_frontier_prefers_query_relevant_seed() -> None:
    irrelevant = candidate(
        title="Unrelated vision survey",
        abstract="A broad survey of image classification.",
    )
    relevant = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="Graph attention learning",
        abstract="Graph attention neural networks.",
    )
    state = SearchState(original_query="graph attention networks")

    ranked = OneHopFrontier(max_seeds=1).rank(
        state,
        (irrelevant, relevant),
    )

    assert ranked[0].candidate.id == relevant.id
    assert "query-relevance" in " ".join(ranked[0].reasons)


def test_frontier_skips_visited_direction_and_rejected_seed() -> None:
    review = candidate(
        title="review seed",
        providers=("semantic_scholar",),
    )
    rejected = candidate(
        candidate_id="00000000-0000-0000-0000-000000000002",
        title="rejected seed",
        providers=("semantic_scholar",),
    )
    store = QueryGraphStore()
    store.mark_expanded(review.id, RelationType.REFERENCES)
    state = SearchState(
        original_query="graph learning",
        pool_assignments={
            str(review.id): PoolType.REVIEW,
            str(rejected.id): PoolType.REJECTED,
        },
        query_time_graph=store.payload(),
    )

    actions = OneHopFrontier(max_seeds=2).propose(
        state,
        (review, rejected),
    )

    assert len(actions) == 1
    assert actions[0].action_type is ActionType.EXPAND_CITED_BY
    assert actions[0].seed_paper_ids == (review.id,)
