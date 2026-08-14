import pytest

from paper_search.citations.executor import CitationExplorerExecutor
from paper_search.citations.expander import CitationExpander
from paper_search.graph.models import GraphEdgeType, QueryTimeGraph
from paper_search.orchestration.harness import (
    AdaptiveHarness,
    ExecutorRegistry,
    HarnessPlan,
)
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ExecutorContext,
    SearchState,
)
from paper_search.orchestration.policy_gate import ActionPolicyGate
from tests.orchestration.test_search_controller import FixedCitationProvider
from tests.ranking.test_pre_ranker import candidate, intent_for


@pytest.mark.asyncio
async def test_harness_persists_one_hop_relations_and_visited_key() -> None:
    seed = candidate(providers=("semantic_scholar",))
    action = ActionSpec(
        action_id="citation-graph",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.EXPAND_REFERENCES,
        seed_paper_ids=(seed.id,),
        citation_direction="references",
        graph_depth=1,
    )
    budget = BudgetState(
        max_api_calls=3,
        max_rounds=2,
        max_elapsed_ms=15_000,
    )
    harness = AdaptiveHarness(ActionPolicyGate())

    execution = await harness.execute_plan(
        SearchState(
            original_query="graph attention",
            budget_state=budget,
        ),
        ExecutorContext(
            intent=intent_for("graph attention"),
            candidates=(seed,),
            budget_state=budget,
        ),
        HarnessPlan(selected_actions=(action,), policy_decisions=()),
        ExecutorRegistry(
            {
                ActionType.EXPAND_REFERENCES: CitationExplorerExecutor(
                    CitationExpander(
                        {"semantic_scholar": FixedCitationProvider()}
                    )
                )
            }
        ),
    )
    graph = QueryTimeGraph.model_validate(
        execution.state.query_time_graph
    )

    assert {edge.edge_type for edge in graph.edges} == {
        GraphEdgeType.CITES,
        GraphEdgeType.CITED_BY,
    }
    assert len(graph.visited_expansions) == 1
    assert graph.visited_expansions[0].seed_id == seed.id
