import pytest

from paper_search.citations.executor import CitationExplorerExecutor
from paper_search.citations.expander import CitationExpander
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ExecutorContext,
    ProviderCallStatus,
)
from tests.orchestration.test_search_controller import FixedCitationProvider
from tests.ranking.test_pre_ranker import candidate, intent_for

pytestmark = pytest.mark.asyncio


async def test_citation_executor_returns_one_hop_outcome_and_relations() -> None:
    seed = candidate(providers=("semantic_scholar",))
    action = ActionSpec(
        action_id="citation-1",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.EXPAND_REFERENCES,
        seed_paper_ids=(seed.id,),
        citation_direction="references",
        graph_depth=1,
    )

    result = await CitationExplorerExecutor(
        CitationExpander(
            {"semantic_scholar": FixedCitationProvider()}
        )
    ).execute(
        action,
        ExecutorContext(
            intent=intent_for("graph attention"),
            candidates=(seed,),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.execution_status is ProviderCallStatus.COMPLETED
    assert result.outcome.new_unique_count == 1
    assert result.outcome.graph_delta == {"references": 1}
    assert len(result.relations) == 1
