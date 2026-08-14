import pytest

from paper_search.agents.evidence_judge import EvidenceJudge
from paper_search.agents.query_evolver import AdaptiveQueryEvolver
from paper_search.orchestration.harness import (
    AdaptiveHarness,
    ExecutorRegistry,
)
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionType,
    BudgetState,
    ExecutorContext,
    ExecutorResult,
    ProviderCallStatus,
    RuntimeProxyGain,
    SearchState,
    StopReason,
)
from paper_search.orchestration.policy_gate import ActionPolicyGate
from paper_search.orchestration.search_loop import AdaptiveSearchLoop
from tests.agents.test_evidence_judge import intent
from tests.ranking.test_pre_ranker import candidate


class MatchingExecutor:
    def __init__(self):
        self.paper = candidate(
            title="Multimodal emotion recognition on MELD",
            abstract="We evaluate multimodal emotion recognition on MELD.",
            year=2024,
        )

    async def execute(self, action, context):
        is_new = not context.candidates
        return ExecutorResult(
            candidates=(self.paper,),
            outcome=ActionOutcome(
                action_id=action.action_id,
                execution_status=ProviderCallStatus.COMPLETED,
                retrieved_count=1,
                new_unique_count=1 if is_new else 0,
                observed_gain=RuntimeProxyGain(api_cost=1),
            ),
        )


@pytest.mark.asyncio
async def test_loop_uses_runtime_gain_and_stops_after_joint_match() -> None:
    executor = MatchingExecutor()
    available = frozenset(
        {"openalex", "semantic_scholar", "crossref", "arxiv", "pubmed"}
    )
    harness = AdaptiveHarness(
        ActionPolicyGate(available_sources=available),
        max_actions_per_round=3,
    )
    loop = AdaptiveSearchLoop(
        harness=harness,
        registry=ExecutorRegistry(
            {
                ActionType.SEARCH_TOPIC: executor,
                ActionType.SEARCH_DATASET: executor,
            }
        ),
        judge=EvidenceJudge(),
        evolver=AdaptiveQueryEvolver(),
    )
    budget = BudgetState(
        max_api_calls=10,
        max_rounds=3,
        max_elapsed_ms=60_000,
    )

    result = await loop.run(
        intent(),
        SearchState(
            original_query=intent().original_query,
            immutable_constraints=("c0", "c1", "c2"),
            budget_state=budget,
        ),
        ExecutorContext(intent=intent(), candidates=(), budget_state=budget),
    )

    assert result.stop_reason is StopReason.COMPLETE
    assert result.state.related_pool == (executor.paper.id,)
    assert result.rounds[0].runtime_gain_score > 0
    assert result.state.budget_state.used_rounds == 1
    assert result.state.budget_state.used_api_calls == 3
    dumped = result.state.model_dump_json().casefold()
    assert "gold" not in dumped
    assert "offline_oracle_gain" not in dumped
