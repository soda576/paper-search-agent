import pytest

from paper_search.orchestration.gain_scheduler import GainScheduler
from paper_search.orchestration.harness import (
    AdaptiveHarness,
    ExecutorRegistry,
    StopController,
)
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ExecutorContext,
    ProviderCallOutcome,
    ProviderCallStatus,
    RuntimeProxyGain,
    SearchState,
    StopReason,
)
from paper_search.orchestration.policy_gate import ActionPolicyGate
from tests.ranking.test_pre_ranker import intent_for


def state() -> SearchState:
    return SearchState(
        original_query="graph learning",
        immutable_constraints=("c0", "c1"),
        coverage_matrix={"c0": True, "c1": False},
        budget_state=BudgetState(
            max_api_calls=10,
            max_rounds=5,
            max_elapsed_ms=60_000,
        ),
    )


def action(
    action_id: str,
    *,
    criterion: str = "c1",
    query: str = "graph learning method",
    expected_utility: float = 0.0,
) -> ActionSpec:
    return ActionSpec(
        action_id=action_id,
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.SEARCH_METHOD,
        target_criterion_ids=(criterion,),
        query_text=query,
        source_names=("openalex",),
        expected_utility=expected_utility,
    )


def test_policy_gate_rejects_unknown_duplicate_and_exhausted_actions() -> None:
    existing = action("existing", criterion="c9")
    current = state().model_copy(
        update={
            "visited_action_signatures": (existing.action_signature,),
            "budget_state": BudgetState(
                max_api_calls=1,
                max_rounds=5,
                max_elapsed_ms=60_000,
                used_api_calls=1,
            ),
        }
    )
    decision = ActionPolicyGate(
        available_sources=frozenset({"openalex"})
    ).evaluate(
        action("next", criterion="c9"),
        current,
    )

    assert not decision.approved
    assert decision.reasons == (
        "DUPLICATE_ACTION_SIGNATURE",
        "UNKNOWN_TARGET_CRITERION",
        "BUDGET_EXHAUSTED",
    )


def test_policy_gate_rejects_second_hop_citation_action() -> None:
    citation = ActionSpec(
        action_id="citation-depth-2",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.EXPAND_REFERENCES,
        seed_paper_ids=("00000000-0000-0000-0000-000000000001",),
        citation_direction="references",
        graph_depth=2,
    )

    decision = ActionPolicyGate().evaluate(citation, state())

    assert not decision.approved
    assert decision.reasons == ("CITATION_DEPTH_NOT_ALLOWED",)


def test_scheduler_prefers_uncovered_criterion_and_is_deterministic() -> None:
    covered = action("covered", criterion="c0", expected_utility=1)
    uncovered = action("uncovered", criterion="c1")
    scheduler = GainScheduler()

    first = scheduler.rank((covered, uncovered), state())
    second = scheduler.rank((covered, uncovered), state())

    assert first == second
    assert first[0].action.action_id == "uncovered"


def test_observed_gain_does_not_reward_raw_new_unique_count() -> None:
    low_noise = ActionOutcome(
        action_id="a1",
        execution_status=ProviderCallStatus.COMPLETED,
        new_unique_count=1,
        observed_gain=RuntimeProxyGain(new_required_criterion_support=1),
    )
    high_noise = low_noise.model_copy(update={"new_unique_count": 1_000})

    assert GainScheduler.observed_score(low_noise) == (
        GainScheduler.observed_score(high_noise)
    )


def test_stop_controller_distinguishes_failure_and_hard_budget_stop() -> None:
    controller = StopController()
    failed = controller.evaluate(
        state(),
        has_joint_match=True,
        uncovered_required_criterion_ids=(),
        minimum_channel_quota_met=True,
        consecutive_zero_gain_rounds=2,
        legal_actions_remaining=False,
        provider_or_agent_failed=True,
    )
    exhausted_state = state().model_copy(
        update={
            "budget_state": BudgetState(
                max_api_calls=1,
                max_rounds=5,
                max_elapsed_ms=60_000,
                used_api_calls=1,
            )
        }
    )
    exhausted = controller.evaluate(
        exhausted_state,
        has_joint_match=False,
        uncovered_required_criterion_ids=("c1",),
        minimum_channel_quota_met=False,
        consecutive_zero_gain_rounds=0,
        legal_actions_remaining=True,
    )

    assert not failed.eligible
    assert "FAILURE_IS_NOT_ZERO_RESULT" in failed.blocking_reasons
    assert exhausted.eligible
    assert exhausted.protection_reason is StopReason.BUDGET_EXHAUSTED


def test_harness_accepts_stop_only_after_runtime_conditions_are_satisfied() -> None:
    controller = StopController()
    current = state()
    eligibility = controller.evaluate(
        current,
        has_joint_match=True,
        uncovered_required_criterion_ids=(),
        minimum_channel_quota_met=True,
        consecutive_zero_gain_rounds=2,
        legal_actions_remaining=False,
    )
    current = current.model_copy(update={"stop_eligibility": eligibility})
    stop = ActionSpec(
        action_id="stop-1",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.STOP_PROPOSAL,
    )

    plan = AdaptiveHarness(ActionPolicyGate()).plan(current, (stop,))

    assert eligibility.eligible
    assert plan.stop_accepted
    assert plan.selected_actions == ()


def test_harness_records_selected_action_and_can_resume_state() -> None:
    current = state()
    selected = action("a1")
    harness = AdaptiveHarness(
        ActionPolicyGate(available_sources=frozenset({"openalex"}))
    )
    plan = harness.plan(current, (selected,))
    outcome = ActionOutcome(
        action_id="a1",
        execution_status=ProviderCallStatus.COMPLETED,
        provider_calls=(
            ProviderCallOutcome(
                provider="openalex",
                status=ProviderCallStatus.COMPLETED,
                candidate_count=2,
                new_unique_count=1,
            ),
        ),
        retrieved_count=2,
        new_unique_count=1,
        observed_gain=RuntimeProxyGain(api_cost=1),
        elapsed_ms=20,
    )

    updated = harness.record_outcome(current, plan.selected_actions[0], outcome)
    restored = SearchState.model_validate_json(updated.model_dump_json())
    replay = harness.plan(restored, (selected,))

    assert restored.action_history == (selected,)
    assert restored.action_outcomes == (outcome,)
    assert restored.provider_status == {
        "openalex": ProviderCallStatus.COMPLETED
    }
    assert restored.budget_state.used_api_calls == 1
    assert not replay.policy_decisions[0].approved
    assert replay.policy_decisions[0].reasons == (
        "DUPLICATE_ACTION_SIGNATURE",
        "DUPLICATE_QUERY_CHANNEL",
    )


@pytest.mark.asyncio
async def test_harness_is_only_executor_and_records_missing_executor_failure() -> None:
    current = state()
    selected = action("a1")
    harness = AdaptiveHarness(ActionPolicyGate())
    plan = harness.plan(current, (selected,))

    execution = await harness.execute_plan(
        current,
        ExecutorContext(
            intent=intent_for("graph learning"),
            candidates=(),
            budget_state=current.budget_state,
        ),
        plan,
        ExecutorRegistry({}),
    )

    assert execution.state.action_history == (selected,)
    assert execution.results[0].outcome.failures == (
        "EXECUTOR_NOT_CONFIGURED",
    )
    assert execution.results[0].outcome.observed_gain.failed_calls == 1
