from collections.abc import Mapping
from typing import Protocol

from pydantic import BaseModel

from paper_search.graph.store import QueryGraphStore
from paper_search.orchestration.gain_scheduler import GainScheduler
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ActionType,
    ExecutorContext,
    ExecutorResult,
    ProviderCallStatus,
    RuntimeProxyGain,
    SearchState,
    StopEligibility,
    StopReason,
)
from paper_search.orchestration.policy_gate import ActionPolicyGate, PolicyDecision


class HarnessPlan(BaseModel):
    selected_actions: tuple[ActionSpec, ...]
    policy_decisions: tuple[PolicyDecision, ...]
    stop_accepted: bool = False


class ActionExecutor(Protocol):
    async def execute(
        self,
        action: ActionSpec,
        context: ExecutorContext,
    ) -> ExecutorResult: ...


class ExecutorRegistry:
    def __init__(
        self,
        executors: Mapping[ActionType, ActionExecutor],
    ) -> None:
        self.executors = dict(executors)

    async def execute(
        self,
        action: ActionSpec,
        context: ExecutorContext,
    ) -> ExecutorResult:
        executor = self.executors.get(action.action_type)
        if executor is None:
            return ExecutorResult(
                candidates=context.candidates,
                outcome=ActionOutcome(
                    action_id=action.action_id,
                    execution_status=ProviderCallStatus.FAILED,
                    observed_gain=RuntimeProxyGain(failed_calls=1),
                    failures=("EXECUTOR_NOT_CONFIGURED",),
                ),
            )
        return await executor.execute(action, context)


class HarnessExecution(BaseModel):
    state: SearchState
    context: ExecutorContext
    results: tuple[ExecutorResult, ...]


class StopController:
    def evaluate(
        self,
        state: SearchState,
        *,
        has_joint_match: bool,
        uncovered_required_criterion_ids: tuple[str, ...],
        minimum_channel_quota_met: bool,
        consecutive_zero_gain_rounds: int,
        legal_actions_remaining: bool,
        provider_or_agent_failed: bool = False,
    ) -> StopEligibility:
        budget = state.budget_state
        if budget is not None and budget.exhausted:
            if budget.used_api_calls >= budget.max_api_calls:
                reason = StopReason.BUDGET_EXHAUSTED
            elif budget.elapsed_ms >= budget.max_elapsed_ms:
                reason = StopReason.DEADLINE_EXCEEDED
            else:
                reason = StopReason.MAX_ROUNDS
            return StopEligibility(
                eligible=True,
                reasons=("HARD_BUDGET_PROTECTION",),
                protection_reason=reason,
            )
        blocking: list[str] = []
        if not has_joint_match:
            blocking.append("NO_JOINT_MATCH")
        if uncovered_required_criterion_ids and legal_actions_remaining:
            blocking.append("UNCOVERED_REQUIRED_CRITERIA")
        if not minimum_channel_quota_met:
            blocking.append("MINIMUM_CHANNEL_QUOTA_NOT_MET")
        if consecutive_zero_gain_rounds < 2 and legal_actions_remaining:
            blocking.append("GAIN_NOT_SATURATED")
        if provider_or_agent_failed:
            blocking.append("FAILURE_IS_NOT_ZERO_RESULT")
        return StopEligibility(
            eligible=not blocking,
            reasons=("RUNTIME_GAIN_SATURATED",) if not blocking else (),
            blocking_reasons=tuple(blocking),
        )


class AdaptiveHarness:
    def __init__(
        self,
        policy_gate: ActionPolicyGate,
        *,
        scheduler: GainScheduler | None = None,
        max_actions_per_round: int = 3,
    ) -> None:
        self.policy_gate = policy_gate
        self.scheduler = scheduler or GainScheduler()
        self.max_actions_per_round = max_actions_per_round

    def plan(
        self,
        state: SearchState,
        proposals: tuple[ActionSpec, ...],
    ) -> HarnessPlan:
        decisions = tuple(
            self.policy_gate.evaluate(action, state) for action in proposals
        )
        approved = tuple(
            action
            for action, decision in zip(proposals, decisions, strict=True)
            if decision.approved
        )
        stop_accepted = any(
            action.action_type is ActionType.STOP_PROPOSAL for action in approved
        )
        executable = tuple(
            action
            for action in approved
            if action.action_type is not ActionType.STOP_PROPOSAL
        )
        selected = tuple(
            item.action
            for item in self.scheduler.rank(executable, state)[
                : self.max_actions_per_round
            ]
        )
        return HarnessPlan(
            selected_actions=selected,
            policy_decisions=decisions,
            stop_accepted=stop_accepted,
        )

    async def execute_plan(
        self,
        state: SearchState,
        context: ExecutorContext,
        plan: HarnessPlan,
        registry: ExecutorRegistry,
        *,
        advance_round: bool = True,
    ) -> HarnessExecution:
        if state.budget_state is None:
            current_state = state.model_copy(
                update={"budget_state": context.budget_state},
                deep=True,
            )
        elif state.budget_state != context.budget_state:
            raise ValueError("SearchState and ExecutorContext budgets must match")
        else:
            current_state = state
        current_context = context
        results: list[ExecutorResult] = []
        for action in plan.selected_actions:
            result = await registry.execute(action, current_context)
            graph = QueryGraphStore.from_payload(
                current_state.query_time_graph
            )
            graph.record_execution(action, result)
            current_state = current_state.model_copy(
                update={"query_time_graph": graph.payload()},
                deep=True,
            )
            current_state = self.record_outcome(
                current_state,
                action,
                result.outcome,
            )
            current_context = current_context.model_copy(
                update={
                    "candidates": result.candidates,
                    "budget_state": current_state.budget_state,
                },
                deep=True,
            )
            results.append(result)
        if results and advance_round:
            current_state, current_context = self.advance_round(
                current_state,
                current_context,
            )
        return HarnessExecution(
            state=current_state,
            context=current_context,
            results=tuple(results),
        )

    @staticmethod
    def advance_round(
        state: SearchState,
        context: ExecutorContext,
    ) -> tuple[SearchState, ExecutorContext]:
        if state.budget_state is None:
            raise ValueError("cannot advance a round without budget state")
        budget = state.budget_state.model_copy(
            update={"used_rounds": state.budget_state.used_rounds + 1}
        )
        return (
            state.model_copy(update={"budget_state": budget}, deep=True),
            context.model_copy(update={"budget_state": budget}, deep=True),
        )

    @staticmethod
    def record_outcome(
        state: SearchState,
        action: ActionSpec,
        outcome: ActionOutcome,
    ) -> SearchState:
        if action.action_id != outcome.action_id:
            raise ValueError("action outcome must match action_id")
        provider_status = dict(state.provider_status)
        provider_status.update(
            {call.provider: call.status for call in outcome.provider_calls}
        )
        budget = state.budget_state
        if budget is not None:
            budget = budget.model_copy(
                update={
                    "used_api_calls": budget.used_api_calls
                    + outcome.observed_gain.api_cost,
                    "elapsed_ms": budget.elapsed_ms + outcome.elapsed_ms,
                    "used_model_tokens": budget.used_model_tokens
                    + outcome.token_usage,
                }
            )
        return state.model_copy(
            update={
                "action_history": (*state.action_history, action),
                "action_outcomes": (*state.action_outcomes, outcome),
                "provider_status": provider_status,
                "visited_action_signatures": (
                    *state.visited_action_signatures,
                    action.action_signature,
                ),
                "budget_state": budget,
            },
            deep=True,
        )
