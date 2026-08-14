from pydantic import BaseModel, Field

from paper_search.agents.evidence_judge import EvidenceJudge
from paper_search.agents.query_evolver import AdaptiveQueryEvolver
from paper_search.orchestration.gain_scheduler import GainScheduler
from paper_search.orchestration.harness import (
    AdaptiveHarness,
    ExecutorRegistry,
    HarnessPlan,
    StopController,
)
from paper_search.orchestration.models import (
    ExecutorContext,
    PoolType,
    ProviderCallStatus,
    RuntimeProxyGain,
    SearchState,
    StopReason,
)
from paper_search.planning.models import ParsedSearchIntent


class SearchLoopRound(BaseModel):
    round_number: int = Field(ge=1)
    action_ids: tuple[str, ...]
    runtime_gain_score: float
    related_count: int = Field(ge=0)
    review_count: int = Field(ge=0)
    rejected_count: int = Field(ge=0)


class SearchLoopResult(BaseModel):
    state: SearchState
    context: ExecutorContext
    rounds: tuple[SearchLoopRound, ...]
    stop_reason: StopReason


class AdaptiveSearchLoop:
    def __init__(
        self,
        *,
        harness: AdaptiveHarness,
        registry: ExecutorRegistry,
        judge: EvidenceJudge,
        evolver: AdaptiveQueryEvolver,
        stop_controller: StopController | None = None,
        minimum_channel_count: int = 2,
    ) -> None:
        self.harness = harness
        self.registry = registry
        self.judge = judge
        self.evolver = evolver
        self.stop_controller = stop_controller or StopController()
        self.minimum_channel_count = minimum_channel_count

    async def run(
        self,
        intent: ParsedSearchIntent,
        state: SearchState,
        context: ExecutorContext,
    ) -> SearchLoopResult:
        current_state = state.model_copy(
            update={
                "budget_state": context.budget_state,
                "candidate_pool": tuple(
                    candidate.id for candidate in context.candidates
                ),
            },
            deep=True,
        )
        initial_judgement = await self.judge.judge(
            intent,
            context.candidates,
        )
        current_state = self.judge.apply_to_state(
            current_state,
            initial_judgement,
        )
        current_context = context
        rounds: list[SearchLoopRound] = []
        zero_gain_rounds = 0
        stop_reason = StopReason.MAX_ROUNDS
        max_rounds = context.budget_state.max_rounds

        for round_number in range(1, max_rounds + 1):
            proposal = self.evolver.propose(
                intent,
                current_state,
                current_context.candidates,
            )
            preview = self.harness.plan(current_state, proposal.actions)
            legal_actions = bool(preview.selected_actions)
            provider_or_agent_failed = self._last_action_failed(current_state)
            eligibility = self.stop_controller.evaluate(
                current_state,
                has_joint_match=bool(current_state.related_pool),
                uncovered_required_criterion_ids=(
                    self._uncovered_required(intent, current_state)
                ),
                minimum_channel_quota_met=(
                    self._channel_count(current_state)
                    >= self.minimum_channel_count
                ),
                consecutive_zero_gain_rounds=zero_gain_rounds,
                legal_actions_remaining=legal_actions,
                provider_or_agent_failed=provider_or_agent_failed,
            )
            current_state = current_state.model_copy(
                update={"stop_eligibility": eligibility},
                deep=True,
            )
            plan = self.harness.plan(current_state, proposal.actions)
            if plan.stop_accepted:
                stop_reason = (
                    eligibility.protection_reason or StopReason.COMPLETE
                )
                break
            if not plan.selected_actions:
                stop_reason = (
                    StopReason.ALL_PROVIDERS_FAILED
                    if provider_or_agent_failed
                    else StopReason.NO_SUPPLEMENTAL_QUERIES
                )
                break

            round_scores: list[float] = []
            action_ids: list[str] = []
            for action in plan.selected_actions:
                before_state = current_state
                before_candidates = current_context.candidates
                execution = await self.harness.execute_plan(
                    current_state,
                    current_context,
                    HarnessPlan(
                        selected_actions=(action,),
                        policy_decisions=plan.policy_decisions,
                    ),
                    self.registry,
                    advance_round=False,
                )
                current_state = execution.state
                current_context = execution.context
                judgement = await self.judge.judge(
                    intent,
                    current_context.candidates,
                )
                current_state = self.judge.apply_to_state(
                    current_state,
                    judgement,
                )
                current_state = current_state.model_copy(
                    update={
                        "candidate_pool": tuple(
                            candidate.id
                            for candidate in current_context.candidates
                        )
                    },
                    deep=True,
                )
                current_state = self._record_runtime_gain(
                    current_state,
                    before_state,
                    before_candidates,
                    current_context.candidates,
                )
                action_ids.append(action.action_id)
                round_scores.append(
                    GainScheduler.observed_score(
                        current_state.action_outcomes[-1]
                    )
                )
            current_state, current_context = self.harness.advance_round(
                current_state,
                current_context,
            )
            round_score = sum(round_scores)
            zero_gain_rounds = (
                zero_gain_rounds + 1 if round_score <= 0 else 0
            )
            rounds.append(
                SearchLoopRound(
                    round_number=round_number,
                    action_ids=tuple(action_ids),
                    runtime_gain_score=round_score,
                    related_count=len(current_state.related_pool),
                    review_count=len(current_state.review_pool),
                    rejected_count=len(current_state.rejected_pool),
                )
            )
        else:
            budget = current_state.budget_state
            if budget is not None and budget.exhausted:
                eligibility = self.stop_controller.evaluate(
                    current_state,
                    has_joint_match=bool(current_state.related_pool),
                    uncovered_required_criterion_ids=(
                        self._uncovered_required(intent, current_state)
                    ),
                    minimum_channel_quota_met=True,
                    consecutive_zero_gain_rounds=zero_gain_rounds,
                    legal_actions_remaining=False,
                )
                current_state = current_state.model_copy(
                    update={"stop_eligibility": eligibility},
                    deep=True,
                )
                stop_reason = eligibility.protection_reason or StopReason.MAX_ROUNDS

        return SearchLoopResult(
            state=current_state,
            context=current_context,
            rounds=tuple(rounds),
            stop_reason=stop_reason,
        )

    @staticmethod
    def _record_runtime_gain(
        state: SearchState,
        before: SearchState,
        before_candidates,
        after_candidates,
    ) -> SearchState:
        outcome = state.action_outcomes[-1]
        old_gain = outcome.observed_gain
        before_coverage = {
            criterion_id
            for criterion_id, covered in before.coverage_matrix.items()
            if bool(covered)
        }
        after_coverage = {
            criterion_id
            for criterion_id, covered in state.coverage_matrix.items()
            if bool(covered)
        }
        before_sources = {
            candidate.id: {item.provider for item in candidate.provenance}
            for candidate in before_candidates
        }
        confirmations = sum(
            len({item.provider for item in candidate.provenance}) >= 2
            and len({item.provider for item in candidate.provenance})
            > len(before_sources.get(candidate.id, set()))
            for candidate in after_candidates
        )
        gain = RuntimeProxyGain(
            new_judge_supported_joint_matches=len(
                set(state.related_pool) - set(before.related_pool)
            ),
            new_required_criterion_support=len(
                after_coverage - before_coverage
            ),
            cross_source_confirmations=confirmations,
            restored_review_candidates=len(
                set(state.related_pool).intersection(before.review_pool)
            ),
            duplicate_count=max(
                0,
                outcome.retrieved_count - outcome.new_unique_count,
            ),
            failed_calls=old_gain.failed_calls,
            token_cost=outcome.token_usage,
            api_cost=old_gain.api_cost,
            latency_cost_ms=old_gain.latency_cost_ms,
        )
        updated = outcome.model_copy(
            update={
                "new_joint_matches": (
                    gain.new_judge_supported_joint_matches
                ),
                "criterion_coverage_delta": {
                    criterion_id: 1
                    for criterion_id in after_coverage - before_coverage
                },
                "pool_delta": {
                    PoolType.RELATED: (
                        gain.new_judge_supported_joint_matches
                    )
                },
                "observed_gain": gain,
            },
            deep=True,
        )
        return state.model_copy(
            update={
                "action_outcomes": (
                    *state.action_outcomes[:-1],
                    updated,
                )
            },
            deep=True,
        )

    @staticmethod
    def _uncovered_required(
        intent: ParsedSearchIntent,
        state: SearchState,
    ) -> tuple[str, ...]:
        return tuple(
            criterion.criterion_id
            for criterion in intent.verification_criteria
            if criterion.required
            and not bool(
                state.coverage_matrix.get(criterion.criterion_id, False)
            )
        )

    @staticmethod
    def _channel_count(state: SearchState) -> int:
        return len(
            {
                action.channel or source
                for action in state.action_history
                for source in (action.source_names or ("",))
            }
        )

    @staticmethod
    def _last_action_failed(state: SearchState) -> bool:
        if not state.action_outcomes:
            return False
        return state.action_outcomes[-1].execution_status in {
            ProviderCallStatus.FAILED,
            ProviderCallStatus.TIMEOUT,
        }
