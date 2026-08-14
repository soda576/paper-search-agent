from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ExecutorContext,
    ExecutorResult,
    ProviderCallOutcome,
    ProviderCallStatus,
    RuntimeProxyGain,
)
from paper_search.orchestration.search_controller import SearchController


class HybridRetrieverExecutor:
    def __init__(self, controller: SearchController) -> None:
        self.controller = controller

    async def execute(
        self,
        action: ActionSpec,
        context: ExecutorContext,
    ) -> ExecutorResult:
        round_, merged, api_calls = (
            await self.controller.execute_retrieval_action(
                action,
                context.intent,
                context.candidates,
                context.budget_state,
            )
        )
        calls = tuple(
            ProviderCallOutcome.from_provider_call(call) for call in round_.calls
        )
        statuses = {call.status for call in calls}
        if ProviderCallStatus.COMPLETED in statuses:
            status = ProviderCallStatus.COMPLETED
        elif ProviderCallStatus.TIMEOUT in statuses:
            status = ProviderCallStatus.TIMEOUT
        elif ProviderCallStatus.BUDGET_EXHAUSTED in statuses:
            status = ProviderCallStatus.BUDGET_EXHAUSTED
        else:
            status = ProviderCallStatus.FAILED
        failures = tuple(
            call.error_code for call in calls if call.error_code is not None
        )
        outcome = ActionOutcome(
            action_id=action.action_id,
            execution_status=status,
            provider_calls=calls,
            retrieved_count=sum(call.candidate_count for call in calls),
            new_unique_count=sum(call.new_unique_count for call in calls),
            observed_gain=RuntimeProxyGain(
                failed_calls=sum(
                    call.status
                    in {
                        ProviderCallStatus.FAILED,
                        ProviderCallStatus.TIMEOUT,
                    }
                    for call in calls
                ),
                api_cost=api_calls,
                latency_cost_ms=sum(call.elapsed_ms for call in calls),
            ),
            elapsed_ms=max((call.elapsed_ms for call in calls), default=0),
            failures=failures,
        )
        return ExecutorResult(candidates=merged, outcome=outcome)
