from paper_search.citations.expander import CitationExpander
from paper_search.citations.models import RelationType
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ActionType,
    ExecutorContext,
    ExecutorResult,
    ProviderCallStatus,
    RuntimeProxyGain,
)


class CitationExplorerExecutor:
    def __init__(self, expander: CitationExpander) -> None:
        self.expander = expander

    async def execute(
        self,
        action: ActionSpec,
        context: ExecutorContext,
    ) -> ExecutorResult:
        if action.graph_depth != 1:
            raise ValueError("only one-hop citation expansion is enabled")
        relation_type = {
            ActionType.EXPAND_REFERENCES: RelationType.REFERENCES,
            ActionType.EXPAND_CITED_BY: RelationType.CITED_BY,
        }.get(action.action_type)
        if relation_type is None:
            raise ValueError("citation executor requires a citation action")
        by_id = {candidate.id: candidate for candidate in context.candidates}
        seeds = [
            by_id[seed_id]
            for seed_id in action.seed_paper_ids
            if seed_id in by_id
        ]
        if not seeds:
            return ExecutorResult(
                candidates=context.candidates,
                outcome=ActionOutcome(
                    action_id=action.action_id,
                    execution_status=ProviderCallStatus.FAILED,
                    failures=("CITATION_SEED_NOT_FOUND",),
                ),
            )
        ledger = ApiCallLedger(
            context.budget_state.max_api_calls,
            used=context.budget_state.used_api_calls,
        )
        expansion = await self.expander.expand(
            seeds,
            context.candidates,
            ledger=ledger,
            relation_type=relation_type,
        )
        if expansion.stats.successful_seed_count:
            status = ProviderCallStatus.COMPLETED
        elif any("API_BUDGET_EXHAUSTED" in item for item in expansion.failures):
            status = ProviderCallStatus.BUDGET_EXHAUSTED
        else:
            status = ProviderCallStatus.FAILED
        return ExecutorResult(
            candidates=expansion.candidates,
            relations=expansion.relations,
            outcome=ActionOutcome(
                action_id=action.action_id,
                execution_status=status,
                retrieved_count=expansion.stats.returned_count,
                new_unique_count=expansion.stats.added_unique_count,
                graph_delta={
                    relation_type.value.casefold(): len(expansion.relations)
                },
                observed_gain=RuntimeProxyGain(
                    failed_calls=len(expansion.failures),
                    api_cost=expansion.api_calls,
                ),
                failures=expansion.failures,
            ),
        )
