from collections.abc import Sequence
from typing import Protocol

from paper_search.literature.candidate_pool import CandidatePool
from paper_search.literature.sources import LiteratureSourceError, SourcePaper
from paper_search.models import PaperCandidate
from paper_search.orchestration.budget import (
    ApiCallLedger,
    BudgetExhausted,
)
from paper_search.orchestration.models import (
    ActionOutcome,
    ActionSpec,
    ActionType,
    ExecutorContext,
    ExecutorResult,
    ProviderCallStatus,
    RuntimeProxyGain,
)


class MetadataHydrator(Protocol):
    name: str

    async def hydrate(
        self,
        candidate: PaperCandidate,
        *,
        ledger: ApiCallLedger,
    ) -> Sequence[SourcePaper]: ...


class MetadataExecutor:
    def __init__(self, hydrator: MetadataHydrator | None = None) -> None:
        self.hydrator = hydrator

    async def execute(
        self,
        action: ActionSpec,
        context: ExecutorContext,
    ) -> ExecutorResult:
        if action.action_type is not ActionType.HYDRATE_METADATA:
            raise ValueError("metadata executor requires HYDRATE_METADATA")
        by_id = {candidate.id: candidate for candidate in context.candidates}
        requested = [
            by_id[candidate_id]
            for candidate_id in action.candidate_ids
            if candidate_id in by_id
        ]
        if self.hydrator is None or not requested:
            reason = (
                "METADATA_HYDRATOR_UNAVAILABLE"
                if self.hydrator is None
                else "METADATA_CANDIDATE_NOT_FOUND"
            )
            return ExecutorResult(
                candidates=context.candidates,
                outcome=ActionOutcome(
                    action_id=action.action_id,
                    execution_status=ProviderCallStatus.FAILED,
                    failures=(reason,),
                    retry_state="hydrate_required",
                ),
            )
        pool = CandidatePool(list(context.candidates))
        ledger = ApiCallLedger(
            context.budget_state.max_api_calls,
            used=context.budget_state.used_api_calls,
        )
        initial_count = len(pool.items())
        failures: list[str] = []
        for candidate in requested:
            try:
                papers = await self.hydrator.hydrate(candidate, ledger=ledger)
            except BudgetExhausted:
                failures.append(f"{candidate.id}:API_BUDGET_EXHAUSTED")
                break
            except LiteratureSourceError as error:
                failures.append(f"{candidate.id}:{error.code}")
                continue
            except (TypeError, ValueError):
                failures.append(f"{candidate.id}:METADATA_HYDRATION_FAILED")
                continue
            if not papers:
                failures.append(f"{candidate.id}:METADATA_NOT_FOUND")
            for rank, paper in enumerate(papers, start=1):
                pool.add(
                    paper,
                    query_id=f"metadata:{action.action_id}",
                    rank=rank,
                )
        api_calls = ledger.used - context.budget_state.used_api_calls
        status = (
            ProviderCallStatus.FAILED
            if len(failures) == len(requested)
            else ProviderCallStatus.COMPLETED
        )
        merged = tuple(pool.items())
        return ExecutorResult(
            candidates=merged,
            outcome=ActionOutcome(
                action_id=action.action_id,
                execution_status=status,
                new_unique_count=max(0, len(merged) - initial_count),
                observed_gain=RuntimeProxyGain(
                    failed_calls=len(failures),
                    api_cost=api_calls,
                ),
                failures=tuple(failures),
                retry_state="hydrate_required" if failures else None,
            ),
        )
