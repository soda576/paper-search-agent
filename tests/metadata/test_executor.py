import pytest

from paper_search.metadata.executor import MetadataExecutor
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ExecutorContext,
    ProviderCallStatus,
)
from tests.literature.test_candidate_pool import paper
from tests.ranking.test_pre_ranker import candidate, intent_for

pytestmark = pytest.mark.asyncio


class FixedHydrator:
    name = "fixture"

    async def hydrate(self, item, *, ledger):
        await ledger.reserve()
        return [
            paper(
                provider="openalex",
                provider_work_id="hydrated",
                doi=item.doi,
                title=item.title,
            )
        ]


async def test_metadata_executor_hydrates_without_replacing_identity() -> None:
    incomplete = candidate(abstract=None, venue=None)
    action = ActionSpec(
        action_id="hydrate-1",
        proposed_by=AgentRole.EVIDENCE_JUDGE,
        action_type=ActionType.HYDRATE_METADATA,
        candidate_ids=(incomplete.id,),
    )

    result = await MetadataExecutor(FixedHydrator()).execute(
        action,
        ExecutorContext(
            intent=intent_for("graph attention"),
            candidates=(incomplete,),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.execution_status is ProviderCallStatus.COMPLETED
    assert result.outcome.observed_gain.api_cost == 1
    assert result.candidates[0].id == incomplete.id
    assert result.candidates[0].abstract == "Evidence"


async def test_metadata_executor_marks_missing_hydrator_for_retry() -> None:
    incomplete = candidate(abstract=None)
    action = ActionSpec(
        action_id="hydrate-1",
        proposed_by=AgentRole.EVIDENCE_JUDGE,
        action_type=ActionType.HYDRATE_METADATA,
        candidate_ids=(incomplete.id,),
    )

    result = await MetadataExecutor().execute(
        action,
        ExecutorContext(
            intent=intent_for("graph attention"),
            candidates=(incomplete,),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.execution_status is ProviderCallStatus.FAILED
    assert result.outcome.retry_state == "hydrate_required"
