from pathlib import Path

import pytest

from paper_search.literature.executor import HybridRetrieverExecutor
from paper_search.literature.snapshots import (
    SnapshottingLiteratureSource,
    SourceSnapshotStore,
)
from paper_search.orchestration.models import (
    ActionSpec,
    ActionType,
    AgentRole,
    BudgetState,
    ExecutorContext,
    ProviderCallStatus,
)
from tests.orchestration.test_search_controller import (
    FailingSource,
    RecordingSource,
    controller,
    intent_with_q0_and_q1,
)

pytestmark = pytest.mark.asyncio


def retrieval_action(*sources: str) -> ActionSpec:
    return ActionSpec(
        action_id="retrieve-1",
        proposed_by=AgentRole.QUERY_EVOLVER,
        action_type=ActionType.SEARCH_TOPIC,
        target_criterion_ids=("c0",),
        query_text="multimodal depression",
        source_names=sources,
    )


async def test_hybrid_executor_consumes_action_and_preserves_provider_calls() -> None:
    source = RecordingSource("openalex")
    result = await HybridRetrieverExecutor(controller(source)).execute(
        retrieval_action("openalex"),
        ExecutorContext(
            intent=intent_with_q0_and_q1(),
            candidates=(),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.action_id == "retrieve-1"
    assert result.outcome.execution_status is ProviderCallStatus.COMPLETED
    assert result.outcome.provider_calls[0].provider == "openalex"
    assert result.outcome.observed_gain.api_cost == 1
    assert len(result.candidates) == 1


async def test_hybrid_executor_isolates_partial_provider_failure() -> None:
    good = RecordingSource("openalex")
    failed = FailingSource("crossref")
    result = await HybridRetrieverExecutor(controller(good, failed)).execute(
        retrieval_action("openalex", "crossref"),
        ExecutorContext(
            intent=intent_with_q0_and_q1(),
            candidates=(),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.execution_status is ProviderCallStatus.COMPLETED
    assert result.outcome.failures == ("SOURCE_UNAVAILABLE",)
    assert result.outcome.observed_gain.api_cost == 2
    assert len(result.candidates) == 1


async def test_snapshot_miss_is_failure_without_api_cost(
    tmp_path: Path,
) -> None:
    source = SnapshottingLiteratureSource(
        RecordingSource("openalex"),
        SourceSnapshotStore(tmp_path),
        mode="replay",
    )
    result = await HybridRetrieverExecutor(controller(source)).execute(
        retrieval_action("openalex"),
        ExecutorContext(
            intent=intent_with_q0_and_q1(),
            candidates=(),
            budget_state=BudgetState(
                max_api_calls=3,
                max_rounds=2,
                max_elapsed_ms=15_000,
            ),
        ),
    )

    assert result.outcome.execution_status is ProviderCallStatus.FAILED
    assert result.outcome.failures == ("SNAPSHOT_MISS",)
    assert result.outcome.observed_gain.api_cost == 0
    assert result.candidates == ()
