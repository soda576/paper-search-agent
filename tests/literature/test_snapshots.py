from datetime import date
from pathlib import Path

import pytest

from paper_search.literature.snapshots import (
    CandidatePoolSnapshotStore,
    SnapshottingLiteratureSource,
    SourceSnapshotStore,
)
from paper_search.literature.sources import (
    LiteratureQuery,
    LiteratureSourceError,
)
from paper_search.orchestration.budget import ApiCallLedger
from paper_search.orchestration.models import SearchExecution, StopReason
from tests.literature.test_candidate_pool import paper
from tests.orchestration.test_search_controller import intent_with_q0_and_q1


class CountingSource:
    name = "example"

    def __init__(self, *, error: LiteratureSourceError | None = None) -> None:
        self.calls = 0
        self.error = error

    async def search(self, query, *, ledger=None):
        self.calls += 1
        if ledger is not None:
            await ledger.reserve()
        if self.error is not None:
            raise self.error
        return [
            paper(
                provider=self.name,
                provider_work_id=query.query,
                doi=f"10.1000/{query.query}",
            )
        ]


@pytest.mark.asyncio
async def test_record_mode_freezes_and_replays_first_source_response(
    tmp_path: Path,
) -> None:
    source = CountingSource()
    wrapped = SnapshottingLiteratureSource(
        source,
        SourceSnapshotStore(tmp_path),
        mode="record",
    )
    query = LiteratureQuery(query="frozen-query")

    first_ledger = ApiCallLedger(4)
    first = await wrapped.search(query, ledger=first_ledger)
    second_ledger = ApiCallLedger(4)
    second = await wrapped.search(query, ledger=second_ledger)

    assert source.calls == 1
    assert first == second
    assert first_ledger.used == second_ledger.used == 1
    snapshots = list(tmp_path.glob("source-responses-v1/example/*.json"))
    assert len(snapshots) == 1
    assert '"schema_version": 1' in snapshots[0].read_text()


@pytest.mark.asyncio
async def test_replay_mode_rejects_snapshot_miss(tmp_path: Path) -> None:
    wrapped = SnapshottingLiteratureSource(
        CountingSource(),
        SourceSnapshotStore(tmp_path),
        mode="replay",
    )

    with pytest.raises(LiteratureSourceError) as raised:
        await wrapped.search(LiteratureQuery(query="missing"))

    assert raised.value.code == "SNAPSHOT_MISS"


@pytest.mark.asyncio
async def test_recorded_source_failure_is_replayed_without_live_call(
    tmp_path: Path,
) -> None:
    source = CountingSource(
        error=LiteratureSourceError("SOURCE_UNAVAILABLE", "fixture failure")
    )
    wrapped = SnapshottingLiteratureSource(
        source,
        SourceSnapshotStore(tmp_path),
        mode="record",
    )
    query = LiteratureQuery(query="failed-query")

    with pytest.raises(LiteratureSourceError):
        await wrapped.search(query, ledger=ApiCallLedger(4))
    source.error = None
    with pytest.raises(LiteratureSourceError) as replayed:
        await wrapped.search(query, ledger=ApiCallLedger(4))

    assert source.calls == 1
    assert replayed.value.code == "SOURCE_UNAVAILABLE"


@pytest.mark.asyncio
async def test_record_mode_can_retry_only_failed_source_snapshots(
    tmp_path: Path,
) -> None:
    source = CountingSource(
        error=LiteratureSourceError("SOURCE_UNAVAILABLE", "fixture failure")
    )
    wrapped = SnapshottingLiteratureSource(
        source,
        SourceSnapshotStore(tmp_path),
        mode="record",
        replay_failures=False,
    )
    query = LiteratureQuery(query="retry-failed-query")

    with pytest.raises(LiteratureSourceError):
        await wrapped.search(query, ledger=ApiCallLedger(4))
    source.error = None
    papers = await wrapped.search(query, ledger=ApiCallLedger(4))
    replayed = await wrapped.search(query, ledger=ApiCallLedger(4))

    assert source.calls == 2
    assert papers == replayed


def test_snapshot_key_includes_all_query_constraints(tmp_path: Path) -> None:
    store = SourceSnapshotStore(tmp_path)
    base = LiteratureQuery(query="same")
    constrained = LiteratureQuery(query="same", year_from=2024)

    assert store.key_for("example", base) != store.key_for(
        "example",
        constrained,
    )


def test_candidate_pool_snapshot_round_trips_execution(tmp_path: Path) -> None:
    store = CandidatePoolSnapshotStore(tmp_path)
    intent = intent_with_q0_and_q1()
    execution = SearchExecution(
        candidates=(),
        rounds=(),
        api_calls=0,
        elapsed_ms=1,
        stop_reason=StopReason.COMPLETE,
    )

    store.save(
        case_id="semantic/1",
        retrieval_mode="base",
        query=intent.original_query,
        query_date=date(2024, 10, 1),
        intent=intent,
        execution=execution,
    )
    loaded = store.load(
        "semantic/1",
        "base",
        query=intent.original_query,
        query_date=date(2024, 10, 1),
    )

    assert loaded is not None
    assert loaded.intent == intent
    assert loaded.execution == execution


def test_candidate_pool_snapshot_accepts_missing_query_date(tmp_path: Path) -> None:
    store = CandidatePoolSnapshotStore(tmp_path)
    intent = intent_with_q0_and_q1()
    execution = SearchExecution(
        candidates=(),
        rounds=(),
        api_calls=0,
        elapsed_ms=1,
        stop_reason=StopReason.COMPLETE,
    )

    store.save(
        case_id="semantic/no-date",
        retrieval_mode="base",
        query=intent.original_query,
        query_date=None,
        intent=intent,
        execution=execution,
    )

    assert store.load(
        "semantic/no-date",
        "base",
        query=intent.original_query,
        query_date=None,
    ) is not None
