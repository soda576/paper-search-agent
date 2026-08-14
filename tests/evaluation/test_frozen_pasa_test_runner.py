from datetime import UTC, date, datetime
from pathlib import Path
from uuid import UUID, uuid4

import pytest

from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkPaper,
    BenchmarkSplit,
    CaseLanguage,
    LabelVerifier,
)
from paper_search.evaluation.frozen_pasa_test_runner import (
    _ensure_output_identity,
    aggregate_frozen_test,
    main,
    run_frozen_case,
    run_frozen_dataset,
    write_frozen_report,
)
from paper_search.evaluation.frozen_test_manifest import FrozenPasaTestManifest
from paper_search.evaluation.frozen_test_state import FrozenTestCaseRecord
from paper_search.evaluation.metrics import RetrievalMetrics
from paper_search.models import (
    CreateSearch,
    EvidenceLevel,
    PaperCandidate,
    SearchMetrics,
    SearchMode,
    SearchRead,
    SearchResults,
    SearchStatus,
)


def _manifest() -> FrozenPasaTestManifest:
    return FrozenPasaTestManifest.model_validate_json(
        Path("evaluation/configs/pasa-p23-frozen-test-v1.json").read_text()
    )


def _case() -> BenchmarkCase:
    return BenchmarkCase(
        benchmark_version="pasa:pinned",
        case_id="AutoScholarQuery_test_7",
        split=BenchmarkSplit.EXTERNAL_TEST,
        language=CaseLanguage.EN,
        query="papers about trustworthy paper search",
        query_date=date(2024, 10, 1),
        relevant_papers=(
            BenchmarkPaper(
                paper_id="2309.04564",
                title="Gold Paper",
                source_url="https://arxiv.org/abs/2309.04564",
                verified_by=LabelVerifier.HUMAN,
            ),
        ),
    )


def _candidate(title: str) -> PaperCandidate:
    return PaperCandidate(
        id=uuid4(),
        doi=None,
        title=title,
        authors=(),
        year=2024,
        venue=None,
        abstract=None,
        source_url="https://example.com/paper",
        evidence_level=EvidenceLevel.METADATA,
    )


class FakeSearchService:
    def __init__(self, *, additional_titles: list[str] | None = None, failed: bool = False) -> None:
        self.commands: list[CreateSearch] = []
        self.additional_titles = additional_titles or []
        self.failed = failed
        self.calls = 0
        self.search_id = uuid4()

    async def search(self, command: CreateSearch) -> SearchRead:
        self.calls += 1
        self.commands.append(command)
        return SearchRead(
            id=self.search_id,
            query=command.query,
            top_k=command.top_k,
            status=SearchStatus.FAILED if self.failed else SearchStatus.COMPLETED,
            provider_summary={"fake": {"status": "completed"}},
            error={"code": "ALL_SOURCES_FAILED"} if self.failed else None,
            metrics=(
                None
                if self.failed
                else SearchMetrics(
                    mode=SearchMode.DEEP,
                    api_calls=3,
                    model_tokens=17,
                    retrieval_elapsed_ms=40,
                    total_elapsed_ms=55,
                    result_count=1,
                    source_count=1,
                    partial_failure_count=0,
                )
            ),
            created_at=datetime.now(UTC),
        )

    def results(self, search_id: UUID) -> SearchResults | None:
        if self.failed:
            return None
        formal = [_candidate("Gold Paper")]
        additional = [_candidate(title) for title in self.additional_titles]
        return SearchResults(search_id=search_id, items=formal, additional_items=additional)


@pytest.mark.asyncio
async def test_runner_uses_frozen_competition_command() -> None:
    service = FakeSearchService()

    await run_frozen_case(_case(), service, _manifest())

    command = service.commands[0]
    assert command.competition_mode is True
    assert command.top_k == 20
    assert command.published_before == date(2024, 9, 24)
    assert command.reference_date == date(2024, 10, 1)


@pytest.mark.asyncio
async def test_additional_items_never_change_formal_score() -> None:
    first = await run_frozen_case(_case(), FakeSearchService(), _manifest())
    second = await run_frozen_case(
        _case(),
        FakeSearchService(additional_titles=["Gold Paper"]),
        _manifest(),
    )

    assert first.metrics == second.metrics
    assert second.additional_titles == ("Gold Paper",)
    assert second.formal_titles == ("Gold Paper",)
    assert second.api_calls == 3
    assert second.model_tokens == 17


@pytest.mark.asyncio
async def test_all_source_failure_is_infrastructure_not_recall_zero() -> None:
    record = await run_frozen_case(_case(), FakeSearchService(failed=True), _manifest())

    assert record.quality_eligible is False
    assert record.infrastructure_failure is True
    assert record.metrics is None


@pytest.mark.asyncio
async def test_completed_case_is_reused_without_service_call(tmp_path: Path) -> None:
    service = FakeSearchService()
    manifest = _manifest()

    first = await run_frozen_dataset([_case()], service, manifest, tmp_path)
    second = await run_frozen_dataset([_case()], service, manifest, tmp_path)

    assert first[0].model_copy(update={"cache_reused": True}) == second[0]
    assert second[0].cache_reused is True
    assert service.calls == 1


@pytest.mark.asyncio
async def test_manifest_mismatch_fails_before_service_call(tmp_path: Path) -> None:
    service = FakeSearchService()
    manifest = _manifest()
    mismatched = manifest.model_copy(
        update={"runtime": manifest.runtime.model_copy(update={"competition_mode": False})}
    )

    with pytest.raises(ValueError, match="competition_mode"):
        await run_frozen_dataset([_case()], service, mismatched, tmp_path)

    assert service.calls == 0


def test_cli_requires_both_live_guards(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail_if_called(_settings: object) -> None:
        raise AssertionError("service factory must not run")

    monkeypatch.setattr(
        "paper_search.evaluation.frozen_pasa_test_runner.build_frozen_service",
        fail_if_called,
    )
    args = [
        "--dataset",
        "pasa-auto-test",
        "--cases",
        str(tmp_path / "test.jsonl"),
        "--output-dir",
        str(tmp_path / "output"),
        "--upstream-version",
        "pinned",
        "--system-version",
        "1cbe838884c7c1390c9d484818d92539aab9d6c2",
        "--freeze-manifest",
        "evaluation/configs/pasa-p23-frozen-test-v1.json",
    ]

    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main([*args, "--live"])


def test_cli_unavailable_auto_exits_before_service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fail_if_called(_settings: object) -> None:
        raise AssertionError("service factory must not run")

    monkeypatch.setattr(
        "paper_search.evaluation.frozen_pasa_test_runner.build_frozen_service",
        fail_if_called,
    )
    with pytest.raises(SystemExit):
        main(
            [
                "--dataset",
                "pasa-auto-test",
                "--cases",
                str(tmp_path / "not-read.jsonl"),
                "--output-dir",
                str(tmp_path / "output"),
                "--upstream-version",
                "232428b0c867268c3b8ded90db4d98c1b30501d6",
                "--system-version",
                "1cbe838884c7c1390c9d484818d92539aab9d6c2",
                "--freeze-manifest",
                "evaluation/configs/pasa-p23-frozen-test-v1.json",
                "--live",
                "--confirm-frozen-test",
            ]
        )


def test_output_identity_conflict_is_rejected(tmp_path: Path) -> None:
    output = tmp_path / "output"
    _ensure_output_identity(output, _manifest())
    (output / "run-identity.json").write_text("{\"different\": true}\n")

    with pytest.raises(ValueError, match="identity conflict"):
        _ensure_output_identity(output, _manifest())


def test_aggregation_separates_quality_and_infrastructure_failures(tmp_path: Path) -> None:
    hit = FrozenTestCaseRecord(
        fingerprint="hit",
        case_id="AutoScholarQuery_hit",
        status="completed",
        quality_eligible=True,
        formal_candidate_ids=("hit",),
        formal_titles=("Gold Paper",),
        metrics=RetrievalMetrics(
            precision=1.0,
            recall=1.0,
            f1=1.0,
            true_positives=1,
            predicted_count=1,
            relevant_count=1,
        ),
        provider_attempts=2,
        api_calls=2,
        flash_attempts=1,
        model_tokens=10,
        total_elapsed_ms=100,
        latency_ms=100,
    )
    miss = hit.model_copy(
        update={
            "fingerprint": "miss",
            "case_id": "AutoScholarQuery_miss",
            "formal_titles": ("Other Paper",),
            "metrics": RetrievalMetrics(
                precision=0.0,
                recall=0.0,
                f1=0.0,
                true_positives=0,
                predicted_count=1,
                relevant_count=1,
            ),
            "total_elapsed_ms": 200,
            "latency_ms": 200,
        }
    )
    failure = FrozenTestCaseRecord(
        fingerprint="failure",
        case_id="AutoScholarQuery_failure",
        status="failed",
        quality_eligible=False,
        infrastructure_failure=True,
        failure_code="ALL_SOURCES_FAILED",
    )

    report = aggregate_frozen_test((hit, miss, failure), _manifest())

    assert report.attempted_case_count == 3
    assert report.quality_eligible_count == 2
    assert report.infrastructure_failure_count == 1
    assert report.macro.recall == 0.5
    assert report.micro.recall == 0.5
    assert report.failures[0].metrics is None
    assert report.additional_items_scored is False
    assert report.average_formal_output_count == 1
    assert report.p50_ms == 100
    assert report.p95_ms == 200

    write_frozen_report(report, tmp_path)
    assert "infrastructure_failure_count" in (tmp_path / "summary.json").read_text()
    assert "additional_items_scored=false" in (tmp_path / "final-report.md").read_text()
