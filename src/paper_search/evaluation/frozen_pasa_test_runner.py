"""Zero-call-testable runner for the frozen P23 PaSa competition path."""

import argparse
import asyncio
import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.evaluation.adapters.pasa import (
    load_pasa_auto_scholar_query_test,
    load_pasa_real_scholar_query,
)
from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkSplit,
    EvaluationRole,
)
from paper_search.evaluation.frozen_test_manifest import (
    FROZEN_STRATEGY,
    FrozenDatasetIdentity,
    FrozenPasaTestManifest,
    identity_fingerprint,
    manifest_sha256,
    validate_freeze_manifest,
    validate_git_identity,
)
from paper_search.evaluation.frozen_test_state import (
    TRANSIENT_FAILURE_CODES,
    FrozenTestCaseRecord,
    FrozenTestLedger,
    FrozenTestOutputLock,
    atomic_write_json,
    record_sha256,
)
from paper_search.evaluation.pasa_scorer import score_pasa_titles
from paper_search.models import CreateSearch, SearchRead, SearchStatus

INFRASTRUCTURE_FAILURE_CODES = frozenset(
    {
        *TRANSIENT_FAILURE_CODES,
        "ALL_SOURCES_FAILED",
        "SEARCH_RESULTS_UNAVAILABLE",
        "SEARCH_FAILED",
        "PROVIDER_UNAVAILABLE",
    }
)


class FrozenMetricSummary(BaseModel):
    precision: float
    recall: float
    f1: float
    true_positives: int = Field(ge=0)
    predicted_count: int = Field(ge=0)
    relevant_count: int = Field(ge=0)
    mean_per_case_f1: float = 0.0


class FrozenPasaTestReport(BaseModel):
    schema_version: str = "pasa-frozen-test-report-v1"
    dataset_id: str
    upstream_version: str
    evaluation_role: EvaluationRole
    test_guided: Literal[False] = False
    additional_items_scored: Literal[False] = False
    attempted_case_count: int = Field(ge=0)
    quality_eligible_count: int = Field(ge=0)
    infrastructure_failure_count: int = Field(ge=0)
    non_infrastructure_failure_count: int = Field(ge=0)
    expected_case_count: int = Field(ge=0)
    report_status: Literal["complete", "incomplete"]
    official_score_available: bool
    macro: FrozenMetricSummary
    micro: FrozenMetricSummary
    average_formal_output_count: float = Field(ge=0)
    provider_attempts: int = Field(ge=0)
    provider_http_attempts: int = Field(ge=0)
    api_calls: int = Field(ge=0)
    flash_attempts: int = Field(ge=0)
    query_augmenter_attempts: int = Field(ge=0)
    evolver_attempts: int = Field(ge=0)
    ranker_attempts: int = Field(ge=0)
    model_tokens: int = Field(ge=0)
    query_augmenter_tokens: int = Field(ge=0)
    evolver_tokens: int = Field(ge=0)
    ranker_tokens: int = Field(ge=0)
    unknown_usage_attempts: int = Field(ge=0)
    p50_ms: int | None = Field(default=None, ge=0)
    p95_ms: int | None = Field(default=None, ge=0)
    cache_reuse_count: int = Field(ge=0)
    system_sha256: str
    config_sha256: str
    data_sha256: str
    scorer_sha256: str
    runtime_fingerprint: str
    raw_recall: float | None = None
    crawler_recall: float | None = None
    raw_r_at_20: float | None = None
    raw_r_at_50: float | None = None
    raw_r_at_100: float | None = None
    crawler_r_at_20: float | None = None
    crawler_r_at_50: float | None = None
    crawler_r_at_100: float | None = None
    raw_crawler_protocol_comparable: bool = False
    records: tuple[FrozenTestCaseRecord, ...]
    failures: tuple[FrozenTestCaseRecord, ...]


def case_fingerprint(case: BenchmarkCase, manifest: FrozenPasaTestManifest) -> str:
    dataset = _dataset_for_case(case, manifest)
    payload = {
        "case_id": case.case_id,
        "benchmark_version": case.benchmark_version,
        "query": case.query,
        "query_date": case.query_date.isoformat() if case.query_date else None,
        "system_sha": manifest.frozen_system_sha,
        "runtime_identity": identity_fingerprint(manifest.runtime),
        "data_sha": dataset.sha256 or _sha256_text(dataset.dataset_id),
    }
    return _sha256_json(payload)


async def run_frozen_case(
    case: BenchmarkCase,
    service: Any,
    identity: FrozenPasaTestManifest,
) -> FrozenTestCaseRecord:
    _validate_static_manifest(identity)
    fingerprint = case_fingerprint(case, identity)
    started_at = _now()
    command = CreateSearch(
        query=case.query,
        top_k=20,
        published_before=(
            case.query_date - timedelta(days=7)
            if case.query_date is not None
            else None
        ),
        reference_date=case.query_date,
        competition_mode=True,
    )
    hashes = _record_hashes(case, identity)
    try:
        search = await service.search(command)
        if search.status is SearchStatus.FAILED:
            return _failure_record(
                fingerprint,
                case,
                identity,
                started_at,
                _search_failure_code(search),
                hashes=hashes,
                search=search,
            )
        results = service.results(search.id)
        if results is None:
            return _failure_record(
                fingerprint,
                case,
                identity,
                started_at,
                "SEARCH_RESULTS_UNAVAILABLE",
                hashes=hashes,
            )
        formal_titles = tuple(item.title for item in results.items)
        formal_ids = tuple(str(item.id) for item in results.items)
        additional_titles = tuple(item.title for item in results.additional_items)
        additional_ids = tuple(str(item.id) for item in results.additional_items)
        score = score_pasa_titles(
            predicted_titles=formal_titles,
            relevant_titles=[paper.title for paper in case.relevant_papers if paper.title],
        )
        trace = search.execution_trace or {}
        raw_titles = tuple(
            title for title in trace.get("candidate_pool_titles", formal_titles)
            if isinstance(title, str)
        )
        crawler_titles = tuple(
            title for title in trace.get("crawler_candidate_titles", raw_titles)
            if isinstance(title, str)
        )
        relevant_titles = [paper.title for paper in case.relevant_papers if paper.title]
        raw_metrics = score_pasa_titles(
            predicted_titles=raw_titles,
            relevant_titles=relevant_titles,
        ).metrics
        crawler_metrics = score_pasa_titles(
            predicted_titles=crawler_titles,
            relevant_titles=relevant_titles,
        ).metrics
        raw_at = {
            limit: score_pasa_titles(
                predicted_titles=raw_titles[:limit],
                relevant_titles=relevant_titles,
            ).metrics.recall
            for limit in (20, 50, 100)
        }
        crawler_at = {
            limit: score_pasa_titles(
                predicted_titles=crawler_titles[:limit],
                relevant_titles=relevant_titles,
            ).metrics.recall
            for limit in (20, 50, 100)
        }
        metrics = search.metrics
        return FrozenTestCaseRecord(
            fingerprint=fingerprint,
            case_id=case.case_id,
            status="completed",
            quality_eligible=True,
            infrastructure_failure=False,
            failure_semantics=("none",),
            formal_candidate_ids=formal_ids,
            formal_titles=formal_titles,
            additional_candidate_ids=additional_ids,
            additional_titles=additional_titles,
            metrics=score.metrics,
            raw_recall=raw_metrics.recall,
            crawler_recall=crawler_metrics.recall,
            raw_r_at_20=raw_at[20],
            raw_r_at_50=raw_at[50],
            raw_r_at_100=raw_at[100],
            crawler_r_at_20=crawler_at[20],
            crawler_r_at_50=crawler_at[50],
            crawler_r_at_100=crawler_at[100],
            provider_summary=search.provider_summary,
            provider_attempts=_provider_attempts(search),
            provider_http_attempts=_provider_attempts(search),
            api_calls=metrics.api_calls if metrics else 0,
            flash_attempts=_flash_attempts(search),
            query_augmenter_attempts=_query_augmenter_attempts(search),
            evolver_attempts=_evolver_attempts(search),
            ranker_attempts=_ranker_attempts(search),
            model_tokens=metrics.model_tokens if metrics else 0,
            query_augmenter_tokens=_query_augmenter_tokens(search),
            evolver_tokens=_evolver_tokens(search),
            ranker_tokens=_ranker_tokens(search),
            unknown_usage=_unknown_usage(search),
            total_elapsed_ms=metrics.total_elapsed_ms if metrics else 0,
            latency_ms=metrics.total_elapsed_ms if metrics else 0,
            cache_reused=False,
            **hashes,
            started_at=started_at,
            completed_at=_now(),
            response_sha256=_sha256_json(
                {"formal_ids": formal_ids, "additional_ids": additional_ids}
            ),
        )
    except Exception as error:
        return _failure_record(
            fingerprint,
            case,
            identity,
            started_at,
            _failure_code(error),
            hashes=hashes,
        )


async def run_frozen_dataset(
    cases: Sequence[BenchmarkCase],
    service: Any,
    manifest: FrozenPasaTestManifest,
    state_dir: Path,
    recover_interrupted: bool = False,
) -> tuple[FrozenTestCaseRecord, ...]:
    _validate_static_manifest(manifest)
    if any(case.split is not BenchmarkSplit.EXTERNAL_TEST for case in cases):
        raise ValueError("frozen PaSa runner accepts external test cases only")
    state_dir.mkdir(parents=True, exist_ok=True)
    with FrozenTestOutputLock(state_dir / ".run.lock"):
        ledger = FrozenTestLedger(state_dir / "attempts.jsonl")
        record_dir = state_dir / "records"
        records: list[FrozenTestCaseRecord] = []
        cases_tuple = tuple(cases)
        expected_count = _expected_case_count(cases_tuple, manifest)
        for chunk_index, offset in enumerate(range(0, len(cases_tuple), 25)):
            chunk_records: list[FrozenTestCaseRecord] = []
            for case in cases_tuple[offset : offset + 25]:
                fingerprint = case_fingerprint(case, manifest)
                record_path = record_dir / f"{fingerprint}.json"
                existing = _load_record(record_path)
                latest = _latest_event(ledger.events(), fingerprint)
                if (
                    existing is not None
                    and existing.fingerprint == fingerprint
                    and latest
                    and latest.get("status") == "completed"
                ):
                    chunk_records.append(existing.model_copy(update={"cache_reused": True}))
                    continue
                retry_allowed = bool(
                    latest
                    and latest.get("status") == "failed"
                    and str(latest.get("failure_code")) in TRANSIENT_FAILURE_CODES
                )
                attempt = ledger.claim(
                    fingerprint=fingerprint,
                    case_id=case.case_id,
                    recover_interrupted=recover_interrupted,
                    allow_transient_retry=retry_allowed,
                    stage=f"pasa-frozen-test:chunk-{chunk_index}",
                )
                record = (await run_frozen_case(case, service, manifest)).model_copy(
                    update={"attempt_number": attempt}
                )
                atomic_write_json(record_dir / f"{fingerprint}.attempt-{attempt}.json", record)
                ledger.finalize(
                    fingerprint=fingerprint,
                    attempt_number=attempt,
                    status=record.status,
                    case_id=case.case_id,
                    failure_code=record.failure_code,
                    total_tokens=record.model_tokens,
                    usage_known=not record.unknown_usage,
                    elapsed_ms=record.total_elapsed_ms,
                    response_sha256=record.response_sha256,
                    canonical_record_sha256=record_sha256(record),
                    retryable=record.failure_code in TRANSIENT_FAILURE_CODES,
                )
                if record.failure_code in TRANSIENT_FAILURE_CODES and attempt == 1:
                    retry_attempt = ledger.claim(
                        fingerprint=fingerprint,
                        case_id=case.case_id,
                        allow_transient_retry=True,
                        stage=f"pasa-frozen-test:chunk-{chunk_index}",
                    )
                    record = (await run_frozen_case(case, service, manifest)).model_copy(
                        update={"attempt_number": retry_attempt}
                    )
                    atomic_write_json(record_dir / f"{fingerprint}.attempt-{retry_attempt}.json", record)
                    ledger.finalize(
                        fingerprint=fingerprint,
                        attempt_number=retry_attempt,
                        status=record.status,
                        case_id=case.case_id,
                        failure_code=record.failure_code,
                        total_tokens=record.model_tokens,
                        usage_known=not record.unknown_usage,
                        elapsed_ms=record.total_elapsed_ms,
                        response_sha256=record.response_sha256,
                        canonical_record_sha256=record_sha256(record),
                        retryable=False,
                    )
                atomic_write_json(record_path, record)
                chunk_records.append(record)
            records.extend(chunk_records)
            atomic_write_json(
                state_dir / "batches" / f"batch-{chunk_index:04d}.json",
                {
                    "batch_index": chunk_index,
                    "expected_case_count": expected_count,
                    "case_count": len(chunk_records),
                    "fingerprints": [record.fingerprint for record in chunk_records],
                    "statuses": [record.status for record in chunk_records],
                },
            )
        return tuple(records)


def aggregate_frozen_test(
    records: Sequence[FrozenTestCaseRecord],
    manifest: FrozenPasaTestManifest,
) -> FrozenPasaTestReport:
    frozen_records = tuple(records)
    eligible = tuple(
        record
        for record in frozen_records
        if record.quality_eligible and record.metrics is not None
    )
    failures = tuple(record for record in frozen_records if record.status == "failed")
    infrastructure_failures = tuple(record for record in failures if record.infrastructure_failure)
    non_infrastructure_failures = tuple(
        record
        for record in frozen_records
        if record.status == "failed" and not record.infrastructure_failure
    )
    macro = _macro_summary(eligible)
    micro = _micro_summary(eligible)
    latencies = [record.latency_ms for record in eligible]
    dataset = _report_dataset(frozen_records, manifest)
    expected_count = dataset.expected_case_count or len(frozen_records)
    complete = (
        len(frozen_records) == expected_count
        and not failures
        and not non_infrastructure_failures
    )
    return FrozenPasaTestReport(
        dataset_id=dataset.dataset_id,
        upstream_version=dataset.upstream_version,
        evaluation_role=dataset.role,
        attempted_case_count=len(frozen_records),
        quality_eligible_count=len(eligible),
        infrastructure_failure_count=len(infrastructure_failures),
        non_infrastructure_failure_count=len(non_infrastructure_failures),
        expected_case_count=expected_count,
        report_status="complete" if complete else "incomplete",
        official_score_available=complete,
        macro=macro,
        micro=micro,
        average_formal_output_count=(
            sum(len(record.formal_candidate_ids) for record in eligible) / len(eligible)
            if eligible
            else 0.0
        ),
        provider_attempts=sum(record.provider_attempts for record in frozen_records),
        provider_http_attempts=sum(record.provider_http_attempts for record in frozen_records),
        api_calls=sum(record.api_calls for record in frozen_records),
        flash_attempts=sum(record.flash_attempts for record in frozen_records),
        query_augmenter_attempts=sum(record.query_augmenter_attempts for record in frozen_records),
        evolver_attempts=sum(record.evolver_attempts for record in frozen_records),
        ranker_attempts=sum(record.ranker_attempts for record in frozen_records),
        model_tokens=sum(record.model_tokens for record in frozen_records),
        query_augmenter_tokens=sum(record.query_augmenter_tokens for record in frozen_records),
        evolver_tokens=sum(record.evolver_tokens for record in frozen_records),
        ranker_tokens=sum(record.ranker_tokens for record in frozen_records),
        unknown_usage_attempts=sum(record.unknown_usage for record in frozen_records),
        p50_ms=_nearest_rank(latencies, 0.50),
        p95_ms=_nearest_rank(latencies, 0.95),
        cache_reuse_count=sum(record.cache_reused for record in frozen_records),
        system_sha256=_combine_hashes(record.system_sha256 for record in frozen_records),
        config_sha256=_combine_hashes(record.config_sha256 for record in frozen_records),
        data_sha256=_combine_hashes(record.data_sha256 for record in frozen_records),
        scorer_sha256=_combine_hashes(record.scorer_sha256 for record in frozen_records),
        runtime_fingerprint=identity_fingerprint(manifest.runtime),
        raw_recall=_mean_optional(record.raw_recall for record in eligible),
        crawler_recall=_mean_optional(record.crawler_recall for record in eligible),
        raw_r_at_20=_mean_optional(record.raw_r_at_20 for record in eligible),
        raw_r_at_50=_mean_optional(record.raw_r_at_50 for record in eligible),
        raw_r_at_100=_mean_optional(record.raw_r_at_100 for record in eligible),
        crawler_r_at_20=_mean_optional(record.crawler_r_at_20 for record in eligible),
        crawler_r_at_50=_mean_optional(record.crawler_r_at_50 for record in eligible),
        crawler_r_at_100=_mean_optional(record.crawler_r_at_100 for record in eligible),
        records=frozen_records,
        failures=failures,
    )


def write_frozen_report(report: FrozenPasaTestReport, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_dir / "summary.json", report)
    lines = [
        "# Frozen PaSa Test Harness Report",
        "",
        f"- dataset: `{report.dataset_id}`",
        f"- role: `{report.evaluation_role.value}`",
        f"- upstream_version: `{report.upstream_version}`",
        f"- attempted cases: {report.attempted_case_count}",
        f"- expected cases: {report.expected_case_count}",
        f"- report status: `{report.report_status}`",
        f"- official score available: `{str(report.official_score_available).lower()}`",
        f"- quality-eligible: {report.quality_eligible_count}",
        f"- infrastructure failures: {report.infrastructure_failure_count}",
        f"- non-infrastructure failures: {report.non_infrastructure_failure_count}",
        "- test_guided=false",
        "- additional_items_scored=false",
        "",
        "## Metrics",
        "",
        "| set | Precision | Recall | F1 |",
        "|---|---:|---:|---:|",
        f"| macro | {report.macro.precision:.6f} | {report.macro.recall:.6f} | {report.macro.f1:.6f} |",
        f"| micro | {report.micro.precision:.6f} | {report.micro.recall:.6f} | {report.micro.f1:.6f} |",
        "",
        "## Usage and identity",
        "",
        f"- formal output average: {report.average_formal_output_count:.3f}",
        f"- provider/API attempts: {report.provider_attempts}/{report.api_calls}",
        f"- provider HTTP attempts: {report.provider_http_attempts}",
        f"- Flash attempts: {report.flash_attempts}",
        f"- model tokens: {report.model_tokens}",
        "- stage attempts (augmenter/evolver/ranker): "
        f"{report.query_augmenter_attempts}/{report.evolver_attempts}/{report.ranker_attempts}",
        "- stage tokens (augmenter/evolver/ranker): "
        f"{report.query_augmenter_tokens}/{report.evolver_tokens}/{report.ranker_tokens}",
        f"- unknown usage attempts: {report.unknown_usage_attempts}",
        f"- latency p50/p95 (ms): {report.p50_ms}/{report.p95_ms}",
        f"- cache reuse: {report.cache_reuse_count}",
        f"- system SHA-256: `{report.system_sha256}`",
        f"- config SHA-256: `{report.config_sha256}`",
        f"- data SHA-256: `{report.data_sha256}`",
        f"- scorer SHA-256: `{report.scorer_sha256}`",
        f"- runtime fingerprint: `{report.runtime_fingerprint}`",
        f"- raw/crawler Recall: {report.raw_recall}/{report.crawler_recall}",
        f"- raw R@20/50/100: {report.raw_r_at_20}/{report.raw_r_at_50}/{report.raw_r_at_100}",
        f"- crawler R@20/50/100: {report.crawler_r_at_20}/{report.crawler_r_at_50}/{report.crawler_r_at_100}",
        "",
        "## Failure semantics",
        "",
        "Infrastructure failures are excluded from the quality denominator and retain null metrics.",
    ]
    (output_dir / "final-report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _macro_summary(records: Sequence[FrozenTestCaseRecord]) -> FrozenMetricSummary:
    metrics = [record.metrics for record in records if record.metrics is not None]
    if not metrics:
        return FrozenMetricSummary(
            precision=0.0,
            recall=0.0,
            f1=0.0,
            true_positives=0,
            predicted_count=0,
            relevant_count=0,
            mean_per_case_f1=0.0,
        )
    precision = sum(metric.precision for metric in metrics) / len(metrics)
    recall = sum(metric.recall for metric in metrics) / len(metrics)
    comparable_f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return FrozenMetricSummary(
        precision=precision,
        recall=recall,
        f1=comparable_f1,
        true_positives=sum(metric.true_positives for metric in metrics),
        predicted_count=sum(metric.predicted_count for metric in metrics),
        relevant_count=sum(metric.relevant_count for metric in metrics),
        mean_per_case_f1=sum(metric.f1 for metric in metrics) / len(metrics),
    )


def _micro_summary(records: Sequence[FrozenTestCaseRecord]) -> FrozenMetricSummary:
    metrics = [record.metrics for record in records if record.metrics is not None]
    true_positives = sum(metric.true_positives for metric in metrics)
    predicted_count = sum(metric.predicted_count for metric in metrics)
    relevant_count = sum(metric.relevant_count for metric in metrics)
    precision = true_positives / predicted_count if predicted_count else 0.0
    recall = true_positives / relevant_count if relevant_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return FrozenMetricSummary(
        precision=precision,
        recall=recall,
        f1=f1,
        true_positives=true_positives,
        predicted_count=predicted_count,
        relevant_count=relevant_count,
    )


def _report_dataset(
    records: Sequence[FrozenTestCaseRecord],
    manifest: FrozenPasaTestManifest,
) -> FrozenDatasetIdentity:
    if records and all(record.case_id.startswith("RealScholarQuery") for record in records):
        return manifest.real
    return manifest.auto


def _expected_case_count(
    cases: Sequence[BenchmarkCase],
    manifest: FrozenPasaTestManifest,
) -> int:
    dataset = _dataset_for_case(cases[0], manifest) if cases else manifest.auto
    return dataset.expected_case_count or len(cases)


def _mean_optional(values: Sequence[float | None]) -> float | None:
    materialized = [value for value in values if value is not None]
    return sum(materialized) / len(materialized) if materialized else None


def _nearest_rank(values: Sequence[int], percentile: float) -> int | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _combine_hashes(values: Sequence[str] | Any) -> str:
    unique = sorted(set(values))
    if not unique:
        return _sha256_text("none")
    if len(unique) == 1:
        return unique[0]
    return _sha256_json(unique)


def build_frozen_service(settings: Settings):
    if settings.local_corpus_path is not None:
        raise ValueError("frozen PaSa runtime forbids local_bm25 and local paper databases")
    return build_default_service(settings)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the frozen P23 PaSa test harness")
    parser.add_argument("--dataset", choices=("pasa-auto-test", "pasa-real-test"), required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--upstream-version", required=True)
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--freeze-manifest", type=Path, required=True)
    parser.add_argument("--recover-interrupted", action="store_true")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--confirm-frozen-test", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.live:
        parser.error("frozen test evaluation requires explicit --live")
    if not arguments.confirm_frozen_test:
        parser.error("frozen test evaluation requires explicit --confirm-frozen-test")

    manifest = FrozenPasaTestManifest.model_validate_json(
        arguments.freeze_manifest.read_text(encoding="utf-8")
    )
    try:
        _validate_static_manifest(manifest)
    except ValueError as error:
        parser.error(str(error))
    if arguments.system_version != manifest.frozen_system_sha:
        parser.error("system version does not match the frozen manifest")
    root = Path(__file__).resolve().parents[3]
    try:
        validate_git_identity(
            manifest,
            root=root,
            execution_git_sha=arguments.system_version,
        )
    except (subprocess.SubprocessError, ValueError) as error:
        parser.error(str(error))
    dataset = _selected_dataset(manifest, arguments.dataset)
    if not dataset.available or dataset.sha256 is None:
        parser.error(f"{arguments.dataset} is unavailable in the frozen manifest")
    expected_cases_path = (root / dataset.local_path).resolve()
    if arguments.cases.resolve() != expected_cases_path:
        parser.error("cases path does not match the frozen manifest")
    if not arguments.cases.is_file():
        parser.error(f"dataset file does not exist: {arguments.cases}")
    if arguments.upstream_version != dataset.upstream_version:
        parser.error("upstream version does not match the frozen manifest")

    settings = Settings.for_runtime(data_dir=arguments.output_dir / "service-data")
    try:
        validate_freeze_manifest(
            manifest,
            settings,
            root=root,
            dataset=dataset,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    _ensure_output_identity(arguments.output_dir, manifest, dataset=dataset)
    if arguments.dataset == "pasa-auto-test":
        adapted = load_pasa_auto_scholar_query_test(
            arguments.cases,
            upstream_version=arguments.upstream_version,
        )
    else:
        adapted = load_pasa_real_scholar_query(
            arguments.cases,
            upstream_version=arguments.upstream_version,
        )
    if adapted.issues:
        parser.error(f"dataset contains {len(adapted.issues)} invalid rows")
    expected_prefix = "AutoScholarQuery_" if arguments.dataset == "pasa-auto-test" else "RealScholarQuery_"
    if len(adapted.cases) != dataset.expected_case_count:
        parser.error(
            f"dataset case count mismatch: expected {dataset.expected_case_count}, got {len(adapted.cases)}"
        )
    case_ids = [case.case_id for case in adapted.cases]
    if len(case_ids) != len(set(case_ids)):
        parser.error("dataset qid values are not unique")
    if any(not case_id.startswith(expected_prefix) for case_id in case_ids):
        parser.error(f"dataset qid prefix must be {expected_prefix}")
    service = build_frozen_service(settings)
    records = asyncio.run(
        run_frozen_dataset(
            adapted.cases,
            service,
            manifest,
            arguments.output_dir,
            recover_interrupted=arguments.recover_interrupted,
        )
    )
    atomic_write_json(
        arguments.output_dir / "records-index.json",
        {"records": [record.model_dump(mode="json") for record in records]},
    )
    write_frozen_report(aggregate_frozen_test(records, manifest), arguments.output_dir)


def _validate_static_manifest(manifest: FrozenPasaTestManifest) -> None:
    if manifest.runtime.strategy != FROZEN_STRATEGY:
        raise ValueError(f"freeze manifest strategy must be {FROZEN_STRATEGY}")
    if not manifest.runtime.competition_mode:
        raise ValueError("freeze manifest must enable competition_mode")
    if manifest.runtime.thinking != "disabled":
        raise ValueError("freeze manifest must disable thinking")
    if manifest.test_guided:
        raise ValueError("freeze manifest must keep test_guided=false")


def _selected_dataset(
    manifest: FrozenPasaTestManifest,
    dataset_name: str,
) -> FrozenDatasetIdentity:
    return manifest.auto if dataset_name == "pasa-auto-test" else manifest.real


def _ensure_output_identity(
    output_dir: Path,
    manifest: FrozenPasaTestManifest,
    *,
    dataset: FrozenDatasetIdentity | None = None,
) -> None:
    identity_path = output_dir / "run-identity.json"
    identity = {
        "manifest_sha256": manifest_sha256(manifest),
        "system_sha": manifest.frozen_system_sha,
        "runtime_code_git_sha": manifest.runtime_code_git_sha,
        "execution_git_sha": manifest.execution_git_sha or manifest.frozen_system_sha,
        "runtime_fingerprint": identity_fingerprint(manifest.runtime),
        "dataset_id": dataset.dataset_id if dataset is not None else None,
        "data_sha256": dataset.sha256 if dataset is not None else None,
    }
    if identity_path.is_file():
        existing = json.loads(identity_path.read_text(encoding="utf-8"))
        if existing != identity:
            raise ValueError("output directory identity conflict")
        return
    atomic_write_json(identity_path, identity)


def _record_hashes(
    case: BenchmarkCase,
    manifest: FrozenPasaTestManifest,
) -> dict[str, str]:
    dataset = _dataset_for_case(case, manifest)
    return {
        "system_sha256": _sha256_text(manifest.frozen_system_sha),
        "config_sha256": identity_fingerprint(manifest.runtime),
        "data_sha256": dataset.sha256 or _sha256_text(dataset.dataset_id),
        "scorer_sha256": manifest.runtime.source_sha256["src/paper_search/evaluation/pasa_scorer.py"],
    }


def _dataset_for_case(
    case: BenchmarkCase,
    manifest: FrozenPasaTestManifest,
) -> FrozenDatasetIdentity:
    return manifest.auto if case.case_id.startswith("AutoScholarQuery") else manifest.real


def _failure_record(
    fingerprint: str,
    case: BenchmarkCase,
    manifest: FrozenPasaTestManifest,
    started_at: str,
    failure_code: str,
    *,
    hashes: dict[str, str],
    search: SearchRead | None = None,
) -> FrozenTestCaseRecord:
    metrics = search.metrics if search is not None else None
    infrastructure = failure_code in INFRASTRUCTURE_FAILURE_CODES
    return FrozenTestCaseRecord(
        fingerprint=fingerprint,
        case_id=case.case_id,
        status="failed",
        quality_eligible=False,
        infrastructure_failure=infrastructure,
        failure_code=failure_code,
        failure_semantics=(
            "infrastructure_failure_excluded_from_quality_denominator"
            if infrastructure
            else "non_infrastructure_failure_included_in_attempted_denominator",
        ),
        failure_class=(
            "transient_infrastructure"
            if failure_code in TRANSIENT_FAILURE_CODES
            else "none"
            if infrastructure
            else "non_infrastructure"
        ),
        provider_summary=search.provider_summary if search is not None else {},
        provider_attempts=_provider_attempts(search) if search is not None else 0,
        api_calls=metrics.api_calls if metrics else 0,
        flash_attempts=_flash_attempts(search) if search is not None else 0,
        model_tokens=metrics.model_tokens if metrics else 0,
        unknown_usage=_unknown_usage(search) if search is not None else False,
        total_elapsed_ms=metrics.total_elapsed_ms if metrics else 0,
        latency_ms=metrics.total_elapsed_ms if metrics else 0,
        **hashes,
        started_at=started_at,
        completed_at=_now(),
    )


def _provider_attempts(search: SearchRead) -> int:
    trace = search.execution_trace or {}
    rounds = trace.get("rounds") if isinstance(trace, dict) else None
    if isinstance(rounds, list):
        return sum(
            len(round_.get("calls", []))
            for round_ in rounds
            if isinstance(round_, dict) and isinstance(round_.get("calls", []), list)
        )
    return search.metrics.api_calls if search.metrics else 0


def _flash_attempts(search: SearchRead) -> int:
    trace = search.execution_trace or {}
    ranker = trace.get("p15r_final_ranker") if isinstance(trace, dict) else None
    return 1 if isinstance(ranker, dict) and ranker.get("model_trace") is not None else 0


def _query_augmenter_attempts(search: SearchRead) -> int:
    return 1 if search.intent is not None and search.intent.analysis_trace is not None else 0


def _query_augmenter_tokens(search: SearchRead) -> int:
    return search.intent.analysis_trace.total_tokens if search.intent and search.intent.analysis_trace else 0


def _evolver_attempts(search: SearchRead) -> int:
    traces = (search.execution_trace or {}).get("crawler_traces", [])
    return len(traces) if isinstance(traces, list) else 0


def _evolver_tokens(search: SearchRead) -> int:
    traces = (search.execution_trace or {}).get("crawler_traces", [])
    if not isinstance(traces, list):
        return 0
    return sum(int(trace.get("total_tokens", 0)) for trace in traces if isinstance(trace, dict))


def _ranker_attempts(search: SearchRead) -> int:
    return _flash_attempts(search)


def _ranker_tokens(search: SearchRead) -> int:
    ranker = (search.execution_trace or {}).get("p15r_final_ranker", {})
    model_trace = ranker.get("model_trace") if isinstance(ranker, dict) else None
    return int(model_trace.get("total_tokens", 0)) if isinstance(model_trace, dict) else 0


def _unknown_usage(search: SearchRead) -> bool:
    trace = search.execution_trace or {}
    ranker = trace.get("p15r_final_ranker") if isinstance(trace, dict) else None
    model_trace = ranker.get("model_trace") if isinstance(ranker, dict) else None
    return isinstance(model_trace, dict) and model_trace.get("usage_known") is False


def _search_failure_code(search: SearchRead) -> str:
    if search.error and isinstance(search.error.get("code"), str):
        return search.error["code"]
    return "SEARCH_FAILED"


def _failure_code(error: Exception) -> str:
    return getattr(error, "code", None) or error.__class__.__name__.upper()


def _load_record(path: Path) -> FrozenTestCaseRecord | None:
    if not path.is_file():
        return None
    return FrozenTestCaseRecord.model_validate_json(path.read_text(encoding="utf-8"))


def _latest_event(
    events: Sequence[dict[str, object]],
    fingerprint: str,
) -> dict[str, object] | None:
    latest = None
    for event in events:
        if event.get("fingerprint") == fingerprint:
            latest = event
    return latest


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


if __name__ == "__main__":
    main()
