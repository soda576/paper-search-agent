import argparse
import asyncio
import hashlib
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench import (
    DatasetAdapterResult,
    DatasetValidationIssue,
    load_astabench_paper_finder,
)
from paper_search.evaluation.adapters.pasa import load_pasa_auto_scholar_query_dev
from paper_search.evaluation.astabench_solver import (
    SemanticScholarCorpusIdResolver,
)
from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkSplit,
    EvaluationRole,
)
from paper_search.evaluation.comparison_runner import (
    ComparisonStage,
    LiveComparisonBackend,
    StageReport,
    evaluate_stage,
)
from paper_search.evaluation.pasa_scorer import SCORER_VERSION
from paper_search.literature.snapshots import CandidatePoolSnapshotStore


def _validate_experiment_agents(
    stage: ComparisonStage | None,
    service: object,
) -> None:
    if stage is ComparisonStage.E1 and service.planner.augmenter is None:
        raise ValueError(
            "E1 requires a configured Query Router; set PAPER_SEARCH_KEY_FILE "
            "or SELECTOR_BASE_URL, SELECTOR_API_KEY, and a supervisor model"
        )
    if (
        stage is ComparisonStage.E2
        and service.controller.query_evolver is None
    ):
        raise ValueError(
            "E2 requires a configured Query Evolver; set PAPER_SEARCH_KEY_FILE "
            "or SELECTOR_BASE_URL, SELECTOR_API_KEY, and a crawler model"
        )
    if stage is ComparisonStage.E4 and service.model_selector is None:
        raise ValueError(
            "E4 requires a configured Evidence Judge; set "
            "PAPER_SEARCH_KEY_FILE or SELECTOR_BASE_URL, SELECTOR_API_KEY, "
            "and a selector model"
        )


class ExternalValidationReport(BaseModel):
    dataset_id: str
    upstream_version: str
    upstream_split: str
    evaluation_role: EvaluationRole
    scorer_version: str
    test_guided: bool
    split: BenchmarkSplit
    system_version: str
    adapted_case_count: int
    issue_count: int
    evaluated_case_count: int
    stages: tuple[StageReport, ...]


def select_deterministic_dev_subset(
    cases: Sequence[BenchmarkCase],
    *,
    size: int,
) -> tuple[BenchmarkCase, ...]:
    if not 1 <= size <= len(cases):
        raise ValueError("dev subset size must select at least one adapted case")
    return tuple(
        sorted(
            cases,
            key=lambda case: (
                hashlib.sha256(case.case_id.encode()).hexdigest(),
                case.case_id,
            ),
        )[:size]
    )


def select_deterministic_nested_dev_subset(
    cases: Sequence[BenchmarkCase],
    *,
    parent_size: int,
    size: int,
) -> tuple[BenchmarkCase, ...]:
    parent = select_deterministic_dev_subset(cases, size=parent_size)
    return select_deterministic_dev_subset(parent, size=size)


def load_external_validation_dataset(
    dataset: str,
    path: Path,
    *,
    upstream_version: str,
) -> tuple[DatasetAdapterResult, str]:
    if dataset == "astabench":
        return (
            load_astabench_paper_finder(
                path,
                upstream_split="validation",
                upstream_version=upstream_version,
            ),
            "astabench-paper-finder-validation-2025-05",
        )
    if dataset == "pasa-auto-dev":
        return (
            load_pasa_auto_scholar_query_dev(
                path,
                upstream_version=upstream_version,
            ),
            "pasa-auto-scholar-query-dev",
        )
    raise ValueError(f"unsupported external validation dataset: {dataset}")


async def evaluate_external_validation(
    cases: Sequence[BenchmarkCase],
    *,
    dataset_id: str,
    upstream_version: str,
    system_version: str,
    upstream_split: str = "validation",
    evaluation_role: EvaluationRole = EvaluationRole.DEVELOPMENT,
    scorer_version: str = SCORER_VERSION,
    issues: Sequence[DatasetValidationIssue] = (),
    include_agent_stage: bool = False,
    only_agent_stage: bool = False,
    include_rrf_stage: bool = False,
    include_semantic_reranker_stage: bool = False,
    source_snapshot_dir: Path | None = None,
    source_snapshot_mode: str = "off",
    candidate_snapshot_mode: str = "off",
    experiment_stage: ComparisonStage | None = None,
) -> ExternalValidationReport:
    if not cases:
        raise ValueError("at least one external validation case is required")
    if any(case.split is not BenchmarkSplit.EXTERNAL_VALIDATION for case in cases):
        raise ValueError("external validation runner rejects test and development splits")
    stages = (
        [experiment_stage]
        if experiment_stage is not None
        else
        [ComparisonStage.B5_AGENT]
        if only_agent_stage
        else [ComparisonStage.B2, ComparisonStage.B3]
    )
    if not only_agent_stage and include_rrf_stage:
        stages.insert(1, ComparisonStage.B2_RRF)
    if not only_agent_stage and include_semantic_reranker_stage:
        insertion_index = 2 if include_rrf_stage else 1
        stages.insert(insertion_index, ComparisonStage.B2_SEMANTIC)
    if include_agent_stage and not only_agent_stage:
        stages.append(ComparisonStage.B5_AGENT)
    with tempfile.TemporaryDirectory(prefix="paper-search-external-validation-") as data_dir:
        settings = Settings.for_runtime(
            data_dir=Path(data_dir),
            source_snapshot_dir=source_snapshot_dir,
            source_snapshot_mode=source_snapshot_mode,
            source_snapshot_retry_failures=source_snapshot_mode == "record",
        )
        service = build_default_service(settings)
        _validate_experiment_agents(experiment_stage, service)
        backend = LiveComparisonBackend(
            service,
            corpus_id_resolver=(
                None
                if dataset_id == "pasa-auto-scholar-query-dev"
                else SemanticScholarCorpusIdResolver(settings)
            ),
            strict_agent_execution=True,
            candidate_snapshot_store=(
                CandidatePoolSnapshotStore(source_snapshot_dir)
                if source_snapshot_dir is not None
                else None
            ),
            candidate_snapshot_mode=candidate_snapshot_mode,
        )
        stage_reports = [
            await evaluate_stage(cases, backend, stage)
            for stage in stages
        ]
    return ExternalValidationReport(
        dataset_id=dataset_id,
        upstream_version=upstream_version,
        upstream_split=upstream_split,
        evaluation_role=evaluation_role,
        scorer_version=scorer_version,
        test_guided=False,
        split=BenchmarkSplit.EXTERNAL_VALIDATION,
        system_version=system_version,
        adapted_case_count=len(cases),
        issue_count=len(issues),
        evaluated_case_count=len(cases),
        stages=tuple(stage_reports),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run an external validation dataset without opening test splits"
    )
    parser.add_argument(
        "--dataset",
        choices=("astabench", "pasa-auto-dev"),
        default="astabench",
    )
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream-version", required=True)
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dev-subset-size", type=int)
    parser.add_argument(
        "--experiment-stage",
        choices=(
            ComparisonStage.E0.value,
            ComparisonStage.E1.value,
            ComparisonStage.E1_CITATION.value,
            ComparisonStage.E2.value,
            ComparisonStage.E3.value,
            ComparisonStage.E4.value,
        ),
        type=ComparisonStage,
    )
    parser.add_argument("--include-agent-stage", action="store_true")
    parser.add_argument("--only-agent-stage", action="store_true")
    parser.add_argument("--include-rrf-stage", action="store_true")
    parser.add_argument(
        "--include-semantic-reranker-stage",
        action="store_true",
    )
    snapshot_group = parser.add_mutually_exclusive_group()
    snapshot_group.add_argument("--record-source-snapshots", action="store_true")
    snapshot_group.add_argument("--replay-source-snapshots", action="store_true")
    parser.add_argument("--resume-candidate-snapshots", action="store_true")
    parser.add_argument("--source-snapshot-dir", type=Path)
    parser.add_argument("--live", action="store_true")
    arguments = parser.parse_args(argv)
    snapshot_enabled = (
        arguments.record_source_snapshots
        or arguments.replay_source_snapshots
    )
    if snapshot_enabled != (arguments.source_snapshot_dir is not None):
        parser.error(
            "--source-snapshot-dir must be provided together with a snapshot mode"
        )
    if not arguments.live and not arguments.replay_source_snapshots:
        parser.error("external validation requires explicit --live")
    source_snapshot_mode = (
        "record"
        if arguments.record_source_snapshots
        else "replay"
        if arguments.replay_source_snapshots
        else "off"
    )
    candidate_snapshot_mode = (
        "resume" if arguments.resume_candidate_snapshots else source_snapshot_mode
    )

    adapted, dataset_id = load_external_validation_dataset(
        arguments.dataset,
        arguments.cases,
        upstream_version=arguments.upstream_version,
    )
    cases = list(adapted.cases)
    upstream_split = "dev" if arguments.dataset == "pasa-auto-dev" else "validation"
    if arguments.dev_subset_size is not None:
        if arguments.dataset != "pasa-auto-dev":
            parser.error("--dev-subset-size is only valid for pasa-auto-dev")
        cases = list(
            select_deterministic_dev_subset(
                cases,
                size=arguments.dev_subset_size,
            )
        )
    if arguments.limit is not None:
        if not 1 <= arguments.limit <= len(cases):
            parser.error("--limit must select at least one adapted case")
        cases = cases[: arguments.limit]
    report = asyncio.run(
        evaluate_external_validation(
            cases,
            dataset_id=dataset_id,
            upstream_version=arguments.upstream_version,
            system_version=arguments.system_version,
            upstream_split=upstream_split,
            issues=adapted.issues,
            include_agent_stage=arguments.include_agent_stage,
            only_agent_stage=arguments.only_agent_stage,
            include_rrf_stage=arguments.include_rrf_stage,
            include_semantic_reranker_stage=(
                arguments.include_semantic_reranker_stage
            ),
            source_snapshot_dir=arguments.source_snapshot_dir,
            source_snapshot_mode=source_snapshot_mode,
            candidate_snapshot_mode=candidate_snapshot_mode,
            experiment_stage=arguments.experiment_stage,
        )
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
