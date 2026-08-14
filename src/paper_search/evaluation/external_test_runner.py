import argparse
import asyncio
import json
import tempfile
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel

from paper_search.bootstrap import build_default_service
from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench import (
    DatasetValidationIssue,
    load_astabench_paper_finder,
)
from paper_search.evaluation.adapters.pasa import load_pasa_real_scholar_query
from paper_search.evaluation.astabench_solver import (
    SemanticScholarCorpusIdResolver,
)
from paper_search.evaluation.cases import BenchmarkCase, BenchmarkSplit
from paper_search.evaluation.comparison_runner import (
    ComparisonStage,
    LiveComparisonBackend,
    StageReport,
    evaluate_stage,
)


class ExternalTestReport(BaseModel):
    dataset_id: str
    upstream_version: str
    split: BenchmarkSplit
    system_version: str
    adapted_case_count: int
    issue_count: int
    evaluated_case_count: int
    stage: StageReport


async def evaluate_external_test(
    cases: Sequence[BenchmarkCase],
    *,
    dataset_id: str,
    upstream_version: str,
    system_version: str,
    issues: Sequence[DatasetValidationIssue] = (),
) -> ExternalTestReport:
    if not cases:
        raise ValueError("at least one external test case is required")
    if any(case.split is not BenchmarkSplit.EXTERNAL_TEST for case in cases):
        raise ValueError("external test runner accepts frozen test cases only")
    with tempfile.TemporaryDirectory(prefix="paper-search-external-test-") as data_dir:
        settings = Settings(data_dir=Path(data_dir))
        service = build_default_service(settings)
        stage = await evaluate_stage(
            cases,
            LiveComparisonBackend(
                service,
                corpus_id_resolver=(
                    SemanticScholarCorpusIdResolver(settings)
                    if dataset_id.startswith("astabench")
                    else None
                ),
            ),
            ComparisonStage.B5_AGENT,
        )
    return ExternalTestReport(
        dataset_id=dataset_id,
        upstream_version=upstream_version,
        split=BenchmarkSplit.EXTERNAL_TEST,
        system_version=system_version,
        adapted_case_count=len(cases),
        issue_count=len(issues),
        evaluated_case_count=len(cases),
        stage=stage,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run one frozen external-test evaluation with the fixed B5 Agent pipeline"
    )
    parser.add_argument("--dataset", choices=("astabench", "pasa"), required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--upstream-version", required=True)
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--confirm-frozen-test", action="store_true")
    arguments = parser.parse_args(argv)
    if not arguments.live:
        parser.error("external test evaluation requires explicit --live")
    if not arguments.confirm_frozen_test:
        parser.error("external test evaluation requires explicit --confirm-frozen-test")

    if arguments.dataset == "astabench":
        adapted = load_astabench_paper_finder(
            arguments.cases,
            upstream_split="test",
            upstream_version=arguments.upstream_version,
        )
        dataset_id = "astabench-paper-finder-test-2025-05"
    else:
        adapted = load_pasa_real_scholar_query(
            arguments.cases,
            upstream_version=arguments.upstream_version,
        )
        dataset_id = "pasa-real-scholar-query-test"

    report = asyncio.run(
        evaluate_external_test(
            adapted.cases,
            dataset_id=dataset_id,
            upstream_version=arguments.upstream_version,
            system_version=arguments.system_version,
            issues=adapted.issues,
        )
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
