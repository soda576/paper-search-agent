import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench_official import (
    load_astabench_official_cases,
)
from paper_search.evaluation.fixed_ablation import (
    candidate_corpus_ids,
    load_fixed_manifest,
    percentile,
    recall_at,
    relevant_corpus_ids,
    select_fixed_cases,
)
from paper_search.literature.providers.arxiv import ArxivSource
from paper_search.literature.providers.crossref import CrossrefSource
from paper_search.literature.providers.openalex import OpenAlexSource
from paper_search.literature.providers.pubmed import PubMedSource
from paper_search.literature.providers.semantic_scholar import (
    SemanticScholarSource,
)
from paper_search.literature.snapshots import (
    CandidatePoolSnapshotStore,
    SnapshottingLiteratureSource,
    SourceSnapshotStore,
)
from paper_search.models import CreateSearch
from paper_search.orchestration.models import ProviderCallStatus, SearchBudget
from paper_search.orchestration.search_controller import SearchController
from paper_search.orchestration.source_router import SourceRouter
from paper_search.planning.planner import QueryPlanner


async def run(args: argparse.Namespace) -> dict[str, object]:
    manifest = load_fixed_manifest(args.manifest)
    adapted = load_astabench_official_cases(
        args.dataset,
        upstream_split="validation",
        upstream_version=manifest.upstream_version,
    )
    cases = select_fixed_cases(
        adapted.cases,
        manifest,
        source_path=args.dataset,
    )
    if args.limit is not None:
        cases = cases[: args.limit]
    settings = Settings(
        connect_timeout_seconds=8,
        read_timeout_seconds=15,
    )
    raw_sources = (
        CrossrefSource(settings),
        OpenAlexSource(settings),
        SemanticScholarSource(settings),
        ArxivSource(settings),
        PubMedSource(settings),
    )
    source_store = SourceSnapshotStore(args.snapshot_dir)
    sources = tuple(
        SnapshottingLiteratureSource(
            source,
            source_store,
            mode="record",
        )
        for source in raw_sources
    )
    controller = SearchController(
        {source.name: source for source in sources},
        SourceRouter(),
    )
    planner = QueryPlanner(reference_year=2026)
    candidate_store = CandidatePoolSnapshotStore(args.snapshot_dir)
    resumed_from_snapshots = any(
        (args.snapshot_dir / "candidate-pools-v1").glob("*")
    )
    results = []
    for case in cases:
        cached = candidate_store.load(
            case.query_id,
            "e0",
            query=case.query,
            query_date=case.inserted_before,
        )
        if cached is None:
            intent = await planner.plan(
                CreateSearch(
                    query=case.query,
                    published_before=case.inserted_before,
                )
            )
            execution = await controller.run(
                intent,
                SearchBudget(
                    max_api_calls=12,
                    max_rounds=2,
                    max_elapsed_ms=60_000,
                ),
            )
            candidate_store.save(
                case_id=case.query_id,
                retrieval_mode="e0",
                query=case.query,
                query_date=case.inserted_before,
                intent=intent,
                execution=execution,
            )
        else:
            execution = cached.execution
        predicted = candidate_corpus_ids(execution.candidates)
        relevant = relevant_corpus_ids(case)
        quality_eligible = any(
            call.status is ProviderCallStatus.COMPLETED
            for round_ in execution.rounds
            for call in round_.calls
        )
        failures = sorted(
            {
                f"{call.provider}:{call.error_code}"
                for round_ in execution.rounds
                for call in round_.calls
                if call.error_code
            }
        )
        results.append(
            {
                "case_id": case.query_id,
                "query_type": case.query_type,
                "candidate_count": len(execution.candidates),
                "relevant_count": len(relevant),
                "quality_eligible": quality_eligible,
                "infrastructure_status": (
                    "usable"
                    if quality_eligible
                    else "all_selected_providers_failed"
                ),
                "raw_recall_20": (
                    recall_at(predicted, relevant, 20)
                    if quality_eligible
                    else None
                ),
                "raw_recall_50": (
                    recall_at(predicted, relevant, 50)
                    if quality_eligible
                    else None
                ),
                "raw_recall_100": (
                    recall_at(predicted, relevant, 100)
                    if quality_eligible
                    else None
                ),
                "api_calls": execution.api_calls,
                "elapsed_ms": execution.elapsed_ms,
                "failures": failures,
                "source_contributions": [
                    contribution.model_dump(mode="json")
                    for contribution in execution.source_contributions
                ],
            }
        )
        print(
            json.dumps(
                results[-1],
                ensure_ascii=False,
                sort_keys=True,
            ),
            flush=True,
        )
    scored = [
        item
        for item in results
        if item["quality_eligible"]
        and item["raw_recall_100"] is not None
    ]
    source_totals: dict[str, dict[str, int]] = {}
    for item in results:
        for contribution in item["source_contributions"]:
            provider = contribution["provider"]
            total = source_totals.setdefault(
                provider,
                {
                    "call_count": 0,
                    "completed_call_count": 0,
                    "retrieved_candidate_count": 0,
                    "new_unique_count": 0,
                    "failure_count": 0,
                },
            )
            for field in total:
                total[field] += contribution[field]
    elapsed_values = [item["elapsed_ms"] for item in results]
    return {
        "schema_version": 1,
        "formal": False,
        "dataset_id": manifest.dataset_id,
        "upstream_version": manifest.upstream_version,
        "started_from_snapshots": resumed_from_snapshots,
        "generated_at": datetime.now(UTC).isoformat(),
        "case_count": len(results),
        "quality_eligible_case_count": sum(
            item["quality_eligible"] for item in results
        ),
        "scored_case_count": len(scored),
        "infrastructure_failed_case_count": sum(
            not item["quality_eligible"] for item in results
        ),
        "quality_status": (
            "usable"
            if any(item["quality_eligible"] for item in results)
            else "blocked"
        ),
        "macro_raw_recall_20": (
            sum(item["raw_recall_20"] for item in scored) / len(scored)
            if scored
            else None
        ),
        "macro_raw_recall_50": (
            sum(item["raw_recall_50"] for item in scored) / len(scored)
            if scored
            else None
        ),
        "macro_raw_recall_100": (
            sum(item["raw_recall_100"] for item in scored) / len(scored)
            if scored
            else None
        ),
        "total_api_calls": sum(item["api_calls"] for item in results),
        "model_tokens": 0,
        "latency_ms": {
            "p50": percentile(elapsed_values, 0.50),
            "p95": percentile(elapsed_values, 0.95),
        },
        "source_contributions": source_totals,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "evaluation/datasets/astabench-validation-fixed12.json"
        ),
    )
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=Path(
            "data/evaluation-snapshots/astabench-validation-fixed12-e0-v1"
        ),
    )
    parser.add_argument("--limit", type=int, choices=range(1, 13))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    main()
