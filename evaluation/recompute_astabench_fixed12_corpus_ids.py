import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path

from paper_search.config import Settings
from paper_search.evaluation.adapters.astabench_official import (
    load_astabench_official_cases,
)
from paper_search.evaluation.astabench_solver import (
    SemanticScholarCorpusIdResolver,
)
from paper_search.evaluation.fixed_ablation import (
    candidate_corpus_ids,
    corpus_id_resolution_counts,
    load_fixed_manifest,
    recall_at,
    relevant_corpus_ids,
    select_fixed_cases,
)
from paper_search.literature.snapshots import CandidatePoolSnapshotStore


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
    store = CandidatePoolSnapshotStore(args.snapshot_dir)
    resolver = SemanticScholarCorpusIdResolver(
        Settings(
            connect_timeout_seconds=args.connect_timeout,
            read_timeout_seconds=args.read_timeout,
        )
    )
    results = []
    for case in cases:
        cached = store.load(
            case.query_id,
            "e0",
            query=case.query,
            query_date=case.inserted_before,
        )
        if cached is None:
            raise RuntimeError(
                f"fixed snapshot is missing for {case.query_id}; "
                "F13a must not retrieve it"
            )
        before = cached.execution.candidates
        after = tuple(await resolver.resolve(before))
        counts = corpus_id_resolution_counts(before, after)
        before_ids = candidate_corpus_ids(before)
        after_ids = candidate_corpus_ids(after)
        relevant = relevant_corpus_ids(case)
        results.append(
            {
                "case_id": case.query_id,
                "candidate_count": counts.candidate_count,
                "relevant_count": len(relevant),
                "before_unique_corpus_id_count": len(before_ids),
                "before_corpus_id_candidate_count": (
                    counts.before_corpus_id_count
                ),
                "resolution_requested_count": (
                    counts.resolution_requested_count
                ),
                "resolved_count": counts.resolved_count,
                "resolution_failed_count": counts.resolution_failed_count,
                "no_stable_identifier_count": (
                    counts.no_stable_identifier_count
                ),
                "after_unique_corpus_id_count": len(after_ids),
                "after_corpus_id_candidate_count": (
                    counts.after_corpus_id_count
                ),
                "raw_recall_20_before": recall_at(before_ids, relevant, 20),
                "raw_recall_50_before": recall_at(before_ids, relevant, 50),
                "raw_recall_100_before": recall_at(before_ids, relevant, 100),
                "raw_recall_20_after": recall_at(after_ids, relevant, 20),
                "raw_recall_50_after": recall_at(after_ids, relevant, 50),
                "raw_recall_100_after": recall_at(after_ids, relevant, 100),
            }
        )
        print(json.dumps(results[-1], ensure_ascii=False), flush=True)
    scored = [item for item in results if item["relevant_count"]]
    count_fields = (
        "candidate_count",
        "before_unique_corpus_id_count",
        "before_corpus_id_candidate_count",
        "resolution_requested_count",
        "resolved_count",
        "resolution_failed_count",
        "no_stable_identifier_count",
        "after_unique_corpus_id_count",
        "after_corpus_id_candidate_count",
    )
    return {
        "schema_version": 1,
        "formal": False,
        "retrieval_performed": False,
        "split": "validation",
        "dataset_id": manifest.dataset_id,
        "upstream_version": manifest.upstream_version,
        "generated_at": datetime.now(UTC).isoformat(),
        "case_count": len(results),
        "scored_case_count": len(scored),
        "resolver": {
            "provider": "semantic_scholar",
            "endpoint": "/graph/v1/paper/batch",
            "identifier_priority": ["DOI", "ARXIV", "PMID"],
            "max_request_attempts": 3,
        },
        "totals": {
            field: sum(int(item[field]) for item in results)
            for field in count_fields
        },
        "macro_raw_recall": {
            key: (
                sum(float(item[key]) for item in scored) / len(scored)
                if scored
                else None
            )
            for key in (
                "raw_recall_20_before",
                "raw_recall_50_before",
                "raw_recall_100_before",
                "raw_recall_20_after",
                "raw_recall_50_after",
                "raw_recall_100_after",
            )
        },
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
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--read-timeout", type=float, default=30.0)
    args = parser.parse_args()
    report = asyncio.run(run(args))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n"
    )


if __name__ == "__main__":
    main()
