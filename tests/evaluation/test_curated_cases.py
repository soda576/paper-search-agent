import json
from collections import Counter
from pathlib import Path

from paper_search.evaluation.cases import (
    BenchmarkCase,
    BenchmarkSplit,
    CaseLanguage,
    LabelVerifier,
    QueryPlanningCase,
)
from paper_search.evaluation.planning_runner import evaluate_planning_cases
from paper_search.evaluation.runner import load_cases
from paper_search.planning.planner import QueryPlanner
from paper_search.planning.query_generator import detect_query_language

ROOT = Path(__file__).parents[2]


def _load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_curated_planning_cases_cover_the_c1_contract() -> None:
    cases = [
        QueryPlanningCase.model_validate(row)
        for row in _load_jsonl(ROOT / "evaluation/query_planning_cases.jsonl")
    ]

    assert len(cases) >= 24
    assert Counter(detect_query_language(case.query).value for case in cases) == {
        "zh": 8,
        "en": 8,
        "mixed": 8,
    }
    assert sum(
        bool(case.expectation.year_from or case.expectation.year_to) for case in cases
    ) >= 6
    assert sum(bool(case.expectation.exclusions) for case in cases) >= 4
    assert sum("CAS" in case.expectation.quality_systems for case in cases) >= 2
    assert sum("JCR" in case.expectation.quality_systems for case in cases) >= 2
    assert sum("CCF" in case.expectation.quality_systems for case in cases) >= 2
    assert sum("UNKNOWN" in case.expectation.quality_systems for case in cases) >= 3
    assert sum(
        case.request_year_from is not None or case.request_year_to is not None for case in cases
    ) >= 3

    report = evaluate_planning_cases(cases, QueryPlanner(reference_year=2026), system_version="test")
    assert report.failed_case_ids == ()


def test_source_backed_development_smoke_cases_have_matching_stable_ids() -> None:
    benchmark_cases = [
        BenchmarkCase.model_validate(row)
        for row in _load_jsonl(ROOT / "evaluation/benchmark_cases.jsonl")
    ]
    smoke_cases = load_cases(ROOT / "evaluation/sample_cases.jsonl")

    assert len(benchmark_cases) == 40
    assert len({case.case_id for case in benchmark_cases}) == len(benchmark_cases)
    development_cases = [
        case for case in benchmark_cases if case.split is BenchmarkSplit.DEVELOPMENT
    ]
    assert len(development_cases) == 40
    assert Counter(case.language for case in development_cases) == {
        CaseLanguage.ZH: 15,
        CaseLanguage.EN: 15,
        CaseLanguage.MIXED: 10,
    }
    assert {case.benchmark_version for case in benchmark_cases} == {"development-v1"}
    assert len(smoke_cases) == 6
    benchmark_ids = {
        case.case_id: {paper.paper_id for paper in case.relevant_papers} for case in benchmark_cases
    }
    for case in benchmark_cases:
        assert all(paper.verified_by is LabelVerifier.HUMAN for paper in case.relevant_papers)
        assert all(str(paper.source_url).startswith("https://") for paper in case.relevant_papers)
    for smoke_case in smoke_cases:
        assert smoke_case.case_id in benchmark_ids
        assert smoke_case.relevant_paper_ids == benchmark_ids[smoke_case.case_id]
        assert smoke_case.offline_predicted_paper_ids == sorted(smoke_case.relevant_paper_ids)
        assert smoke_case.offline_sourced_paper_ids == smoke_case.relevant_paper_ids


def test_human_confirmed_candidate_audit_matches_formal_benchmark_labels() -> None:
    candidates = _load_jsonl(ROOT / "evaluation/development_case_candidates.jsonl")
    benchmark_rows = _load_jsonl(ROOT / "evaluation/benchmark_cases.jsonl")
    benchmark_case_ids = {row["case_id"] for row in benchmark_rows}
    benchmark_paper_ids = {
        paper["paper_id"]
        for row in benchmark_rows
        for paper in row["relevant_papers"]
    }
    candidate_paper_ids = {
        candidate["proposed_paper"]["paper_id"] for candidate in candidates
    }

    assert len(candidates) == 34
    assert len({candidate["case_id"] for candidate in candidates}) == len(candidates)
    assert len(candidate_paper_ids) == len(candidates)
    candidate_languages = Counter(candidate["language"] for candidate in candidates)
    assert candidate_languages == {
        "zh": 13,
        "en": 13,
        "mixed": 8,
    }
    assert candidate_paper_ids <= benchmark_paper_ids
    assert all(
        candidate["verification_status"] == "human_confirmed"
        for candidate in candidates
    )
    assert all(candidate["case_id"] in benchmark_case_ids for candidate in candidates)
    benchmark_by_case_id = {row["case_id"]: row for row in benchmark_rows}
    assert all(
        benchmark_by_case_id[candidate["case_id"]]["query"] == candidate["query"]
        for candidate in candidates
    )
    assert all(
        str(candidate["proposed_paper"]["source_url"]).startswith("https://")
        for candidate in candidates
    )
    review_checklist = (
        ROOT / "evaluation/development_case_review.md"
    ).read_text()
    review_lines = review_checklist.splitlines()
    assert all(
        sum(
            line.startswith(f"- [{mark}] `{candidate['case_id']}`")
            for mark in ("x",)
            for line in review_lines
        )
        == 1
        for candidate in candidates
    )
