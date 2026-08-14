import json
import subprocess
import sys
from pathlib import Path

from paper_search.evaluation.cases import PlanningExpectation, QueryPlanningCase
from paper_search.evaluation.planning_runner import evaluate_planning_cases
from paper_search.planning.planner import QueryPlanner


def test_planning_report_counts_field_mismatches() -> None:
    cases = [
        QueryPlanningCase(
            case_id="year-range",
            query="2021至2025年的多模态抑郁识别",
            expectation=PlanningExpectation(year_from=2021, year_to=2025),
        )
    ]

    report = evaluate_planning_cases(
        cases,
        QueryPlanner(reference_year=2026),
        dataset_version="planning-v1",
        system_version="abc123",
    )

    assert report.case_count == 1
    assert report.passed_count == 1
    assert report.failed_case_ids == ()
    assert report.case_reports[0].field_mismatches == {}
    assert report.dataset_version == "planning-v1"
    assert report.system_version == "abc123"


def test_planning_report_identifies_the_wrong_field() -> None:
    cases = [
        QueryPlanningCase(
            case_id="bad-year",
            query="papers from 2021 to 2025",
            expectation=PlanningExpectation(year_from=2020, year_to=2025),
        )
    ]

    report = evaluate_planning_cases(cases, QueryPlanner(reference_year=2026), system_version="abc123")

    assert report.passed_count == 0
    assert report.failed_case_ids == ("bad-year",)
    assert report.case_reports[0].field_mismatches == {"year_from": {"expected": 2020, "actual": 2021}}


def test_planning_runner_cli_writes_supplied_system_version(tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "report.json"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "year-range",
                "query": "2021至2025年的多模态抑郁识别",
                "expectation": {"year_from": 2021, "year_to": 2025},
            }
        )
        + "\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "paper_search.evaluation.planning_runner",
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--system-version",
            "deadbeef",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output_path.read_text())
    assert report["system_version"] == "deadbeef"
    assert report["passed_count"] == 1
