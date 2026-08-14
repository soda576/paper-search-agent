import argparse
import asyncio
import json
from pathlib import Path

from pydantic import BaseModel

from paper_search.evaluation.cases import PlanningExpectation, QueryPlanningCase
from paper_search.models import CreateSearch
from paper_search.planning.planner import QueryPlanner


class PlanningCaseReport(BaseModel):
    case_id: str
    field_mismatches: dict[str, dict[str, object]]


class PlanningReport(BaseModel):
    dataset_version: str
    system_version: str
    case_count: int
    passed_count: int
    failed_case_ids: tuple[str, ...]
    case_reports: tuple[PlanningCaseReport, ...]


def _actual_values(intent: object) -> dict[str, object]:
    return {
        "year_from": intent.year_from,
        "year_to": intent.year_to,
        "publication_types": intent.publication_types,
        "exclusions": intent.exclusions,
        "quality_systems": tuple(item.system.value for item in intent.quality_constraints),
        "warning_codes": tuple(item.code for item in intent.warnings),
    }


def _expected_values(expectation: PlanningExpectation) -> dict[str, object]:
    return expectation.model_dump()


def evaluate_planning_cases(
    cases: list[QueryPlanningCase],
    planner: QueryPlanner,
    *,
    dataset_version: str = "query-planning-v1",
    system_version: str,
) -> PlanningReport:
    case_reports: list[PlanningCaseReport] = []
    failed_case_ids: list[str] = []
    for case in cases:
        intent = asyncio.run(
            planner.plan(
                CreateSearch(
                    query=case.query,
                    year_from=case.request_year_from,
                    year_to=case.request_year_to,
                )
            )
        )
        actual_values = _actual_values(intent)
        mismatches = {
            name: {"expected": expected, "actual": actual_values[name]}
            for name, expected in _expected_values(case.expectation).items()
            if actual_values[name] != expected
        }
        case_reports.append(PlanningCaseReport(case_id=case.case_id, field_mismatches=mismatches))
        if mismatches:
            failed_case_ids.append(case.case_id)
    return PlanningReport(
        dataset_version=dataset_version,
        system_version=system_version,
        case_count=len(cases),
        passed_count=len(cases) - len(failed_case_ids),
        failed_case_ids=tuple(failed_case_ids),
        case_reports=tuple(case_reports),
    )


def load_planning_cases(path: Path) -> list[QueryPlanningCase]:
    return [
        QueryPlanningCase.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic query-planning contract cases")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-version", default="query-planning-v1")
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--reference-year", type=int, default=2026)
    arguments = parser.parse_args()
    report = evaluate_planning_cases(
        load_planning_cases(arguments.cases),
        QueryPlanner(reference_year=arguments.reference_year),
        dataset_version=arguments.dataset_version,
        system_version=arguments.system_version,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(
        json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
