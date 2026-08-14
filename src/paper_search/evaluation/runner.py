import argparse
import json
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel

from paper_search.evaluation.cases import EvaluationCase, EvaluationRole
from paper_search.evaluation.metrics import precision_recall_f1


class EvaluationSearchOutput(BaseModel):
    paper_ids: list[str]
    sourced_paper_ids: set[str]
    api_calls: int
    elapsed_ms: int


class EvaluationSearcher(Protocol):
    def search(self, case: EvaluationCase) -> EvaluationSearchOutput: ...


class CaseReport(BaseModel):
    case_id: str
    precision: float
    recall: float
    f1: float
    api_calls: int
    elapsed_ms: int
    unsourced_result_count: int


class EvaluationReport(BaseModel):
    evaluation_role: EvaluationRole
    dataset_version: str
    system_version: str
    case_count: int
    macro_f1: float
    micro_f1: float
    api_calls: int
    elapsed_ms: int
    unsourced_result_count: int
    cases: list[CaseReport]


class OfflineSearcher:
    def search(self, case: EvaluationCase) -> EvaluationSearchOutput:
        return EvaluationSearchOutput(
            paper_ids=case.offline_predicted_paper_ids,
            sourced_paper_ids=case.offline_sourced_paper_ids,
            api_calls=case.api_calls,
            elapsed_ms=case.elapsed_ms,
        )


def evaluate_cases(
    cases: list[EvaluationCase],
    searcher: EvaluationSearcher,
    *,
    evaluation_role: EvaluationRole,
    dataset_version: str = "unspecified",
    system_version: str = "unspecified",
) -> EvaluationReport:
    case_reports: list[CaseReport] = []
    total_true_positives = 0
    total_predictions = 0
    total_relevant = 0
    total_api_calls = 0
    total_elapsed_ms = 0
    total_unsourced = 0
    for case in cases:
        output = searcher.search(case)
        metrics = precision_recall_f1(predicted=output.paper_ids, relevant=case.relevant_paper_ids)
        unsourced = len(set(output.paper_ids) - output.sourced_paper_ids)
        case_reports.append(
            CaseReport(
                case_id=case.case_id,
                precision=metrics.precision,
                recall=metrics.recall,
                f1=metrics.f1,
                api_calls=output.api_calls,
                elapsed_ms=output.elapsed_ms,
                unsourced_result_count=unsourced,
            )
        )
        total_true_positives += metrics.true_positives
        total_predictions += metrics.predicted_count
        total_relevant += metrics.relevant_count
        total_api_calls += output.api_calls
        total_elapsed_ms += output.elapsed_ms
        total_unsourced += unsourced
    micro_precision = total_true_positives / total_predictions if total_predictions else 0.0
    micro_recall = total_true_positives / total_relevant if total_relevant else 0.0
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if micro_precision + micro_recall
        else 0.0
    )
    macro_f1 = sum(report.f1 for report in case_reports) / len(case_reports) if case_reports else 0.0
    return EvaluationReport(
        evaluation_role=evaluation_role,
        dataset_version=dataset_version,
        system_version=system_version,
        case_count=len(case_reports),
        macro_f1=macro_f1,
        micro_f1=micro_f1,
        api_calls=total_api_calls,
        elapsed_ms=total_elapsed_ms,
        unsourced_result_count=total_unsourced,
        cases=case_reports,
    )


def load_cases(path: Path) -> list[EvaluationCase]:
    return [
        EvaluationCase.model_validate_json(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic academic retrieval evaluation")
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--evaluation-role",
        type=EvaluationRole,
        choices=EvaluationRole,
        default=EvaluationRole.PIPELINE_SMOKE,
    )
    parser.add_argument("--dataset-version", default="p0-c1-smoke-v1")
    parser.add_argument("--system-version", required=True)
    parser.add_argument("--offline", action="store_true")
    arguments = parser.parse_args()
    if not arguments.offline:
        parser.error("C0 runner requires --offline; live evaluation is added with iterative search")
    report = evaluate_cases(
        load_cases(arguments.cases),
        OfflineSearcher(),
        evaluation_role=arguments.evaluation_role,
        dataset_version=arguments.dataset_version,
        system_version=arguments.system_version,
    )
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
    arguments.output.write_text(content + "\n")


if __name__ == "__main__":
    main()
