import json
import subprocess
import sys
from pathlib import Path

from paper_search.evaluation.cases import EvaluationRole
from paper_search.evaluation.runner import EvaluationCase, EvaluationSearchOutput, evaluate_cases


class FakeSearcher:
    def search(self, _: EvaluationCase) -> EvaluationSearchOutput:
        return EvaluationSearchOutput(
            paper_ids=["W1", "W2"],
            sourced_paper_ids={"W1", "W2"},
            api_calls=2,
            elapsed_ms=25,
        )


def test_evaluation_report_contains_quality_and_cost() -> None:
    cases = [
        EvaluationCase(
            case_id="case-1",
            query="multimodal depression",
            relevant_paper_ids={"W1", "W3"},
        )
    ]

    report = evaluate_cases(cases, FakeSearcher(), evaluation_role=EvaluationRole.PIPELINE_SMOKE)

    assert report.evaluation_role is EvaluationRole.PIPELINE_SMOKE
    assert report.macro_f1 == 0.5
    assert report.micro_f1 == 0.5
    assert report.api_calls == 2
    assert report.elapsed_ms == 25
    assert report.unsourced_result_count == 0


def test_evaluation_counts_unsourced_results() -> None:
    class UnsourcedSearcher:
        def search(self, _: EvaluationCase) -> EvaluationSearchOutput:
            return EvaluationSearchOutput(
                paper_ids=["W1", "UNKNOWN"],
                sourced_paper_ids={"W1"},
                api_calls=1,
                elapsed_ms=5,
            )

    case = EvaluationCase(case_id="case-1", query="query", relevant_paper_ids={"W1"})

    report = evaluate_cases(
        [case],
        UnsourcedSearcher(),
        evaluation_role=EvaluationRole.PIPELINE_SMOKE,
    )

    assert report.unsourced_result_count == 1


def test_evaluation_report_records_dataset_and_system_versions() -> None:
    report = evaluate_cases(
        [EvaluationCase(case_id="case-1", query="query", relevant_paper_ids={"W1"})],
        FakeSearcher(),
        evaluation_role=EvaluationRole.PIPELINE_SMOKE,
        dataset_version="p0-c1-smoke-v1",
        system_version="deadbeef",
    )

    assert report.dataset_version == "p0-c1-smoke-v1"
    assert report.system_version == "deadbeef"


def test_runner_cli_records_explicit_evaluation_role(tmp_path: Path) -> None:
    system_version = "0123456789abcdef0123456789abcdef01234567"
    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "report.json"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "smoke-1",
                "query": "multimodal depression",
                "relevant_paper_ids": ["W1"],
                "offline_predicted_paper_ids": ["W1"],
                "offline_sourced_paper_ids": ["W1"],
            }
        )
        + "\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "paper_search.evaluation.runner",
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--evaluation-role",
            "pipeline_smoke",
            "--system-version",
            system_version,
            "--offline",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    report = json.loads(output_path.read_text())
    assert report["evaluation_role"] == "pipeline_smoke"
    assert report["system_version"] == system_version


def test_runner_cli_defaults_to_pipeline_smoke(tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "report.json"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "smoke-1",
                "query": "multimodal depression",
                "relevant_paper_ids": ["1706.03762"],
                "offline_predicted_paper_ids": ["1706.03762"],
                "offline_sourced_paper_ids": ["1706.03762"],
            }
        )
        + "\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "paper_search.evaluation.runner",
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--system-version",
            "deadbeef",
            "--offline",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert json.loads(output_path.read_text())["evaluation_role"] == "pipeline_smoke"


def test_runner_cli_requires_system_version(tmp_path: Path) -> None:
    cases_path = tmp_path / "cases.jsonl"
    output_path = tmp_path / "report.json"
    cases_path.write_text(
        json.dumps(
            {
                "case_id": "smoke-1",
                "query": "multimodal depression",
                "relevant_paper_ids": ["1706.03762"],
            }
        )
        + "\n"
    )

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "paper_search.evaluation.runner",
            "--cases",
            str(cases_path),
            "--output",
            str(output_path),
            "--offline",
        ],
        capture_output=True,
        check=False,
        text=True,
    )

    assert completed.returncode != 0
    assert "--system-version" in completed.stderr
