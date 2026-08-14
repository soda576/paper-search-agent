import json
from pathlib import Path

from paper_search.evaluation.astabench_run_validation import (
    validate_official_log,
)


def write_log(
    path: Path,
    *,
    status: str = "success",
    samples: list[dict[str, object]] | None = None,
) -> None:
    path.write_text(
        json.dumps(
            {
                "status": status,
                "samples": samples
                if samples is not None
                else [
                    {
                        "id": "metadata_4",
                        "scores": {"score_paper_finder": {"value": 0}},
                    }
                ],
            }
        )
    )


def test_validates_successful_expected_sample(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_log(path)

    failures = validate_official_log(
        path,
        expected_sample_ids=("metadata_4",),
    )

    assert failures == ()


def test_rejects_error_status_even_when_process_exit_was_zero(
    tmp_path: Path,
) -> None:
    path = tmp_path / "run.json"
    write_log(
        path,
        status="error",
        samples=[
            {
                "id": "specific_7",
                "error": {"message": "solver failed"},
                "scores": {},
            }
        ],
    )

    failures = validate_official_log(
        path,
        expected_sample_ids=("specific_7",),
    )

    assert failures == (
        "eval_status:error",
        "sample_error:specific_7",
        "sample_scores_missing:specific_7",
    )


def test_rejects_missing_full_validation_cases(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    write_log(path)

    failures = validate_official_log(path, expected_count=66)

    assert failures == ("sample_count:1!=expected:66",)
