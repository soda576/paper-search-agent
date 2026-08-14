import argparse
import json
from pathlib import Path


def validate_official_log(
    path: Path,
    *,
    expected_sample_ids: tuple[str, ...] = (),
    expected_count: int | None = None,
) -> tuple[str, ...]:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return (f"unreadable_log:{type(error).__name__}",)
    if not isinstance(payload, dict):
        return ("invalid_log_root",)

    failures: list[str] = []
    if payload.get("status") != "success":
        failures.append(f"eval_status:{payload.get('status', 'missing')}")
    samples = payload.get("samples")
    if not isinstance(samples, list):
        return (*failures, "samples_missing")

    if expected_count is not None and len(samples) != expected_count:
        failures.append(f"sample_count:{len(samples)}!=expected:{expected_count}")
    actual_ids = tuple(str(sample.get("id")) for sample in samples if isinstance(sample, dict))
    if expected_sample_ids and set(actual_ids) != set(expected_sample_ids):
        failures.append(
            "sample_ids:"
            + ",".join(actual_ids)
            + "!=expected:"
            + ",".join(expected_sample_ids)
        )
    for sample in samples:
        if not isinstance(sample, dict):
            failures.append("invalid_sample")
            continue
        sample_id = str(sample.get("id", "missing"))
        if sample.get("error"):
            failures.append(f"sample_error:{sample_id}")
        scores = sample.get("scores")
        if not isinstance(scores, dict) or not scores:
            failures.append(f"sample_scores_missing:{sample_id}")
    return tuple(failures)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--expected-sample-ids", default="")
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()
    expected_ids = tuple(
        item.strip()
        for item in args.expected_sample_ids.split(",")
        if item.strip()
    )
    failures = validate_official_log(
        args.log,
        expected_sample_ids=expected_ids,
        expected_count=args.expected_count,
    )
    print(
        json.dumps(
            {
                "log": str(args.log),
                "valid": not failures,
                "failures": failures,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
