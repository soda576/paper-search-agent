import json
from pathlib import Path

import pytest

from paper_search.evaluation.frozen_test_manifest import (
    FrozenPasaTestManifest,
    manifest_sha256,
)
from paper_search.evaluation.frozen_test_state import (
    FrozenTestBatchLockedError,
    FrozenTestLedger,
    FrozenTestOutputLock,
)


def test_manifest_hash_excludes_its_own_field() -> None:
    manifest = FrozenPasaTestManifest.model_validate_json(
        Path("evaluation/configs/pasa-p23-frozen-test-v1.json").read_text()
    )
    first = manifest_sha256(manifest)
    second = manifest.model_copy(update={"manifest_sha256": first})
    assert manifest_sha256(second) == first


def test_transient_failure_has_one_recovery_and_unknown_usage_charge(tmp_path: Path) -> None:
    ledger = FrozenTestLedger(tmp_path / "attempts.jsonl")
    ledger.claim(fingerprint="fp", case_id="case", stage="ranker")
    ledger.finalize(
        fingerprint="fp",
        attempt_number=1,
        status="failed",
        failure_code="TIMEOUT",
        retryable=True,
        usage_known=False,
    )
    assert ledger.usage()["attempts"] == 1
    assert ledger.usage()["token_charge"] == 10_000

    assert ledger.claim(
        fingerprint="fp",
        case_id="case",
        allow_transient_retry=True,
        stage="ranker",
    ) == 2
    ledger.finalize(
        fingerprint="fp",
        attempt_number=2,
        status="completed",
        failure_code=None,
        total_tokens=12,
        usage_known=True,
    )
    with pytest.raises(ValueError, match="completed"):
        ledger.claim(
            fingerprint="fp",
            case_id="case",
            allow_transient_retry=True,
            stage="ranker",
        )


def test_output_lock_rejects_a_second_runner(tmp_path: Path) -> None:
    first = FrozenTestOutputLock(tmp_path / ".run.lock")
    first.__enter__()
    try:
        with pytest.raises(FrozenTestBatchLockedError):
            with FrozenTestOutputLock(tmp_path / ".run.lock"):
                pass
    finally:
        first.__exit__(None, None, None)


def test_ledger_is_append_only(tmp_path: Path) -> None:
    path = tmp_path / "attempts.jsonl"
    ledger = FrozenTestLedger(path)
    ledger.claim(fingerprint="fp", case_id="case")
    before = path.read_text()
    ledger.finalize(fingerprint="fp", attempt_number=1, status="completed")
    after = path.read_text()
    assert after.startswith(before)
    assert [json.loads(line)["status"] for line in after.splitlines()] == [
        "started",
        "completed",
    ]
