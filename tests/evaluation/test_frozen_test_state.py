import json
from pathlib import Path

import pytest

from paper_search.evaluation.frozen_test_state import (
    FrozenTestCaseRecord,
    FrozenTestLedger,
    atomic_write_json,
)


def test_claim_is_persisted_before_execution(tmp_path: Path) -> None:
    ledger_path = tmp_path / "attempts.jsonl"
    ledger = FrozenTestLedger(ledger_path)

    attempt = ledger.claim(fingerprint="fp-1", case_id="case-1")

    assert attempt == 1
    event = json.loads(ledger_path.read_text().splitlines()[0])
    assert event["status"] == "started"
    assert event["fingerprint"] == "fp-1"
    assert event["case_id"] == "case-1"


def test_completed_fingerprint_cannot_be_claimed_again(tmp_path: Path) -> None:
    ledger = FrozenTestLedger(tmp_path / "attempts.jsonl")
    ledger.claim(fingerprint="fp-1", case_id="case-1")
    ledger.finalize(fingerprint="fp-1", attempt_number=1, status="completed")

    with pytest.raises(ValueError, match="completed"):
        ledger.claim(fingerprint="fp-1", case_id="case-1")


def test_active_claim_requires_explicit_interrupted_recovery(tmp_path: Path) -> None:
    ledger = FrozenTestLedger(tmp_path / "attempts.jsonl")
    ledger.claim(fingerprint="fp-1", case_id="case-1")

    assert ledger.recoverable_interrupted("fp-1") is True
    with pytest.raises(ValueError, match="active claim"):
        ledger.claim(fingerprint="fp-1", case_id="case-1")


def test_only_one_same_fingerprint_recovery_is_allowed(tmp_path: Path) -> None:
    ledger = FrozenTestLedger(tmp_path / "attempts.jsonl")
    ledger.claim(fingerprint="fp-1", case_id="case-1")
    recovered = ledger.claim(
        fingerprint="fp-1",
        case_id="case-1",
        recover_interrupted=True,
    )

    assert recovered == 2
    assert ledger.recoverable_interrupted("fp-1") is False
    with pytest.raises(ValueError, match="recovery"):
        ledger.claim(
            fingerprint="fp-1",
            case_id="case-1",
            recover_interrupted=True,
        )


def test_atomic_case_record_survives_reload(tmp_path: Path) -> None:
    record_path = tmp_path / "records" / "case-1.json"
    record = FrozenTestCaseRecord(
        fingerprint="fp-1",
        case_id="case-1",
        status="completed",
        quality_eligible=True,
        formal_candidate_ids=("paper-1",),
        formal_titles=("Paper One",),
        additional_candidate_ids=("paper-2",),
        additional_titles=("Paper Two",),
        system_sha256="a" * 64,
        config_sha256="b" * 64,
        data_sha256="c" * 64,
        scorer_sha256="d" * 64,
    )

    atomic_write_json(record_path, record)

    loaded = FrozenTestCaseRecord.model_validate_json(record_path.read_text())
    assert loaded == record


def test_failure_record_does_not_fabricate_zero_metrics(tmp_path: Path) -> None:
    record = FrozenTestCaseRecord(
        fingerprint="fp-1",
        case_id="case-1",
        status="failed",
        quality_eligible=False,
        infrastructure_failure=True,
        failure_code="ALL_SOURCES_FAILED",
        system_sha256="a" * 64,
        config_sha256="b" * 64,
        data_sha256="c" * 64,
        scorer_sha256="d" * 64,
    )

    assert record.metrics is None
    assert record.quality_eligible is False
    assert record.infrastructure_failure is True
