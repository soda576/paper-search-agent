"""Append-only, crash-safe state for frozen PaSa test cases."""

import fcntl
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from paper_search.evaluation.metrics import RetrievalMetrics

UNKNOWN_USAGE_TOKEN_RESERVE = 10_000
TRANSIENT_FAILURE_CODES = frozenset(
    {
        "TIMEOUT",
        "REQUEST_TIMEOUT",
        "P15_SELECTOR_TIMEOUT",
        "P15_SELECTOR_TRANSIENT_HTTP",
        "SELECTOR_TIMEOUT",
        "CRAWLER_TIMEOUT",
        "SUPERVISOR_TIMEOUT",
        "CONNECTION_INTERRUPTED",
        "SEARCH_TIMEOUT",
    }
)


class FrozenTestBatchLockedError(RuntimeError):
    """A second frozen Auto/Real runner entered the same output directory."""


class FrozenTestOutputLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle = None

    def __enter__(self) -> "FrozenTestOutputLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+")
        try:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self._handle.close()
            self._handle = None
            raise FrozenTestBatchLockedError(
                f"frozen test output is already active: {self.path}"
            ) from error
        return self

    def __exit__(self, *_args: object) -> None:
        if self._handle is not None:
            fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
            self._handle.close()
            self._handle = None


class FrozenTestAttempt(BaseModel):
    fingerprint: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    attempt_number: int = Field(ge=1)
    stage: str = "pasa-frozen-test"
    status: Literal["started", "completed", "failed", "interrupted"]
    started_at: str
    finished_at: str | None = None
    failure_code: str | None = None
    total_tokens: int = Field(default=0, ge=0)
    usage_known: bool = True
    elapsed_ms: int = Field(default=0, ge=0)
    response_sha256: str | None = None
    canonical_record_sha256: str | None = None
    retryable: bool = False


class FrozenTestCaseRecord(BaseModel):
    schema_version: str = "pasa-frozen-test-case-v1"
    fingerprint: str = Field(min_length=1)
    case_id: str = Field(min_length=1)
    status: Literal["completed", "failed"]
    quality_eligible: bool
    infrastructure_failure: bool = False
    failure_code: str | None = None
    failure_semantics: tuple[str, ...] = ()
    failure_class: Literal["none", "transient_infrastructure", "non_infrastructure"] = "none"
    attempt_number: int = Field(default=1, ge=1)
    formal_candidate_ids: tuple[str, ...] = ()
    formal_titles: tuple[str, ...] = ()
    additional_candidate_ids: tuple[str, ...] = ()
    additional_titles: tuple[str, ...] = ()
    metrics: RetrievalMetrics | None = None
    raw_recall: float | None = Field(default=None, ge=0, le=1)
    crawler_recall: float | None = Field(default=None, ge=0, le=1)
    raw_r_at_20: float | None = Field(default=None, ge=0, le=1)
    raw_r_at_50: float | None = Field(default=None, ge=0, le=1)
    raw_r_at_100: float | None = Field(default=None, ge=0, le=1)
    crawler_r_at_20: float | None = Field(default=None, ge=0, le=1)
    crawler_r_at_50: float | None = Field(default=None, ge=0, le=1)
    crawler_r_at_100: float | None = Field(default=None, ge=0, le=1)
    provider_summary: dict[str, dict[str, object]] = Field(default_factory=dict)
    provider_attempts: int = Field(default=0, ge=0)
    provider_http_attempts: int = Field(default=0, ge=0)
    api_calls: int = Field(default=0, ge=0)
    flash_attempts: int = Field(default=0, ge=0)
    query_augmenter_attempts: int = Field(default=0, ge=0)
    evolver_attempts: int = Field(default=0, ge=0)
    ranker_attempts: int = Field(default=0, ge=0)
    query_augmenter_tokens: int = Field(default=0, ge=0)
    evolver_tokens: int = Field(default=0, ge=0)
    ranker_tokens: int = Field(default=0, ge=0)
    model_tokens: int = Field(default=0, ge=0)
    unknown_usage: bool = False
    total_elapsed_ms: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    cache_reused: bool = False
    system_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    config_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    data_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    scorer_sha256: str = Field(default="0" * 64, pattern=r"^[0-9a-f]{64}$")
    started_at: str | None = None
    completed_at: str | None = None
    response_sha256: str | None = None


def atomic_write_json(path: Path, payload: BaseModel | Mapping[str, object]) -> None:
    """Write one canonical JSON record and atomically replace its destination."""

    path.parent.mkdir(parents=True, exist_ok=True)
    data = (
        payload.model_dump(mode="json")
        if isinstance(payload, BaseModel)
        else dict(payload)
    )
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = temporary.name
            json.dump(data, temporary, ensure_ascii=False, indent=2)
            temporary.write("\n")
            temporary.flush()
            os.fsync(temporary.fileno())
        os.replace(temporary_path, path)
        _fsync_directory(path.parent)
    finally:
        if temporary_path is not None and os.path.exists(temporary_path):
            os.unlink(temporary_path)


class FrozenTestLedger:
    """A single-file append-only claim ledger with explicit recovery semantics."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock_path = path.with_name(f".{path.name}.lock")
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def claim(
        self,
        *,
        fingerprint: str,
        case_id: str,
        recover_interrupted: bool = False,
        allow_transient_retry: bool = False,
        stage: str = "pasa-frozen-test",
    ) -> int:
        now = _now()
        with self._locked():
            events = self._events_unlocked()
            previous = _latest_state(events, fingerprint)
            interruptions = [
                event
                for event in events
                if event.get("fingerprint") == fingerprint
                and event.get("status") == "interrupted"
            ]
            if previous is not None:
                if previous.get("status") == "completed":
                    raise ValueError(f"fingerprint already completed: {fingerprint}")
                if previous.get("status") == "started":
                    if not recover_interrupted:
                        raise ValueError(f"active claim requires interrupted recovery: {fingerprint}")
                    if interruptions:
                        raise ValueError(f"interrupted recovery already used: {fingerprint}")
                    self._append_unlocked(
                        {
                            "event": "interrupted",
                            "fingerprint": fingerprint,
                            "case_id": case_id,
                            "attempt_number": int(previous["attempt_number"]),
                            "status": "interrupted",
                            "started_at": previous["started_at"],
                            "finished_at": now,
                            "failure_code": "PROCESS_INTERRUPTED",
                            "usage_known": False,
                            "total_tokens": 0,
                            "retryable": True,
                        }
                    )
                elif previous.get("status") == "interrupted":
                    if not recover_interrupted or len(interruptions) != 1:
                        raise ValueError(f"interrupted recovery already used: {fingerprint}")
                elif previous.get("status") == "failed":
                    if not allow_transient_retry or not _is_transient_failure(previous):
                        raise ValueError(f"failed fingerprint is not retryable: {fingerprint}")
                    if int(previous.get("attempt_number", 1)) >= 2:
                        raise ValueError(f"transient recovery already used: {fingerprint}")
                if previous.get("case_id") != case_id:
                    raise ValueError(f"fingerprint case mismatch: {fingerprint}")
                attempt_number = int(previous["attempt_number"]) + 1
            else:
                attempt_number = 1
            self._append_unlocked(
                {
                    "event": "started",
                    "stage": stage,
                    "fingerprint": fingerprint,
                    "case_id": case_id,
                    "attempt_number": attempt_number,
                    "status": "started",
                    "started_at": now,
                    "finished_at": None,
                    "retryable": False,
                }
            )
            return attempt_number

    def finalize(
        self,
        *,
        fingerprint: str,
        attempt_number: int,
        status: Literal["completed", "failed", "interrupted"],
        case_id: str | None = None,
        failure_code: str | None = None,
        total_tokens: int = 0,
        usage_known: bool = True,
        elapsed_ms: int = 0,
        response_sha256: str | None = None,
        canonical_record_sha256: str | None = None,
        retryable: bool = False,
    ) -> None:
        if status == "completed" and failure_code is not None:
            raise ValueError("completed ledger events cannot have a failure code")
        with self._locked():
            events = self._events_unlocked()
            previous = _latest_state(events, fingerprint)
            if previous is None or previous.get("status") != "started":
                raise ValueError(f"cannot finalize an unclaimed fingerprint: {fingerprint}")
            if int(previous["attempt_number"]) != attempt_number:
                raise ValueError(f"attempt number mismatch: {fingerprint}")
            if case_id is not None and previous.get("case_id") != case_id:
                raise ValueError(f"fingerprint case mismatch: {fingerprint}")
            self._append_unlocked(
                {
                    "event": status,
                    "fingerprint": fingerprint,
                    "case_id": previous["case_id"],
                    "attempt_number": attempt_number,
                    "status": status,
                    "started_at": previous["started_at"],
                    "finished_at": _now(),
                    "failure_code": failure_code,
                    "total_tokens": total_tokens,
                    "usage_known": usage_known,
                    "elapsed_ms": elapsed_ms,
                    "response_sha256": response_sha256,
                    "canonical_record_sha256": canonical_record_sha256,
                    "retryable": retryable,
                }
            )

    def completed_fingerprints(self) -> set[str]:
        events = self.events()
        states = _last_states(events)
        return {
            fingerprint
            for fingerprint, event in states.items()
            if event.get("status") == "completed"
        }

    def usage(self) -> dict[str, int]:
        events = self.events()
        states = _last_states(events)
        attempts = sum(event.get("status") == "started" for event in events)
        token_charge = 0
        unknown_usage_attempts = 0
        for event in states.values():
            status = event.get("status")
            if status == "completed":
                if event.get("usage_known", True):
                    token_charge += int(event.get("total_tokens", 0))
                else:
                    token_charge += UNKNOWN_USAGE_TOKEN_RESERVE
                    unknown_usage_attempts += 1
            elif status in {"failed", "interrupted", "started"}:
                if event.get("usage_known", False):
                    token_charge += int(event.get("total_tokens", 0))
                else:
                    token_charge += UNKNOWN_USAGE_TOKEN_RESERVE
                    unknown_usage_attempts += 1
        return {
            "attempts": int(attempts),
            "token_charge": int(token_charge),
            "active": sum(event.get("status") == "started" for event in states.values()),
            "retries": sum(
                event.get("status") == "started" and int(event.get("attempt_number", 1)) > 1
                for event in events
            ),
            "unknown_usage_attempts": int(unknown_usage_attempts),
        }

    def recoverable_interrupted(self, fingerprint: str) -> bool:
        events = self.events()
        latest = _latest_state(events, fingerprint)
        interruptions = [
            event
            for event in events
            if event.get("fingerprint") == fingerprint
            and event.get("status") == "interrupted"
        ]
        return bool(
            latest
            and (
                (latest.get("status") == "started" and len(interruptions) == 0)
                or (latest.get("status") == "interrupted" and len(interruptions) == 1)
            )
        )

    def events(self) -> tuple[dict[str, object], ...]:
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_SH)
            try:
                return self._events()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        with self.lock_path.open("a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _events(self) -> tuple[dict[str, object], ...]:
        if not self.path.is_file():
            return ()
        return tuple(
            json.loads(line)
            for line in self.path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )

    def _events_unlocked(self) -> tuple[dict[str, object], ...]:
        return self._events()

    def _append_unlocked(self, event: dict[str, object]) -> None:
        with self.path.open("a", encoding="utf-8") as ledger_file:
            ledger_file.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
            ledger_file.flush()
            os.fsync(ledger_file.fileno())


def record_sha256(record: FrozenTestCaseRecord) -> str:
    return hashlib.sha256(record.model_dump_json().encode()).hexdigest()


def _is_transient_failure(event: Mapping[str, object]) -> bool:
    return bool(event.get("retryable")) or str(event.get("failure_code")) in TRANSIENT_FAILURE_CODES


def _latest_state(
    events: tuple[dict[str, object], ...],
    fingerprint: str,
) -> dict[str, object] | None:
    latest = None
    for event in events:
        if event.get("fingerprint") == fingerprint:
            latest = event
    return latest


def _last_states(events: tuple[dict[str, object], ...]) -> dict[str, dict[str, object]]:
    states: dict[str, dict[str, object]] = {}
    for event in events:
        states[str(event["fingerprint"])] = event
    return states


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
