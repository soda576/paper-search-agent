"""Async job queue for research work: persistence, cancellation and interruption.

One research job runs at a time in this process; anything else submitted while a
job is in flight stays QUEUED. Job state and result are written in a single
transaction so a refresh can never show "finished" without a result.
"""

import asyncio
import json
import re
from collections.abc import Awaitable, Callable
from uuid import UUID, uuid4

from pydantic import BaseModel, ValidationError

from paper_search.research.budget import BudgetExhausted, BudgetLedger, JobCancelled, JobContext
from paper_search.research.models import (
    TERMINAL_JOB_STATES,
    EventKind,
    EvidenceAnswer,
    JobKind,
    JobState,
    ReportRead,
    ResearchBudget,
    ResearchJobRead,
    ResearchRunRead,
    ResearchState,
    utcnow,
)
from paper_search.research.repository import ResearchRepository, redact_audit


class JobCancelledError(RuntimeError):
    pass


JobRunner = Callable[[JobContext, ResearchJobRead], Awaitable[tuple[BaseModel | None, str | None]]]


class JobService:
    def __init__(
        self,
        repository: ResearchRepository,
        *,
        default_budget: ResearchBudget | None = None,
    ) -> None:
        self.repository = repository
        self.default_budget = default_budget or ResearchBudget()
        self._tasks: dict[UUID, asyncio.Task[None]] = {}
        self._cancel: dict[UUID, bool] = {}
        self._handlers: dict[JobKind, JobRunner] = {}
        self._pump: asyncio.Event | None = None

    def register(self, kind: JobKind, runner: JobRunner) -> None:
        self._handlers[kind] = runner

    def interrupt_stale(self) -> int:
        """Called once at startup so leftover jobs do not look like they are running."""
        return self.repository.interrupt_stale_jobs()

    # ------------------------------------------------------------------
    # submission
    # ------------------------------------------------------------------
    def submit(
        self,
        kind: JobKind,
        payload: BaseModel | dict,
        *,
        budget: ResearchBudget | None = None,
    ) -> ResearchJobRead:
        body = payload if isinstance(payload, dict) else payload.model_dump(mode="json")
        if budget is not None:
            # Persist the override so `_run` can pick it up; otherwise the caller's
            # budget was silently ignored and the default applied instead.
            body = {**body, "budget": budget.model_dump(mode="json")}
        job = ResearchJobRead(
            id=uuid4(),
            kind=kind,
            state=JobState.QUEUED,
            created_at=utcnow(),
            updated_at=utcnow(),
        )
        self.repository.save_job(job, input_payload=body)
        self._cancel[job.id] = False
        self._start_pending()
        return job

    def _start_pending(self) -> None:
        """Start the queued job if nothing else is in flight."""
        if self._tasks and any(not task.done() for task in self._tasks.values()):
            return
        pending = self.repository.active_job()
        if pending is None or pending.state is not JobState.QUEUED:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # No loop yet (e.g. submitted during app construction). The job stays
            # QUEUED and is picked up on the next submission or by `drain`.
            return
        task = loop.create_task(self._run(pending.id))
        self._tasks[pending.id] = task
        def finished(_task):
            self._tasks.pop(pending.id, None)
            self._start_pending()
        task.add_done_callback(finished)

    def get(self, job_id: UUID) -> ResearchJobRead | None:
        return self.repository.job(job_id)

    def get_running_job(self) -> ResearchJobRead | None:
        """The job currently occupying the single research slot, if any.

        One job runs at a time; a second concurrent run must be refused rather
        than interleaved. A job this process started but has not finished counts.
        """
        for job_id, task in list(self._tasks.items()):
            if not task.done():
                job = self.repository.job(job_id)
                if job is not None:
                    return job
        return self.repository.active_job()

    def result(self, job_id: UUID) -> tuple[str, BaseModel] | None:
        """Return (kind, typed result) once the job produced one."""
        job = self.repository.job(job_id)
        if job is None or job.state not in TERMINAL_JOB_STATES:
            return None
        payload = self.repository.load_result(job_id)
        if payload is None:
            return None
        kind, data = payload
        schema = result_schemas().get(kind)
        if schema is None:  # pragma: no cover - all kinds are registered
            return None
        return kind, schema.model_validate(data)

    def cancel(self, job_id: UUID) -> ResearchJobRead:
        """Idempotent: cancelling a terminal job returns it unchanged."""
        job = self.repository.job(job_id)
        if job is None:
            raise LookupError(f"unknown job {job_id}")
        if job.state in TERMINAL_JOB_STATES:
            return job
        self._cancel[job_id] = True
        cancelled = job.model_copy(
            update={"state": JobState.CANCELLED, "updated_at": utcnow()}
        )
        self.repository.save_job(cancelled)
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return cancelled

    def is_cancelled(self, job_id: UUID) -> bool:
        if self._cancel.get(job_id):
            return True
        # Also honour a cancel that arrived through another path.
        return self.repository.cancel_requested(job_id)

    # ------------------------------------------------------------------
    # execution
    # ------------------------------------------------------------------
    async def _run(self, job_id: UUID) -> None:
        runner = self._handlers.get(self.repository.job(job_id).kind)  # type: ignore[union-attr]
        job = self.repository.job(job_id)
        if job is None:
            return
        if runner is None:
            self._finish(
                job.model_copy(
                    update={
                        "state": JobState.FAILED,
                        "error_code": "NO_HANDLER",
                        "updated_at": utcnow(),
                    }
                )
            )
            return

        budget = self.default_budget
        stored = self.repository.job_input(job_id)
        if stored and stored.get("budget"):
            try:
                budget = ResearchBudget.model_validate(stored["budget"])
            except ValidationError:
                # A malformed override must not silently widen the budget; fall
                # back to the default, which is the documented ceiling.
                budget = self.default_budget
        ledger = BudgetLedger(budget)
        running = job.model_copy(update={"state": JobState.RUNNING, "updated_at": utcnow()})
        self.repository.save_job(running)
        self.repository.append_event(job_id, EventKind.STARTED, {"kind": str(job.kind)})
        ctx = JobContext(
            job_id=job_id,
            ledger=ledger,
            deadline=ledger.now() + budget.max_elapsed_ms / 1000,
            cancel_requested=lambda: self.is_cancelled(job_id),
        )
        try:
            result, stop_reason = await runner(ctx, running)
        except (JobCancelled, asyncio.CancelledError):
            self._finish(
                running.model_copy(
                    update={
                        "state": JobState.CANCELLED,
                        "stop_reason": "CANCELLED",
                        "usage": ledger.terminal_snapshot(),
                        "updated_at": utcnow(),
                    }
                )
            )
            self._start_pending()
            return
        except BudgetExhausted as error:
            self._finish(
                running.model_copy(
                    update={
                        "state": JobState.BUDGET_EXHAUSTED,
                        "stop_reason": f"BUDGET_EXHAUSTED:{error.kind}",
                        "usage": ledger.terminal_snapshot(),
                        "updated_at": utcnow(),
                    }
                ),
                result=None,
                event_kind=EventKind.FINISHED,
            )
            self._start_pending()
            return
        except LookupError as error:
            self._finish(
                running.model_copy(
                    update={
                        "state": JobState.FAILED,
                        "error_code": "NOT_FOUND",
                        "stop_reason": "NOT_FOUND",
                        "usage": ledger.terminal_snapshot(),
                        "updated_at": utcnow(),
                    }
                ),
                error_detail=str(error),
            )
            self._start_pending()
            return
        except ValueError as error:
            # Includes the tool services' validation codes (e.g. scope limits).
            prefix = str(error).split(":", 1)[0]
            code = prefix if re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", prefix) else "INVALID_INPUT"
            self._finish(
                running.model_copy(
                    update={
                        "state": JobState.FAILED,
                        "error_code": code,
                        "stop_reason": code,
                        "usage": ledger.terminal_snapshot(),
                        "updated_at": utcnow(),
                    }
                ),
                error_detail=str(error),
            )
            self._start_pending()
            return
        except Exception as error:
            code = re.sub(r"[^A-Z0-9_]", "_", type(error).__name__.upper())[:40]
            self._finish(
                running.model_copy(
                    update={
                        "state": JobState.FAILED,
                        "error_code": code,
                        "stop_reason": code,
                        "usage": ledger.terminal_snapshot(),
                        "updated_at": utcnow(),
                    }
                ),
                error_detail=str(error),
            )
            self._start_pending()
            return

        if isinstance(result, EvidenceAnswer) and result.failure:
            if result.failure.category != "NO_EVIDENCE":
                stop_reason = result.failure.code
        usage = ledger.terminal_snapshot()
        final = running.model_copy(
            update={
                # A research run carries its own terminal state (it may be waiting
                # on material or only partly answered). Never overwrite it with a
                # blanket COMPLETED just because a result object exists.
                "state": self._result_state(result, stop_reason),
                "stop_reason": stop_reason,
                "usage": usage,
                "updated_at": utcnow(),
            }
        )
        self._finish(final, result=result)
        self._start_pending()

    @staticmethod
    def _result_state(result: BaseModel | None, stop_reason: str | None) -> JobState:
        """Adopt the result's own terminal state when it declares one."""
        # A budget stop is visible even when there is no result object at all;
        # checking it after `result is None` would hide the exhaustion.
        if stop_reason and stop_reason.startswith("BUDGET_EXHAUSTED"):
            return JobState.BUDGET_EXHAUSTED
        if isinstance(result, EvidenceAnswer) and result.failure:
            failure_states = {
                "MODEL": JobState.FAILED,
                "RETRIEVAL": JobState.FAILED,
                "CANCELLED": JobState.CANCELLED,
                "BUDGET": JobState.BUDGET_EXHAUSTED,
            }
            if result.failure.category in failure_states:
                return failure_states[result.failure.category]
        declared = getattr(result, "state", None)
        if isinstance(declared, JobState):
            return declared
        if declared is not None:
            try:
                return JobState(str(declared))
            except ValueError:
                pass
        if result is None:
            return JobState.PARTIAL
        return JobState.COMPLETED

    def _finish(
        self,
        job: ResearchJobRead,
        *,
        result: BaseModel | None = None,
        event_kind: EventKind | None = None,
        error_detail: str | None = None,
    ) -> None:
        # The FINISHED event and the terminal state land in the same transaction
        # as the result, so a refresh never shows completion without a result.
        with self.repository.transaction() as connection:
            # Use the already-settled terminal snapshot, including report usage,
            # for every persisted view. Rendering is local and makes no calls.
            row = connection.execute(
                "SELECT input_json FROM research_jobs WHERE id = ?", (str(job.id),)
            ).fetchone()
            payload = json.loads(row["input_json"]) if row and row["input_json"] else {}
            if result is not None and payload.pop("checkpoint", None):
                connection.execute("UPDATE research_jobs SET input_json = ? WHERE id = ?",
                                   (json.dumps(payload), str(job.id)))
            if job.kind == JobKind.DIALOG and result is not None and (
                job.state == JobState.COMPLETED or (
                    job.state == JobState.PARTIAL and payload.get("allow_abstracts")
                    and result.only_abstract_gaps()
                )
            ):
                # Commit the checked manuscript and its successor together, even with the UI closed.
                stage = payload.get("stage", 0) + 1
                if stage < len(payload.get("sequence", [])):
                    successor = ResearchJobRead(id=uuid4(), kind=job.kind, state=JobState.QUEUED)
                    self.repository.insert_job(connection, successor, {
                        **payload, "parent_id": str(job.id), "stage": stage,
                    })
            if "state" in payload:
                from paper_search.research.reports import render_markdown

                state = ResearchState.model_validate(payload["state"])
                state.usage = job.usage.model_copy(deep=True)
                payload["state"] = state.model_dump(mode="json")
                connection.execute("UPDATE research_jobs SET input_json = ? WHERE id = ?",
                                   (json.dumps(payload), str(job.id)))
                for report_row in connection.execute(
                    "SELECT id,report_json FROM reports WHERE job_id = ?", (str(job.id),)
                ).fetchall():
                    report = ReportRead.model_validate_json(report_row["report_json"])
                    report.markdown = render_markdown(report, state)
                    connection.execute("UPDATE reports SET report_json = ?, markdown = ? WHERE id = ?",
                                       (report.model_dump_json(), report.markdown, report_row["id"]))
            if isinstance(result, ResearchRunRead):
                result = result.model_copy(update={"usage": job.usage.model_copy(deep=True)})
            connection.execute(
                """
                UPDATE research_jobs SET
                    state = ?, result_json = ?, error_code = ?, stop_reason = ?,
                    budget_json = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    str(job.state),
                    result.model_dump_json() if result is not None else None,
                    job.error_code,
                    job.stop_reason,
                    job.usage.model_dump_json(),
                    job.updated_at.isoformat(),
                    str(job.id),
                ),
            )
            row = connection.execute(
                "SELECT COALESCE(MAX(seq), -1) AS seq FROM research_events WHERE job_id = ?",
                (str(job.id),),
            ).fetchone()
            payload = {
                "state": str(job.state),
                "stop_reason": job.stop_reason,
                "error_code": job.error_code,
            }
            if error_detail is not None:
                payload["failure"] = redact_audit({
                    "code": job.error_code, "detail": error_detail,
                })
            # Sequences start at 0, matching `append_event`.
            seq = int(row["seq"]) + 1
            connection.execute(
                """
                INSERT INTO research_events (job_id, seq, kind, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    str(job.id),
                    seq,
                    str(event_kind or EventKind.FINISHED),
                    json.dumps(payload),
                    job.updated_at.isoformat(),
                ),
            )

    async def drain(self, timeout: float = 30.0) -> None:
        """Wait for in-flight jobs. Used by tests and by graceful shutdown."""
        deadline = asyncio.get_running_loop().time() + timeout
        while pending := [task for task in self._tasks.values() if not task.done()]:
            remaining = deadline - asyncio.get_running_loop().time()
            if remaining <= 0:
                break
            await asyncio.wait(pending, timeout=remaining)


_RESULT_SCHEMAS: dict[str, type[BaseModel]] = {}


def result_schemas() -> dict[str, type[BaseModel]]:
    """Map job kind -> the Pydantic type of its result payload."""
    global _RESULT_SCHEMAS
    if not _RESULT_SCHEMAS:
        from paper_search.research.dialog import StudyResult
        from paper_search.research.models import (
            ComparisonRead,
            DocumentRead,
            EvidenceAnswer,
            ResearchPlan,
            ResearchRunRead,
        )

        _RESULT_SCHEMAS = {
            str(JobKind.DIALOG): StudyResult,
            str(JobKind.IMPORT): DocumentRead,
            str(JobKind.INGEST): DocumentRead,
            str(JobKind.QA): EvidenceAnswer,
            str(JobKind.COMPARE): ComparisonRead,
            str(JobKind.PLAN): ResearchPlan,
            str(JobKind.RESEARCH): ResearchRunRead,
        }
    return _RESULT_SCHEMAS
