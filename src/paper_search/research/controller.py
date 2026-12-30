"""The research controller: decide, act, observe, stop.

This is a real loop, not a fixed workflow. Each turn the controller reads the
goal, the plan, the evidence collected so far, the open gaps and the remaining
budget, asks the model for one typed decision, validates that decision's arguments
in code, and dispatches it. The next turn therefore depends on what actually
happened: with evidence it answers, without evidence it looks for more or waits
for material, and it stops when nothing new arrives or the budget runs out.

Corrections reuse the corrective-routing idea from
`rag_tutorials/corrective_rag/corrective_rag.py`: when the body evidence does not
support a task, at most `max_corrections` extra retrieval rounds are allowed,
counted against the same shared budget. That reference's web-search fallback is
not used to substitute for paper facts.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field, replace
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ValidationError

from paper_search.research.budget import (
    BudgetExhausted,
    JobCancelled,
    JobContext,
)
from paper_search.research.completion import requires_completion_review
from paper_search.research.models import (
    AnswerRequirement,
    DocumentScope,
    EventKind,
    JobState,
    PlanTask,
    PlanTaskState,
    ResearchAction,
    ResearchDecision,
    ResearchPlan,
    ResearchRunRead,
    ResearchState,
    ToolObservation,
    ToolOutcome,
)
from paper_search.research.providers import ProviderFailed, ProviderUnavailable, ResearchModel
from paper_search.research.repository import ResearchRepository, redact_audit
from paper_search.research.tools import ResearchTools, ToolArgumentError, refresh_paper_state

MAX_CONSECUTIVE_DRY_STEPS = 2
# Only the most recent tool results are shown to the model, so the prompt cannot
# grow without bound over a long run.
MAX_OBSERVATIONS = 4
MAX_OBSERVATION_PASSAGES = 4
MAX_OBSERVATION_PASSAGE_CHARS = 1400
MAX_OBSERVATION_CANDIDATES = 6
MAX_OBSERVATION_CANDIDATE_CHARS = 160

# The per-tool argument contract. A generic `args: dict` in the decision schema
# is not enough: the model must know which keys each action accepts.
TOOL_CONTRACTS = """
Tool argument contracts (use exactly these keys):
- SEARCH_PAPERS: {"query": str, "limit": int 1..20}
- EXPAND_REFERENCES: {"paper_id": str}  # must be a candidate listed below
- IMPORT_DOCUMENT: {"paper_id": str, "source_url": str}
- RETRIEVE_PASSAGES: {"query": str, "paper_id": optional uuid within pinned scope,
  "requirement_ids": optional [str] max 3}
  Target paper_id when a mixed retrieval omits the paper you need; a title in query is not a scope filter.
- ANSWER_QUESTION: {"question": str}
- COMPARE_PAPERS: {}
- SAVE_NOTE: {"text": str, "citation_ids": [str]}
- WRITE_REPORT: {}
- STOP: {}
""".strip()

DECISION_INSTRUCTIONS = """
You choose the single next action for a research task.
ANSWER_QUESTION and COMPARE_PAPERS read the full cached chunks and their neighboring
context, then check unanswered parts. Use them to assess the evidence after one
or two retrievals; do not wait for every fact to appear in an excerpt before
calling them. Further retrieval should address a concrete gap returned by those tools.

Rules:
1. Answer from evidence you already have. Do not search again if the passages
   already support the question.
2. Search or expand references only when a specific gap blocks the next step.
3. If a needed paper has no full text, request the document and stop; do not guess
   its contents.
4. Stop when no new evidence is obtainable or the budget cannot fund another step.
5. Keep the reason under 160 characters and state the concrete observation that
   drove this action.
6. Base the decision on the observations below: they are what the previous step
   actually returned.
7. For an old task without answer_requirements, supply at most 8 minimal requirements
   in this same decision (id, description, selected paper_ids, neutral search_query).
   Put negative instructions in answer_constraints; never create a goal from a prohibition.
8. A partial comparison is evidence, not a complete answer. Use ANSWER_QUESTION
   to address the full question and its listed gaps rather than repeat the table.
""".strip()


class DecisionDraft(BaseModel):
    answer_requirements: list[AnswerRequirement] = Field(default_factory=list, max_length=8)
    answer_constraints: list[str] = Field(default_factory=list, max_length=8)
    action: ResearchAction
    task_id: UUID | None = None
    args: dict = Field(default_factory=dict)
    reason: str = ""


# One extra repair after the first malformed decision. It is funded from the
# shared correction budget, so a run that has already spent its corrections
# cannot retry. Two is the hard ceiling even when the budget would allow more,
# because a model that cannot produce a valid decision once will not produce one
# on the fifth try either.
MAX_DECISION_REPAIRS = 1

# Field values are echoed back to the model so it can see what it wrote. They
# are model-authored and bounded, never credentials or document text.
_MAX_ECHOED_VALUE = 120


def validated_decision(draft: object) -> tuple[DecisionDraft | None, str]:
    """Return (usable draft, failure detail).

    A draft built with `model_construct` passes `isinstance` while its declared
    constraints were never checked, so the fields are validated explicitly
    here. The detail is small on purpose: type, field path and the concrete
    constraint, which is all the model needs to repair the answer.
    """
    if draft is None:
        return None, "模型返回空决策"
    if isinstance(draft, DecisionDraft):
        payload = draft.model_dump()
    elif isinstance(draft, dict):
        payload = draft
    else:
        return None, f"模型返回了 {type(draft).__name__}，不是决策对象"
    try:
        return DecisionDraft.model_validate(payload), ""
    except ValidationError as error:
        return None, _summarise_validation_error(error)


def describe_decision_failure(draft: object) -> str:
    """Describe why `draft` is not a usable `DecisionDraft`."""
    return validated_decision(draft)[1]


def _summarise_validation_error(error: ValidationError) -> str:
    parts: list[str] = []
    for item in error.errors()[:3]:
        location = ".".join(str(piece) for piece in item.get("loc", ())) or "(root)"
        kind = item.get("type", "invalid")
        message = str(item.get("msg", ""))[:120]
        parts.append(f"{location}: {kind} - {message}")
    return "; ".join(parts) or "字段校验失败"


def _is_recoverable_decision_error(draft: object) -> bool:
    """Whether a repair is worth one more call.

    A field that failed validation is something the model can fix when told
    what was wrong. An output that is not decision-shaped at all is a provider
    problem, and retrying would just nest loops on the same failure.
    """
    if draft is None:
        return True
    if isinstance(draft, (DecisionDraft, dict)):
        usable, _detail = validated_decision(draft)
        return usable is None
    return False


def build_decision_repair_prompt(detail: str, attempt: int) -> str:
    """The correction message: what failed, and the contract to satisfy.

    Only recovery information goes here. The original reasoning and any long
    body stay in the audit record, so the prompt stays bounded.
    """
    valid_actions = ", ".join(action.value for action in ResearchAction)
    return (
        f"Your previous answer could not be used (attempt {attempt}).\n"
        f"Validation reported: {detail}\n\n"
        "Return one JSON object with exactly these fields:\n"
        '  {"action": "<one of the actions below>", "task_id": "<uuid or null>",'
        ' "args": {}, "reason": "<at most 160 characters>"}\n'
        f"Valid actions: {valid_actions}.\n"
        "Keep `reason` under 160 characters. Do not add extra fields, prose or "
        "code fences. Do not repeat the previous invalid answer."
    )



class ResearchController:
    def __init__(
        self,
        repository: ResearchRepository,
        tools: ResearchTools,
        model: ResearchModel | None,
    ) -> None:
        # Why the last decision could not be produced, if it could not.
        self._last_decision_failure: str | None = None
        self.repository = repository
        self.tools = tools
        self.model = model

    # ------------------------------------------------------------------
    # entry point
    # ------------------------------------------------------------------
    async def run(
        self, job_id: UUID, ctx: JobContext, state: ResearchState
    ) -> tuple[ResearchRunRead, str]:
        try:
            result, reason = await self._run(job_id, ctx, state)
        except BudgetExhausted as error:
            if error.kind == "TIME":
                state.missing_evidence.append("研究时间预算耗尽，保留已有证据，未完成部分尚待回答")
                state.usage = ctx.ledger.snapshot()
                self.repository.save_state(state)
            raise
        finally:
            # A cancelled/timed-out tool must not leave an active sub-task on disk.
            self._finalize_running_tasks(state)
            state.usage = ctx.ledger.terminal_snapshot()
            self.repository.save_state(state)
        result.usage = state.usage
        return result, reason

    def _finalize_running_tasks(self, state: ResearchState) -> None:
        attempted = set(state.task_action_counts)
        attempted.update(str(e.payload.get("task_id")) for e in
                         self.repository.events(state.job_id, limit=10000)
                         if e.kind is EventKind.TOOL_STARTED)
        active = [task for task in state.plan.tasks if task.state is PlanTaskState.RUNNING
                  or (task.state is PlanTaskState.PENDING and str(task.id) in attempted)]
        if active:
            for task in active:
                task.state = PlanTaskState.PARTIAL
            self.repository.save_state(state)

    async def _run(
        self, job_id: UUID, ctx: JobContext, state: ResearchState
    ) -> tuple[ResearchRunRead, str]:
        self.repository.append_event(
            job_id,
            EventKind.PLAN_UPDATED,
            {
                "tasks": [task.model_dump(mode="json") for task in state.plan.tasks],
                "revision": state.plan.revision,
            },
        )
        ctx.require_time()
        # Reserve the report allowance up front so a report is always affordable.
        ctx.ledger.hold_report_allowance(2000, 3000, 1)

        dry_steps = 0
        dry_tasks = set()
        turn_task_id = None
        turn_steps = 0
        turn_limit = 0
        stop_reason: str | None = None

        while True:
            ctx.require_time()
            task = self._next_task(state)
            if task is None:
                stop_reason = "VERIFICATION_PENDING" if any(
                    r.get("verification_errors") for r in state.task_completion_reviews.values()
                ) else "PLAN_COMPLETE"
                break

            if task.id != turn_task_id:
                turn_task_id, turn_steps = task.id, 0
                pending = len(state.task_turn_order)
                available = ctx.ledger.breakdown()["actions"]["available"]
                turn_limit = max(1, (available + max(1, pending) - 1) // max(1, pending))
                dry_steps = 0

            stop_reason = self._budget_stop_reason(ctx)
            if stop_reason:
                self.repository.append_event(job_id, EventKind.GAP_FOUND, {"reason": stop_reason})
                break
            self._last_decision_failure = None
            decision = await self._decide(state, task, ctx)
            if decision is None:
                if self._last_decision_failure == "BUDGET:TIME":
                    raise BudgetExhausted("TIME")
                # Say why the loop ended. `NO_DECISION` on its own is
                # indistinguishable from a provider failure, which made real
                # runs impossible to diagnose from the stop reason alone.
                stop_reason = self._last_decision_failure or "NO_DECISION"
                state.missing_evidence.append("模型没有给出可执行的下一步")
                break
            if decision.action is ResearchAction.STOP:
                # The stop reason is a machine-readable code, because this field
                # is what runs are grouped and counted by. A real run reported
                # "No full text for the listed paper, no verified evidence, and
                # 0 action budget remains" here, which no aggregation can count.
                # The model's own words are still recorded — in the event log
                # and in the missing evidence — so nothing is lost.
                stop_reason = "MODEL_STOPPED"
                note = decision.reason or ""
                if note and note not in state.missing_evidence:
                    state.missing_evidence.append(note)
                self.repository.append_event(
                    job_id,
                    EventKind.GAP_FOUND,
                    {"reason": stop_reason, "model_reason": note},
                )
                break

            self.repository.append_event(
                job_id,
                EventKind.TOOL_STARTED,
                {
                    "action": str(decision.action),
                    "task_id": str(task.id),
                    "question": task.question,
                    "reason": decision.reason,
                    "args": _safe_args(decision.args),
                },
            )
            task.state = PlanTaskState.RUNNING
            key = str(task.id)
            state.task_action_counts[key] = state.task_action_counts.get(key, 0) + 1
            self.repository.save_state(state)
            try:
                outcome = await self.tools.execute(decision, state, ctx)
            except BudgetExhausted as error:
                if error.kind == "TIME":
                    raise
                # The tool could not start because the budget is gone. Stop with
                # what has already been verified instead of failing the run.
                stop_reason = f"BUDGET_EXHAUSTED:{error.kind}"
                state.missing_evidence.append(f"研究预算不足，未完成：{task.question}")
                self.repository.append_event(
                    job_id,
                    EventKind.TOOL_FAILED,
                    {"action": str(decision.action), "reason": stop_reason},
                )
                break
            except ToolArgumentError as error:
                # A malformed decision is a correction, not a silent pass.
                state.corrections_used += 1
                task.state = PlanTaskState.PENDING
                state.missing_evidence.append(f"动作参数无效：{error.message}")
                self.repository.append_event(
                    job_id, EventKind.TOOL_FAILED, {"reason": error.message}
                )
                if state.corrections_used > ctx.ledger.budget.max_corrections:
                    stop_reason = "TOO_MANY_CORRECTIONS"
                    break
                continue

            state.usage = ctx.ledger.snapshot()
            self._record(job_id, decision, outcome, state)
            progressed = self._apply_outcome(task, outcome, state)
            turn_steps += 1
            unfinished = task.state in (PlanTaskState.PENDING, PlanTaskState.PARTIAL)
            rotate = unfinished and turn_steps >= turn_limit
            if progressed:
                dry_steps = 0
                dry_tasks.discard(str(task.id))
            else:
                dry_steps += 1
                if unfinished and dry_steps >= MAX_CONSECUTIVE_DRY_STEPS:
                    task.state = PlanTaskState.PARTIAL
                    dry_tasks.add(str(task.id))
                    rotate = True
                    note = f"连续未取得新证据：{task.question}"
                    if note not in state.missing_evidence:
                        state.missing_evidence.append(note)
            if rotate:
                task.state = PlanTaskState.PARTIAL
                key = str(task.id)
                state.task_turn_order = [k for k in state.task_turn_order if k != key] + [key]
                turn_task_id = None
                self.repository.append_event(job_id, EventKind.GAP_FOUND, {
                    "task_id": key, "reason": "TASK_TURN_LIMIT",
                })
            self.repository.save_state(state)
            eligible = {str(t.id) for t in state.plan.tasks if t.selected
                        and t.state in (PlanTaskState.PENDING, PlanTaskState.PARTIAL)}
            if eligible and eligible.issubset(dry_tasks):
                stop_reason = "NO_NEW_EVIDENCE"
                break

        if stop_reason is None:
            stop_reason = "PLAN_COMPLETE"

        self._finalize_running_tasks(state)

        for task in state.plan.tasks:
            if task.selected and task.state is not PlanTaskState.ANSWERED:
                review = state.task_completion_reviews.get(str(task.id), {})
                pending = review.get("verification_errors") and not review.get("missing_evidence")
                gap = f"完整性核验待完成：{task.question}" if pending else f"未完整回答：{task.question}"
                if gap not in state.missing_evidence:
                    state.missing_evidence.append(gap)

        # Keep the report affordable even after a long run: the allowance held at
        # the start of the job is spent here, so an exhausted budget does not stop
        # the report from being written.
        try:
            if state.report_id:
                # Finalize the already-budgeted report from validated evidence;
                # do not spend its allowance or call its model a second time.
                report = await self.tools.reports.write_report(state, ctx, review=False)
                state.report_id = report.id
                outcome = ToolOutcome(status="OK", missing_evidence=report.missing_evidence)
            else:
                ctx.require_time()
                outcome = await self._write_report(state, ctx)
        except JobCancelled:
            raise
        except BudgetExhausted as error:
            if error.kind == "TIME":
                raise
            # Without budget for the report itself, record the gap rather than
            # pretending a report exists.
            state.missing_evidence.append("预算不足，未能生成研究报告")
            outcome = ToolOutcome(
                status="SKIPPED", message="BUDGET_EXHAUSTED_FOR_REPORT"
            )
        state.usage = ctx.ledger.snapshot()
        self.repository.save_state(state)

        # The report's own gaps are part of the research result: a report that
        # could not answer something must not be reported as a clean completion.
        if outcome.missing_evidence:
            for item in outcome.missing_evidence:
                if item not in state.missing_evidence:
                    state.missing_evidence.append(item)

        answered = [task for task in state.plan.tasks if task.state is PlanTaskState.ANSWERED]
        blocked = [task for task in state.plan.tasks if task.state is PlanTaskState.BLOCKED]
        has_report = state.report_id is not None
        if not has_report:
            final_state = JobState.PARTIAL if answered else JobState.WAITING_INPUT
        elif blocked and not answered:
            # Everything left is waiting on material the user must supply.
            final_state = JobState.WAITING_INPUT
        elif state.missing_evidence or blocked:
            final_state = JobState.PARTIAL
        else:
            final_state = JobState.COMPLETED
        return (
            ResearchRunRead(
                job_id=job_id,
                topic_id=state.topic_id,
                state=final_state,
                plan=state.plan,
                answer_ids=list(state.answer_ids),
                comparison_ids=list(state.comparison_ids),
                report_id=state.report_id,
                missing_evidence=list(state.missing_evidence),
                stop_reason=stop_reason,
                usage=state.usage,
            ),
            stop_reason,
        )

    # ------------------------------------------------------------------
    # decision
    # ------------------------------------------------------------------
    def _next_task(self, state: ResearchState):
        eligible = {str(t.id): t for t in state.plan.tasks if t.selected
                    and t.state in (PlanTaskState.PENDING, PlanTaskState.RUNNING, PlanTaskState.PARTIAL)
                    and not (state.task_completion_reviews.get(str(t.id), {}).get("verification_errors")
                             and not state.task_completion_reviews[str(t.id)].get("missing_evidence"))}
        if not state.task_action_counts:
            for event in self.repository.events(state.job_id, limit=10000):
                if event.kind is EventKind.TOOL_STARTED:
                    key = str(event.payload.get("task_id"))
                    state.task_action_counts[key] = state.task_action_counts.get(key, 0) + 1
        order = [key for key in state.task_turn_order if key in eligible]
        order.extend(key for key in eligible if key not in order)
        # New questions get an initial opportunity before another question's next turn.
        order.sort(key=lambda key: bool(state.task_action_counts.get(key)))
        state.task_turn_order = order
        return eligible[order[0]] if order else None

    async def _decide(
        self, state: ResearchState, task, ctx: JobContext
    ) -> ResearchDecision | None:
        if self.model is None:
            self._last_decision_failure = "MODEL:CHAT_MODEL_NOT_CONFIGURED"
            self.repository.append_event(state.job_id, EventKind.TOOL_FAILED, {
                "action": "DECISION", "code": "CHAT_MODEL_NOT_CONFIGURED", "model_called": False,
            })
            return None
        if (
            task and task.report_section and task.retrieval_hint
            and not state.task_action_counts.get(str(task.id))
        ):
            return ResearchDecision(
                action=ResearchAction.ANSWER_QUESTION, task_id=task.id,
                args={"question": task.question},
                reason="按模板先从所选论文提取本节证据",
            )
        refresh_paper_state(self.repository, state)
        state.usage = ctx.ledger.snapshot()
        observation = self._observation(state, task, ctx)
        messages = [
            {"role": "system", "content": DECISION_INSTRUCTIONS},
            {"role": "user", "content": observation},
        ]

        attempt = 0
        generation_id = str(uuid4())
        provider_attempt_ids = []
        repair_reservation = None

        def observe(payload):
            record = {k: v for k, v in payload.items() if k != "output"}
            record.update(job_id=str(state.job_id), question_id=str(task.id) if task else None,
                          generation_id=generation_id, attempt=attempt,
                          parent_attempt_id=provider_attempt_ids[-1] if provider_attempt_ids else None)
            provider_attempt_ids.append(record["attempt_id"])
            self.repository.append_event(state.job_id, EventKind.MODEL_ATTEMPT, redact_audit(record))

        while True:
            attempt += 1
            # The provider owns MODEL billing for its own call; the controller
            # only checks whether a round is affordable before attempting it.
            if not ctx.ledger.can_afford(
                actions=0, model_calls=1, input_tokens=0, output_tokens=0
            ):
                self._last_decision_failure = "BUDGET:MODEL"
                if repair_reservation:
                    ctx.ledger.release(repair_reservation)
                return None
            calls_before = ctx.ledger.snapshot().model_calls
            try:
                ctx.require_time()
                observation = self._observation(state, task, ctx)
                messages[1] = {"role": "user", "content": observation}
                self.repository.append_event(state.job_id, EventKind.DECISION_INPUT, {
                    "task_id": str(task.id) if task else None, "attempt": attempt,
                    "messages": redact_audit(messages), "budget": ctx.ledger.breakdown(),
                    "remaining_ms": ctx.remaining_ms(),
                    "scope": [s.model_dump(mode="json") for s in state.scope],
                })
                call_ctx = replace(ctx, allow_output_recovery=attempt == 1, model_attempt_observer=observe)
                try:
                    result = await self.model.generate(messages, DecisionDraft, call_ctx)
                finally:
                    if repair_reservation:
                        if ctx.ledger.snapshot().model_calls > calls_before:
                            ctx.ledger.settle(repair_reservation)
                        else:
                            ctx.ledger.release(repair_reservation)
                        repair_reservation = None
            except ProviderUnavailable as error:
                self._last_decision_failure = f"MODEL:{error.code}"
                self.repository.append_event(state.job_id, EventKind.TOOL_FAILED, {
                    "action": "DECISION", "code": error.code, "model_called": False,
                })
                return None
            except ProviderFailed as error:
                # The real reason has to reach the caller: a truncated decision
                # and a genuine "the model had no next step" both used to
                # arrive as `None`, so the run reported NO_DECISION and stopped
                # as if the model had simply declined to continue.
                #
                # A schema mismatch is different: the model wrote valid JSON
                # that the draft rejects, and the provider carried the decoded
                # payload along with the error. That is exactly what the repair
                # path exists for, so it falls through to a repair instead of
                # ending the run on the first malformed answer.
                #
                # A truncation is already retried once inside the provider with
                # a larger budget; retrying it here as well would nest two retry
                # loops on the same failure, so it is reported instead.
                code = getattr(error, "code", "FAILED")
                decoded = getattr(error, "decoded", None)
                if code in ("MODEL_OUTPUT_INVALID", "MODEL_OUTPUT_NOT_JSON"):
                    detail = error.detail or describe_decision_failure(decoded)
                    self._last_decision_failure = (
                        "MODEL_OUTPUT_INVALID" if code == "MODEL_OUTPUT_INVALID" else f"MODEL:{code}"
                    )
                    recoverable = not error.recovery_used
                    self.repository.append_event(
                        state.job_id,
                        EventKind.TOOL_FAILED,
                        {
                            "action": "DECISION",
                            "attempt": attempt,
                            "recoverable": recoverable,
                            "reason": detail,
                            "output_type": type(decoded).__name__,
                        },
                    )
                    if not recoverable or attempt > MAX_DECISION_REPAIRS:
                        return None
                    try:
                        ctx.require_time()
                        repair_reservation = ctx.ledger.reserve_correction()
                    except BudgetExhausted as budget_error:
                        self._last_decision_failure = f"BUDGET:{budget_error.kind}"
                        self.repository.append_event(state.job_id, EventKind.TOOL_FAILED, {
                            "action": "DECISION_REPAIR", "attempt": attempt,
                            "code": self._last_decision_failure, "detail": detail,
                        })
                        return None
                    except JobCancelled:
                        self._last_decision_failure = "CANCELLED"
                        raise
                    messages = [
                        {"role": "system", "content": DECISION_INSTRUCTIONS},
                        {"role": "user", "content": observation},
                        {
                            "role": "user",
                            "content": build_decision_repair_prompt(detail, attempt),
                        },
                    ]
                    continue
                self._last_decision_failure = f"MODEL:{code}"
                self.repository.append_event(state.job_id, EventKind.TOOL_FAILED, {
                    "action": "DECISION", "attempt": attempt, "code": code, "detail": error.detail,
                })
                return None
            except BudgetExhausted as error:
                self._last_decision_failure = f"BUDGET:{error.kind}"
                if repair_reservation:
                    ctx.ledger.release(repair_reservation)
                self.repository.append_event(
                    state.job_id,
                    EventKind.TOOL_FAILED,
                    {
                        "action": "DECISION",
                        "attempt": attempt,
                        "reason": f"BUDGET:{error.kind}",
                    },
                )
                return None
            except JobCancelled:
                # A cancel is not a format problem and must not be repaired. It
                # propagates so the job layer can mark the run CANCELLED; the
                # reason is recorded so the event log says why the loop ended.
                self._last_decision_failure = "CANCELLED"
                if repair_reservation:
                    ctx.ledger.release(repair_reservation)
                self.repository.append_event(
                    state.job_id,
                    EventKind.TOOL_FAILED,
                    {"action": "DECISION", "attempt": attempt, "reason": "cancelled"},
                )
                raise

            draft = result.output
            # `model_construct` produces a real DecisionDraft without running
            # validation, so an `isinstance` check alone would accept a draft
            # whose `reason` has the wrong type. Validate before trusting it.
            usable, detail = validated_decision(draft)
            if usable is not None and task is not None and not task.answer_requirements:
                try:
                    enriched = PlanTask.model_validate({**task.model_dump(),
                        "answer_requirements": usable.answer_requirements,
                        "answer_constraints": usable.answer_constraints})
                    enriched.validate_requirement_scope(state.selected_paper_ids)
                except (ValueError, ValidationError):
                    self._last_decision_failure = "REQUIREMENTS_INVALID"
                    return None
                task.answer_requirements = enriched.answer_requirements
                task.answer_constraints = enriched.answer_constraints
                self.repository.save_state(state)
            if usable is not None:
                self._last_decision_failure = None
                args = dict(usable.args)
                if task is not None:
                    args["task_id"] = str(task.id)
                if usable.action is ResearchAction.ANSWER_QUESTION:
                    args["question"] = (
                        task.question if task else ""
                    ) or args.get("question", "")
                return ResearchDecision(
                    action=usable.action,
                    task_id=task.id if task else usable.task_id,
                    args=args,
                    reason=usable.reason,
                )

            detail = describe_decision_failure(draft)
            recoverable = _is_recoverable_decision_error(draft)
            self._last_decision_failure = "MODEL_OUTPUT_INVALID"
            # The decision failure is recorded so a real run can be diagnosed
            # from its event log. Without it, a stop reason of
            # MODEL_OUTPUT_INVALID says nothing about what the model returned.
            self.repository.append_event(
                state.job_id,
                EventKind.TOOL_FAILED,
                {
                    "action": "DECISION",
                    "attempt": attempt,
                    "recoverable": recoverable,
                    "reason": detail,
                    "output_type": type(draft).__name__,
                },
            )
            if not recoverable:
                return None
            if attempt > MAX_DECISION_REPAIRS:
                # Out of repair attempts. The run stops as PARTIAL and keeps
                # whatever was already verified; it does not claim completion.
                return None
            # A repair is a real model call, so it is funded from the shared
            # correction budget rather than granted for free.
            try:
                ctx.require_time()
                repair_reservation = ctx.ledger.reserve_correction()
            except BudgetExhausted as error:
                self._last_decision_failure = f"BUDGET:{error.kind}"
                self.repository.append_event(
                    state.job_id,
                    EventKind.TOOL_FAILED,
                    {
                        "action": "DECISION_REPAIR",
                        "attempt": attempt,
                        "reason": self._last_decision_failure,
                        "output_type": type(draft).__name__,
                    },
                )
                return None
            repair = build_decision_repair_prompt(detail, attempt)
            messages = [
                {"role": "system", "content": DECISION_INSTRUCTIONS},
                {"role": "user", "content": observation},
                {"role": "user", "content": repair},
            ]

    def _observation(self, state: ResearchState, task, ctx: JobContext | None = None) -> str:
        """What the model sees: real observations, stable ids and tool contracts."""
        owned = {gap for values in state.task_missing_evidence.values() for gap in values}
        current_gaps = state.task_missing_evidence.get(str(task.id), []) if task else []
        system_gaps = [gap for gap in state.missing_evidence if gap not in owned]
        gaps = "\n".join(f"- {item}" for item in [*system_gaps, *current_gaps][-8:]) or "- 无"
        lines = [
            f"Research goal: {state.goal}",
            f"Current sub-question: {task.question if task else '-'}",
            "Task answer attempts (used / remaining): "
            + (f"{state.task_answer_attempts.get(str(task.id), 0)} / "
               f"{max(0, 2 - state.task_answer_attempts.get(str(task.id), 0))}" if task else "-"),
            "Answer requirements: " + json.dumps([r.model_dump(mode="json") for r in
                                                 task.answer_requirements] if task else []),
            "Answer constraints (not research goals): "
            + str(task.answer_constraints if task else []),
            "Verification pending (not factual gaps; do not retrieve to repair anchors): "
            + json.dumps(state.task_completion_reviews.get(str(task.id), {}).get("verification_errors", [])
                         if task else []),
            TOOL_CONTRACTS,
            "",
            "Papers in this topic (paper_id | full text searchable?):",
        ]
        if any(item.selected and item.report_section for item in state.plan.tasks):
            lines.insert(
                0,
                "This report is limited to the selected papers. Use only their indexed PDF evidence. "
                "Do not search for, expand references to, or import other papers.",
            )
        paper_lines = []
        for paper_id in list(state.selected_paper_ids) + [
            value for value in state.candidate_paper_ids
            if value not in state.selected_paper_ids
        ]:
            key = str(paper_id)
            title = state.paper_titles.get(key, "(title unknown)")
            # Full-text status is tracked per paper, so one indexed paper never
            # makes an unindexed sibling look available.
            has_text = state.paper_fulltext.get(key, False)
            paper_lines.append(f"- {key} | {'yes' if has_text else 'no'} | {title}")
        lines.extend(paper_lines or ["- (none)"])
        lines.extend(
            [
                "",
                f"Verified citations so far: {len(state.evidence_ids)}",
                f"Answers produced: {len(state.answer_ids)}",
                f"Full chunks cached for current question: "
                f"{len(state.task_passage_ids.get(str(task.id), [])) if task else 0}",
                f"Actions already tried: {len(state.previous_action_signatures)}",
                "Budget (used / reserved / available; reserved = pending + report): "
                + (json.dumps(ctx.ledger.breakdown()) if ctx else "context unavailable"),
                f"{ctx.remaining_ms() if ctx else ctx_ms(state)} ms left",
                "",
                "Open gaps:",
                gaps,
                "",
                "What the previous steps actually returned:",
            ]
        )
        if state.recent_observations:
            for observation in state.recent_observations:
                if (observation.task_id == (task.id if task else None)
                        or (observation.task_id is None and len(state.plan.tasks) == 1)):
                    lines.append(_render_observation(observation))
        else:
            lines.append("- (nothing yet)")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # outcome handling
    # ------------------------------------------------------------------
    def _record(
        self, job_id: UUID, decision: ResearchDecision, outcome: ToolOutcome, state: ResearchState
    ) -> None:
        state.evidence_ids.extend(outcome.evidence_ids)
        task_id = decision.task_id or decision.args.get("task_id")
        if task_id is None and (task := self._next_task(state)):
            task_id = task.id
        if task_id is not None and outcome.error_code != "TASK_ANSWER_LIMIT":
            key = str(task_id)
            previous = state.task_missing_evidence.get(key, [])
            completed = (("answer" in outcome.data and outcome.status == "OK")
                         or outcome.data.get("comparison", {}).get("completion", {}).get("complete") is True)
            if outcome.missing_evidence or completed or key in state.task_completion_reviews:
                state.task_missing_evidence[key] = [] if completed else list(outcome.missing_evidence)
                remaining = {gap for values in state.task_missing_evidence.values() for gap in values}
                state.missing_evidence = [gap for gap in state.missing_evidence
                                          if gap not in previous or gap in remaining]
        if outcome.missing_evidence:
            for item in outcome.missing_evidence:
                if item not in state.missing_evidence:
                    state.missing_evidence.append(item)
        # Keep a bounded, faithful trace of what the tool actually returned so the
        # next decision sees the passages and candidates, not just a count.
        state.recent_observations.append(
            build_observation(
                seq=len(state.recent_observations),
                action=str(decision.action),
                outcome=outcome,
                reason=decision.reason,
            )
        )
        state.recent_observations[-1].task_id = task_id
        del state.recent_observations[: -MAX_OBSERVATIONS]
        kind = (
            EventKind.EVIDENCE_ADDED
            if outcome.evidence_ids
            else EventKind.GAP_FOUND
            if outcome.missing_evidence
            else EventKind.TOOL_COMPLETED
        )
        if outcome.status == "FAILED":
            kind = EventKind.TOOL_FAILED
        self.repository.append_event(
            job_id,
            kind,
            {
                "action": str(decision.action),
                "status": outcome.status,
                "reason": decision.reason,
                "message": outcome.message,
                "evidence_added": len(outcome.evidence_ids),
                "gaps": outcome.missing_evidence[:5],
                "observation": state.recent_observations[-1].model_dump(mode="json"),
            },
        )

    def _apply_outcome(self, task, outcome: ToolOutcome, state: ResearchState) -> bool:
        """Return True when this step produced something new."""
        if outcome.error_code == "TASK_ANSWER_LIMIT":
            task.state = PlanTaskState.BLOCKED
            return False
        if outcome.status == "FAILED":
            task.state = PlanTaskState.PENDING
            state.missing_evidence.append(outcome.message or "动作执行失败")
            return False
        if outcome.status == "WAITING_DOCUMENT":
            task.state = PlanTaskState.BLOCKED
            return False
        if outcome.data.get("passages"):
            previous = state.retrieval_coverage.setdefault(str(task.id), [])
            keys = [str(p.get("chunk_id") or hashlib.sha256(
                json.dumps(p, sort_keys=True).encode()).hexdigest()) for p in outcome.data["passages"]]
            added = [key for key in keys if key not in previous]
            previous.extend(added)
            task.state = PlanTaskState.PENDING
            return bool(added)
        if outcome.data.get("answer"):
            if outcome.status == "NO_EVIDENCE":
                task.state = PlanTaskState.PENDING
                return False
            was_answered = task.state is PlanTaskState.ANSWERED
            task.state = (
                PlanTaskState.ANSWERED
                if outcome.status == "OK"
                else PlanTaskState.PARTIAL
            )
            answer = outcome.data["answer"]
            citations = {str(c["id"]): {k: v for k, v in c.items() if k != "id"}
                         for c in answer.get("citations", [])}
            content = [
                {"text": claim.get("text"), "kind": claim.get("kind"),
                 "sources": [citations[str(ref)] for ref in claim.get("citation_ids", [])
                             if str(ref) in citations]}
                for claim in answer.get("claims", [])
            ]
            key = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
            previous = state.answer_coverage.setdefault(str(task.id), [])
            progressed = key not in previous or (task.state is PlanTaskState.ANSWERED and not was_answered)
            if key not in previous:
                previous.append(key)
            return progressed
        if outcome.data.get("comparison"):
            # A comparison advances the task only when it actually says
            # something about it. A non-empty id, or a table that exists at
            # all, is not evidence that this sub-question was answered.
            previous = state.comparison_coverage.setdefault(str(task.id), [])
            verdict = comparison_progress(
                outcome.data["comparison"], task.question,
                required_fields=task.required_fields, required_facts=task.required_facts,
                paper_ids=state.selected_paper_ids, previous=previous,
                requirements=task.answer_requirements,
            )
            previous.extend(key for key in verdict.coverage_keys if key not in previous)
            if verdict.answered:
                task.state = (
                    PlanTaskState.ANSWERED
                    if verdict.complete
                    else PlanTaskState.PARTIAL
                )
            else:
                task.state = PlanTaskState.PENDING
            # Either way the gaps are recorded: a partial result still has to
            # say what is missing, otherwise the report reads as if the
            # question were fully covered.
            for note in verdict.gaps:
                if note not in state.missing_evidence:
                    state.missing_evidence.append(note)
            # New coverage is progress even when the task is not finished, so
            # the loop does not spin on the same comparison.
            return verdict.added_coverage
        if outcome.status in ("OK", "PARTIAL") and outcome.evidence_ids:
            task.state = (
                PlanTaskState.ANSWERED
                if outcome.status == "OK"
                else PlanTaskState.PARTIAL
            )
            return True
        if outcome.status == "NO_EVIDENCE":
            task.state = PlanTaskState.PENDING
            return False
        task.state = PlanTaskState.PENDING
        return bool(outcome.data)

    async def _write_report(self, state: ResearchState, ctx: JobContext) -> ToolOutcome:
        from paper_search.research.tools import ResearchDecision as Decision

        try:
            return await self.tools.execute(
                Decision(
                    action=ResearchAction.WRITE_REPORT,
                    args={},
                    reason="研究循环结束，生成带引用的报告",
                ),
                state,
                ctx,
            )
        except ToolArgumentError:  # pragma: no cover - no args to validate
            return ToolOutcome(status="FAILED", message="报告生成参数无效")

    @staticmethod
    def _budget_stop_reason(ctx: JobContext) -> str | None:
        ctx.check_cancelled()
        if ctx.remaining_ms() <= 0:
            return "BUDGET_EXHAUSTED:TIME"
        for dimension, code in (("actions", "ACTION"), ("model_calls", "MODEL"),
                                ("http_requests", "HTTP"), ("model_tokens", "TOKENS")):
            if ctx.ledger.breakdown()[dimension]["available"] <= 0:
                return f"BUDGET_EXHAUSTED:{code}"
        return None


@dataclass(frozen=True)
class ComparisonProgress:
    """Whether a comparison actually addresses the current sub-question."""

    answered: bool
    complete: bool
    added_coverage: bool
    gaps: list[str]
    coverage_keys: list[str] = field(default_factory=list)


# Words that signal the sub-question is about limitations. A LIMITATIONS cell
# is the evidence for such a question; a DATASET cell is not.
_LIMITATION_WORDS = ("局限", "限制", "缺陷", "不足", "limitation", "constraint")


def comparison_progress(
    comparison: dict, question: str, *, required_fields=(), required_facts=(),
    paper_ids=(), previous=(), requirements=(),
) -> ComparisonProgress:
    """Decide what a comparison means for the current sub-question.

    The rule has to distinguish four cases, because treating them alike is what
    left tasks PENDING forever:

    * the comparison carries supported content relevant to the question — the
      question can advance (ANSWERED when every paper is covered, PARTIAL when
      some are not);
    * the comparison has content but none of it is about this question — the
      task must not be marked done, and the mismatch is recorded as a gap;
    * the comparison produced nothing new — no progress, no completion.
    """
    question = (question or "").casefold()
    fields = set(required_fields)
    facts = set(required_facts)
    if any(word in question for word in ("多少受试者", "人数", "样本量", "sample size", "participants")):
        facts.add("SAMPLE_COUNT")
    if "SAMPLE_COUNT" in facts:
        fields.add("DATASET")
    if any(word in question for word in _LIMITATION_WORDS):
        fields.add("AUTHOR_LIMITATION")
    if not fields:
        for words, name in (
            (("方法", "method"), "METHOD"), (("数据集", "dataset"), "DATASET"),
            (("结果", "result"), "RESULT"), (("实验设置", "experimental setup"), "EXPERIMENT_SETUP"),
        ):
            if any(word in question for word in words):
                fields.add(name)
    cells = comparison.get("cells") or []
    # 比较服务按锁定 scope 生成逐论文格子；选择列表不完整时也不能漏掉这些论文。
    expected = {str(p) for p in paper_ids} | {
        str(c["paper_id"]) for c in cells if c.get("paper_id")
    }
    covered = {p: set() for p in expected}
    keys = []
    for cell in cells:
        paper = str(cell.get("paper_id", ""))
        name = cell.get("field")
        if (paper not in expected or cell.get("status") != "SUPPORTED"
                or (fields and name not in fields) or not cell.get("citations")):
            continue
        if "SAMPLE_COUNT" in facts and name == "DATASET":
            value_numbers = _sample_counts(cell.get("value") or "")
            quote_numbers = _sample_counts(" ".join(c.get("quoted_span") or "" for c in cell["citations"]))
            if not value_numbers.intersection(quote_numbers):
                continue
        covered[paper].add(name)
        identity = [paper, name, cell.get("value"), cell["citations"]]
        keys.append(hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest())
    gaps = []
    for paper, found in covered.items():
        missing = fields - found
        if missing or not found:
            gaps.append(f"覆盖不足：{paper} 缺少当前问题的证据：{', '.join(sorted(missing)) or '比较字段'}")
    complete = bool(expected) and not gaps
    if requirements or requires_completion_review(question) or len(fields) > 1:
        review = comparison.get("completion") or {}
        if not review.get("complete"):
            complete = False
            gaps.extend(review.get("missing_evidence") or ([] if review.get("verification_errors") else
                                                          ["比较字段有证据，但完整问题尚未核查通过"]))
    if (comparison.get("completion") or {}).get("verification_errors"):
        complete = False
        gaps = list(comparison["completion"].get("missing_evidence", []))
    return ComparisonProgress(bool(keys), complete, bool(set(keys) - set(previous)), gaps, keys)


def _sample_counts(text: str) -> set[str]:
    units = r"(?:participants?|subjects?|samples?|patients?|受试者|参与者|样本|患者)"
    number = r"(\d[\d,]*)"
    return {
        match.replace(",", "") for match in re.findall(
            number + r"\s*(?:名|个|位)?\s*" + units, text, re.I,
        )
    } | {
        match.replace(",", "") for match in re.findall(
            units + r"\s*(?:人数|数量)?\s*(?:为|共|[=:])\s*" + number, text, re.I,
        )
    }


def build_observation(
    *,
    seq: int,
    action: str,
    outcome: ToolOutcome,
    reason: str = "",
) -> ToolObservation:
    """Summarise one tool result into a bounded, faithful observation."""
    data = outcome.data or {}
    passages = [
        ((f"{str(item.get('paper_title', ''))[:80]} | paper_id={str(item.get('paper_id', ''))[:36]} "
          f"| page={item.get('page', '?')} | " if item.get("paper_id") else "")
         + str(item.get("text", "")))[:MAX_OBSERVATION_PASSAGE_CHARS]
        for item in (data.get("passages") or [])[:MAX_OBSERVATION_PASSAGES]
        if isinstance(item, dict)
    ]
    candidates = [
        {
            "paper_id": str(item.get("paper_id", ""))[:MAX_OBSERVATION_CANDIDATE_CHARS],
            "title": str(item.get("title", ""))[:MAX_OBSERVATION_CANDIDATE_CHARS],
        }
        for item in (data.get("papers") or data.get("added") or [])[
            :MAX_OBSERVATION_CANDIDATES
        ]
        if isinstance(item, dict)
    ]
    answer_summary = ""
    answer = data.get("answer")
    if isinstance(answer, dict):
        claims = answer.get("claims") or []
        answer_summary = "; ".join(
            str(claim.get("text", ""))[:MAX_OBSERVATION_PASSAGE_CHARS]
            for claim in claims[:3]
            if isinstance(claim, dict)
        )
    return ToolObservation(
        seq=seq,
        action=action,
        status=outcome.status,
        reason=reason[:200],
        message=outcome.message[:200],
        passages=passages,
        candidates=candidates,
        answer_summary=answer_summary,
        citation_count=len(outcome.evidence_ids),
        missing_evidence=list(outcome.missing_evidence)[:5],
        # The verified comparison content, kept bounded by the tool.
        comparison=_bounded_comparison(data.get("comparison")),
    )


def _bounded_comparison(raw) -> dict:
    """Keep the observation small even if a tool returns a large table."""
    if not isinstance(raw, dict):
        return {}
    cells = [cell for cell in (raw.get("cells") or []) if isinstance(cell, dict)]
    return {
        "completion": {
            "complete": bool((raw.get("completion") or {}).get("complete")),
            "missing_evidence": [str(note)[:200] for note in
                                 (raw.get("completion") or {}).get("missing_evidence", [])[:5]],
            "verification_errors": [str(note)[:200] for note in
                                    (raw.get("completion") or {}).get("verification_errors", [])[:5]],
        },
        "comparison_id": str(raw.get("comparison_id", ""))[:64],
        "cell_count": int(raw.get("cell_count") or len(cells)),
        "supported_count": int(raw.get("supported_count") or 0),
        "supported_summary": [str(line)[:200] for line in (raw.get("supported_summary") or [])[:8]],
        "coverage": [
            {
                "paper_title": str(item.get("paper_title", ""))[:80],
                "supported_fields": [str(f)[:40] for f in (item.get("supported_fields") or [])[:8]],
                "unresolved_fields": [str(f)[:60] for f in (item.get("unresolved_fields") or [])[:8]],
            }
            for item in (raw.get("coverage") or [])[:6]
            if isinstance(item, dict)
        ],
        "comparability_notes": [str(n)[:160] for n in (raw.get("comparability_notes") or [])[:3]],
    }


def _render_observation(observation: ToolObservation) -> str:
    """Render one observation for the decision prompt, bounded in length."""
    parts = [f"[step {observation.seq}] {observation.action} -> {observation.status}"]
    if observation.reason:
        parts.append(f"  reason: {observation.reason}")
    if observation.message:
        parts.append(f"  message: {observation.message}")
    if observation.passages:
        parts.append(f"  passages returned ({len(observation.passages)} shown):")
        parts.extend(f"    - {text}" for text in observation.passages)
    if observation.candidates:
        parts.append("  candidates:")
        parts.extend(
            f"    - {item.get('paper_id')} | {item.get('title')}"
            for item in observation.candidates
        )
    if observation.answer_summary:
        parts.append(f"  answer: {observation.answer_summary}")
    if observation.citation_count:
        parts.append(f"  verified citations: {observation.citation_count}")
    if observation.comparison:
        comp = observation.comparison
        review = comp.get("completion") or {}
        if review.get("missing_evidence"):
            parts.append("  incomplete question: " + "; ".join(review["missing_evidence"]))
        parts.append(
            f"  comparison: {comp.get('supported_count', 0)} of "
            f"{comp.get('cell_count', 0)} cells supported"
        )
        for line in comp.get("supported_summary") or []:
            parts.append(f"    - {line}")
        for item in comp.get("coverage") or []:
            supported = ", ".join(item.get("supported_fields") or []) or "无"
            parts.append(
                f"    coverage {item.get('paper_title')}: {supported}"
            )
        for note in comp.get("comparability_notes") or []:
            parts.append(f"    note: {note}")
    if observation.missing_evidence:
        parts.append(
            "  gaps: " + "; ".join(observation.missing_evidence)
        )
    return "\n".join(parts)


def ctx_ms(state: ResearchState) -> int:
    return max(0, state.budget.max_elapsed_ms - state.usage.elapsed_ms)


def _safe_args(args: dict) -> dict:
    """Events never echo secrets; args are already plain values."""
    return {
        key: value
        for key, value in (args or {}).items()
        if isinstance(value, (str, int, float, bool, list))
    }


def build_initial_state(
    topic,
    job_id: UUID,
    scope: list[DocumentScope],
    document_ids: list[UUID],
) -> ResearchState:
    """Seed the loop from a confirmed topic and plan. Nothing is pre-completed."""
    plan = topic.plan.model_copy(deep=True) if topic.plan else ResearchPlan()
    for task in plan.tasks:
        # A saved plan may contain stale progress; a new run starts clean.
        task.state = PlanTaskState.PENDING
    return ResearchState(
        topic_id=topic.id,
        job_id=job_id,
        goal=topic.goal,
        candidate_paper_ids=list(topic.paper_ids),
        selected_paper_ids=list(topic.paper_ids),
        document_ids=list(document_ids),
        scope=list(scope),
        plan=plan,
    )


__all__ = [
    "DecisionDraft",
    "MAX_CONSECUTIVE_DRY_STEPS",
    "ResearchController",
    "build_initial_state",
]
