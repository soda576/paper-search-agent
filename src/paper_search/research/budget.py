"""Shared job context: deadline, cancellation and the budget ledger."""

import asyncio
import time
from collections.abc import Callable
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from uuid import UUID

from paper_search.research.models import BudgetUsage, ModelUsage, ResearchBudget


class JobCancelled(RuntimeError):
    """Raised when a cancel was requested for this job."""


class BudgetExhausted(RuntimeError):
    """Raised when a reservation would exceed the job budget."""

    def __init__(self, kind: str) -> None:
        super().__init__(f"BUDGET_EXHAUSTED:{kind}")
        self.kind = kind


class ReservationKind:
    ACTION = "ACTION"
    MODEL = "MODEL"
    HTTP = "HTTP"
    CORRECTION = "CORRECTION"


@dataclass
class Reservation:
    id: str
    kind: str
    actions: int = 0
    model_calls: int = 0
    http_requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    settled: bool = False
    released: bool = False


class BudgetLedger:
    """Counts actions, model calls, real HTTP requests and tokens for one job.

    Reservation happens before a request leaves the process; settlement happens
    after it returns. A reservation can never be settled twice, and released
    reservations do not count as consumption.
    """

    def __init__(self, budget: ResearchBudget, *, monotonic=time.monotonic) -> None:
        self.budget = budget
        self.usage = BudgetUsage()
        self._monotonic = monotonic
        self._started = monotonic()
        self._reservations: dict[str, Reservation] = {}
        self._counter = 0
        # Non-zero while the report is spending its own reserve. The transport
        # reads this so a report's real HTTP send is charged against the hold
        # instead of being refused for lack of regular capacity.
        self._held_scope = 0

    @contextmanager
    def spending_held(self):
        """Charge reservations inside this block to the report's reserve."""
        self._held_scope += 1
        try:
            yield self
        finally:
            self._held_scope -= 1

    @property
    def spending_reserve(self) -> bool:
        return self._held_scope > 0

    # -- lifecycle ------------------------------------------------------
    def elapsed_ms(self) -> int:
        return int((self._monotonic() - self._started) * 1000)

    def remaining_ms(self) -> int:
        return max(0, self.budget.max_elapsed_ms - self.usage.elapsed_ms)

    def now(self) -> float:
        return self._monotonic()

    def breakdown(self) -> dict[str, dict[str, int]]:
        pending = [r for r in self._reservations.values() if not r.settled and not r.released]
        dimensions = {
            "actions": ("actions",),
            "model_calls": ("model_calls",),
            "http_requests": ("http_requests",),
            "model_tokens": ("input_tokens", "output_tokens"),
            "corrections": ("corrections",),
        }
        result = {}
        for name, fields in dimensions.items():
            total = sum(getattr(self.usage, f) for f in fields)
            held = sum(getattr(self.usage, f"held_{f}", 0) for f in fields)
            outstanding = sum(getattr(r, f, 0) for r in pending for f in fields)
            if name == "corrections":
                outstanding = sum(r.kind == ReservationKind.CORRECTION for r in pending)
            limit = getattr(self.budget, f"max_{name}")
            result[name] = {
                "used": total - outstanding, "reserved": outstanding + held,
                "pending": outstanding, "report": held,
                "available": max(0, limit - total - held), "limit": limit,
            }
        return result

    def remaining_http(self) -> int:
        return max(0, self.budget.max_http_requests - self.usage.http_requests)

    def remaining_actions(self) -> int:
        return max(0, self.budget.max_actions - self.usage.actions)

    def charge_http(self, count: int = 1) -> None:
        """Record real HTTP sends that were not pre-reserved.

        Every attempt that left the process counts, including failed ones: the
        request happened and its cost is real. This is separate from `api_calls`,
        which counts business-level source calls.
        """
        self.usage.http_requests += count

    def reserve_http(self, count: int = 1) -> Reservation:
        """Reserve capacity for `count` real HTTP sends before they happen."""
        return self.reserve(
            ReservationKind.HTTP, http_requests=count, use_held=False
        )

    def reserve_correction(self) -> Reservation:
        """Reserve one corrective retrieval round.

        A correction re-queries the index; it does not by itself call a model, so
        it must not consume a model call. The generation that may follow is billed
        by the provider that performs it.
        """
        if self.usage.corrections + 1 > self.budget.max_corrections:
            raise BudgetExhausted("CORRECTIONS")
        self.refresh_elapsed()
        if self.remaining_ms() <= 0:
            raise BudgetExhausted("TIME")
        self._counter += 1
        reservation = Reservation(
            id=f"{ReservationKind.CORRECTION}-{self._counter}",
            kind=ReservationKind.CORRECTION,
        )
        self.usage.corrections += 1
        self._reservations[reservation.id] = reservation
        return reservation

    def refresh_elapsed(self) -> int:
        self.usage.elapsed_ms = self.elapsed_ms()
        return self.usage.elapsed_ms

    def snapshot(self) -> BudgetUsage:
        self.refresh_elapsed()
        return self.usage.model_copy(deep=True)

    # -- reservations ---------------------------------------------------
    def can_afford(
        self,
        *,
        actions: int = 0,
        model_calls: int = 0,
        http_requests: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        use_held: bool = False,
    ) -> bool:
        """Whether a regular (non-report) reservation fits in the remaining budget.

        Held capacity is what was set aside for the report, so a regular call may
        not consume it. That applies to *every* dimension, not only tokens:
        deducting held tokens alone let a regular action use the whole action
        limit, after which the report's `spend_held(actions=1)` pushed the run
        past `max_actions`. When `use_held` is set the caller is the report
        itself and the held amount is available to it.
        """
        usage = self.usage
        if use_held:
            # The report pays from its own reserve: the total allowance applies,
            # and the reserve itself must cover what this call needs.
            if usage.held_model_calls < model_calls:
                return False
            if usage.held_actions < actions or usage.held_http_requests < http_requests:
                return False
            if usage.held_input_tokens + usage.held_output_tokens < (
                input_tokens + output_tokens
            ):
                return False
            held_actions = held_model_calls = held_http = 0
            held_input = held_output = 0
        else:
            held_actions = usage.held_actions
            held_model_calls = usage.held_model_calls
            held_http = usage.held_http_requests
            held_input = usage.held_input_tokens
            held_output = usage.held_output_tokens
        # Tokens are a single combined allowance: input + output must fit together.
        token_limit = self.budget.max_model_tokens - (held_input + held_output)
        return (
            usage.actions + actions <= self.budget.max_actions - held_actions
            and usage.model_calls + model_calls <= self.budget.max_model_calls - held_model_calls
            and usage.http_requests + http_requests
            <= self.budget.max_http_requests - held_http
            and usage.input_tokens + usage.output_tokens + input_tokens + output_tokens
            <= token_limit
        )

    def can_afford_held(
        self,
        *,
        actions: int = 0,
        model_calls: int = 0,
        http_requests: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
    ) -> bool:
        """Whether the report can be paid for out of the held allowance."""
        usage = self.usage
        if usage.held_actions < actions or usage.held_model_calls < model_calls:
            return False
        if usage.held_http_requests < http_requests:
            return False
        return (
            usage.input_tokens
            + usage.output_tokens
            + input_tokens
            + output_tokens
            <= self.budget.max_model_tokens
        )

    def reserve(
        self,
        kind: str,
        input_estimate: int = 0,
        max_output_tokens: int = 0,
        *,
        actions: int = 0,
        http_requests: int = 0,
        use_held: bool = False,
    ) -> Reservation:
        """Reserve capacity before sending a request.

        Raises BudgetExhausted when the job cannot afford the call, so the
        controller can stop with BUDGET_EXHAUSTED instead of overspending.
        """
        self.refresh_elapsed()
        if self.remaining_ms() <= 0:
            raise BudgetExhausted("TIME")
        # Inside the report's own scope every reservation is paid from the hold,
        # including the transport's HTTP charge for the real send.
        use_held = use_held or self.spending_reserve
        model_calls = 1 if kind in (ReservationKind.MODEL, ReservationKind.CORRECTION) else 0
        action_cost = actions or (1 if kind == ReservationKind.ACTION else 0)
        http_cost = http_requests or (1 if kind == ReservationKind.HTTP else 0)
        correction_cost = 1 if kind == ReservationKind.CORRECTION else 0
        if correction_cost and self.usage.corrections + 1 > self.budget.max_corrections:
            raise BudgetExhausted("CORRECTIONS")
        if not self.can_afford(
            actions=action_cost,
            model_calls=model_calls,
            http_requests=http_cost,
            input_tokens=input_estimate,
            output_tokens=max_output_tokens,
            use_held=use_held,
        ):
            raise BudgetExhausted(kind)
        self._counter += 1
        reservation = Reservation(
            id=f"{kind}-{self._counter}",
            kind=kind,
            actions=action_cost,
            model_calls=model_calls,
            http_requests=http_cost,
            input_tokens=input_estimate,
            output_tokens=max_output_tokens,
        )
        self.usage.actions += action_cost
        self.usage.model_calls += model_calls
        self.usage.http_requests += http_cost
        self.usage.corrections += correction_cost
        self.usage.input_tokens += input_estimate
        self.usage.output_tokens += max_output_tokens
        if use_held:
            # This call is paid out of the report's own reserve, so the held
            # capacity becomes real consumption. Leaving it held would let the
            # same tokens be spent twice. HTTP is included because inside the
            # report's scope the transport's send is charged through here too.
            self.usage.held_actions = max(0, self.usage.held_actions - action_cost)
            self.usage.held_model_calls = max(0, self.usage.held_model_calls - model_calls)
            self.usage.held_http_requests = max(0, self.usage.held_http_requests - http_cost)
            self.usage.held_input_tokens = max(0, self.usage.held_input_tokens - input_estimate)
            self.usage.held_output_tokens = max(0, self.usage.held_output_tokens - max_output_tokens)
        self._reservations[reservation.id] = reservation
        return reservation

    def settle(self, reservation: Reservation, usage: ModelUsage | None = None) -> None:
        """Replace an estimate with the real usage. Never settles twice."""
        if reservation.settled:
            return
        reservation.settled = True
        if usage is None:
            # Keep the reservation estimate; never write a fake zero.
            return
        self.usage.input_tokens -= reservation.input_tokens
        self.usage.output_tokens -= reservation.output_tokens
        self.usage.input_tokens += usage.input_tokens
        self.usage.output_tokens += usage.output_tokens
        if usage.estimated:
            self.usage.token_usage_estimated = True

    def release(self, reservation: Reservation) -> None:
        """Give back an unused reservation, e.g. when a request was not sent."""
        if reservation.settled or reservation.released:
            return
        reservation.released = True
        self.usage.actions -= reservation.actions
        self.usage.model_calls -= reservation.model_calls
        self.usage.http_requests -= reservation.http_requests
        self.usage.corrections -= 1 if reservation.kind == ReservationKind.CORRECTION else 0
        self.usage.input_tokens -= reservation.input_tokens
        self.usage.output_tokens -= reservation.output_tokens

    def hold_report_allowance(
        self,
        input_estimate: int,
        max_output_tokens: int,
        max_attempts: int = 1,
    ) -> bool:
        """Hold back budget for the report without counting it as spent.

        Held amounts are tracked separately so that "reserved for the report"
        never looks like an already-paid model call. The hold also removes that
        capacity from what regular calls may spend, which is what makes the
        report affordable after a long run.
        """
        attempts = max(1, max_attempts)
        needed_input = input_estimate * attempts
        needed_output = max_output_tokens * attempts
        self.refresh_elapsed()
        usage = self.usage
        if usage.actions + 1 > self.budget.max_actions:
            return False
        if usage.model_calls + attempts > self.budget.max_model_calls:
            return False
        if usage.http_requests + attempts > self.budget.max_http_requests:
            return False
        # Input and output share one allowance, so compare the sum.
        if usage.input_tokens + usage.output_tokens + needed_input + needed_output > (
            self.budget.max_model_tokens
        ):
            return False
        usage.held_actions += 1
        usage.held_model_calls += attempts
        usage.held_http_requests += attempts
        usage.held_input_tokens += needed_input
        usage.held_output_tokens += needed_output
        return True

    def release_unused(self) -> None:
        """Release the report's unused capacity after all requests have settled."""
        for dimension in ("actions", "model_calls", "http_requests", "input_tokens", "output_tokens"):
            setattr(self.usage, f"held_{dimension}", 0)

    def terminal_snapshot(self) -> BudgetUsage:
        self.release_unused()
        return self.snapshot()

    def spend_held(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        estimated: bool = False,
        actions: int = 0,
        model_calls: int = 0,
        http_requests: int = 0,
    ) -> None:
        """Convert held capacity into real consumption.

        Only what was actually spent is converted. Held buckets are decremented by
        exactly what is added, so a report that made no model call and no HTTP
        request cannot invent consumption.
        """
        usage = self.usage
        if not self.can_afford_held(
            actions=actions,
            model_calls=model_calls,
            http_requests=http_requests,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        ):
            raise BudgetExhausted("REPORT_ALLOWANCE")
        usage.held_actions = max(0, usage.held_actions - actions)
        usage.held_model_calls = max(0, usage.held_model_calls - model_calls)
        usage.held_http_requests = max(0, usage.held_http_requests - http_requests)
        usage.actions += actions
        usage.model_calls += model_calls
        usage.http_requests += http_requests
        usage.input_tokens += input_tokens
        usage.output_tokens += output_tokens
        # Real tokens come out of the same combined allowance the hold reserved.
        if usage.held_input_tokens + usage.held_output_tokens:
            usage.held_input_tokens -= min(usage.held_input_tokens, input_tokens)
            usage.held_output_tokens -= min(usage.held_output_tokens, output_tokens)
        if estimated:
            usage.token_usage_estimated = True


@dataclass
class JobContext:
    """Per-job deadline, cancellation flag and shared ledger."""

    job_id: UUID
    ledger: BudgetLedger
    deadline: float
    cancel_requested: Callable[[], bool] = field(default=lambda: False)
    # Why a tool returned nothing because the budget stopped it, as opposed to
    # the source genuinely having no result. Kept apart from `missing_evidence`
    # so "ran out of HTTP" is never reported as "found nothing".
    blocked_reasons: list[str] = field(default_factory=list)
    model_attempt_observer: Callable[[dict], None] | None = None
    allow_output_recovery: bool = True
    structured_generation: bool = False

    def note_blocked(self, reason: str) -> None:
        if reason not in self.blocked_reasons:
            self.blocked_reasons.append(reason)

    def check_cancelled(self) -> None:
        if self.cancel_requested():
            raise JobCancelled(f"job {self.job_id} cancelled")

    def remaining_ms(self) -> int:
        self.ledger.refresh_elapsed()
        return max(0, min(self.ledger.remaining_ms(), int((self.deadline - self.ledger.now()) * 1000)))

    def require_time(self) -> None:
        self.check_cancelled()
        if self.remaining_ms() <= 0:
            raise BudgetExhausted("TIME")

    @asynccontextmanager
    async def time_limit(self):
        """Interrupt in-flight I/O at this job's remaining absolute deadline."""
        self.require_time()
        limit = asyncio.timeout(self.remaining_ms() / 1000)
        try:
            async with limit:
                yield
        except TimeoutError as error:
            if limit.expired():
                raise BudgetExhausted("TIME") from error
            raise
