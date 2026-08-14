import asyncio

import pytest

from paper_search.orchestration.budget import (
    ApiCallLedger,
    AsyncRateGate,
    BudgetExhausted,
)


def test_api_ledger_can_resume_with_used_budget() -> None:
    ledger = ApiCallLedger(12, used=7)

    assert ledger.used == 7

    with pytest.raises(ValueError):
        ApiCallLedger(12, used=13)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


@pytest.mark.asyncio
async def test_api_ledger_never_reserves_above_limit_concurrently() -> None:
    ledger = ApiCallLedger(max_calls=2)
    results = await asyncio.gather(
        ledger.reserve(),
        ledger.reserve(),
        ledger.reserve(),
        return_exceptions=True,
    )

    assert sum(result is None for result in results) == 2
    assert sum(isinstance(result, BudgetExhausted) for result in results) == 1
    assert ledger.used == 2


@pytest.mark.asyncio
async def test_rate_gate_spaces_request_starts() -> None:
    clock = FakeClock()
    gate = AsyncRateGate(3.0, monotonic=clock.monotonic, sleep=clock.sleep)

    await gate.wait()
    await gate.wait()

    assert clock.sleeps == [3.0]


@pytest.mark.asyncio
async def test_rate_gate_does_not_record_a_rejected_before_start() -> None:
    clock = FakeClock()
    gate = AsyncRateGate(3.0, monotonic=clock.monotonic, sleep=clock.sleep)

    async def reject_start() -> None:
        raise BudgetExhausted()

    with pytest.raises(BudgetExhausted):
        await gate.wait(before_start=reject_start)
    await gate.wait()

    assert clock.sleeps == []
