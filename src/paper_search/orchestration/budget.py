import asyncio
import time
from collections.abc import Awaitable, Callable


class BudgetExhausted(RuntimeError):
    pass


class ApiCallLedger:
    def __init__(self, max_calls: int, *, used: int = 0, stop_retries: asyncio.Event | None = None) -> None:
        if not 0 <= used <= max_calls:
            raise ValueError("used API calls must be within the budget")
        self.max_calls = max_calls
        self.used = used
        self.stop_retries = stop_retries
        self._lock = asyncio.Lock()

    async def reserve(self) -> None:
        async with self._lock:
            if self.used >= self.max_calls:
                raise BudgetExhausted("academic API call budget exhausted")
            self.used += 1


class AsyncRateGate:
    def __init__(self, min_interval_seconds, *, monotonic=time.monotonic, sleep=asyncio.sleep):
        self.min_interval_seconds = min_interval_seconds
        self.monotonic = monotonic
        self.sleep = sleep
        self._last_started: float | None = None
        self._lock = asyncio.Lock()

    def defer(self, seconds: int) -> None:
        now = self.monotonic()
        self._last_started = max(self._last_started or now, now + seconds - self.min_interval_seconds)

    async def wait(self, *, before_start: Callable[[], Awaitable[None]] | None = None) -> None:
        async with self._lock:
            now = self.monotonic()
            if self._last_started is not None:
                delay = self.min_interval_seconds - (now - self._last_started)
                if delay > 0:
                    await self.sleep(delay)
            if before_start is not None:
                await before_start()
            self._last_started = self.monotonic()
