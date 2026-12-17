"""Relógio injetável e determinístico para testes offline (T03)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...
    def monotonic(self) -> float: ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def monotonic(self) -> float:
        return time.monotonic()


class FakeClock:
    """Relógio controlável para testes determinísticos sem sleep real."""

    def __init__(
        self,
        initial_time: datetime | None = None,
        initial_monotonic: float = 0.0,
    ) -> None:
        self._now = initial_time or datetime(2026, 12, 17, 14, 0, 0, tzinfo=timezone.utc)
        self._monotonic = initial_monotonic

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return self._monotonic

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("FakeClock não pode retroceder no tempo")
        self._now += timedelta(seconds=seconds)
        self._monotonic += seconds
