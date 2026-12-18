"""Tarifa, parser monetário inteiro e livro de orçamento em memória (T07)."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import logging
import re
from typing import Literal
from uuid import UUID, uuid4

from app.clock import Clock
from app.dialogue.contracts import (
    DialogueError,
    Usage,
    _normalize_utc,
    _validate_id,
)

_MONTHLY_LIMIT_RE = re.compile(r"(?:0|[1-9][0-9]{0,8})(?:\.[0-9]{1,6})?", re.ASCII)
_LOGGER = logging.getLogger("app.dialogue")
_MAX_INPUT_TOKENS = 8192
_MAX_OUTPUT_TOKENS = 256

Outcome = Literal["released", "settled", "uncertain"]


@dataclass(frozen=True)
class Tariff:
    model_id: str
    price_version: str
    effective_at: datetime
    currency: str
    input_rate: int
    output_rate: int

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id:
            raise DialogueError("CONFIG")
        if not isinstance(self.price_version, str) or not self.price_version:
            raise DialogueError("CONFIG")
        if self.currency != "USD":
            raise DialogueError("CONFIG")
        if (
            not isinstance(self.input_rate, int)
            or isinstance(self.input_rate, bool)
            or self.input_rate <= 0
        ):
            raise DialogueError("CONFIG")
        if (
            not isinstance(self.output_rate, int)
            or isinstance(self.output_rate, bool)
            or self.output_rate <= 0
        ):
            raise DialogueError("CONFIG")
        try:
            norm_dt = _normalize_utc(self.effective_at)
        except DialogueError as exc:
            raise DialogueError("CONFIG") from exc
        object.__setattr__(self, "effective_at", norm_dt)


def parse_monthly_limit_micro(raw: str | None) -> int:
    if raw is None:
        return 0
    if not isinstance(raw, str) or not _MONTHLY_LIMIT_RE.fullmatch(raw):
        raise DialogueError("CONFIG")
    whole_str, _, frac_str = raw.partition(".")
    return int(whole_str) * 1_000_000 + int(frac_str.ljust(6, "0"))


def calculate_cost_micro(input_tokens: int, output_tokens: int, tariff: Tariff) -> int:
    if (
        not isinstance(input_tokens, int)
        or isinstance(input_tokens, bool)
        or input_tokens < 0
        or not isinstance(output_tokens, int)
        or isinstance(output_tokens, bool)
        or output_tokens < 0
    ):
        raise DialogueError("PROTOCOL")
    return (input_tokens * tariff.input_rate + output_tokens * tariff.output_rate + 999_999) // 1_000_000


@dataclass(frozen=True)
class Hold:
    id: UUID
    month: str
    session_ref: str = field(repr=False)
    turn_id: str = field(repr=False)
    amount_micro: int


@dataclass
class _LedgerEntry:
    hold: Hold
    model_id: str
    price_version: str
    effective_at: datetime
    currency: str
    state: Literal["reserved", "released", "settled", "uncertain"] = "reserved"
    usage: Usage | None = None
    actual_cost_micro: int | None = None


class Budget:
    """Livro em memória de exposição mensal por micro-USD; operações async sob Lock."""

    def __init__(self, limit_micro: int, tariff: Tariff | None, clock: Clock) -> None:
        if not isinstance(limit_micro, int) or isinstance(limit_micro, bool) or limit_micro < 0:
            raise DialogueError("CONFIG")
        self._limit_micro = limit_micro
        self._tariff = tariff
        self._clock = clock
        self._lock = asyncio.Lock()
        self._frozen = False
        self._holds: dict[UUID, _LedgerEntry] = {}
        self._seen_pairs: set[tuple[str, str]] = set()
        self._settled: dict[str, int] = defaultdict(int)
        self._reserved: dict[str, int] = defaultdict(int)
        self._uncertain: dict[str, int] = defaultdict(int)
        self._budget_80_months: set[str] = set()

    def _month_exposure(self, month: str) -> int:
        return self._settled[month] + self._reserved[month] + self._uncertain[month]

    def exposure(self, month: str) -> int:
        return self._month_exposure(month)

    def _maybe_emit_budget_80(self, month: str) -> None:
        if (
            self._limit_micro > 0
            and month not in self._budget_80_months
            and 5 * self._month_exposure(month) >= 4 * self._limit_micro
        ):
            self._budget_80_months.add(month)
            _LOGGER.info(
                "dialogue_event",
                extra={
                    "trace_id": str(uuid4()),
                    "event": "budget_80",
                    "provider": "gemini",
                    "code": "BUDGET_80",
                    "partial": False,
                    "duration_ms": 0,
                    "cost_micro": self._month_exposure(month),
                },
            )

    async def reserve(self, session_ref: str, turn_id: str) -> Hold:
        _validate_id(session_ref)
        _validate_id(turn_id)
        async with self._lock:
            if self._frozen:
                raise DialogueError("LEDGER_ERROR")
            if self._limit_micro <= 0:
                raise DialogueError("BUDGET_DISABLED")
            if self._tariff is None:
                raise DialogueError("CONFIG")
            now = self._clock.now().astimezone(timezone.utc)
            if self._tariff.effective_at > now:
                raise DialogueError("CONFIG")
            pair = (session_ref, turn_id)
            if pair in self._seen_pairs:
                raise DialogueError("DUPLICATE")

            month = now.strftime("%Y-%m")
            reserve_amount = calculate_cost_micro(_MAX_INPUT_TOKENS, _MAX_OUTPUT_TOKENS, self._tariff)
            if self._month_exposure(month) + reserve_amount > self._limit_micro:
                raise DialogueError("BUDGET_EXCEEDED")

            hold = Hold(
                id=uuid4(),
                month=month,
                session_ref=session_ref,
                turn_id=turn_id,
                amount_micro=reserve_amount,
            )
            self._seen_pairs.add(pair)
            self._reserved[month] += reserve_amount
            self._holds[hold.id] = _LedgerEntry(
                hold=hold,
                model_id=self._tariff.model_id,
                price_version=self._tariff.price_version,
                effective_at=self._tariff.effective_at,
                currency=self._tariff.currency,
            )
            self._maybe_emit_budget_80(month)
            return hold

    async def finish(self, hold: Hold, outcome: Outcome, usage: Usage | None = None) -> None:
        async with self._lock:
            entry = self._holds.get(hold.id)
            if entry is None or entry.hold != hold:
                self._frozen = True
                raise DialogueError("LEDGER_ERROR")

            if entry.state != "reserved":
                if entry.state == outcome and (outcome != "settled" or entry.usage == usage):
                    return
                self._frozen = True
                raise DialogueError("LEDGER_ERROR")

            month = hold.month
            if outcome == "released":
                entry.state = "released"
                self._reserved[month] -= hold.amount_micro
                return

            if outcome == "uncertain":
                entry.state = "uncertain"
                self._reserved[month] -= hold.amount_micro
                self._uncertain[month] += hold.amount_micro
                return

            if outcome == "settled":
                if usage is None or self._tariff is None:
                    self._frozen = True
                    raise DialogueError("LEDGER_ERROR")
                actual_cost = calculate_cost_micro(usage.input_tokens, usage.output_tokens, self._tariff)
                entry.state = "settled"
                entry.usage = usage
                entry.actual_cost_micro = actual_cost
                self._reserved[month] -= hold.amount_micro
                self._settled[month] += actual_cost
                self._maybe_emit_budget_80(month)
                if (
                    usage.input_tokens > _MAX_INPUT_TOKENS
                    or usage.output_tokens > _MAX_OUTPUT_TOKENS
                    or actual_cost > hold.amount_micro
                    or self._month_exposure(month) > self._limit_micro
                ):
                    self._frozen = True
                    raise DialogueError("USAGE_OVERRUN")
                return

            self._frozen = True
            raise DialogueError("LEDGER_ERROR")
