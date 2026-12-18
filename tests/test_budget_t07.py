"""Testes de aceite B01-B03 de tarifa e orçamento em memória (T07)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import logging
import socket

import httpx
import pytest

from app.clock import FakeClock
from app.config import Settings
from app.dialogue import (
    Budget,
    DialogueError,
    Tariff,
    Usage,
    calculate_cost_micro,
    parse_monthly_limit_micro,
)
from app.providers import build_service


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("External network/DNS access is forbidden in T07 tests")

    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny)


def _tariff(**overrides: object) -> Tariff:
    defaults: dict[str, object] = {
        "model_id": "gemini-3.8-flash",
        "price_version": "v1-sim",
        "effective_at": datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
        "currency": "USD",
        "input_rate": 1_250_000,
        "output_rate": 2_500_000,
    }
    defaults.update(overrides)
    return Tariff(**defaults)  # type: ignore[arg-type]


def _mock_transport() -> httpx.MockTransport:
    return httpx.MockTransport(lambda _req: httpx.Response(500))


# --- B01 ---


@pytest.mark.parametrize("limit_env", [None, "0", "0.000000"])
def test_b01_zero_or_absent_limit_disables_gemini(limit_env: str | None) -> None:
    clock = FakeClock()
    env: dict[str, str] = {
        "DIALOGUE_PROVIDER": "gemini",
        "GEMINI_MODEL": "gemini-3.8-flash",
        "GEMINI_API_KEY": "synthetic-key",
    }
    if limit_env is not None:
        env["MONTHLY_LIMIT"] = limit_env
    with pytest.raises(DialogueError) as exc:
        build_service(Settings(), clock, env=env, transport=_mock_transport(), tariff=_tariff())
    assert exc.value.code == "BUDGET_DISABLED"


@pytest.mark.parametrize(
    "bad_limit",
    ["", "-1", "NaN", "1e2", "1,50", "1.1234567", "01", " 1.0", "inf"],
)
def test_b01_invalid_monthly_limit_strings(bad_limit: str) -> None:
    with pytest.raises(DialogueError) as exc:
        parse_monthly_limit_micro(bad_limit)
    assert exc.value.code == "CONFIG"


def test_b01_tariff_absent_future_or_wrong_currency() -> None:
    now = datetime(2026, 12, 17, 14, 0, tzinfo=timezone.utc)
    clock = FakeClock(initial_time=now)

    with pytest.raises(DialogueError) as exc_cur:
        _tariff(currency="BRL")
    assert exc_cur.value.code == "CONFIG"

    async def _run() -> None:
        b_none = Budget(100_000, None, clock)
        with pytest.raises(DialogueError) as exc1:
            await b_none.reserve("s1", "t1")
        assert exc1.value.code == "CONFIG"

        b_future = Budget(100_000, _tariff(effective_at=now + timedelta(seconds=1)), clock)
        with pytest.raises(DialogueError) as exc2:
            await b_future.reserve("s1", "t1")
        assert exc2.value.code == "CONFIG"

    asyncio.run(_run())


# --- B02 ---


def test_b02_arithmetic_vector_exact_boundary_concurrency_duplicate_and_80_alert(
    caplog: pytest.LogCaptureFixture,
) -> None:
    tariff = _tariff()
    assert calculate_cost_micro(8192, 256, tariff) == 10_880
    assert calculate_cost_micro(3, 2, tariff) == 9

    clock = FakeClock()
    month = clock.now().strftime("%Y-%m")

    async def _run() -> None:
        # Igualdade exata aceita; 1 micro abaixo nega
        b_exact = Budget(10_880, tariff, clock)
        h = await b_exact.reserve("s1", "t1")
        assert b_exact.exposure(month) == 10_880
        await b_exact.finish(h, "released")
        assert b_exact.exposure(month) == 0

        b_short = Budget(10_879, tariff, clock)
        with pytest.raises(DialogueError) as exc_ex:
            await b_short.reserve("s1", "t1")
        assert exc_ex.value.code == "BUDGET_EXCEEDED"

        # Duas reservas concorrentes distintas com saldo para uma -> só uma admitida
        b_conc = Budget(15_000, tariff, clock)
        r1, r2 = await asyncio.gather(
            b_conc.reserve("s1", "t1"),
            b_conc.reserve("s2", "t2"),
            return_exceptions=True,
        )
        successes = [r for r in (r1, r2) if not isinstance(r, BaseException)]
        errors = [r for r in (r1, r2) if isinstance(r, DialogueError)]
        assert len(successes) == 1
        assert len(errors) == 1 and errors[0].code == "BUDGET_EXCEEDED"

        # Repetir dupla (session_ref, turn_id) -> DUPLICATE
        b_dup = Budget(100_000, tariff, clock)
        h_dup = await b_dup.reserve("s1", "t1")
        await b_dup.finish(h_dup, "released")
        with pytest.raises(DialogueError) as exc_dup:
            await b_dup.reserve("s1", "t1")
        assert exc_dup.value.code == "DUPLICATE"

        # Alerta único em 80% exatos (10880 / 13600 == 0.80)
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="app.dialogue"):
            b_80 = Budget(13_600, tariff, clock)
            h1 = await b_80.reserve("s1", "t1")
            await b_80.finish(h1, "settled", Usage(3, 2))
            h2 = await b_80.reserve("s1", "t2")
            await b_80.finish(h2, "released")
        alerts = [rec for rec in caplog.records if getattr(rec, "event", None) == "budget_80"]
        assert len(alerts) == 1

    asyncio.run(_run())


# --- B03 ---


def test_b03_finish_outcomes_idempotency_utc_rollover_and_freeze() -> None:
    tariff = _tariff()
    start = datetime(2026, 12, 31, 23, 59, 50, tzinfo=timezone.utc)
    clock = FakeClock(initial_time=start)

    async def _run() -> None:
        budget = Budget(50_000, tariff, clock)
        h_rel = await budget.reserve("s1", "t-rel")
        await budget.finish(h_rel, "released")
        await budget.finish(h_rel, "released")  # idempotente
        assert budget.exposure("2026-12") == 0

        h_unc = await budget.reserve("s1", "t-unc")
        await budget.finish(h_unc, "uncertain")
        assert budget.exposure("2026-12") == 10_880

        # Virada UTC preserva mês original na liquidação
        h_roll = await budget.reserve("s1", "t-roll")
        clock.advance(20.0)  # agora 2027-01-01
        await budget.finish(h_roll, "settled", Usage(3, 2))
        assert budget.exposure("2026-12") == 10_880 + 9
        assert budget.exposure("2027-01") == 0

        # Transição incompatível congela admissões
        with pytest.raises(DialogueError) as exc_incomp:
            await budget.finish(h_roll, "released")
        assert exc_incomp.value.code == "LEDGER_ERROR"

        with pytest.raises(DialogueError) as exc_frozen:
            await budget.reserve("s1", "t-after-freeze")
        assert exc_frozen.value.code == "LEDGER_ERROR"

        # Excesso de uso congela admissões e registra custo integral
        b_over = Budget(50_000, tariff, clock)
        h_over = await b_over.reserve("s1", "t-over")
        with pytest.raises(DialogueError) as exc_over:
            await b_over.finish(h_over, "settled", Usage(20_000, 1_000))
        assert exc_over.value.code == "USAGE_OVERRUN"
        assert b_over.exposure("2027-01") == calculate_cost_micro(20_000, 1_000, tariff)
        with pytest.raises(DialogueError) as exc_over_frozen:
            await b_over.reserve("s1", "t-next")
        assert exc_over_frozen.value.code == "LEDGER_ERROR"

    asyncio.run(_run())


@pytest.mark.parametrize("usage", [Usage(8193, 0), Usage(0, 257)])
def test_b03_usage_overrun_on_token_caps(usage: Usage) -> None:
    clock = FakeClock()
    tariff = Tariff(
        model_id="gemini-3.8-flash",
        price_version="2026-12",
        effective_at=datetime(2026, 12, 1, tzinfo=timezone.utc),
        currency="USD",
        input_rate=1_250_000,
        output_rate=2_500_000,
    )
    budget = Budget(50_000, tariff, clock)

    async def _run() -> None:
        hold = await budget.reserve("s1", "t-cap")
        expected_cost = calculate_cost_micro(usage.input_tokens, usage.output_tokens, tariff)
        assert expected_cost <= hold.amount_micro
        with pytest.raises(DialogueError) as exc:
            await budget.finish(hold, "settled", usage)
        assert exc.value.code == "USAGE_OVERRUN"
        month = clock.now().strftime("%Y-%m")
        assert budget.exposure(month) == expected_cost
        with pytest.raises(DialogueError) as exc_frozen:
            await budget.reserve("s1", "t-after")
        assert exc_frozen.value.code == "LEDGER_ERROR"

    asyncio.run(_run())
