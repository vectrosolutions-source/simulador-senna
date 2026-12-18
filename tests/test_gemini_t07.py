"""Testes de aceite G01-G06 do adaptador Gemini simulado (T07)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import aclosing
from datetime import datetime, timezone
import json
import logging
import socket

import httpx
import pytest

from app.clock import FakeClock
from app.config import Settings
from app.dialogue import (
    Cancellation,
    Context,
    Delta,
    DialogueError,
    Message,
    Past,
    Prompt,
    Scope,
    Segment,
    Tariff,
    Turn,
    calculate_cost_micro,
)
from app.providers import ALLOWED_GEMINI_MODEL, GeminiProvider, build_service


@pytest.fixture(autouse=True)
def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    def _deny(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("External network/DNS access is forbidden in T07 tests")

    monkeypatch.setattr(socket, "getaddrinfo", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(socket.socket, "connect_ex", _deny)


def _settings() -> Settings:
    return Settings(
        app_env="sim",
        instance_name="lab",
        gateway_mode="sim",
        allowed_contacts=frozenset({"u1"}),
        max_call_seconds=600,
        memory_enabled=False,
        calls_enabled=True,
    )


def _scope() -> Scope:
    return Scope(
        instance="lab",
        contact_id="u1",
        conversation_id="conv-g",
        character_id="senna",
        version="v1",
        session_ref="sess-g",
    )


def _ctx(history: tuple[Past, ...] = ()) -> Context:
    return Context(
        scope=_scope(),
        allowed=True,
        deleted=False,
        memory_opt_in=False,
        first_turn=True,
        started_monotonic=0.0,
        history=history,
    )


def _turn(turn_id: str = "tg-1", text: str = "Olá") -> Turn:
    return Turn(scope=_scope(), turn_id=turn_id, channel="text", generation=0, text=text)


def _tariff(model_id: str = ALLOWED_GEMINI_MODEL) -> Tariff:
    return Tariff(
        model_id=model_id,
        price_version="v1-sim",
        effective_at=datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc),
        currency="USD",
        input_rate=1_250_000,
        output_rate=2_500_000,
    )


def _sse_event(obj: dict[str, object], sep: str = "\n") -> bytes:
    return f"data: {json.dumps(obj)}{sep}{sep}".encode("utf-8")


class _ByteChunksStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.closed = True


# --- G01 ---


@pytest.mark.parametrize(
    "env,tariff,use_mock,expected_code",
    [
        ({"DIALOGUE_PROVIDER": "openai"}, _tariff(), True, "CONFIG"),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
                "GEMINI_API_KEY": "",
            },
            _tariff(),
            True,
            "CONFIG",
        ),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_API_KEY": "key-ok",
            },
            _tariff(),
            True,
            "CONFIG",
        ),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_MODEL": "gemini-2.5-flash",
                "GEMINI_API_KEY": "key-ok",
            },
            _tariff(),
            True,
            "MODEL_MISMATCH",
        ),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_MODEL": "gemini-3.8-flash/../../other",
                "GEMINI_API_KEY": "key-ok",
            },
            _tariff(),
            True,
            "MODEL_MISMATCH",
        ),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
                "GEMINI_API_KEY": "key-ok",
            },
            _tariff("gemini-other"),
            True,
            "MODEL_MISMATCH",
        ),
        (
            {
                "DIALOGUE_PROVIDER": "gemini",
                "MONTHLY_LIMIT": "1.00",
                "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
                "GEMINI_API_KEY": "key-ok",
            },
            _tariff(),
            False,
            "LIVE_DISABLED",
        ),
    ],
)
def test_g01_config_model_mismatch_and_live_disabled(
    env: dict[str, str], tariff: Tariff, use_mock: bool, expected_code: str
) -> None:
    clock = FakeClock()
    calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(500)

    transport = httpx.MockTransport(_handler) if use_mock else None
    with pytest.raises(DialogueError) as exc:
        build_service(_settings(), clock, env=env, transport=transport, tariff=tariff)
    assert exc.value.code == expected_code
    assert calls == 0


# --- G02 ---


def test_g02_single_post_fragmented_utf8_crlf_thought_and_usage() -> None:
    clock = FakeClock()
    captured: list[httpx.Request] = []

    ev1 = {
        "modelVersion": ALLOWED_GEMINI_MODEL,
        "candidates": [
            {
                "index": 0,
                "content": {
                    "parts": [
                        {"thought": True, "text": "raciocínio oculto"},
                        {"text": "Olá, "},
                        {"text": "coração!"},
                    ]
                },
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 1,
            "totalTokenCount": 4,
        },
    }
    ev2 = {
        "modelVersion": ALLOWED_GEMINI_MODEL,
        "candidates": [{"index": 0, "finishReason": "STOP"}],
        "usageMetadata": {
            "promptTokenCount": 3,
            "candidatesTokenCount": 1,
            "thoughtsTokenCount": 1,
            "cachedContentTokenCount": 1,
            "totalTokenCount": 5,
        },
    }
    raw_stream = (
        b": keep-alive\r\n\r\n"
        + _sse_event(ev1, sep="\r\n")
        + _sse_event(ev2, sep="\r\n")
    )
    # Fragmentar no meio de UTF-8 multibyte ('ç'/'ã') e CRLF
    chunks = [raw_stream[:30], raw_stream[30:95], raw_stream[95:140], raw_stream[140:]]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(request)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream; charset=utf-8"},
            stream=_ByteChunksStream(chunks),
        )

    transport = httpx.MockTransport(_handler)
    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key-123",
    }
    service = build_service(_settings(), clock, env=env, transport=transport, tariff=_tariff())

    async def _run() -> list[Segment]:
        async with aclosing(service.responder(_ctx(), _turn(), Cancellation(0))) as gen:
            return [s async for s in gen]

    segs = asyncio.run(_run())
    assert len(captured) == 1
    req = captured[0]
    assert req.method == "POST"
    assert str(req.url) == (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{ALLOWED_GEMINI_MODEL}:streamGenerateContent?alt=sse"
    )
    assert req.headers["x-goog-api-key"] == "synthetic-key-123"
    payload = json.loads(req.content.decode("utf-8"))
    assert payload["generationConfig"] == {"candidateCount": 1, "maxOutputTokens": 256}
    assert "scope" not in payload and "contact_id" not in payload
    assert [s.text for s in segs] == ["Olá, coração!"]
    month = clock.now().strftime("%Y-%m")
    assert service._budget.exposure(month) == calculate_cost_micro(3, 2, _tariff())


# --- G03 ---


@pytest.mark.parametrize(
    "events,expected_partial",
    [
        ([{"candidates": [{"index": 0, "content": {"parts": [{"text": "x"}]}}]}], False),
        (
            [
                {
                    "modelVersion": "gemini-other",
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "x"}]}}],
                }
            ],
            False,
        ),
        (
            [
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "ok"}]}}],
                },
                {
                    "modelVersion": "gemini-other",
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "bad"}]}}],
                },
            ],
            True,
        ),
    ],
)
def test_g03_model_version_mismatch_blocks_and_retains_uncertain(
    events: list[dict[str, object]], expected_partial: bool
) -> None:
    clock = FakeClock()
    calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = b"".join(_sse_event(ev) for ev in events)
        return httpx.Response(
            200, headers={"Content-Type": "text/event-stream"}, content=body
        )

    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }
    service = build_service(
        _settings(), clock, env=env, transport=httpx.MockTransport(_handler), tariff=_tariff()
    )
    received: list[Segment] = []

    async def _run() -> None:
        with pytest.raises(DialogueError) as exc:
            async with aclosing(service.responder(_ctx(), _turn(), Cancellation(0))) as gen:
                async for seg in gen:
                    received.append(seg)
        assert exc.value.code == "MODEL_MISMATCH"
        assert exc.value.partial is expected_partial

    asyncio.run(_run())
    assert calls == 1
    assert all("bad" not in s.text for s in received)
    assert service._budget.exposure(clock.now().strftime("%Y-%m")) == 10_880


# --- G04 ---


@pytest.mark.parametrize(
    "status_code,expected_code,expected_retryable",
    [
        (429, "QUOTA", False),
        (401, "AUTH", False),
        (403, "AUTH", False),
        (404, "MODEL_UNAVAILABLE", False),
        (408, "TIMEOUT", True),
        (503, "UNAVAILABLE", True),
        (302, "PROTOCOL", False),
    ],
)
def test_g04_http_error_mapping_no_retry(
    status_code: int, expected_code: str, expected_retryable: bool
) -> None:
    clock = FakeClock()
    calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, headers={"Location": "https://evil.test"})

    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }
    service = build_service(
        _settings(), clock, env=env, transport=httpx.MockTransport(_handler), tariff=_tariff()
    )

    async def _run() -> None:
        with pytest.raises(DialogueError) as exc:
            async with aclosing(service.responder(_ctx(), _turn(), Cancellation(0))) as gen:
                await anext(gen)
        assert exc.value.code == expected_code
        assert exc.value.retryable is expected_retryable

    asyncio.run(_run())
    assert calls == 1
    assert service._budget.exposure(clock.now().strftime("%Y-%m")) == 10_880


def test_g04_sse_resource_exhausted_and_stream_drop_after_partial() -> None:
    clock = FakeClock()

    def _sse_err(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_event({"error": {"status": "RESOURCE_EXHAUSTED"}}),
        )

    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }
    s1 = build_service(
        _settings(), clock, env=env, transport=httpx.MockTransport(_sse_err), tariff=_tariff()
    )

    async def _run1() -> None:
        with pytest.raises(DialogueError) as exc:
            async with aclosing(s1.responder(_ctx(), _turn(), Cancellation(0))) as gen:
                await anext(gen)
        assert exc.value.code == "QUOTA"

    asyncio.run(_run1())

    class _DropStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "ok"}]}}],
                }
            )
            raise httpx.ReadError("drop")

    s2 = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_DropStream())
        ),
        tariff=_tariff(),
    )

    async def _run2() -> None:
        with pytest.raises(DialogueError) as exc:
            async with aclosing(s2.responder(_ctx(), _turn(), Cancellation(0))) as gen:
                async for _ in gen:
                    pass
        assert exc.value.code == "UNAVAILABLE"
        assert exc.value.partial is True
        assert exc.value.retryable is False

    asyncio.run(_run2())


# --- G05 ---


@pytest.mark.parametrize(
    "raw_body,expected_code",
    [
        (b"data: {bad json\n\n", "PROTOCOL"),
        (b"data: " + b"a" * 65_537 + b"\n\n", "PROTOCOL"),
        (
            _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [{"index": 0}, {"index": 1}],
                }
            ),
            "PROTOCOL",
        ),
        (
            _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [
                        {"index": 0, "content": {"parts": [{"functionCall": {"name": "x"}}]}}
                    ],
                }
            ),
            "PROTOCOL",
        ),
        (
            _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "promptFeedback": {"blockReason": "SAFETY"},
                }
            ),
            "BLOCKED",
        ),
        (
            _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "hi"}]}}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
                }
            ),
            "PROTOCOL",  # falta STOP
        ),
        (
            _sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [{"index": 0, "content": {"parts": [{"text": "hi"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 99},
                }
            ),
            "PROTOCOL",  # totalTokenCount inconsistente
        ),
    ],
)
def test_g05_sse_protocol_and_blocked_errors(raw_body: bytes, expected_code: str) -> None:
    clock = FakeClock()
    provider = GeminiProvider(
        model_id=ALLOWED_GEMINI_MODEL,
        api_key="synthetic-key",
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=raw_body)
        ),
    )
    service = build_service(
        _settings(),
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "synthetic-key",
        },
        transport=provider._transport,
        tariff=_tariff(),
    )

    async def _run() -> None:
        with pytest.raises(DialogueError) as exc:
            async with aclosing(service.responder(_ctx(), _turn(), Cancellation(0))) as gen:
                async for _ in gen:
                    pass
        assert exc.value.code == expected_code

    asyncio.run(_run())


def test_g05_cancel_pending_http_read_closes_response_and_retains_uncertain() -> None:
    clock = FakeClock()
    started = asyncio.Event()
    closed_flag = False

    class _BlockingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            started.set()
            await asyncio.Event().wait()
            yield b""

        async def aclose(self) -> None:
            nonlocal closed_flag
            closed_flag = True

    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }
    service = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_BlockingStream())
        ),
        tariff=_tariff(),
    )

    async def _run() -> None:
        token = Cancellation(0)
        async with aclosing(service.responder(_ctx(), _turn(), token)) as gen:
            task = asyncio.create_task(anext(gen))
            await started.wait()
            token.cancel()
            with pytest.raises(DialogueError) as exc:
                await task
            assert exc.value.code == "CANCELLED"

    asyncio.run(_run())
    assert closed_flag is True
    assert service._budget.exposure(clock.now().strftime("%Y-%m")) == 10_880


# --- G06 ---


def test_g06_zero_canary_leakage_in_logs_output_repr_and_errors(
    caplog: pytest.LogCaptureFixture, capsys: pytest.CaptureFixture[str]
) -> None:
    canaries = [
        "CANARY_KEY_SECRET_999",
        "CANARY_PROMPT_USER_888",
        "CANARY_CONTACT_777",
        "CANARY_HISTORY_666",
        "CANARY_RESPONSE_555",
        "CANARY_EXC_444",
    ]
    clock = FakeClock()
    scope = Scope(
        instance="lab",
        contact_id="CANARY_CONTACT_777",
        conversation_id="conv-canary",
        character_id="senna",
        version="v1",
        session_ref="sess-canary",
    )
    settings = Settings(instance_name="lab", allowed_contacts=frozenset({"CANARY_CONTACT_777"}))
    past_u = Past(
        turn=Turn(scope=scope, turn_id="tu-1", channel="text", generation=0, text="CANARY_HISTORY_666"),
        role="user",
        status="completed",
        occurred_at=datetime(2026, 12, 17, 13, 0, tzinfo=timezone.utc),
        expires_at=None,
        delivered=True,
    )
    past_a = Past(
        turn=Turn(scope=scope, turn_id="ta-1", channel="text", generation=0, text="ok"),
        role="assistant",
        status="completed",
        occurred_at=datetime(2026, 12, 17, 13, 1, tzinfo=timezone.utc),
        expires_at=None,
        delivered=True,
    )
    ctx = Context(
        scope=scope,
        allowed=True,
        deleted=False,
        memory_opt_in=False,
        first_turn=True,
        started_monotonic=0.0,
        history=(past_u, past_a),
    )
    turno = Turn(scope=scope, turn_id="tc-1", channel="text", generation=0, text="CANARY_PROMPT_USER_888")

    def _ok_handler(_req: httpx.Request) -> httpx.Response:
        clock.advance(0.05)
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=_sse_event(
                {
                    "modelVersion": ALLOWED_GEMINI_MODEL,
                    "candidates": [
                        {
                            "index": 0,
                            "content": {"parts": [{"text": "CANARY_RESPONSE_555"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2, "totalTokenCount": 5},
                }
            ),
        )

    provider = GeminiProvider(
        model_id=ALLOWED_GEMINI_MODEL,
        api_key="CANARY_KEY_SECRET_999",
        transport=httpx.MockTransport(_ok_handler),
    )
    service = build_service(
        settings,
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "CANARY_KEY_SECRET_999",
        },
        transport=provider._transport,
        tariff=_tariff(),
    )

    with caplog.at_level(logging.INFO, logger="app.dialogue"):
        async def _run_ok() -> list[Segment]:
            async with aclosing(service.responder(ctx, turno, Cancellation(0))) as gen:
                return [s async for s in gen]

        segs = asyncio.run(_run_ok())

    # Falha com exceção de transporte contendo canário
    def _err_handler(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("CANARY_EXC_444")

    s_err = build_service(
        settings,
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "CANARY_KEY_SECRET_999",
        },
        transport=httpx.MockTransport(_err_handler),
        tariff=_tariff(),
    )
    with caplog.at_level(logging.INFO, logger="app.dialogue"):
        async def _run_err() -> str:
            try:
                async with aclosing(s_err.responder(ctx, Turn(scope=scope, turn_id="tc-2", channel="text", generation=0, text="CANARY_PROMPT_USER_888"), Cancellation(0))) as gen:
                    await anext(gen)
            except DialogueError as err:
                return f"{err!s} {err!r}"
            return ""

        err_str = asyncio.run(_run_err())

    captured = capsys.readouterr()
    repr_blob = " ".join(
        [
            repr(scope),
            repr(turno),
            repr(past_u),
            repr(ctx),
            repr(Message(role="user", text="CANARY_PROMPT_USER_888")),
            repr(Prompt(system="CANARY_PROMPT_USER_888", messages=())),
            repr(Delta("CANARY_RESPONSE_555")),
            repr(segs[0]),
            repr(provider),
            err_str,
            caplog.text,
            captured.out,
            captured.err,
        ]
    )
    for canary in canaries:
        assert canary not in repr_blob

    first_deltas = [r for r in caplog.records if getattr(r, "event", None) == "first_delta"]
    assert len(first_deltas) == 1
    assert getattr(first_deltas[0], "duration_ms", -1) >= 50
