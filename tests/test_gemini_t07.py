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


def test_g02_real_utf8_multibyte_and_crlf_split() -> None:
    clock = FakeClock()
    ev1 = {
        "modelVersion": ALLOWED_GEMINI_MODEL,
        "candidates": [{"index": 0, "content": {"parts": [{"text": "Olá, coração! 🚀"}]}}],
    }
    ev2 = {
        "modelVersion": ALLOWED_GEMINI_MODEL,
        "candidates": [{"index": 0, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 3, "totalTokenCount": 5},
    }
    raw1 = f"data: {json.dumps(ev1, ensure_ascii=False)}\r\n\r\n".encode("utf-8")
    raw2 = f"data: {json.dumps(ev2, ensure_ascii=False)}\r\n\r\n".encode("utf-8")
    # Cortar exatamente dentro de 'ç' (C3 A7) e '🚀' (F0 9F 9A 80) e entre \r e \n
    idx_c = raw1.index("ç".encode("utf-8")) + 1
    idx_rocket = raw1.index("🚀".encode("utf-8")) + 2
    idx_crlf = len(raw1) - 3
    chunks = [raw1[:idx_c], raw1[idx_c:idx_rocket], raw1[idx_rocket:idx_crlf], raw1[idx_crlf:], raw2]

    service = build_service(
        _settings(),
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "synthetic-key",
        },
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                stream=_ByteChunksStream(chunks),
            )
        ),
        tariff=_tariff(),
    )

    async def _run() -> list[Segment]:
        async with aclosing(service.responder(_ctx(), _turn(), Cancellation(0))) as gen:
            return [s async for s in gen]

    segs = asyncio.run(_run())
    assert [s.text for s in segs] == ["Olá, coração! 🚀"]


def test_g04_read_timeout_sse_unavailable_and_1mib_limit() -> None:
    clock = FakeClock()
    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }

    # 1. httpx.ReadTimeout (diferente de status 408)
    svc_timeout = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ReadTimeout("read-timeout"))),
        tariff=_tariff(),
    )
    with pytest.raises(DialogueError) as exc_to:
        asyncio.run(anext(svc_timeout.responder(_ctx(), _turn(turn_id="t-to"), Cancellation(0))))
    assert (exc_to.value.code, exc_to.value.retryable) == ("TIMEOUT", True)

    # 2. SSE UNAVAILABLE
    sse_unavail = _sse_event({"error": {"code": 503, "status": "UNAVAILABLE"}})
    svc_unavail = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse_unavail)
        ),
        tariff=_tariff(),
    )
    with pytest.raises(DialogueError) as exc_un:
        asyncio.run(anext(svc_unavail.responder(_ctx(), _turn(turn_id="t-un"), Cancellation(0))))
    assert (exc_un.value.code, exc_un.value.retryable) == ("UNAVAILABLE", True)

    # 3. Limite agregado de corpo > 1 MiB (1_048_576 bytes)
    chunk_32k = b"a" * 32_768
    big_chunks = [b"data: " + chunk_32k + b"\n" for _ in range(33)]
    svc_big = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_ByteChunksStream(big_chunks),
            )
        ),
        tariff=_tariff(),
    )
    with pytest.raises(DialogueError) as exc_big:
        asyncio.run(anext(svc_big.responder(_ctx(), _turn(turn_id="t-big"), Cancellation(0))))
    assert (exc_big.value.code, exc_big.value.retryable) == ("PROTOCOL", False)


@pytest.mark.parametrize("bad_reason", [[], {}, 123, True])
def test_g05_non_textual_finish_reason_returns_protocol_and_retains_hold(bad_reason: object) -> None:
    clock = FakeClock()
    calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = _sse_event(
            {
                "modelVersion": ALLOWED_GEMINI_MODEL,
                "candidates": [{"index": 0, "finishReason": bad_reason}],
            }
        )
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=body)

    service = build_service(
        _settings(),
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "synthetic-key",
        },
        transport=httpx.MockTransport(_handler),
        tariff=_tariff(),
    )
    with pytest.raises(DialogueError) as exc:
        asyncio.run(anext(service.responder(_ctx(), _turn(), Cancellation(0))))
    assert (exc.value.code, exc.value.retryable, exc.value.partial) == ("PROTOCOL", False, False)
    assert calls == 1
    assert service._budget.exposure(clock.now().strftime("%Y-%m")) == 10_880


def test_g06_root_info_logs_exclude_url_and_preserve_global_httpx_policy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    env = {
        "DIALOGUE_PROVIDER": "gemini",
        "MONTHLY_LIMIT": "1.00",
        "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
        "GEMINI_API_KEY": "synthetic-key",
    }
    ok_body = _sse_event(
        {
            "modelVersion": ALLOWED_GEMINI_MODEL,
            "candidates": [{"index": 0, "content": {"parts": [{"text": "ok"}]}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        }
    )
    svc_ok = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=ok_body)
        ),
        tariff=_tariff(),
    )
    svc_429 = build_service(
        _settings(),
        clock,
        env=env,
        transport=httpx.MockTransport(lambda _r: httpx.Response(429)),
        tariff=_tariff(),
    )

    async def _run() -> None:
        async with aclosing(svc_ok.responder(_ctx(), _turn(turn_id="t-ok"), Cancellation(0))) as gen:
            assert [s.text async for s in gen] == ["ok"]
        with pytest.raises(DialogueError) as exc:
            await anext(svc_429.responder(_ctx(), _turn(turn_id="t-429"), Cancellation(0)))
        assert exc.value.code == "QUOTA"

    with caplog.at_level(logging.INFO):
        asyncio.run(_run())
    assert not any(
        "https://" in rec.getMessage() or "generativelanguage.googleapis.com" in rec.getMessage()
        for rec in caplog.records
    )

    # Política global do logger httpx fora do GeminiProvider não é alterada
    caplog.clear()
    async def _outside() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: httpx.Response(200))) as client:
            await client.get("https://example.invalid/ping")

    with caplog.at_level(logging.INFO):
        asyncio.run(_outside())
    assert any("https://example.invalid/ping" in rec.getMessage() for rec in caplog.records)


def test_g05_finish_reason_null_with_text_raises_protocol_before_yield() -> None:
    clock = FakeClock()
    calls = 0
    bad_ev = _sse_event(
        {
            "modelVersion": ALLOWED_GEMINI_MODEL,
            "candidates": [
                {
                    "index": 0,
                    "finishReason": None,
                    "content": {"parts": [{"text": "texto-nao-entregue"}]},
                }
            ],
        }
    )
    stop_ev = _sse_event(
        {
            "modelVersion": ALLOWED_GEMINI_MODEL,
            "candidates": [{"index": 0, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 2, "candidatesTokenCount": 1, "totalTokenCount": 3},
        }
    )

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=bad_ev + stop_ev)

    service = build_service(
        _settings(),
        clock,
        env={
            "DIALOGUE_PROVIDER": "gemini",
            "MONTHLY_LIMIT": "1.00",
            "GEMINI_MODEL": ALLOWED_GEMINI_MODEL,
            "GEMINI_API_KEY": "synthetic-key",
        },
        transport=httpx.MockTransport(_handler),
        tariff=_tariff(),
    )

    async def _run() -> None:
        async with aclosing(service.responder(_ctx(), _turn(turn_id="t-null-fr"), Cancellation(0))) as gen:
            with pytest.raises(DialogueError) as exc:
                await anext(gen)
            assert (exc.value.code, exc.value.partial, exc.value.retryable) == ("PROTOCOL", False, False)

    asyncio.run(_run())
    assert calls == 1
    assert service._budget.exposure(clock.now().strftime("%Y-%m")) > 0


def test_g06_independent_httpx_client_logs_info_while_stream_paused_at_yield(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = FakeClock()
    ev1 = _sse_event(
        {
            "modelVersion": ALLOWED_GEMINI_MODEL,
            "candidates": [{"index": 0, "content": {"parts": [{"text": "parte-1"}]}}],
        }
    )
    ev2 = _sse_event(
        {
            "modelVersion": ALLOWED_GEMINI_MODEL,
            "candidates": [{"index": 0, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 1, "candidatesTokenCount": 1, "totalTokenCount": 2},
        }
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
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=ev1 + ev2)
        ),
        tariff=_tariff(),
    )
    probe_url = "https://generativelanguage.googleapis.com/independent-probe"

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(204)),
            trust_env=False,
        ) as other:
            async with aclosing(service.responder(_ctx(), _turn(turn_id="t-yield-log"), Cancellation(0))) as gen:
                first = await anext(gen)
                assert first.text == "parte-1"
                resp = await other.get(probe_url)
                assert resp.status_code == 204

    with caplog.at_level(logging.INFO):
        asyncio.run(_run())

    assert any(rec.name == "httpx" and probe_url in rec.getMessage() for rec in caplog.records)
    assert not any("streamGenerateContent" in rec.getMessage() for rec in caplog.records)
    assert not logging.getLogger("httpx").filters
    assert not logging.getLogger("httpcore").filters
