"""Testes determinísticos de controle de sessão, fila 200 ms, barge-in e isolamento (T11)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import AsyncIterator

import pytest

from app.clock import FakeClock
from app.config import Settings
from app.gateway.events import AudioFrame, CallOfferEvent
from app.gateway.fake import FakeGateway
from app.voice.media_poc import FRAME_BYTES
from app.voice.pipeline import VoiceCallController
from app.voice.session import CallSessionManager, CallState
from app.voice.tts import FakeTTS


def _start_call(
    call_id: str = "c1",
    *,
    clock: FakeClock | None = None,
    gateway: FakeGateway | None = None,
    manager: CallSessionManager | None = None,
) -> tuple[VoiceCallController, CallSessionManager, FakeGateway, FakeClock]:
    clk = clock or FakeClock()
    gw = gateway or FakeGateway()
    mgr = manager or CallSessionManager(Settings(allowed_contacts=frozenset({"u1"})), gw, clk)
    offer = CallOfferEvent(
        instance="lab",
        event_id=f"evt-{call_id}",
        contact="u1",
        call_id=call_id,
        at=datetime(2026, 12, 20, 19, 0, 0, tzinfo=timezone.utc),
    )
    out = mgr.handle_offer(offer)
    assert out.action == "accepted" and out.session is not None
    ctrl = VoiceCallController(session=out.session, session_manager=mgr, gateway=gw, clock=clk, max_queue_ms=200)
    return ctrl, mgr, gw, clk


def _frame(call_id: str, seq: int, generation: int, monotonic_s: float = 0.0) -> AudioFrame:
    return AudioFrame(
        call_id=call_id,
        direction="outbound",
        sequence=seq,
        generation=generation,
        monotonic_s=monotonic_s,
        payload=b"\x01\x02" * (FRAME_BYTES // 2),
    )


def test_barge_in_cancels_generation_flushes_queue_and_discards_stale_blocks() -> None:
    ctrl, _mgr, gw, clk = _start_call("c1")
    old_token = ctrl.current_cancellation
    assert ctrl.generation == 0

    # Enfileira 2 frames da geração 0
    assert ctrl.submit_outbound_frame(_frame("c1", 0, generation=0)) == "enqueued"
    assert ctrl.submit_outbound_frame(_frame("c1", 1, generation=0)) == "enqueued"
    assert len(ctrl.queue) == 2

    # Usuário fala por cima (barge-in)
    new_gen = ctrl.interrupt_barge_in()
    assert new_gen == 1
    assert old_token.cancelled is True
    assert ctrl.current_cancellation.cancelled is False
    assert len(ctrl.queue) == 0
    assert ctrl.queue.flushed_frames == 2

    # Bloco atrasado da geração 0 chegando após o cancelamento é descartado
    assert ctrl.submit_outbound_frame(_frame("c1", 2, generation=0)) == "dropped_stale"
    assert ctrl.queue.dropped_stale_frames == 1

    # Bloco da nova geração 1 é aceito e entregue ao gateway
    clk.advance(0.05)
    assert ctrl.submit_outbound_frame(_frame("c1", 3, generation=1, monotonic_s=clk.monotonic())) == "enqueued"
    clk.advance(0.02)
    sent = ctrl.drain_one_to_gateway()
    assert sent is not None and sent.generation == 1
    assert ctrl.queue.max_observed_delay_ms == 20.0
    assert len(gw.sent_frames) == 1


def test_outbound_queue_enforces_200ms_limit_and_counts_drops() -> None:
    ctrl, _mgr, _gw, _clk = _start_call("c-queue")
    # 200 ms / 60 ms por frame = máximo 3 frames (180 ms)
    assert ctrl.queue.max_frames == 3

    assert ctrl.submit_outbound_frame(_frame("c-queue", 0, 0)) == "enqueued"
    assert ctrl.submit_outbound_frame(_frame("c-queue", 1, 0)) == "enqueued"
    assert ctrl.submit_outbound_frame(_frame("c-queue", 2, 0)) == "enqueued"
    # 4º frame excede 200 ms → contrapressão/descarte medido
    assert ctrl.submit_outbound_frame(_frame("c-queue", 3, 0)) == "dropped_overflow"
    assert ctrl.queue.dropped_overflow_frames == 1
    assert len(ctrl.queue) == 3


def test_parallel_stream_interrupted_records_only_emitted_segments() -> None:
    ctrl, _mgr, gw, _clk = _start_call("c-barge")

    async def _segments() -> AsyncIterator[str]:
        yield "Primeira frase emitida."
        # Simula fala humana interrompendo antes da segunda frase
        ctrl.interrupt_barge_in()
        yield "Segunda frase que nunca deve virar fato."

    async def _run() -> None:
        turn = await ctrl.stream_response_turn(
            _segments(),
            FakeTTS(frames_per_call=2),
            drain_immediately=True,
        )
        assert turn.status == "interrupted"
        assert turn.emitted_segments == ["Primeira frase emitida."]
        assert "Segunda frase" not in turn.emitted_text
        assert len(gw.sent_frames) == 2

    asyncio.run(_run())


def test_error_in_tts_cleans_up_buffers_and_releases_call_slot() -> None:
    ctrl, mgr, gw, clk = _start_call("c-err")

    async def _segments() -> AsyncIterator[str]:
        yield "Vai falhar no TTS"

    async def _run() -> None:
        with pytest.raises(RuntimeError, match="tts_crash"):
            await ctrl.stream_response_turn(_segments(), FakeTTS(fail_with=RuntimeError("tts_crash")))

    asyncio.run(_run())

    assert ctrl.state == CallState.CLOSED
    assert mgr.active_session is None
    assert len(ctrl.queue) == 0
    assert gw.ended_calls == [("lab", "c-err", "pipeline_error")]

    # Nova chamada funciona normalmente após limpeza do erro
    ctrl2, _, _, _ = _start_call("c-next", clock=clk, gateway=gw, manager=mgr)
    assert ctrl2.state == CallState.ACTIVE


def test_call_separation_ignores_foreign_and_closed_call_frames() -> None:
    ctrl, mgr, gw, clk = _start_call("c-alpha")

    # Frame pertencente a outra chamada é ignorado
    assert ctrl.submit_outbound_frame(_frame("c-beta", 0, 0)) == "ignored_wrong_call"
    assert ctrl.ignored_wrong_call_frames == 1
    assert len(ctrl.queue) == 0

    # Encerrar c-alpha e iniciar c-beta; frames atrasados para c-alpha não afetam c-beta
    ctrl.close("normal_hangup")
    assert ctrl.submit_outbound_frame(_frame("c-alpha", 1, 0)) == "ignored_not_active"
    assert ctrl.ignored_closed_frames == 1

    ctrl_beta, _, _, _ = _start_call("c-beta", clock=clk, gateway=gw, manager=mgr)
    assert ctrl_beta.submit_outbound_frame(_frame("c-beta", 0, 0)) == "enqueued"
    assert len(ctrl_beta.queue) == 1
