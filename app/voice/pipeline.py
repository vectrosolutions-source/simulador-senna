"""Controle de sessão de voz, fila de saída limitada (200 ms) e barge-in cancelável (T11)."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass, field
from typing import AsyncIterator, Literal

from app.clock import Clock, SystemClock
from app.dialogue.cancellation import Cancellation
from app.gateway.events import AudioFrame
from app.gateway.fake import GatewayPort
from app.voice.media_poc import FRAME_DURATION_S
from app.voice.session import CallSession, CallSessionManager, CallState
from app.voice.tts import TTSPort


@dataclass(frozen=True)
class QueuedAudioItem:
    frame: AudioFrame
    enqueued_monotonic: float


@dataclass
class OutboundAudioQueue:
    """Fila de saída limitada em ms (padrão 200 ms) com descarte de gerações antigas e métricas."""

    max_ms: int = 200
    frame_duration_ms: int = int(FRAME_DURATION_S * 1000)  # 60 ms
    _items: deque[QueuedAudioItem] = field(default_factory=deque)
    dropped_stale_frames: int = 0
    dropped_overflow_frames: int = 0
    flushed_frames: int = 0
    max_observed_delay_ms: float = 0.0

    @property
    def max_frames(self) -> int:
        return max(1, self.max_ms // self.frame_duration_ms)

    def __len__(self) -> int:
        return len(self._items)

    def try_enqueue(
        self,
        frame: AudioFrame,
        *,
        current_generation: int,
        now_monotonic: float,
    ) -> Literal["enqueued", "dropped_stale", "dropped_overflow"]:
        if frame.generation != current_generation:
            self.dropped_stale_frames += 1
            return "dropped_stale"
        if len(self._items) >= self.max_frames:
            self.dropped_overflow_frames += 1
            return "dropped_overflow"
        self._items.append(QueuedAudioItem(frame=frame, enqueued_monotonic=now_monotonic))
        return "enqueued"

    def flush(self) -> int:
        count = len(self._items)
        self._items.clear()
        self.flushed_frames += count
        return count

    def pop_next(self, *, current_generation: int, now_monotonic: float) -> AudioFrame | None:
        while self._items:
            item = self._items.popleft()
            if item.frame.generation != current_generation:
                self.dropped_stale_frames += 1
                continue
            delay_ms = max(0.0, (now_monotonic - item.enqueued_monotonic) * 1000.0)
            if delay_ms > self.max_observed_delay_ms:
                self.max_observed_delay_ms = round(delay_ms, 3)
            return item.frame
        return None


@dataclass
class SpokenTurnRecord:
    generation: int
    status: Literal["in_progress", "completed", "interrupted", "failed"]
    emitted_segments: list[str] = field(default_factory=list)
    emitted_frames: int = 0

    @property
    def emitted_text(self) -> str:
        return " ".join(self.emitted_segments).strip()


class VoiceCallController:
    """Controla uma chamada ativa com gerações canceláveis, fila limitada e limpeza garantida."""

    def __init__(
        self,
        *,
        session: CallSession,
        session_manager: CallSessionManager,
        gateway: GatewayPort,
        clock: Clock | None = None,
        max_queue_ms: int = 200,
    ) -> None:
        self._session = session
        self._manager = session_manager
        self._gateway = gateway
        self._clock = clock or SystemClock()
        self.queue = OutboundAudioQueue(max_ms=max_queue_ms)
        self._generation: int = session.generation
        self._active_cancellation = Cancellation(generation=self._generation)
        self._active_tts_cancel = asyncio.Event()
        self._active_turn: SpokenTurnRecord | None = None
        self.turn_history: list[SpokenTurnRecord] = []
        self._seq: int = 0
        self.ignored_wrong_call_frames: int = 0
        self.ignored_closed_frames: int = 0

    @property
    def call_id(self) -> str:
        return self._session.call_id

    @property
    def instance(self) -> str:
        return self._session.instance

    @property
    def state(self) -> CallState:
        return self._session.state

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def current_cancellation(self) -> Cancellation:
        return self._active_cancellation

    def interrupt_barge_in(self) -> int:
        """Executa barge-in: incrementa generation, cancela geração/TTS, limpa fila e marca turno interrompido."""
        if self._session.state != CallState.ACTIVE:
            return self._generation

        self._active_cancellation.cancel()
        self._active_tts_cancel.set()
        self.queue.flush()

        if self._active_turn is not None and self._active_turn.status == "in_progress":
            self._active_turn.status = "interrupted"
            self.turn_history.append(self._active_turn)
            self._active_turn = None

        self._generation += 1
        self._session.generation = self._generation
        self._active_cancellation = Cancellation(generation=self._generation)
        self._active_tts_cancel = asyncio.Event()
        return self._generation

    def submit_outbound_frame(self, frame: AudioFrame) -> str:
        """Valida separação de chamada, estado ativo, geração atual e limite da fila."""
        if frame.call_id != self.call_id:
            self.ignored_wrong_call_frames += 1
            return "ignored_wrong_call"
        if self._session.state != CallState.ACTIVE:
            self.ignored_closed_frames += 1
            return "ignored_not_active"
        return self.queue.try_enqueue(
            frame,
            current_generation=self._generation,
            now_monotonic=self._clock.monotonic(),
        )

    def drain_one_to_gateway(self) -> AudioFrame | None:
        """Retira 1 frame válido da fila e envia ao gateway, descartando blocos de gerações antigas."""
        if self._session.state != CallState.ACTIVE:
            return None
        frame = self.queue.pop_next(
            current_generation=self._generation,
            now_monotonic=self._clock.monotonic(),
        )
        if frame is not None:
            self._gateway.send_audio_frame(self.instance, frame)
        return frame

    async def stream_response_turn(
        self,
        text_segments: AsyncIterator[str],
        tts: TTSPort,
        *,
        drain_immediately: bool = False,
    ) -> SpokenTurnRecord:
        """Sintetiza e enfileira trechos faláveis para a geração atual; limpa tudo em erro ou cancelamento."""
        if self._session.state != CallState.ACTIVE:
            raise RuntimeError("Não é possível emitir resposta fora do estado ACTIVE")

        turn_gen = self._generation
        cancel_token = self._active_cancellation
        tts_cancel = self._active_tts_cancel
        turn = SpokenTurnRecord(generation=turn_gen, status="in_progress")
        self._active_turn = turn

        try:
            async for segment in text_segments:
                if cancel_token.cancelled or self._generation != turn_gen or self._session.state != CallState.ACTIVE:
                    break

                emitted_for_segment = 0
                async for pcm_bytes in tts.synthesize_stream(segment, cancel_event=tts_cancel):
                    if cancel_token.cancelled or self._generation != turn_gen or self._session.state != CallState.ACTIVE:
                        break
                    frame = AudioFrame(
                        call_id=self.call_id,
                        direction="outbound",
                        sequence=self._seq,
                        generation=turn_gen,
                        monotonic_s=self._clock.monotonic(),
                        payload=pcm_bytes,
                    )
                    self._seq += 1
                    res = self.submit_outbound_frame(frame)
                    if res == "enqueued":
                        emitted_for_segment += 1
                        turn.emitted_frames += 1
                        if drain_immediately:
                            self.drain_one_to_gateway()
                    elif res == "dropped_overflow" and drain_immediately:
                        self.drain_one_to_gateway()

                # Só registra o trecho como emitido se pelo menos 1 frame foi efetivamente aceito
                if emitted_for_segment > 0:
                    turn.emitted_segments.append(segment)

                if cancel_token.cancelled or self._generation != turn_gen:
                    break

            if self._active_turn is turn:
                turn.status = "interrupted" if (cancel_token.cancelled or self._generation != turn_gen) else "completed"
                self.turn_history.append(turn)
                self._active_turn = None
            return turn
        except Exception:
            if self._active_turn is turn:
                turn.status = "failed"
                self.turn_history.append(turn)
                self._active_turn = None
            self.close(reason="pipeline_error")
            raise

    def close(self, reason: str = "hangup") -> None:
        """Fecha fila, cancela gerações ativas e encerra a chamada de forma idempotente."""
        self._active_cancellation.cancel()
        self._active_tts_cancel.set()
        self.queue.flush()
        if self._active_turn is not None and self._active_turn.status == "in_progress":
            self._active_turn.status = "interrupted"
            self.turn_history.append(self._active_turn)
            self._active_turn = None
        self._manager.close_call(self.instance, self.call_id, reason=reason)
