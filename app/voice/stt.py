"""Interfaces de STT (Speech-to-Text) e implementação falsa determinística para CI (T09)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import AsyncIterator, Protocol


@dataclass(frozen=True)
class TranscriptChunk:
    text: str
    is_final: bool
    latency_ms: float = 0.0
    provider: str = "fake"


@dataclass(frozen=True)
class TranscriptResult:
    text: str
    latency_ms: float
    audio_seconds: float
    provider: str = "fake"


class STTPort(Protocol):
    provider_name: str

    async def transcribe_audio(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
    ) -> TranscriptResult: ...

    def transcribe_stream(
        self,
        frames: AsyncIterator[bytes],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TranscriptChunk]: ...


class FakeSTT:
    """Provedor STT determinístico offline para CI (T09)."""

    def __init__(
        self,
        *,
        responses: list[str] | None = None,
        fail_with: Exception | None = None,
        chunk_latency_ms: float = 15.0,
    ) -> None:
        self.provider_name = "fake-stt"
        self._responses = list(responses or ["Vamos falar de Interlagos e Mônaco na McLaren."])
        self._fail_with = fail_with
        self._chunk_latency_ms = chunk_latency_ms
        self._call_idx = 0
        self.calls: int = 0

    def _next_text(self) -> str:
        text = self._responses[self._call_idx % len(self._responses)]
        self._call_idx += 1
        return text

    async def transcribe_audio(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
    ) -> TranscriptResult:
        self.calls += 1
        if self._fail_with is not None:
            raise self._fail_with
        audio_seconds = len(pcm16_bytes) / (sample_rate * 2) if sample_rate > 0 else 0.0
        return TranscriptResult(
            text=self._next_text(),
            latency_ms=self._chunk_latency_ms,
            audio_seconds=round(audio_seconds, 3),
            provider=self.provider_name,
        )

    async def transcribe_stream(
        self,
        frames: AsyncIterator[bytes],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TranscriptChunk]:
        self.calls += 1
        if self._fail_with is not None:
            raise self._fail_with

        text = self._next_text()
        words = text.split()
        partial = " ".join(words[: max(1, len(words) // 2)])
        emitted_partial = False

        async for _frame in frames:
            if cancel_event is not None and cancel_event.is_set():
                return
            if not emitted_partial:
                emitted_partial = True
                yield TranscriptChunk(
                    text=partial,
                    is_final=False,
                    latency_ms=self._chunk_latency_ms,
                    provider=self.provider_name,
                )

        if cancel_event is not None and cancel_event.is_set():
            return
        yield TranscriptChunk(
            text=text,
            is_final=True,
            latency_ms=self._chunk_latency_ms * 2,
            provider=self.provider_name,
        )
