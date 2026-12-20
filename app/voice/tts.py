"""Interfaces de TTS (Text-to-Speech), fake para CI e adaptador local macOS (T09)."""

from __future__ import annotations

import asyncio
import math
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Protocol

from app.voice.media_poc import FRAME_BYTES, FRAME_SAMPLES, SAMPLE_RATE, load_pcm16_wav_frames


@dataclass(frozen=True)
class SynthesisMetrics:
    provider: str
    characters: int
    frames_emitted: int
    ttfb_ms: float
    total_ms: float
    cancelled: bool


class TTSPort(Protocol):
    provider_name: str

    def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]: ...


class FakeTTS:
    """Provedor TTS determinístico offline para CI (emite frames PCM16LE 16kHz de 60ms)."""

    def __init__(
        self,
        *,
        frames_per_call: int = 5,
        fail_with: Exception | None = None,
        frame_delay_s: float = 0.0,
    ) -> None:
        self.provider_name = "fake-tts"
        self._frames_per_call = frames_per_call
        self._fail_with = fail_with
        self._frame_delay_s = frame_delay_s
        self.calls: list[str] = []

    @staticmethod
    def _synthetic_frame(freq_hz: float = 440.0) -> bytes:
        samples = [
            int(8000 * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE))
            for i in range(FRAME_SAMPLES)
        ]
        return struct.pack(f"<{FRAME_SAMPLES}h", *samples)

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        self.calls.append(text)
        if self._fail_with is not None:
            raise self._fail_with

        frame = self._synthetic_frame()
        assert len(frame) == FRAME_BYTES
        for _ in range(self._frames_per_call):
            if cancel_event is not None and cancel_event.is_set():
                return
            if self._frame_delay_s > 0:
                await asyncio.sleep(self._frame_delay_s)
                if cancel_event is not None and cancel_event.is_set():
                    return
            yield frame


class MacOSSayTTS:
    """Adaptador TTS local de custo zero (macOS `say` + `afconvert`) para baseline local em pt-BR."""

    def __init__(self, voice: str = "Luciana") -> None:
        self.provider_name = f"macos-say:{voice}"
        self._voice = voice

    @staticmethod
    def is_available() -> bool:
        return bool(shutil.which("say") and shutil.which("afconvert"))

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if not self.is_available():
            raise RuntimeError("macOS say/afconvert indisponíveis neste ambiente")

        with tempfile.TemporaryDirectory(prefix="senna_tts_") as tmpdir:
            aiff = Path(tmpdir) / "out.aiff"
            wav = Path(tmpdir) / "out.wav"
            await asyncio.to_thread(
                subprocess.run,
                ["say", "-v", self._voice, "-o", str(aiff), text],
                check=True,
            )
            if cancel_event is not None and cancel_event.is_set():
                return
            await asyncio.to_thread(
                subprocess.run,
                [
                    "afconvert",
                    "-f",
                    "WAVE",
                    "-d",
                    "LEI16@16000",
                    "-c",
                    "1",
                    str(aiff),
                    str(wav),
                ],
                check=True,
            )
            frames = load_pcm16_wav_frames(wav)

        for frame in frames:
            if cancel_event is not None and cancel_event.is_set():
                return
            yield frame
