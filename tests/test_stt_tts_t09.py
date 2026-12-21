"""Testes offline de CI para STT e TTS (T09)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import AsyncIterator

import pytest

from app.voice.media_poc import FRAME_BYTES
from app.voice.stt import FakeSTT
from app.voice.tts import FakeTTS
from scripts.t09_benchmark_stt_tts import BENCHMARK_FIXTURE, benchmark_tts_provider


async def _yield_frames(count: int) -> AsyncIterator[bytes]:
    for _ in range(count):
        yield b"\x00" * FRAME_BYTES


def test_benchmark_fixture_contains_required_ptbr_names() -> None:
    data = json.loads(Path(BENCHMARK_FIXTURE).read_text(encoding="utf-8"))
    joined = " ".join(p["text"] for p in data["phrases"])
    assert data["language"] == "pt-BR"
    assert len(data["phrases"]) == 5
    for term in ("Interlagos", "Mônaco", "McLaren"):
        assert term in joined


def test_fake_stt_streaming_cancellation_and_errors() -> None:
    async def _run() -> None:
        stt = FakeSTT(responses=["Vamos falar de Interlagos e Mônaco na McLaren."])
        chunks = [c async for c in stt.transcribe_stream(_yield_frames(3))]
        assert len(chunks) == 2
        assert chunks[0].is_final is False
        assert chunks[1].is_final is True
        assert "McLaren" in chunks[1].text

        # Cancelamento imediato não emite final
        cancel = asyncio.Event()
        cancel.set()
        cancelled_chunks = [c async for c in stt.transcribe_stream(_yield_frames(3), cancel_event=cancel)]
        assert cancelled_chunks == []

        # Transcrição de bloco único (nota de voz)
        res = await stt.transcribe_audio(b"\x01\x02" * 16000)
        assert res.audio_seconds == 1.0
        assert res.provider == "fake-stt"

        # Erro propagado de forma explícita
        failing = FakeSTT(fail_with=RuntimeError("stt_down"))
        with pytest.raises(RuntimeError, match="stt_down"):
            await failing.transcribe_audio(b"\x00" * 3200)

    asyncio.run(_run())


def test_fake_tts_frame_alignment_cancellation_and_benchmark() -> None:
    async def _run() -> None:
        tts = FakeTTS(frames_per_call=6)
        frames = [f async for f in tts.synthesize_stream("Teste em Interlagos.")]
        assert len(frames) == 6
        assert all(len(f) == FRAME_BYTES for f in frames)

        # Cancelamento após 2 frames interrompe imediatamente
        cancel = asyncio.Event()
        partial: list[bytes] = []
        async for f in tts.synthesize_stream("Interrupção", cancel_event=cancel):
            partial.append(f)
            if len(partial) == 2:
                cancel.set()
        assert len(partial) == 2

        # Benchmark harness funciona 100% offline com FakeTTS
        data = json.loads(Path(BENCHMARK_FIXTURE).read_text(encoding="utf-8"))
        summary, _audio = await benchmark_tts_provider(FakeTTS(), data["phrases"])
        assert summary["provider"] == "fake-tts"
        assert summary["phrases_count"] == 5
        assert summary["cancel_frames_before_stop"] == 2

    asyncio.run(_run())
