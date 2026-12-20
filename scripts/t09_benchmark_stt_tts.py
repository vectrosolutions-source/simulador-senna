"""Harness de benchmark reproduzível de TTS/STT em pt-BR (T09)."""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.voice.media_poc import FRAME_DURATION_S
from app.voice.tts import FakeTTS, MacOSSayTTS, TTSPort

BENCHMARK_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ptbr_voice_benchmark.json"


async def benchmark_tts_provider(provider: TTSPort, phrases: list[dict[str, Any]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for item in phrases:
        text = item["text"]
        t0 = time.monotonic()
        ttfb_ms: float | None = None
        frames = 0
        async for _frame in provider.synthesize_stream(text):
            if ttfb_ms is None:
                ttfb_ms = (time.monotonic() - t0) * 1000.0
            frames += 1
        total_ms = (time.monotonic() - t0) * 1000.0
        rows.append(
            {
                "id": item["id"],
                "chars": len(text),
                "frames": frames,
                "audio_s": round(frames * FRAME_DURATION_S, 2),
                "ttfb_ms": round(ttfb_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
            }
        )

    # Teste de interrupção (cancelar após o 2º frame)
    cancel_evt = asyncio.Event()
    t_cancel = time.monotonic()
    cancel_frames = 0
    async for _frame in provider.synthesize_stream(phrases[0]["text"], cancel_event=cancel_evt):
        cancel_frames += 1
        if cancel_frames >= 2:
            cancel_evt.set()
    cancel_stop_ms = round((time.monotonic() - t_cancel) * 1000.0, 1)

    return {
        "provider": provider.provider_name,
        "phrases_count": len(rows),
        "total_chars": sum(r["chars"] for r in rows),
        "avg_ttfb_ms": round(sum(r["ttfb_ms"] for r in rows) / len(rows), 1),
        "avg_total_ms": round(sum(r["total_ms"] for r in rows) / len(rows), 1),
        "cancel_frames_before_stop": cancel_frames,
        "cancel_total_ms": cancel_stop_ms,
        "rows": rows,
    }


async def _main() -> None:
    data = json.loads(BENCHMARK_FIXTURE.read_text(encoding="utf-8"))
    phrases = data["phrases"]
    results = [await benchmark_tts_provider(FakeTTS(), phrases)]
    if MacOSSayTTS.is_available():
        results.append(await benchmark_tts_provider(MacOSSayTTS("Luciana"), phrases))
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(_main())
