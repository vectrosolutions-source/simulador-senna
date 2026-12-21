"""Harness de benchmark reproduzível de TTS/STT em pt-BR (T09 — offline e --run-live)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
import wave
from pathlib import Path
from typing import Any

from app.voice.deepgram_stt import DeepgramSTT
from app.voice.elevenlabs_tts import ElevenLabsTTS
from app.voice.media_poc import CHANNELS, FRAME_DURATION_S, SAMPLE_RATE, SAMPLE_WIDTH
from app.voice.stt import STTPort
from app.voice.tts import FakeTTS, MacOSSayTTS, TTSPort

BENCHMARK_FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ptbr_voice_benchmark.json"


def _load_local_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _save_pcm16_wav(path: Path, pcm_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(CHANNELS)
        wf.setsampwidth(SAMPLE_WIDTH)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm_bytes)


async def benchmark_tts_provider(
    provider: TTSPort,
    phrases: list[dict[str, Any]],
    *,
    save_wav_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    rows: list[dict[str, Any]] = []
    audio_by_id: dict[str, bytes] = {}

    for item in phrases:
        text = item["text"]
        t0 = time.monotonic()
        ttfb_ms: float | None = None
        chunks: list[bytes] = []
        async for frame in provider.synthesize_stream(text):
            if ttfb_ms is None:
                ttfb_ms = (time.monotonic() - t0) * 1000.0
            chunks.append(frame)
        total_ms = (time.monotonic() - t0) * 1000.0
        pcm = b"".join(chunks)
        audio_by_id[item["id"]] = pcm
        if save_wav_dir is not None and pcm:
            _save_pcm16_wav(save_wav_dir / f"{item['id']}.wav", pcm)

        rows.append(
            {
                "id": item["id"],
                "chars": len(text),
                "frames": len(chunks),
                "audio_s": round(len(chunks) * FRAME_DURATION_S, 2),
                "ttfb_ms": round(ttfb_ms or total_ms, 1),
                "total_ms": round(total_ms, 1),
            }
        )

    cancel_evt = asyncio.Event()
    t_cancel = time.monotonic()
    cancel_frames = 0
    async for _frame in provider.synthesize_stream(phrases[0]["text"], cancel_event=cancel_evt):
        cancel_frames += 1
        if cancel_frames >= 2:
            cancel_evt.set()
    cancel_stop_ms = round((time.monotonic() - t_cancel) * 1000.0, 1)

    summary = {
        "provider": provider.provider_name,
        "phrases_count": len(rows),
        "total_chars": sum(r["chars"] for r in rows),
        "avg_ttfb_ms": round(sum(r["ttfb_ms"] for r in rows) / len(rows), 1),
        "avg_total_ms": round(sum(r["total_ms"] for r in rows) / len(rows), 1),
        "cancel_frames_before_stop": cancel_frames,
        "cancel_total_ms": cancel_stop_ms,
        "rows": rows,
    }
    return summary, audio_by_id


async def benchmark_stt_provider(
    provider: STTPort,
    phrases: list[dict[str, Any]],
    audio_by_id: dict[str, bytes],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    key_terms = ("Interlagos", "Mônaco", "McLaren", "Senna")
    terms_expected = 0
    terms_hit = 0

    for item in phrases:
        pcm = audio_by_id.get(item["id"], b"")
        res = await provider.transcribe_audio(pcm, sample_rate=SAMPLE_RATE)
        for term in key_terms:
            if term.lower() in item["text"].lower():
                terms_expected += 1
                if term.lower() in res.text.lower():
                    terms_hit += 1
        rows.append(
            {
                "id": item["id"],
                "audio_s": res.audio_seconds,
                "latency_ms": res.latency_ms,
                "expected": item["text"],
                "observed": res.text,
            }
        )

    return {
        "provider": provider.provider_name,
        "phrases_count": len(rows),
        "avg_latency_ms": round(sum(r["latency_ms"] for r in rows) / len(rows), 1),
        "key_terms_hit": f"{terms_hit}/{terms_expected}",
        "rows": rows,
    }


async def _main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark STT e TTS em pt-BR (T09)")
    parser.add_argument("--run-live", action="store_true", help="Executa provedores nuvem usando chaves do .env local")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--save-wav-dir", type=Path, default=Path("lab/tmp/t09"))
    args = parser.parse_args()

    data = json.loads(BENCHMARK_FIXTURE.read_text(encoding="utf-8"))
    phrases = data["phrases"]

    if not args.run_live:
        fake_summary, _ = await benchmark_tts_provider(FakeTTS(), phrases)
        out: list[dict[str, Any]] = [fake_summary]
        if MacOSSayTTS.is_available():
            mac_summary, _ = await benchmark_tts_provider(MacOSSayTTS("Luciana"), phrases)
            out.append(mac_summary)
        print(json.dumps(out, indent=2, ensure_ascii=False))
        return

    _load_local_dotenv(args.env_file)
    report: dict[str, Any] = {"mode": "live_cloud_benchmark", "tts": [], "stt": []}
    audio_for_stt: dict[str, bytes] = {}

    el_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
    el_voice = os.getenv("ELEVENLABS_VOICE_ID", "").strip()
    el_model = os.getenv("ELEVENLABS_MODEL", "eleven_flash_v2_5").strip()
    if el_key and el_voice:
        tts = ElevenLabsTTS(api_key=el_key, voice_id=el_voice, model_id=el_model)
        tts_summary, audio_for_stt = await benchmark_tts_provider(
            tts, phrases, save_wav_dir=args.save_wav_dir / "elevenlabs"
        )
        report["tts"].append(tts_summary)
    else:
        report["tts_skipped"] = "Defina ELEVENLABS_API_KEY e ELEVENLABS_VOICE_ID no .env local"

    dg_key = os.getenv("DEEPGRAM_API_KEY", "").strip()
    dg_model = os.getenv("DEEPGRAM_MODEL", "nova-3").strip()
    if dg_key:
        if not audio_for_stt and MacOSSayTTS.is_available():
            _, audio_for_stt = await benchmark_tts_provider(MacOSSayTTS("Luciana"), phrases)
        if audio_for_stt:
            stt = DeepgramSTT(api_key=dg_key, model=dg_model)
            report["stt"].append(await benchmark_stt_provider(stt, phrases, audio_for_stt))
    else:
        report["stt_skipped"] = "Defina DEEPGRAM_API_KEY no .env local"

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(_main())
