"""Testes offline (MockTransport) dos adaptadores DeepgramSTT e ElevenLabsTTS (T09)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from app.voice.deepgram_stt import DeepgramSTT, DeepgramSTTError
from app.voice.elevenlabs_tts import ElevenLabsTTS, ElevenLabsTTSError
from app.voice.media_poc import FRAME_BYTES
from scripts.t09_benchmark_stt_tts import BENCHMARK_FIXTURE, benchmark_stt_provider, benchmark_tts_provider


def test_deepgram_stt_parses_ptbr_and_never_leaks_key() -> None:
    secret = "dg-super-secret-canary-999"

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/listen"
        assert req.url.params["model"] == "nova-3"
        assert req.url.params["language"] == "pt-BR"
        assert req.headers["Authorization"] == f"Token {secret}"
        return httpx.Response(
            200,
            json={
                "results": {
                    "channels": [
                        {
                            "alternatives": [
                                {"transcript": "Em Interlagos e Mônaco com a McLaren."}
                            ]
                        }
                    ]
                }
            },
        )

    async def _run() -> None:
        stt = DeepgramSTT(
            api_key=secret,
            model="nova-3",
            transport=httpx.MockTransport(_handler),
        )
        res = await stt.transcribe_audio(b"\x01\x02" * 16000)
        assert res.text == "Em Interlagos e Mônaco com a McLaren."
        assert res.audio_seconds == 1.0
        assert res.provider == "deepgram:nova-3"

        # Erro HTTP não pode vazar a chave
        failing = DeepgramSTT(
            api_key=secret,
            model="nova-3",
            transport=httpx.MockTransport(lambda _r: httpx.Response(401, text="invalid")),
        )
        with pytest.raises(DeepgramSTTError) as exc:
            await failing.transcribe_audio(b"\x00" * 3200)
        assert secret not in str(exc.value)
        assert "deepgram_http_401" in str(exc.value)

    asyncio.run(_run())


def test_elevenlabs_tts_streams_exact_1920b_frames_supports_cancel_and_hides_key() -> None:
    secret = "el-super-secret-canary-777"
    # 2 frames completos + 100 bytes finais (deve fazer zero-padding para o 3º frame de 1920 bytes)
    raw_audio = b"\x05\x00" * (FRAME_BYTES // 2 * 2) + b"\x01" * 100

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/text-to-speech/voice-ptbr-1/stream"
        assert req.url.params["output_format"] == "pcm_16000"
        assert req.headers["xi-api-key"] == secret
        return httpx.Response(200, content=raw_audio)

    async def _run() -> None:
        tts = ElevenLabsTTS(
            api_key=secret,
            voice_id="voice-ptbr-1",
            model_id="eleven_flash_v2_5",
            transport=httpx.MockTransport(_handler),
        )
        frames = [f async for f in tts.synthesize_stream("Correr em Mônaco com a McLaren.")]
        assert len(frames) == 3
        assert all(len(f) == FRAME_BYTES for f in frames)

        # Cancelamento no 1º frame interrompe streaming imediatamente
        cancel = asyncio.Event()
        partial: list[bytes] = []
        async for f in tts.synthesize_stream("Interrupção", cancel_event=cancel):
            partial.append(f)
            cancel.set()
        assert len(partial) == 1

        # Erro HTTP não pode vazar a chave
        failing = ElevenLabsTTS(
            api_key=secret,
            voice_id="voice-ptbr-1",
            transport=httpx.MockTransport(lambda _r: httpx.Response(403, text="denied")),
        )
        with pytest.raises(ElevenLabsTTSError) as exc:
            _ = [f async for f in failing.synthesize_stream("teste")]
        assert secret not in str(exc.value)
        assert "elevenlabs_http_403" in str(exc.value)

        # Benchmark harness ponta a ponta (ElevenLabs mock → Deepgram mock)
        phrases = json.loads(Path(BENCHMARK_FIXTURE).read_text(encoding="utf-8"))["phrases"]
        tts_summary, audio_map = await benchmark_tts_provider(tts, phrases)
        assert tts_summary["provider"] == "elevenlabs:eleven_flash_v2_5"
        assert len(audio_map) == 5

        stt_mock = DeepgramSTT(
            api_key="dg-k",
            model="nova-3",
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    200,
                    json={"results": {"channels": [{"alternatives": [{"transcript": "Interlagos Mônaco McLaren Senna"}]}]}},
                )
            ),
        )
        stt_summary = await benchmark_stt_provider(stt_mock, phrases, audio_map)
        assert stt_summary["provider"] == "deepgram:nova-3"
        assert stt_summary["phrases_count"] == 5

    asyncio.run(_run())
