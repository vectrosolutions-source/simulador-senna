"""Adaptador Deepgram STT (pt-BR, PCM16LE 16 kHz mono) com suporte a MockTransport (T09)."""

from __future__ import annotations

import asyncio
import json
import time
from typing import AsyncIterator
from urllib.parse import urlencode

import httpx
import websockets

from app.voice.stt import TranscriptChunk, TranscriptResult


class DeepgramSTTError(RuntimeError):
    """Erro de domínio do adaptador Deepgram sem expor credenciais."""


class DeepgramSTT:
    """Cliente Deepgram Nova-2/3 em pt-BR (batch REST para notas/benchmark e WS para chamadas)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "nova-2",
        language: str = "pt-BR",
        base_url: str = "https://api.deepgram.com",
        timeout_s: float = 15.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise DeepgramSTTError("DEEPGRAM_API_KEY ausente")
        self.provider_name = f"deepgram:{model}"
        self._api_key = api_key.strip()
        self._model = model
        self._language = language
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_s
        self._transport = transport

    def _query_params(self, sample_rate: int = 16000) -> dict[str, str]:
        return {
            "model": self._model,
            "language": self._language,
            "encoding": "linear16",
            "sample_rate": str(sample_rate),
            "channels": "1",
            "smart_format": "true",
            "punctuate": "true",
        }

    async def transcribe_audio(
        self,
        pcm16_bytes: bytes,
        sample_rate: int = 16000,
    ) -> TranscriptResult:
        """Transcreve áudio PCM16LE mono via `POST /v1/listen` (notas de voz e benchmark T09)."""
        t0 = time.monotonic()
        headers = {
            "Authorization": f"Token {self._api_key}",
            "Content-Type": f"audio/raw;encoding=linear16;rate={sample_rate};channels=1",
        }
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                resp = await client.post(
                    "/v1/listen",
                    params=self._query_params(sample_rate),
                    headers=headers,
                    content=pcm16_bytes,
                )
                if resp.status_code >= 400:
                    raise DeepgramSTTError(f"deepgram_http_{resp.status_code}")
                data = resp.json()
        except DeepgramSTTError:
            raise
        except Exception as exc:
            raise DeepgramSTTError(f"deepgram_request_failed:{type(exc).__name__}") from None

        latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
        transcript = ""
        try:
            transcript = (
                data["results"]["channels"][0]["alternatives"][0]["transcript"]
            ).strip()
        except (KeyError, IndexError, TypeError):
            transcript = ""

        audio_seconds = len(pcm16_bytes) / (sample_rate * 2) if sample_rate > 0 else 0.0
        return TranscriptResult(
            text=transcript,
            latency_ms=latency_ms,
            audio_seconds=round(audio_seconds, 3),
            provider=self.provider_name,
        )

    async def transcribe_stream(
        self,
        frames: AsyncIterator[bytes],
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[TranscriptChunk]:
        """Transcreve fluxo PCM16LE 16 kHz em tempo real via WebSocket Deepgram."""
        ws_base = self._base_url.replace("https://", "wss://").replace("http://", "ws://")
        params = self._query_params(16000)
        params["interim_results"] = "true"
        params["endpointing"] = "300"
        url = f"{ws_base}/v1/listen?{urlencode(params)}"
        headers = {"Authorization": f"Token {self._api_key}"}

        t0 = time.monotonic()
        async with websockets.connect(url, additional_headers=headers) as ws:
            async def _sender() -> None:
                try:
                    async for frame in frames:
                        if cancel_event is not None and cancel_event.is_set():
                            break
                        await ws.send(frame)
                    await ws.send(json.dumps({"type": "CloseStream"}))
                except Exception:
                    pass

            sender_task = asyncio.create_task(_sender())
            try:
                async for raw_msg in ws:
                    if cancel_event is not None and cancel_event.is_set():
                        break
                    msg = json.loads(raw_msg)
                    if msg.get("type") != "Results":
                        continue
                    alts = msg.get("channel", {}).get("alternatives", [])
                    text = (alts[0].get("transcript", "") if alts else "").strip()
                    if not text:
                        continue
                    yield TranscriptChunk(
                        text=text,
                        is_final=bool(msg.get("is_final")),
                        latency_ms=round((time.monotonic() - t0) * 1000.0, 1),
                        provider=self.provider_name,
                    )
            finally:
                sender_task.cancel()
                await asyncio.gather(sender_task, return_exceptions=True)
