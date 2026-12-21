"""Adaptador ElevenLabs TTS em streaming PCM16LE 16 kHz mono (zero transcodificação, T09)."""

from __future__ import annotations

import asyncio
from typing import AsyncIterator

import httpx

from app.voice.media_poc import FRAME_BYTES


class ElevenLabsTTSError(RuntimeError):
    """Erro de domínio do adaptador ElevenLabs sem expor credenciais."""


class ElevenLabsTTS:
    """Cliente ElevenLabs streaming que emite frames exatos de 1920 bytes (60 ms @ 16 kHz PCM16LE)."""

    def __init__(
        self,
        *,
        api_key: str,
        voice_id: str,
        model_id: str = "eleven_flash_v2_5",
        base_url: str = "https://api.elevenlabs.io",
        timeout_s: float = 20.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key or not api_key.strip():
            raise ElevenLabsTTSError("ELEVENLABS_API_KEY ausente")
        if not voice_id or not voice_id.strip():
            raise ElevenLabsTTSError("ELEVENLABS_VOICE_ID ausente")
        self.provider_name = f"elevenlabs:{model_id}"
        self._api_key = api_key.strip()
        self._voice_id = voice_id.strip()
        self._model_id = model_id
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout_s
        self._transport = transport

    async def synthesize_stream(
        self,
        text: str,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncIterator[bytes]:
        if cancel_event is not None and cancel_event.is_set():
            return

        headers = {
            "xi-api-key": self._api_key,
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }
        payload = {
            "text": text,
            "model_id": self._model_id,
            "language_code": "pt",
        }
        buf = bytearray()

        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                transport=self._transport,
            ) as client:
                async with client.stream(
                    "POST",
                    f"/v1/text-to-speech/{self._voice_id}/stream",
                    params={"output_format": "pcm_16000"},
                    headers=headers,
                    json=payload,
                ) as resp:
                    if resp.status_code >= 400:
                        raise ElevenLabsTTSError(f"elevenlabs_http_{resp.status_code}")

                    async for chunk in resp.aiter_bytes(chunk_size=FRAME_BYTES):
                        if cancel_event is not None and cancel_event.is_set():
                            return
                        if not chunk:
                            continue
                        buf.extend(chunk)
                        while len(buf) >= FRAME_BYTES:
                            if cancel_event is not None and cancel_event.is_set():
                                return
                            yield bytes(buf[:FRAME_BYTES])
                            del buf[:FRAME_BYTES]
        except ElevenLabsTTSError:
            raise
        except Exception as exc:
            raise ElevenLabsTTSError(f"elevenlabs_request_failed:{type(exc).__name__}") from None

        if buf and (cancel_event is None or not cancel_event.is_set()):
            buf.extend(b"\x00" * (FRAME_BYTES - len(buf)))
            yield bytes(buf)
