"""POC de mídia bidirecional sem IA via WebSocket /call/stream/:callId (T04)."""

from __future__ import annotations

import asyncio
import base64
import json
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import websockets

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # PCM16LE
FRAME_SAMPLES = 960  # 60 ms @ 16 kHz (meowcaller.FrameSamples)
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH  # 1920 bytes
FRAME_DURATION_S = FRAME_SAMPLES / SAMPLE_RATE  # 0.06 s


def frame_stats(pcm16_bytes: bytes) -> tuple[bool, int]:
    """Calcula (tem_audio_nao_zero, pico_absoluto) para um frame PCM16LE."""
    if not pcm16_bytes:
        return False, 0
    count = len(pcm16_bytes) // 2
    samples = struct.unpack(f"<{count}h", pcm16_bytes[: count * 2])
    peak = 0
    nonzero = False
    for s in samples:
        a = -s if s < 0 else s
        if a > peak:
            peak = a
        if a > 8:  # ~0.00025 * 32768 (equivalente a bridge.go:192)
            nonzero = True
    return nonzero, peak


def load_pcm16_wav_frames(wav_path: Path) -> list[bytes]:
    """Lê um WAV PCM16LE mono 16 kHz e fatia em frames exatos de 1920 bytes (60 ms)."""
    with wave.open(str(wav_path), "rb") as wf:
        if wf.getnchannels() != CHANNELS or wf.getsampwidth() != SAMPLE_WIDTH or wf.getframerate() != SAMPLE_RATE:
            raise ValueError(
                f"WAV deve ser mono 16-bit 16kHz; recebido: "
                f"{wf.getnchannels()}ch {wf.getsampwidth()*8}bit {wf.getframerate()}Hz"
            )
        raw = wf.readframes(wf.getnframes())

    frames: list[bytes] = []
    for offset in range(0, len(raw), FRAME_BYTES):
        chunk = raw[offset : offset + FRAME_BYTES]
        if len(chunk) < FRAME_BYTES:
            chunk = chunk + b"\x00" * (FRAME_BYTES - len(chunk))
        frames.append(chunk)
    return frames


@dataclass
class MediaPocReport:
    call_id: str
    outbound_frames: int = 0
    outbound_nonzero_frames: int = 0
    inbound_frames: int = 0
    inbound_nonzero_frames: int = 0
    inbound_peak: int = 0
    duration_s: float = 0.0
    events_seen: list[str] = field(default_factory=list)
    server_diagnostics: dict[str, Any] | None = None
    end_reason: str = ""

    @property
    def bidirectional_confirmed(self) -> bool:
        return self.outbound_nonzero_frames > 0 and self.inbound_nonzero_frames > 0


async def run_stream_media_poc(
    ws_url: str,
    call_id: str,
    outbound_frames: list[bytes],
    max_duration_s: float = 30.0,
    loop_outbound: bool = False,
    frame_interval_s: float = FRAME_DURATION_S,
    inbound_wav_path: Path | None = None,
) -> MediaPocReport:
    """Conecta ao WebSocket de mídia do gateway, envia áudio de teste e mede recepção simultânea."""
    report = MediaPocReport(call_id=call_id)
    media_ready = asyncio.Event()
    stop_event = asyncio.Event()
    inbound_chunks: list[bytes] = []
    started = time.monotonic()

    async with websockets.connect(ws_url, max_size=2 * 1024 * 1024) as ws:
        async def reader() -> None:
            try:
                async for raw_msg in ws:
                    msg = json.loads(raw_msg)
                    evt = str(msg.get("event") or "")
                    if evt and evt != "media":
                        report.events_seen.append(evt)
                    if evt in {"media_ready", "peer_accept"}:
                        media_ready.set()
                    elif evt == "state" and msg.get("phase") == "active":
                        media_ready.set()
                    elif evt == "media" and msg.get("track") == "inbound":
                        payload_b64 = msg.get("payload") or ""
                        if payload_b64:
                            pcm = base64.b64decode(payload_b64)
                            inbound_chunks.append(pcm)
                            report.inbound_frames += 1
                            nz, peak = frame_stats(pcm)
                            if nz:
                                report.inbound_nonzero_frames += 1
                            if peak > report.inbound_peak:
                                report.inbound_peak = peak
                    elif evt == "diagnostics":
                        stats = msg.get("stats")
                        if isinstance(stats, dict):
                            report.server_diagnostics = stats
                    elif evt == "stop":
                        report.end_reason = str(msg.get("reason") or "stop")
                        stop_event.set()
                        break
            except websockets.ConnectionClosed:
                stop_event.set()

        async def writer() -> None:
            try:
                await asyncio.wait_for(media_ready.wait(), timeout=min(10.0, max_duration_s))
            except asyncio.TimeoutError:
                pass

            if not outbound_frames:
                return

            idx = 0
            next_tick = time.monotonic()
            while not stop_event.is_set() and (time.monotonic() - started) < max_duration_s:
                frame = outbound_frames[idx]
                nz, _ = frame_stats(frame)
                msg = {
                    "event": "media",
                    "track": "outbound",
                    "sampleRate": SAMPLE_RATE,
                    "payload": base64.b64encode(frame).decode("ascii"),
                }
                try:
                    await ws.send(json.dumps(msg))
                except websockets.ConnectionClosed:
                    break
                report.outbound_frames += 1
                if nz:
                    report.outbound_nonzero_frames += 1

                idx += 1
                if idx >= len(outbound_frames):
                    if not loop_outbound:
                        break
                    idx = 0

                next_tick += frame_interval_s
                sleep_for = next_tick - time.monotonic()
                if sleep_for > 0:
                    await asyncio.sleep(sleep_for)

        reader_task = asyncio.create_task(reader())
        writer_task = asyncio.create_task(writer())

        try:
            await asyncio.wait_for(stop_event.wait(), timeout=max_duration_s)
        except asyncio.TimeoutError:
            report.end_reason = report.end_reason or "max_duration_reached"
            try:
                await ws.send(json.dumps({"event": "stop"}))
            except Exception:
                pass
        finally:
            stop_event.set()
            writer_task.cancel()
            await asyncio.gather(writer_task, return_exceptions=True)
            try:
                await asyncio.wait_for(reader_task, timeout=2.0)
            except asyncio.TimeoutError:
                reader_task.cancel()
                await asyncio.gather(reader_task, return_exceptions=True)

    report.duration_s = round(time.monotonic() - started, 3)

    if inbound_wav_path is not None and inbound_chunks:
        inbound_wav_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(inbound_wav_path), "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(b"".join(inbound_chunks))

    return report
