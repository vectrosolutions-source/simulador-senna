"""Testes offline do adaptador Evolution Go Calls e POC de mídia (T04)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import struct
import wave
from pathlib import Path

import websockets

from app.gateway.evolution import (
    build_stream_ws_url,
    normalize_call_webhook,
    sign_stream_token,
)
from app.voice.media_poc import (
    FRAME_BYTES,
    FRAME_SAMPLES,
    SAMPLE_RATE,
    frame_stats,
    load_pcm16_wav_frames,
    run_stream_media_poc,
)


def _make_sine_wav(path: Path, freq_hz: float = 440.0, duration_s: float = 0.24) -> Path:
    n_samples = int(SAMPLE_RATE * duration_s)
    samples = [
        int(12000 * math.sin(2.0 * math.pi * freq_hz * i / SAMPLE_RATE))
        for i in range(n_samples)
    ]
    raw = struct.pack(f"<{n_samples}h", *samples)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(raw)
    return path


def test_hmac_stream_token_matches_evolution_go_calls_vector() -> None:
    """Valida compatibilidade exata com pkg/call/stream/handler_test.go:86-97."""
    token = sign_stream_token(
        instance_id="rekovi",
        call_id="ABC123",
        exp_unix=1_800_000_000,
        signing_key="test-signing-key-with-at-least-32-chars",
    )
    assert token == "b3cc9b81c9d31c8efd991e92f91c0821c6b7be242d925676210ca6ab76c7072b"

    url = build_stream_ws_url(
        gateway_url="http://127.0.0.1:18080",
        instance_id="rekovi",
        call_id="ABC123",
        signing_key="test-signing-key-with-at-least-32-chars",
        now_unix=1_799_999_940,
        ttl_seconds=60,
    )
    assert url == (
        "ws://127.0.0.1:18080/call/stream/ABC123"
        "?instance=rekovi&exp=1800000000"
        "&token=b3cc9b81c9d31c8efd991e92f91c0821c6b7be242d925676210ca6ab76c7072b"
    )


def test_normalize_call_webhook_handles_offer_stale_and_terminate() -> None:
    offer = normalize_call_webhook(
        {
            "event": "CallOffer",
            "instance": "senna-lab",
            "data": {"CallID": "c99", "CallCreator": "5511999990000@s.whatsapp.net"},
        }
    )
    assert offer is not None
    assert offer.kind == "call.offer"
    assert offer.call_id == "c99"
    assert offer.instance == "senna-lab"

    offer_lid = normalize_call_webhook(
        {
            "event": "CallOffer",
            "instance": "senna-lab",
            "data": {
                "CallID": "c100",
                "CallCreator": "245457448108073:47@lid",
                "CallCreatorAlt": "5511999990000@s.whatsapp.net",
            },
        }
    )
    assert offer_lid is not None
    assert offer_lid.contact == "5511999990000@s.whatsapp.net"

    stale = normalize_call_webhook(
        {
            "event": "CallOffer",
            "instance": "senna-lab",
            "data": {"CallID": "c99", "CallCreator": "u1", "is_call_ended": "1"},
        }
    )
    assert stale is None

    term = normalize_call_webhook(
        {
            "event": "CallTerminate",
            "instance": "senna-lab",
            "data": {"CallID": "c99", "Reason": "hangup"},
        }
    )
    assert term is not None
    assert term.kind == "call.end"
    assert term.reason == "hangup"


def test_wav_chunking_and_bidirectional_mock_ws_poc(tmp_path: Path) -> None:
    wav_path = _make_sine_wav(tmp_path / "phrase.wav", duration_s=0.24)
    frames = load_pcm16_wav_frames(wav_path)
    assert len(frames) == 4  # 240 ms / 60 ms
    assert all(len(f) == FRAME_BYTES for f in frames)
    nz, peak = frame_stats(frames[0])
    assert nz is True and peak > 10000

    inbound_out = tmp_path / "inbound.wav"

    async def _run() -> None:
        received_outbound: list[bytes] = []

        async def mock_gateway_ws(ws: websockets.ServerConnection) -> None:
            await ws.send(json.dumps({"event": "start", "callId": "c1", "sampleRate": SAMPLE_RATE}))
            await ws.send(json.dumps({"event": "media_ready", "callId": "c1", "direction": "incoming"}))
            # Emite áudio inbound simulado em paralelo enquanto recebe outbound
            inbound_frame = frames[0]
            for _ in range(3):
                await ws.send(
                    json.dumps(
                        {
                            "event": "media",
                            "track": "inbound",
                            "payload": base64.b64encode(inbound_frame).decode("ascii"),
                        }
                    )
                )
            async for raw in ws:
                msg = json.loads(raw)
                if msg.get("event") == "media" and msg.get("track") == "outbound":
                    received_outbound.append(base64.b64decode(msg["payload"]))
                    if len(received_outbound) >= 4:
                        await ws.send(
                            json.dumps(
                                {
                                    "event": "diagnostics",
                                    "stats": {"bidirectionalMedia": True, "inboundFrames": 3, "outboundFrames": 4},
                                }
                            )
                        )
                        await ws.send(json.dumps({"event": "stop", "reason": "hangup"}))
                        break

        async with websockets.serve(mock_gateway_ws, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            report = await run_stream_media_poc(
                ws_url=f"ws://127.0.0.1:{port}/call/stream/c1",
                call_id="c1",
                outbound_frames=frames,
                max_duration_s=5.0,
                frame_interval_s=0.01,
                inbound_wav_path=inbound_out,
            )

        assert len(received_outbound) == 4
        assert report.outbound_nonzero_frames == 4
        assert report.inbound_nonzero_frames == 3
        assert report.bidirectional_confirmed is True
        assert report.server_diagnostics == {
            "bidirectionalMedia": True,
            "inboundFrames": 3,
            "outboundFrames": 4,
        }
        assert inbound_out.exists()
        assert len(load_pcm16_wav_frames(inbound_out)) == 3

    asyncio.run(_run())
