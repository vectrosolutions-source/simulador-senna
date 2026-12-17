"""Harness CLI para a prova de mídia bidirecional no telefone sem IA (T04).

Uso típico (com túnel SSH ativo: `ssh -L 18080:127.0.0.1:18080 -R 18000:127.0.0.1:18000 ...`):
  .venv/bin/python scripts/t04_media_poc.py \
    --gateway-url http://127.0.0.1:18080 \
    --instance-id <ID_DA_INSTANCIA> \
    --instance-token <TOKEN_DA_INSTANCIA> \
    --signing-key <CALL_STREAM_SIGNING_KEY> \
    --allowed-contact <NUMERO_OU_JID_AUTORIZADO> \
    --duration-s 30
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from app.gateway.events import CallEndEvent, CallOfferEvent
from app.gateway.evolution import (
    EvolutionGatewayClient,
    build_stream_ws_url,
    normalize_call_webhook,
)
from app.voice.media_poc import load_pcm16_wav_frames, run_stream_media_poc


def generate_spoken_phrase_wav(output_wav: Path, code: str) -> Path:
    """Gera frase de teste em pt-BR (16 kHz mono PCM16LE) usando `say` + `afconvert` no macOS."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    phrase = (
        f"Teste de áudio do Simulador Senna. Código {code[0]}, {code[1]}, {code[2]}, {code[3]}. "
        "Por favor, fale enquanto esta frase toca para confirmar recepção simultânea."
    )
    aiff_path = output_wav.with_suffix(".aiff")
    if shutil.which("say") and shutil.which("afconvert"):
        voice = "Luciana"
        subprocess.run(["say", "-v", voice, "-o", str(aiff_path), phrase], check=True)
        subprocess.run(
            [
                "afconvert",
                "-f",
                "WAVE",
                "-d",
                "LEI16@16000",
                "-c",
                "1",
                str(aiff_path),
                str(output_wav),
            ],
            check=True,
        )
        aiff_path.unlink(missing_ok=True)
        return output_wav
    raise RuntimeError("Forneça --wav-path com um WAV PCM16LE mono 16 kHz (say/afconvert indisponíveis).")


def build_poc_app(
    gateway_url: str,
    instance_id: str,
    instance_token: str,
    signing_key: str,
    allowed_contacts: set[str],
    outbound_frames: list[bytes],
    max_duration_s: float,
    loop_outbound: bool,
    artifacts_dir: Path,
) -> FastAPI:
    app = FastAPI(title="Simulador Senna · T04 Media POC (sem IA)")
    client = EvolutionGatewayClient(gateway_url=gateway_url, instance_token=instance_token)
    active_calls: set[str] = set()
    seen_call_ids: set[str] = set()
    reports: list[dict[str, Any]] = []

    def _is_allowed(contact: str) -> bool:
        if not allowed_contacts:
            return False
        digits = "".join(ch for ch in contact if ch.isdigit())
        return contact in allowed_contacts or (digits != "" and any(digits.endswith(a) or a.endswith(digits) for a in allowed_contacts))

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "active_calls": len(active_calls), "completed_reports": len(reports)}

    @app.get("/reports")
    async def get_reports() -> list[dict[str, Any]]:
        return reports

    @app.post("/webhooks/gateway")
    async def webhook(payload: dict[str, Any]) -> dict[str, Any]:
        evt = normalize_call_webhook(payload, default_instance=instance_id)
        if evt is None:
            return {"action": "ignored"}

        if isinstance(evt, CallEndEvent):
            active_calls.discard(evt.call_id)
            return {"action": "call_terminated", "call_id": evt.call_id}

        if isinstance(evt, CallOfferEvent):
            if evt.call_id in seen_call_ids:
                return {"action": "duplicate_offer_ignored", "call_id": evt.call_id}
            seen_call_ids.add(evt.call_id)

            if not _is_allowed(evt.contact):
                try:
                    await client.reject_call(evt.call_id, evt.contact)
                except Exception:
                    pass
                return {"action": "rejected_unauthorized", "call_id": evt.call_id}

            if active_calls:
                try:
                    await client.reject_call(evt.call_id, evt.contact)
                except Exception:
                    pass
                return {"action": "rejected_busy", "call_id": evt.call_id}

            active_calls.add(evt.call_id)

            async def _handle_call() -> None:
                try:
                    await client.answer_call(evt.call_id, evt.contact)
                    ws_url = build_stream_ws_url(
                        gateway_url=gateway_url,
                        instance_id=instance_id,
                        call_id=evt.call_id,
                        signing_key=signing_key,
                    )
                    inbound_wav = artifacts_dir / f"inbound-{evt.call_id}.wav"
                    rep = await run_stream_media_poc(
                        ws_url=ws_url,
                        call_id=evt.call_id,
                        outbound_frames=outbound_frames,
                        max_duration_s=max_duration_s,
                        loop_outbound=loop_outbound,
                        inbound_wav_path=inbound_wav,
                    )
                    try:
                        await client.hangup_call(evt.call_id)
                    except Exception:
                        pass
                    entry = asdict(rep)
                    entry["bidirectional_confirmed"] = rep.bidirectional_confirmed
                    reports.append(entry)
                    print("\n=== T04 MEDIA POC REPORT ===")
                    print(json.dumps(entry, indent=2, ensure_ascii=False))
                finally:
                    active_calls.discard(evt.call_id)

            asyncio.create_task(_handle_call())
            return {"action": "answering", "call_id": evt.call_id}

        return {"action": "ignored"}

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="T04 — Prova de mídia bidirecional sem IA")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:18080")
    parser.add_argument("--instance-id", required=True)
    parser.add_argument("--instance-token", required=True)
    parser.add_argument("--signing-key", required=True)
    parser.add_argument("--allowed-contact", action="append", required=True)
    parser.add_argument("--wav-path", type=Path, default=None)
    parser.add_argument("--duration-s", type=float, default=30.0)
    parser.add_argument("--loop-outbound", action="store_true")
    parser.add_argument("--listen-host", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=18000)
    args = parser.parse_args()

    artifacts_dir = Path("lab/tmp/t04")
    if args.wav_path is None:
        code = f"{random.randint(1000, 9999)}"
        wav_path = generate_spoken_phrase_wav(artifacts_dir / f"phrase-{code}.wav", code)
        print(f"[T04] Frase sintética gerada (código aleatório = {code}): {wav_path}")
    else:
        wav_path = args.wav_path

    frames = load_pcm16_wav_frames(wav_path)
    print(f"[T04] {len(frames)} frames PCM16LE 16kHz (60 ms) prontos para emissão.")

    app = build_poc_app(
        gateway_url=args.gateway_url,
        instance_id=args.instance_id,
        instance_token=args.instance_token,
        signing_key=args.signing_key,
        allowed_contacts=set(args.allowed_contact),
        outbound_frames=frames,
        max_duration_s=args.duration_s,
        loop_outbound=args.loop_outbound,
        artifacts_dir=artifacts_dir,
    )
    uvicorn.run(app, host=args.listen_host, port=args.listen_port, log_level="info")


if __name__ == "__main__":
    main()
