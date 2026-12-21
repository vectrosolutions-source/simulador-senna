"""Runner HTTP de T08 — conecta o núcleo de diálogo (T07) ao webhook de texto do WhatsApp."""

from __future__ import annotations

import argparse
import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, status

from app.clock import SystemClock
from app.config import Settings
from app.gateway.evolution import EvolutionGatewayClient
from app.gateway.text_dialogue import WhatsAppDialogueTextService
from app.providers.factory import build_service
from app.storage.migrations import apply_migrations
from app.storage.repository import StorageRepository


def build_t08_app(service: WhatsAppDialogueTextService) -> FastAPI:
    app = FastAPI(title="Simulador Senna · T08 Dialogue Text")
    events_log: list[dict[str, Any]] = []

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "processed": len(events_log)}

    @app.get("/reports")
    async def reports() -> list[dict[str, Any]]:
        return events_log

    @app.post("/webhooks/gateway")
    async def webhook(
        payload: dict[str, Any],
        token: str = Query(default=""),
        x_webhook_secret: str = Header(default=""),
    ) -> dict[str, Any]:
        provided = x_webhook_secret or token
        result = await service.handle_webhook(payload, provided_secret=provided)
        if result.action == "rejected_invalid_signature":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="invalid webhook signature",
            )
        entry = asdict(result)
        events_log.append(entry)
        return entry

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="T08 — Diálogo conectado ao texto do WhatsApp")
    parser.add_argument("--gateway-url", default="http://senna-lab-gateway:8080")
    parser.add_argument("--instance-name", default="senna-lab")
    parser.add_argument("--instance-token", required=True)
    parser.add_argument("--webhook-secret", required=True)
    parser.add_argument("--allowed-contact", action="append", required=True)
    parser.add_argument("--db-path", type=Path, default=Path("/tmp/senna_t08.db"))
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=18000)
    args = parser.parse_args()

    clock = SystemClock()
    repo = StorageRepository(args.db_path, clock=clock)
    with repo.connect() as conn:
        apply_migrations(conn)

    settings = Settings(
        app_env=os.getenv("APP_ENV", "sim"),
        instance_name=args.instance_name,
        allowed_contacts=frozenset(args.allowed_contact),
    )
    dialogue = build_service(settings, clock, env=os.environ)
    client = EvolutionGatewayClient(gateway_url=args.gateway_url, instance_token=args.instance_token)
    service = WhatsAppDialogueTextService(
        repository=repo,
        dialogue_service=dialogue,
        sender=client,
        allowed_contacts=set(args.allowed_contact),
        clock=clock,
        webhook_secret=args.webhook_secret,
        instance_name=args.instance_name,
    )
    uvicorn.run(build_t08_app(service), host=args.listen_host, port=args.listen_port, log_level="info")


if __name__ == "__main__":
    main()
