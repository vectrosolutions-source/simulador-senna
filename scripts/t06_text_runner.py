"""Runner HTTP para validação de texto real no WhatsApp (T06)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Query, status

from app.gateway.evolution import EvolutionGatewayClient
from app.gateway.text_service import WhatsAppTextService
from app.storage.migrations import apply_migrations
from app.storage.repository import StorageRepository


def build_t06_app(service: WhatsAppTextService) -> FastAPI:
    app = FastAPI(title="Simulador Senna · T06 Text Integration")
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
    parser = argparse.ArgumentParser(description="T06 — Integração de texto no WhatsApp")
    parser.add_argument("--gateway-url", default="http://senna-lab-gateway:8080")
    parser.add_argument("--instance-name", default="senna-lab")
    parser.add_argument("--instance-token", required=True)
    parser.add_argument("--webhook-secret", required=True)
    parser.add_argument("--allowed-contact", action="append", required=True)
    parser.add_argument("--db-path", type=Path, default=Path("/tmp/senna_t06.db"))
    parser.add_argument("--listen-host", default="0.0.0.0")
    parser.add_argument("--listen-port", type=int, default=18000)
    args = parser.parse_args()

    repo = StorageRepository(args.db_path)
    with repo.connect() as conn:
        apply_migrations(conn)

    client = EvolutionGatewayClient(gateway_url=args.gateway_url, instance_token=args.instance_token)
    service = WhatsAppTextService(
        repository=repo,
        sender=client,
        allowed_contacts=set(args.allowed_contact),
        webhook_secret=args.webhook_secret,
        instance_name=args.instance_name,
    )
    uvicorn.run(build_t06_app(service), host=args.listen_host, port=args.listen_port, log_level="info")


if __name__ == "__main__":
    main()
