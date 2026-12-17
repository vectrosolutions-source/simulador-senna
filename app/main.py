"""Aplicação FastAPI mínima do simulador offline (T03)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Header, HTTPException, status

from app.clock import Clock, SystemClock
from app.config import Settings
from app.gateway.events import CallEndEvent, CallOfferEvent, TextEvent, VoiceNoteEvent, parse_event
from app.gateway.fake import FakeGateway, GatewayPort
from app.voice.session import CallSessionManager


def create_app(
    settings: Settings | None = None,
    gateway: GatewayPort | None = None,
    clock: Clock | None = None,
) -> FastAPI:
    cfg = settings or Settings.from_env()
    gw = gateway or FakeGateway(expected_secret=cfg.gateway_secret)
    clk = clock or SystemClock()
    call_manager = CallSessionManager(settings=cfg, gateway=gw, clock=clk)

    app = FastAPI(title="Simulador Senna", version="0.1.0")
    app.state.settings = cfg
    app.state.gateway = gw
    app.state.clock = clk
    app.state.call_manager = call_manager

    @app.get("/health/live")
    def health_live() -> dict[str, Any]:
        return {"status": "alive", "mode": "sim" if cfg.is_simulated else cfg.app_env}

    @app.get("/health/ready")
    def health_ready() -> dict[str, Any]:
        return {
            "status": "ready",
            "mode": "sim" if cfg.is_simulated else cfg.app_env,
            "active_call": call_manager.active_session is not None,
        }

    @app.post("/sim/events")
    def ingest_event(
        payload: dict[str, Any],
        x_gateway_secret: str = Header(default=""),
    ) -> dict[str, Any]:
        if not gw.verify_authenticity(x_gateway_secret):
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid secret")

        event = parse_event(payload)

        if isinstance(event, CallOfferEvent):
            outcome = call_manager.handle_offer(event)
            return {
                "action": outcome.action,
                "call_id": event.call_id,
                "state": outcome.session.state.value if outcome.session else None,
            }

        if isinstance(event, CallEndEvent):
            outcome = call_manager.handle_end(event)
            return {
                "action": outcome.action,
                "call_id": event.call_id,
                "state": outcome.session.state.value if outcome.session else None,
            }

        if isinstance(event, (TextEvent, VoiceNoteEvent)):
            if event.contact not in cfg.allowed_contacts:
                return {"action": "ignored_unauthorized", "event_id": event.event_id}
            return {"action": "accepted_event", "kind": event.kind, "event_id": event.event_id}

        return {"action": "ignored"}

    return app


app = create_app()
