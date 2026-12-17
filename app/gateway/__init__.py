"""Adaptador de gateway e contratos de eventos (CONTRATOS.md)."""

from app.gateway.events import (
    AudioFrame,
    CallEndEvent,
    CallOfferEvent,
    GatewayEvent,
    TextEvent,
    VoiceNoteEvent,
    parse_event,
)
from app.gateway.fake import FakeGateway, GatewayPort

__all__ = [
    "AudioFrame",
    "CallEndEvent",
    "CallOfferEvent",
    "FakeGateway",
    "GatewayEvent",
    "GatewayPort",
    "TextEvent",
    "VoiceNoteEvent",
    "parse_event",
]
