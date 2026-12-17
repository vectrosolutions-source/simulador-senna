"""Contratos de eventos internos e quadros de áudio (CONTRATOS.md)."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter


class BaseEvent(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    v: Literal[1] = 1
    instance: str = Field(min_length=1)
    event_id: str = Field(min_length=1)
    contact: str = Field(min_length=1)
    at: datetime


class TextEvent(BaseEvent):
    kind: Literal["text"] = "text"
    text: str = Field(min_length=1)


class VoiceNoteEvent(BaseEvent):
    kind: Literal["voice_note"] = "voice_note"
    media_ref: str = Field(min_length=1)


class CallOfferEvent(BaseEvent):
    kind: Literal["call.offer"] = "call.offer"
    call_id: str = Field(min_length=1)


class CallEndEvent(BaseEvent):
    kind: Literal["call.end"] = "call.end"
    call_id: str = Field(min_length=1)
    reason: str = "remote_hangup"


GatewayEvent = Annotated[
    Union[TextEvent, VoiceNoteEvent, CallOfferEvent, CallEndEvent],
    Field(discriminator="kind"),
]

_EVENT_ADAPTER: TypeAdapter[GatewayEvent] = TypeAdapter(GatewayEvent)


def parse_event(raw: dict[str, Any]) -> GatewayEvent:
    """Normaliza e valida um evento de entrada conforme o contrato v1."""
    return _EVENT_ADAPTER.validate_python(raw)


class AudioFrame(BaseModel):
    """Quadro efêmero interno de áudio (PCM16LE mono 16 kHz, 60 ms por padrão).

    O campo payload nunca aparece em repr/logs (CONTRATOS.md).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    call_id: str = Field(min_length=1)
    direction: Literal["inbound", "outbound"]
    sequence: int = Field(ge=0)
    generation: int = Field(ge=0)
    monotonic_s: float = Field(ge=0.0)
    sample_rate: int = 16000
    channels: int = 1
    encoding: Literal["pcm16le"] = "pcm16le"
    payload: bytes = Field(repr=False)
