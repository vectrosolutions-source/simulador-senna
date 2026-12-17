"""Interface de gateway e implementação falsa offline para testes (T03)."""

from __future__ import annotations

import hmac
from dataclasses import dataclass, field
from typing import Protocol

from app.gateway.events import AudioFrame


class GatewayPort(Protocol):
    def verify_authenticity(self, provided_secret: str) -> bool: ...
    def accept_call(self, instance: str, call_id: str) -> None: ...
    def reject_call(self, instance: str, call_id: str, reason: str) -> None: ...
    def end_call(self, instance: str, call_id: str, reason: str) -> None: ...
    def send_text(self, instance: str, contact: str, text: str) -> None: ...
    def send_voice_note(self, instance: str, contact: str, media_ref: str) -> None: ...
    def send_audio_frame(self, instance: str, frame: AudioFrame) -> None: ...


@dataclass
class FakeGateway:
    """Gateway falso determinístico em memória (sem rede, sem chaves externas)."""

    expected_secret: str = ""
    accepted_calls: list[tuple[str, str]] = field(default_factory=list)
    rejected_calls: list[tuple[str, str, str]] = field(default_factory=list)
    ended_calls: list[tuple[str, str, str]] = field(default_factory=list)
    sent_texts: list[tuple[str, str, str]] = field(default_factory=list)
    sent_voice_notes: list[tuple[str, str, str]] = field(default_factory=list)
    sent_frames: list[tuple[str, AudioFrame]] = field(default_factory=list)

    def verify_authenticity(self, provided_secret: str) -> bool:
        if not self.expected_secret:
            return True
        return hmac.compare_digest(provided_secret, self.expected_secret)

    def accept_call(self, instance: str, call_id: str) -> None:
        self.accepted_calls.append((instance, call_id))

    def reject_call(self, instance: str, call_id: str, reason: str) -> None:
        self.rejected_calls.append((instance, call_id, reason))

    def end_call(self, instance: str, call_id: str, reason: str) -> None:
        self.ended_calls.append((instance, call_id, reason))

    def send_text(self, instance: str, contact: str, text: str) -> None:
        self.sent_texts.append((instance, contact, text))

    def send_voice_note(self, instance: str, contact: str, media_ref: str) -> None:
        self.sent_voice_notes.append((instance, contact, media_ref))

    def send_audio_frame(self, instance: str, frame: AudioFrame) -> None:
        self.sent_frames.append((instance, frame))
