"""Ciclo de vida de chamadas de voz: OFFERED → ACCEPTING → ACTIVE → CLOSING → CLOSED."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum

from app.clock import Clock
from app.config import Settings
from app.gateway.events import CallEndEvent, CallOfferEvent
from app.gateway.fake import GatewayPort


class CallState(str, Enum):
    OFFERED = "OFFERED"
    ACCEPTING = "ACCEPTING"
    ACTIVE = "ACTIVE"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


@dataclass
class CallSession:
    instance: str
    call_id: str
    contact: str
    state: CallState
    started_at: datetime
    started_monotonic: float
    ended_at: datetime | None = None
    ended_monotonic: float | None = None
    end_reason: str | None = None
    generation: int = 0
    history: list[CallState] = field(default_factory=list)


@dataclass(frozen=True)
class CallOutcome:
    action: str
    session: CallSession | None = None


class CallSessionManager:
    """Gerencia o ciclo de vida de chamadas com garantia de 1 chamada ativa no piloto."""

    def __init__(self, settings: Settings, gateway: GatewayPort, clock: Clock) -> None:
        self._settings = settings
        self._gateway = gateway
        self._clock = clock
        self._sessions: dict[tuple[str, str], CallSession] = {}
        self._seen_events: set[tuple[str, str]] = set()
        self._active_key: tuple[str, str] | None = None

    @property
    def sessions(self) -> dict[tuple[str, str], CallSession]:
        return dict(self._sessions)

    @property
    def active_session(self) -> CallSession | None:
        if self._active_key is None:
            return None
        return self._sessions.get(self._active_key)

    def handle_offer(self, event: CallOfferEvent) -> CallOutcome:
        event_key = (event.instance, event.event_id)
        call_key = (event.instance, event.call_id)

        if event_key in self._seen_events:
            return CallOutcome(action="duplicate_event", session=self._sessions.get(call_key))
        self._seen_events.add(event_key)

        if event.instance != self._settings.instance_name:
            self._gateway.reject_call(event.instance, event.call_id, "wrong_instance")
            return CallOutcome(action="rejected_wrong_instance", session=None)

        if not self._settings.calls_enabled:
            self._gateway.reject_call(event.instance, event.call_id, "calls_disabled")
            return CallOutcome(action="rejected_disabled", session=None)

        if event.contact not in self._settings.allowed_contacts:
            self._gateway.reject_call(event.instance, event.call_id, "unauthorized_contact")
            return CallOutcome(action="rejected_unauthorized", session=None)

        existing = self._sessions.get(call_key)
        if existing is not None:
            if existing.state == CallState.CLOSED:
                return CallOutcome(action="ignored_closed_call", session=existing)
            return CallOutcome(action="duplicate_offer", session=existing)

        if self._active_key is not None:
            self._gateway.reject_call(event.instance, event.call_id, "busy")
            return CallOutcome(action="rejected_busy", session=None)

        session = CallSession(
            instance=event.instance,
            call_id=event.call_id,
            contact=event.contact,
            state=CallState.OFFERED,
            started_at=self._clock.now(),
            started_monotonic=self._clock.monotonic(),
            history=[CallState.OFFERED],
        )
        self._sessions[call_key] = session
        self._active_key = call_key

        self._transition(session, CallState.ACCEPTING)
        try:
            self._gateway.accept_call(event.instance, event.call_id)
        except Exception:
            self.close_call(event.instance, event.call_id, reason="accept_error")
            raise

        self._transition(session, CallState.ACTIVE)
        return CallOutcome(action="accepted", session=session)

    def handle_end(self, event: CallEndEvent) -> CallOutcome:
        event_key = (event.instance, event.event_id)
        call_key = (event.instance, event.call_id)
        if event_key in self._seen_events:
            return CallOutcome(action="duplicate_end", session=self._sessions.get(call_key))
        self._seen_events.add(event_key)
        return self.close_call(event.instance, event.call_id, reason=event.reason)

    def close_call(self, instance: str, call_id: str, reason: str = "hangup") -> CallOutcome:
        call_key = (instance, call_id)
        session = self._sessions.get(call_key)
        if session is None:
            return CallOutcome(action="ignored_unknown_call", session=None)

        if session.state == CallState.CLOSED:
            return CallOutcome(action="already_closed", session=session)

        self._transition(session, CallState.CLOSING)
        try:
            self._gateway.end_call(instance, call_id, reason)
        finally:
            session.ended_at = self._clock.now()
            session.ended_monotonic = self._clock.monotonic()
            session.end_reason = reason
            self._transition(session, CallState.CLOSED)
            if self._active_key == call_key:
                self._active_key = None

        return CallOutcome(action="closed", session=session)

    @staticmethod
    def _transition(session: CallSession, new_state: CallState) -> None:
        session.state = new_state
        session.history.append(new_state)
