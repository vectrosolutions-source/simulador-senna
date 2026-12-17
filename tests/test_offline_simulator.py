"""Testes determinísticos offline do simulador (T03).

Todos os testes rodam sem rede, sem chaves externas e usando apenas fixtures sintéticas.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from app.clock import FakeClock
from app.config import Settings
from app.gateway.events import (
    AudioFrame,
    CallEndEvent,
    CallOfferEvent,
    TextEvent,
    VoiceNoteEvent,
    parse_event,
)
from app.gateway.fake import FakeGateway
from app.main import create_app
from app.voice.session import CallSessionManager, CallState

FIXTURES_PATH = Path(__file__).parent / "fixtures" / "events.json"


def _load_fixtures() -> dict:
    return json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))


def test_default_settings_use_simulated_mode_without_keys() -> None:
    settings = Settings()
    assert settings.is_simulated is True
    assert settings.app_env == "sim"
    assert settings.monthly_limit == 0.0
    assert settings.memory_enabled is False


def test_contract_fixtures_parse_cleanly() -> None:
    fixtures = _load_fixtures()
    e_text = parse_event(fixtures["text_event"])
    e_offer = parse_event(fixtures["call_offer_event"])
    e_note = parse_event(fixtures["voice_note_event"])
    e_end = parse_event(fixtures["call_end_event"])

    assert isinstance(e_text, TextEvent)
    assert e_text.text == "Vamos falar de Mônaco?"
    assert isinstance(e_offer, CallOfferEvent)
    assert e_offer.call_id == "c1"
    assert isinstance(e_note, VoiceNoteEvent)
    assert e_note.media_ref == "lab://media/synthetic-note-001"
    assert isinstance(e_end, CallEndEvent)
    assert e_end.call_id == "c1"


def test_audio_frame_never_leaks_raw_bytes_in_repr() -> None:
    secret_bytes = b"\x12\x34" * 960
    frame = AudioFrame(
        call_id="c1",
        direction="inbound",
        sequence=1,
        generation=0,
        monotonic_s=0.06,
        payload=secret_bytes,
    )
    rendered = repr(frame)
    assert "payload" not in rendered
    assert "x12" not in rendered
    assert len(frame.payload) == 1920


def test_duplicate_offer_creates_single_session() -> None:
    fixtures = _load_fixtures()
    clock = FakeClock()
    gateway = FakeGateway()
    manager = CallSessionManager(Settings(allowed_contacts=frozenset({"u1"})), gateway, clock)

    first = parse_event(fixtures["call_offer_event"])
    second_same_event = parse_event(fixtures["call_offer_event"])
    third_same_call_new_event = parse_event({**fixtures["call_offer_event"], "event_id": "e2-dup"})

    assert isinstance(first, CallOfferEvent)
    assert isinstance(second_same_event, CallOfferEvent)
    assert isinstance(third_same_call_new_event, CallOfferEvent)

    out1 = manager.handle_offer(first)
    out2 = manager.handle_offer(second_same_event)
    out3 = manager.handle_offer(third_same_call_new_event)

    assert out1.action == "accepted"
    assert out2.action == "duplicate_event"
    assert out3.action == "duplicate_offer"
    assert len(manager.sessions) == 1
    assert gateway.accepted_calls == [("lab", "c1")]
    assert out1.session is not None
    assert out1.session.history == [CallState.OFFERED, CallState.ACCEPTING, CallState.ACTIVE]


def test_denied_contact_creates_zero_sessions() -> None:
    fixtures = _load_fixtures()
    clock = FakeClock()
    gateway = FakeGateway()
    manager = CallSessionManager(Settings(allowed_contacts=frozenset({"u1"})), gateway, clock)

    unauthorized_offer = parse_event(
        {**fixtures["call_offer_event"], "event_id": "e-denied", "contact": "u-intruso", "call_id": "c-denied"}
    )
    assert isinstance(unauthorized_offer, CallOfferEvent)

    outcome = manager.handle_offer(unauthorized_offer)

    assert outcome.action == "rejected_unauthorized"
    assert outcome.session is None
    assert len(manager.sessions) == 0
    assert manager.active_session is None
    assert gateway.accepted_calls == []
    assert gateway.rejected_calls == [("lab", "c-denied", "unauthorized_contact")]


def test_busy_call_rejected_without_creating_second_session() -> None:
    fixtures = _load_fixtures()
    clock = FakeClock()
    gateway = FakeGateway()
    manager = CallSessionManager(
        Settings(allowed_contacts=frozenset({"u1", "u2"})), gateway, clock
    )

    first = parse_event(fixtures["call_offer_event"])
    second = parse_event(
        {**fixtures["call_offer_event"], "event_id": "e-busy", "contact": "u2", "call_id": "c2"}
    )
    assert isinstance(first, CallOfferEvent)
    assert isinstance(second, CallOfferEvent)

    assert manager.handle_offer(first).action == "accepted"
    busy_out = manager.handle_offer(second)

    assert busy_out.action == "rejected_busy"
    assert busy_out.session is None
    assert len(manager.sessions) == 1
    assert gateway.rejected_calls == [("lab", "c2", "busy")]


def test_repeated_hangup_does_not_fail_and_ignores_late_events() -> None:
    fixtures = _load_fixtures()
    clock = FakeClock()
    gateway = FakeGateway()
    manager = CallSessionManager(Settings(allowed_contacts=frozenset({"u1"})), gateway, clock)

    offer = parse_event(fixtures["call_offer_event"])
    end = parse_event(fixtures["call_end_event"])
    assert isinstance(offer, CallOfferEvent)
    assert isinstance(end, CallEndEvent)

    manager.handle_offer(offer)
    clock.advance(42.5)

    first_close = manager.handle_end(end)
    second_close = manager.close_call("lab", "c1", reason="duplicate_hangup")
    unknown_close = manager.close_call("lab", "c-inexistente", reason="cleanup")
    late_offer = manager.handle_offer(
        parse_event({**fixtures["call_offer_event"], "event_id": "e-late"})  # type: ignore[arg-type]
    )

    assert first_close.action == "closed"
    assert second_close.action == "already_closed"
    assert unknown_close.action == "ignored_unknown_call"
    assert late_offer.action == "ignored_closed_call"
    assert manager.active_session is None
    assert gateway.ended_calls == [("lab", "c1", "remote_hangup")]

    session = manager.sessions[("lab", "c1")]
    assert session.state == CallState.CLOSED
    assert session.history == [
        CallState.OFFERED,
        CallState.ACCEPTING,
        CallState.ACTIVE,
        CallState.CLOSING,
        CallState.CLOSED,
    ]
    assert session.ended_monotonic is not None
    assert session.ended_monotonic - session.started_monotonic == 42.5


def test_fastapi_offline_health_and_event_endpoints() -> None:
    fixtures = _load_fixtures()
    clock = FakeClock()
    gateway = FakeGateway(expected_secret="sim-secret")
    app = create_app(
        settings=Settings(gateway_secret="sim-secret", allowed_contacts=frozenset({"u1"})),
        gateway=gateway,
        clock=clock,
    )
    client = TestClient(app)

    assert client.get("/health/live").json() == {"status": "alive", "mode": "sim"}
    assert client.get("/health/ready").json()["status"] == "ready"

    # Rejeita assinatura/segredo inválido
    unauth = client.post("/sim/events", json=fixtures["call_offer_event"])
    assert unauth.status_code == 401

    headers = {"X-Gateway-Secret": "sim-secret"}
    r_offer = client.post("/sim/events", json=fixtures["call_offer_event"], headers=headers)
    assert r_offer.status_code == 200
    assert r_offer.json() == {"action": "accepted", "call_id": "c1", "state": "ACTIVE"}

    r_end_1 = client.post("/sim/events", json=fixtures["call_end_event"], headers=headers)
    r_end_2 = client.post(
        "/sim/events",
        json={**fixtures["call_end_event"], "event_id": "e4-repeat"},
        headers=headers,
    )
    assert r_end_1.json()["state"] == "CLOSED"
    assert r_end_2.json() == {"action": "already_closed", "call_id": "c1", "state": "CLOSED"}
