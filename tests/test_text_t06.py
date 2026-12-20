"""Testes offline de T06 — integração de texto no WhatsApp com resposta fixa e idempotência."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.clock import FakeClock
from app.gateway.text_service import FIXED_TEST_REPLY, WhatsAppTextService
from app.storage.migrations import apply_migrations
from app.storage.repository import StorageRepository
from scripts.t06_text_runner import build_t06_app


class FakeTextSender:
    def __init__(self, *, fail_timeout: bool = False) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail_timeout = fail_timeout

    async def send_text(self, number: str, text: str) -> dict[str, Any]:
        if self.fail_timeout:
            raise httpx.ReadTimeout("simulated timeout")
        self.sent.append((number, text))
        return {"message": "success", "data": {"Info": {"ID": f"out-{len(self.sent)}"}}}


def _make_client(
    tmp_path: Path,
    *,
    fail_timeout: bool = False,
) -> tuple[TestClient, FakeTextSender, StorageRepository]:
    repo = StorageRepository(tmp_path / "t06.db", clock=FakeClock())
    with repo.connect() as conn:
        apply_migrations(conn)
    sender = FakeTextSender(fail_timeout=fail_timeout)
    service = WhatsAppTextService(
        repository=repo,
        sender=sender,
        allowed_contacts={"95132323"},
        webhook_secret="t06-secret-xyz",
        instance_name="senna-lab",
    )
    return TestClient(build_t06_app(service)), sender, repo


def _msg_payload(
    *,
    msg_id: str = "MSG001",
    sender: str = "245457448108073:47@lid",
    sender_alt: str = "553195132323@s.whatsapp.net",
    chat: str = "553195132323@s.whatsapp.net",
    text: str = "Oi Senna, teste T06",
    is_from_me: bool = False,
    is_group: bool = False,
) -> dict[str, Any]:
    return {
        "event": "Message",
        "instance": "senna-lab",
        "data": {
            "Info": {
                "ID": msg_id,
                "Chat": chat,
                "Sender": sender,
                "SenderAlt": sender_alt,
                "IsFromMe": is_from_me,
                "IsGroup": is_group,
                "Timestamp": "2026-12-20T21:40:00Z",
            },
            "Message": {"conversation": text},
        },
    }


def test_authorized_text_gets_single_fixed_reply_and_ignores_resend(tmp_path: Path) -> None:
    client, sender, repo = _make_client(tmp_path)
    headers = {"X-Webhook-Secret": "t06-secret-xyz"}

    r1 = client.post("/webhooks/gateway", json=_msg_payload(msg_id="M1"), headers=headers)
    r2 = client.post("/webhooks/gateway", json=_msg_payload(msg_id="M1"), headers=headers)
    # Também resolve quando SenderAlt é @lid mas Chat/Sender traz @s.whatsapp.net
    r3 = client.post(
        "/webhooks/gateway",
        json=_msg_payload(
            msg_id="M2-LID-ALT",
            sender="553195132323@s.whatsapp.net",
            sender_alt="245457448108073@lid",
            chat="553195132323@s.whatsapp.net",
        ),
        headers=headers,
    )

    assert r1.status_code == 200
    assert r1.json() == {"action": "replied", "event_id": "M1", "outbox_status": "sent"}
    assert r2.status_code == 200
    assert r2.json() == {"action": "ignored_duplicate", "event_id": "M1", "outbox_status": None}
    assert r3.status_code == 200
    assert r3.json() == {"action": "replied", "event_id": "M2-LID-ALT", "outbox_status": "sent"}
    assert sender.sent == [
        ("553195132323@s.whatsapp.net", FIXED_TEST_REPLY),
        ("553195132323@s.whatsapp.net", FIXED_TEST_REPLY),
    ]
    assert len(repo.list_outbox(status="sent")) == 2


def test_own_message_group_unauthorized_and_invalid_signature_produce_zero_outputs(tmp_path: Path) -> None:
    client, sender, repo = _make_client(tmp_path)
    headers = {"X-Webhook-Secret": "t06-secret-xyz"}

    # Assinatura inválida
    r_sig = client.post("/webhooks/gateway", json=_msg_payload(msg_id="M-SIG"))
    assert r_sig.status_code == 401

    # Evento próprio (IsFromMe=True)
    r_me = client.post(
        "/webhooks/gateway",
        json=_msg_payload(msg_id="M-ME", is_from_me=True),
        headers=headers,
    )
    assert r_me.json()["action"] == "ignored_from_me"

    # Grupo (@g.us e IsGroup=True)
    r_grp = client.post(
        "/webhooks/gateway",
        json=_msg_payload(msg_id="M-GRP", chat="12036300000@g.us", is_group=True),
        headers=headers,
    )
    assert r_grp.json()["action"] == "ignored_group"

    # Remetente não autorizado
    r_unauth = client.post(
        "/webhooks/gateway",
        json=_msg_payload(
            msg_id="M-UNAUTH",
            sender="5511000000000@s.whatsapp.net",
            sender_alt="5511000000000@s.whatsapp.net",
            chat="5511000000000@s.whatsapp.net",
        ),
        headers=headers,
    )
    assert r_unauth.json()["action"] == "ignored_unauthorized"

    assert sender.sent == []
    assert repo.list_outbox() == []


def test_timeout_on_send_marks_outbox_uncertain(tmp_path: Path) -> None:
    client, sender, repo = _make_client(tmp_path, fail_timeout=True)
    r = client.post(
        "/webhooks/gateway?token=t06-secret-xyz",
        json=_msg_payload(msg_id="M-TIMEOUT"),
    )
    assert r.status_code == 200
    assert r.json() == {
        "action": "send_uncertain_timeout",
        "event_id": "M-TIMEOUT",
        "outbox_status": "uncertain",
    }
    assert sender.sent == []
    assert len(repo.list_outbox(status="uncertain")) == 1
