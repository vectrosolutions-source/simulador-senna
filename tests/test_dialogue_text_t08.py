"""Testes offline de T08 — diálogo conectado ao texto com contexto em sessão e aviso único em falha."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from app.clock import FakeClock
from app.config import Settings
from app.dialogue.budget import Budget
from app.dialogue.cancellation import Cancellation
from app.dialogue.contracts import Delta, DialogueError, End, Prompt, ProviderName, Usage
from app.dialogue.service import DialogueService
from app.gateway.text_dialogue import PROVIDER_FALLBACK_NOTICE, WhatsAppDialogueTextService
from app.storage.migrations import apply_migrations
from app.storage.repository import StorageRepository
from scripts.t08_dialogue_text_runner import build_t08_app


class RecordingFakeProvider:
    """Provedor falso que registra prompts recebidos (para comprovar contexto entre turnos)."""

    name: ProviderName = "fake"
    model_id: str = "fake-v1"

    def __init__(self, *, fail_code: str | None = None) -> None:
        self.fail_code = fail_code
        self.prompts: list[Prompt] = []

    async def stream(
        self, prompt: Prompt, cancelamento: Cancellation
    ) -> AsyncGenerator[Delta | End, None]:
        self.prompts.append(prompt)
        if self.fail_code is not None:
            raise DialogueError(self.fail_code, retryable=True)
        if len(prompt.messages) == 1:
            reply = "Olá! Sou uma simulação por IA inspirada em Ayrton Senna. Como posso ajudar?"
        else:
            prev_user = prompt.messages[0].text
            reply = f"Continuando sobre '{prev_user}': em Mônaco cada centímetro conta."
        yield Delta(text=reply)
        yield End(usage=Usage(input_tokens=10, output_tokens=15))


class FakeTextSender:
    def __init__(self, *, fail_timeout: bool = False) -> None:
        self.sent: list[tuple[str, str]] = []
        self.fail_timeout = fail_timeout

    async def send_text(self, number: str, text: str) -> dict[str, Any]:
        if self.fail_timeout:
            raise httpx.ReadTimeout("simulated send timeout")
        self.sent.append((number, text))
        return {"message": "success", "data": {"Info": {"ID": f"out-{len(self.sent)}"}}}


def _msg_payload(msg_id: str, text: str, *, is_from_me: bool = False, is_group: bool = False) -> dict[str, Any]:
    return {
        "event": "Message",
        "instance": "lab",
        "data": {
            "Info": {
                "ID": msg_id,
                "Chat": "12036300000@g.us" if is_group else "553195132323@s.whatsapp.net",
                "Sender": "553195132323@s.whatsapp.net",
                "SenderAlt": "245457448108073@lid",
                "IsFromMe": is_from_me,
                "IsGroup": is_group,
                "Timestamp": "2026-12-21T13:25:00Z",
            },
            "Message": {"conversation": text},
        },
    }


def _make_setup(
    tmp_path: Path,
    *,
    fail_code: str | None = None,
    fail_timeout: bool = False,
) -> tuple[TestClient, RecordingFakeProvider, FakeTextSender, StorageRepository, FakeClock]:
    clock = FakeClock()
    repo = StorageRepository(tmp_path / "t08.db", clock=clock)
    with repo.connect() as conn:
        apply_migrations(conn)

    # Note: DialogueService.validate_access checks scope.contact_id in settings.allowed_contacts
    # Let's compute the protected contact_id for the test user so Settings allows it cleanly.
    from app.gateway.text_service import _protect_ref

    protected_id = f"ct-{_protect_ref('553195132323@s.whatsapp.net')}"
    settings = Settings(
        app_env="sim",
        instance_name="lab",
        allowed_contacts=frozenset({protected_id}),
    )
    provider = RecordingFakeProvider(fail_code=fail_code)
    dialogue = DialogueService(
        provider=provider,
        settings=settings,
        budget=Budget(limit_micro=0, tariff=None, clock=clock),
        clock=clock,
    )
    sender = FakeTextSender(fail_timeout=fail_timeout)
    service = WhatsAppDialogueTextService(
        repository=repo,
        dialogue_service=dialogue,
        sender=sender,
        allowed_contacts={"95132323"},
        clock=clock,
        webhook_secret="t08-secret",
        instance_name="lab",
    )
    return TestClient(build_t08_app(service)), provider, sender, repo, clock


def test_two_consecutive_messages_preserve_session_context_and_idempotency(tmp_path: Path) -> None:
    client, provider, sender, repo, clock = _make_setup(tmp_path)
    headers = {"X-Webhook-Secret": "t08-secret"}

    r1 = client.post("/webhooks/gateway", json=_msg_payload("M1", "Vamos falar de Mônaco?"), headers=headers)
    # Reenvio duplicado de M1 não gera nova chamada nem nova saída
    r1_dup = client.post("/webhooks/gateway", json=_msg_payload("M1", "Vamos falar de Mônaco?"), headers=headers)

    clock.advance(5.0)
    r2 = client.post("/webhooks/gateway", json=_msg_payload("M2", "E como era na chuva?"), headers=headers)

    assert r1.status_code == 200 and r1.json() == {"action": "replied", "event_id": "M1", "outbox_status": "sent"}
    assert r1_dup.status_code == 200 and r1_dup.json()["action"] == "ignored_duplicate"
    assert r2.status_code == 200 and r2.json() == {"action": "replied", "event_id": "M2", "outbox_status": "sent"}

    assert len(provider.prompts) == 2
    # Turno 1: apenas a primeira mensagem do usuário, com identidade de simulação por IA
    assert len(provider.prompts[0].messages) == 1
    assert "simulação por IA" in sender.sent[0][1]

    # Turno 2: mantém contexto da sessão (user M1 + assistant M1 + user M2)
    assert len(provider.prompts[1].messages) == 3
    assert provider.prompts[1].messages[0].text == "Vamos falar de Mônaco?"
    assert provider.prompts[1].messages[2].text == "E como era na chuva?"
    assert "Continuando sobre 'Vamos falar de Mônaco?'" in sender.sent[1][1]
    assert len(repo.list_outbox(status="sent")) == 2


def test_provider_failure_emits_only_one_fallback_notice(tmp_path: Path) -> None:
    client, provider, sender, repo, _clock = _make_setup(tmp_path, fail_code="UNAVAILABLE")
    headers = {"X-Webhook-Secret": "t08-secret"}

    r1 = client.post("/webhooks/gateway", json=_msg_payload("M-FAIL", "Oi Senna"), headers=headers)
    # Reenvio do mesmo evento não pode gerar um segundo aviso
    r2 = client.post("/webhooks/gateway", json=_msg_payload("M-FAIL", "Oi Senna"), headers=headers)

    assert r1.status_code == 200
    assert r1.json() == {
        "action": "replied_provider_fallback",
        "event_id": "M-FAIL",
        "outbox_status": "sent",
    }
    assert r2.status_code == 200
    assert r2.json()["action"] == "ignored_duplicate"
    assert len(provider.prompts) == 1
    assert sender.sent == [("553195132323@s.whatsapp.net", PROVIDER_FALLBACK_NOTICE)]
    assert len(repo.list_outbox(status="sent")) == 1


def test_filters_invalid_signature_own_message_group_and_timeout_uncertain(tmp_path: Path) -> None:
    client, _provider, sender, repo, _clock = _make_setup(tmp_path, fail_timeout=True)
    headers = {"X-Webhook-Secret": "t08-secret"}

    assert client.post("/webhooks/gateway", json=_msg_payload("M-SIG", "x")).status_code == 401
    assert client.post("/webhooks/gateway", json=_msg_payload("M-ME", "x", is_from_me=True), headers=headers).json()["action"] == "ignored_from_me"
    assert client.post("/webhooks/gateway", json=_msg_payload("M-GRP", "x", is_group=True), headers=headers).json()["action"] == "ignored_group"

    r_to = client.post("/webhooks/gateway", json=_msg_payload("M-TO", "Oi"), headers=headers)
    assert r_to.status_code == 200
    assert r_to.json() == {
        "action": "send_uncertain_timeout",
        "event_id": "M-TO",
        "outbox_status": "uncertain",
    }
    assert sender.sent == []
    assert len(repo.list_outbox(status="uncertain")) == 1
