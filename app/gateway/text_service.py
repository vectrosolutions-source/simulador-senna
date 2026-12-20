"""Serviço de integração de texto no WhatsApp com idempotência via T05 (T06)."""

from __future__ import annotations

import hashlib
import hmac
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.gateway.evolution import normalize_text_webhook
from app.storage.repository import StorageRepository

FIXED_TEST_REPLY = (
    "[Teste Simulador Senna] Mensagem recebida com sucesso. "
    "Esta é uma resposta fixa de validação técnica (T06)."
)


class AsyncTextSender(Protocol):
    async def send_text(self, number: str, text: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class TextWebhookResult:
    action: str
    event_id: str | None = None
    outbox_status: str | None = None


def _is_contact_allowed(contact: str, allowed_contacts: set[str]) -> bool:
    if not allowed_contacts:
        return False
    digits = "".join(ch for ch in contact if ch.isdigit())
    return contact in allowed_contacts or (
        digits != ""
        and any(digits.endswith(a) or a.endswith(digits) for a in allowed_contacts)
    )


def _protect_ref(contact: str) -> str:
    return hashlib.sha256(contact.encode("utf-8")).hexdigest()[:16]


class WhatsAppTextService:
    """Processa webhooks de texto com validação de assinatura, autorização e inbox/outbox."""

    def __init__(
        self,
        *,
        repository: StorageRepository,
        sender: AsyncTextSender,
        allowed_contacts: set[str],
        webhook_secret: str = "",
        instance_name: str = "lab",
        fixed_reply: str = FIXED_TEST_REPLY,
    ) -> None:
        self._repo = repository
        self._sender = sender
        self._allowed = allowed_contacts
        self._secret = webhook_secret
        self._instance = instance_name
        self._fixed_reply = fixed_reply

    def verify_signature(self, provided_secret: str) -> bool:
        if not self._secret:
            return True
        return hmac.compare_digest(provided_secret, self._secret)

    async def handle_webhook(
        self,
        payload: dict[str, Any],
        provided_secret: str = "",
    ) -> TextWebhookResult:
        if not self.verify_signature(provided_secret):
            return TextWebhookResult(action="rejected_invalid_signature")

        event, reason = normalize_text_webhook(payload, default_instance=self._instance)
        if event is None:
            return TextWebhookResult(action=reason)

        if not _is_contact_allowed(event.contact, self._allowed):
            return TextWebhookResult(action="ignored_unauthorized", event_id=event.event_id)

        # Persiste evento na inbox ANTES de qualquer envio (idempotência por (instance, event_id))
        inserted = self._repo.persist_inbox_event(
            instance=event.instance,
            event_id=event.event_id,
            payload_ref=f"msg://{event.instance}/{event.event_id}",
        )
        if not inserted:
            return TextWebhookResult(action="ignored_duplicate", event_id=event.event_id)

        contact_key = _protect_ref(event.contact)
        contact_id = f"ct-{contact_key}"
        conv_id = f"conv-{contact_key}"
        self._repo.upsert_contact_and_conversation(
            contact_id=contact_id,
            instance=event.instance,
            external_ref_protected=contact_key,
            allowed=True,
            conversation_id=conv_id,
        )

        job = self._repo.claim_next_inbox_job(lease_seconds=30)
        if job is None or job.event_id != event.event_id:
            return TextWebhookResult(action="deferred", event_id=event.event_id)

        created_intent = self._repo.record_response_and_outbox(
            instance=event.instance,
            event_id=event.event_id,
            conversation_id=conv_id,
            turn_id=f"turn-{event.event_id}",
            channel="text",
            response_text=self._fixed_reply,
            parte=0,
        )
        if not created_intent:
            return TextWebhookResult(action="ignored_duplicate_outbox", event_id=event.event_id)

        try:
            resp = await self._sender.send_text(event.contact, self._fixed_reply)
        except httpx.TimeoutException:
            self._repo.mark_outbox_uncertain(event.instance, event.event_id, parte=0)
            return TextWebhookResult(
                action="send_uncertain_timeout",
                event_id=event.event_id,
                outbox_status="uncertain",
            )

        provider_ref = str(
            (resp.get("data") or {}).get("Info", {}).get("ID")
            if isinstance(resp.get("data"), dict)
            else resp.get("message", "sent")
        )
        self._repo.mark_outbox_sent(event.instance, event.event_id, parte=0, provider_ref=provider_ref)
        return TextWebhookResult(
            action="replied",
            event_id=event.event_id,
            outbox_status="sent",
        )
