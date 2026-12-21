"""Integração do núcleo de diálogo (T07) ao canal de texto do WhatsApp (T08)."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

import httpx

from app.clock import Clock, SystemClock
from app.dialogue.cancellation import Cancellation
from app.dialogue.contracts import Context, DialogueError, Past, Scope, Turn
from app.dialogue.service import DialogueService
from app.gateway.evolution import normalize_text_webhook
from app.gateway.text_service import (
    AsyncTextSender,
    TextWebhookResult,
    _is_contact_allowed,
    _protect_ref,
)
from app.knowledge.persona import PERSONA_VERSION
from app.storage.repository import StorageRepository

PROVIDER_FALLBACK_NOTICE = (
    "Desculpe, tive uma instabilidade momentânea por aqui. "
    "Pode mandar sua mensagem novamente em alguns instantes?"
)


class WhatsAppDialogueTextService:
    """Conecta o webhook de texto do WhatsApp ao DialogueService (T07) com idempotência e ordem."""

    def __init__(
        self,
        *,
        repository: StorageRepository,
        dialogue_service: DialogueService,
        sender: AsyncTextSender,
        allowed_contacts: set[str],
        clock: Clock | None = None,
        webhook_secret: str = "",
        instance_name: str = "lab",
        character_id: str = "senna",
        persona_version: str = "v1",
        fallback_notice: str = PROVIDER_FALLBACK_NOTICE,
    ) -> None:
        self._repo = repository
        self._dialogue = dialogue_service
        self._sender = sender
        self._allowed = allowed_contacts
        self._clock = clock or SystemClock()
        self._secret = webhook_secret
        self._instance = instance_name
        self._character_id = character_id
        self._persona_version = persona_version
        self._fallback_notice = fallback_notice
        self._contact_locks: dict[str, asyncio.Lock] = {}

    def verify_signature(self, provided_secret: str) -> bool:
        if not self._secret:
            return True
        import hmac

        return hmac.compare_digest(provided_secret, self._secret)

    def _lock_for(self, contact_key: str) -> asyncio.Lock:
        lock = self._contact_locks.get(contact_key)
        if lock is None:
            lock = asyncio.Lock()
            self._contact_locks[contact_key] = lock
        return lock

    def _load_history(self, scope: Scope, conversation_id: str) -> tuple[Past, ...]:
        rows = self._repo.list_turns(conversation_id)
        history: list[Past] = []
        for idx, row in enumerate(rows):
            role = row["role"]
            status = row["status"]
            channel = row["channel"]
            if role not in ("user", "assistant") or status not in ("completed", "interrupted", "pending"):
                continue
            if channel not in ("text", "voice_note", "call"):
                continue
            occurred_raw = row["occurred_at"] or self._clock.now().isoformat()
            occurred_at = datetime.fromisoformat(occurred_raw.replace("Z", "+00:00"))
            if occurred_at.tzinfo is None:
                occurred_at = occurred_at.replace(tzinfo=timezone.utc)
            past_turn = Turn(
                scope=scope,
                turn_id=str(row["id"]),
                channel=channel,  # type: ignore[arg-type]
                generation=0,
                text=str(row["text"]),
            )
            history.append(
                Past(
                    turn=past_turn,
                    role=role,  # type: ignore[arg-type]
                    status=status,  # type: ignore[arg-type]
                    occurred_at=occurred_at,
                    expires_at=None,
                    delivered=True,
                )
            )
        return tuple(history)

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

        contact_key = _protect_ref(event.contact)
        async with self._lock_for(contact_key):
            # Persiste evento na inbox ANTES de qualquer geração ou envio
            inserted = self._repo.persist_inbox_event(
                instance=event.instance,
                event_id=event.event_id,
                payload_ref=f"msg://{event.instance}/{event.event_id}",
            )
            if not inserted:
                return TextWebhookResult(action="ignored_duplicate", event_id=event.event_id)

            contact_id = f"ct-{contact_key}"
            conv_id = f"conv-{contact_key}"
            self._repo.upsert_contact_and_conversation(
                contact_id=contact_id,
                instance=event.instance,
                external_ref_protected=contact_key,
                allowed=True,
                conversation_id=conv_id,
                character_id=self._character_id,
                version=self._persona_version,
            )

            job = self._repo.claim_next_inbox_job(lease_seconds=30)
            if job is None or job.event_id != event.event_id:
                return TextWebhookResult(action="deferred", event_id=event.event_id)

            scope = Scope(
                instance=event.instance,
                contact_id=contact_id,
                conversation_id=conv_id,
                character_id=self._character_id,
                version=self._persona_version,
                session_ref=f"sess-{conv_id}",
            )
            history = self._load_history(scope, conv_id)
            first_turn = len(history) == 0

            context = Context(
                scope=scope,
                allowed=True,
                deleted=False,
                memory_opt_in=False,
                first_turn=first_turn,
                started_monotonic=self._clock.monotonic(),
                history=history,
            )
            turn = Turn(
                scope=scope,
                turn_id=f"u-{event.event_id}",
                channel="text",
                generation=0,
                text=event.text,
            )
            cancel = Cancellation(generation=0)

            provider_failed = False
            try:
                parts: list[str] = []
                async for seg in self._dialogue.responder(context, turn, cancel):
                    if seg.text:
                        parts.append(seg.text)
                reply_text = "".join(parts).strip() or self._fallback_notice
            except DialogueError:
                provider_failed = True
                reply_text = self._fallback_notice

            # Persiste turno do usuário com o relógio local e prefixo ordenável (1-u antes de 2-a)
            if not provider_failed:
                self._repo.record_user_turn(
                    conversation_id=conv_id,
                    turn_id=f"1-u-{event.event_id}",
                    channel="text",
                    text=event.text,
                    occurred_at=self._clock.now(),
                )

            created_intent = self._repo.record_response_and_outbox(
                instance=event.instance,
                event_id=event.event_id,
                conversation_id=conv_id,
                turn_id=f"2-a-{event.event_id}",
                channel="text",
                response_text=reply_text,
                parte=0,
            )
            if not created_intent:
                return TextWebhookResult(action="ignored_duplicate_outbox", event_id=event.event_id)

            try:
                resp = await self._sender.send_text(event.contact, reply_text)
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
            self._repo.mark_outbox_sent(
                event.instance, event.event_id, parte=0, provider_ref=provider_ref
            )
            return TextWebhookResult(
                action="replied_provider_fallback" if provider_failed else "replied",
                event_id=event.event_id,
                outbox_status="sent",
            )
