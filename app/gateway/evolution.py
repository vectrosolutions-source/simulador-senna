"""Adaptador HTTP/WebSocket para Evolution Go Calls (SHA 21377194, T01/T04/T06)."""

from __future__ import annotations

import hashlib
import hmac
import time
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode

import httpx

from app.gateway.events import CallEndEvent, CallOfferEvent, TextEvent


def sign_stream_token(instance_id: str, call_id: str, exp_unix: int, signing_key: str) -> str:
    """Assina `<instance>|<callId>|<exp>` com HMAC-SHA256 hex (pkg/call/stream/handler.go:84-91)."""
    if not signing_key:
        raise ValueError("CALL_STREAM_SIGNING_KEY não pode ser vazio")
    message = f"{instance_id}|{call_id}|{exp_unix}".encode("utf-8")
    return hmac.new(signing_key.encode("utf-8"), message, hashlib.sha256).hexdigest()


def build_stream_ws_url(
    gateway_url: str,
    instance_id: str,
    call_id: str,
    signing_key: str,
    now_unix: int | None = None,
    ttl_seconds: int = 120,
) -> str:
    """Monta a URL WebSocket autenticada por HMAC para `GET /call/stream/:callId`."""
    if ttl_seconds <= 0 or ttl_seconds > 300:
        raise ValueError("ttl_seconds deve estar entre 1 e 300 segundos")
    base = gateway_url.rstrip("/")
    if base.startswith("https://"):
        ws_base = "wss://" + base[len("https://") :]
    elif base.startswith("http://"):
        ws_base = "ws://" + base[len("http://") :]
    elif base.startswith(("ws://", "wss://")):
        ws_base = base
    else:
        raise ValueError(f"gateway_url inválida: {gateway_url}")

    exp = (int(time.time()) if now_unix is None else now_unix) + ttl_seconds
    token = sign_stream_token(instance_id, call_id, exp, signing_key)
    query = urlencode({"instance": instance_id, "exp": str(exp), "token": token})
    return f"{ws_base}/call/stream/{call_id}?{query}"


def normalize_call_webhook(
    payload: dict[str, Any],
    default_instance: str = "lab",
) -> CallOfferEvent | CallEndEvent | None:
    """Normaliza webhooks CallOffer/CallTerminate da Evolution Go Calls.

    Ignora ofertas já encerradas reenviadas após reconexão (`is_call_ended=1` ou `terminate_reason`).
    """
    event_name = str(payload.get("event") or "").strip()
    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    instance = str(payload.get("instance") or data.get("instance") or default_instance)

    call_id = str(
        data.get("CallID")
        or data.get("callId")
        or data.get("call_id")
        or ""
    ).strip()
    if not call_id:
        return None

    creator = str(
        data.get("CallCreatorAlt")
        or data.get("callCreatorAlt")
        or data.get("CallCreator")
        or data.get("callCreator")
        or data.get("From")
        or data.get("from")
        or "unknown"
    ).strip()

    ts_raw = data.get("Timestamp") or data.get("timestamp") or payload.get("at")
    if isinstance(ts_raw, str) and ts_raw:
        try:
            at = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        except ValueError:
            at = datetime.now(timezone.utc)
    else:
        at = datetime.now(timezone.utc)

    event_id = str(payload.get("event_id") or f"{event_name}:{call_id}:{int(at.timestamp())}")

    if event_name == "CallOffer":
        is_ended = str(data.get("is_call_ended") or data.get("IsCallEnded") or "").strip()
        term_reason = str(data.get("terminate_reason") or data.get("TerminateReason") or "").strip()
        if is_ended in {"1", "true", "True"} or term_reason:
            return None
        return CallOfferEvent(
            instance=instance,
            event_id=event_id,
            contact=creator,
            call_id=call_id,
            at=at,
        )

    if event_name == "CallTerminate":
        reason = str(data.get("Reason") or data.get("reason") or "remote_hangup")
        return CallEndEvent(
            instance=instance,
            event_id=event_id,
            contact=creator,
            call_id=call_id,
            reason=reason,
            at=at,
        )

    return None


def _extract_text_body(message_obj: dict[str, Any]) -> str:
    if not isinstance(message_obj, dict):
        return ""
    conv = message_obj.get("conversation")
    if isinstance(conv, str) and conv.strip():
        return conv.strip()
    ext = message_obj.get("extendedTextMessage") or message_obj.get("ExtendedTextMessage")
    if isinstance(ext, dict):
        txt = ext.get("text") or ext.get("Text")
        if isinstance(txt, str) and txt.strip():
            return txt.strip()
    return ""


def normalize_text_webhook(
    payload: dict[str, Any],
    default_instance: str = "lab",
) -> tuple[TextEvent | None, str]:
    """Normaliza webhook `Message` da Evolution Go Calls para `TextEvent`.

    Retorna `(evento, motivo)`:
    - filtra mensagens próprias (`IsFromMe`)
    - filtra grupos (`IsGroup` ou `@g.us`)
    - prioriza `SenderAlt`/`Chat` com telefone sobre `@lid`
    """
    event_name = str(payload.get("event") or "").strip()
    if event_name != "Message":
        return None, "ignored_event_type"

    data = payload.get("data") if isinstance(payload.get("data"), dict) else payload
    info = data.get("Info") if isinstance(data.get("Info"), dict) else data.get("info")
    if not isinstance(info, dict):
        return None, "ignored_missing_info"

    if bool(info.get("IsFromMe") or info.get("isFromMe") or info.get("fromMe")):
        return None, "ignored_from_me"

    chat = str(info.get("Chat") or info.get("chat") or "").strip()
    if bool(info.get("IsGroup") or info.get("isGroup")) or chat.endswith("@g.us"):
        return None, "ignored_group"

    msg_obj = data.get("Message") if isinstance(data.get("Message"), dict) else data.get("message")
    text = _extract_text_body(msg_obj or {})
    if not text:
        return None, "ignored_non_text"

    event_id = str(info.get("ID") or info.get("id") or payload.get("event_id") or "").strip()
    if not event_id:
        return None, "ignored_missing_id"

    raw_candidates = [
        str(info.get("SenderAlt") or info.get("senderAlt") or "").strip(),
        str(info.get("Sender") or info.get("sender") or "").strip(),
        chat,
    ]
    phone_jid = next((c for c in raw_candidates if "@s.whatsapp.net" in c), "")
    contact = phone_jid or next((c for c in raw_candidates if c), "unknown")
    instance = str(payload.get("instance") or data.get("instance") or default_instance)

    ts_raw = info.get("Timestamp") or info.get("timestamp") or payload.get("at")
    if isinstance(ts_raw, str) and ts_raw:
        try:
            at = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        except ValueError:
            at = datetime.now(timezone.utc)
    else:
        at = datetime.now(timezone.utc)

    return (
        TextEvent(
            instance=instance,
            event_id=event_id,
            contact=contact,
            text=text,
            at=at,
        ),
        "ok",
    )


class EvolutionGatewayClient:
    """Cliente HTTP mínimo para rotas auditadas em T01 (`POST /call/*` e `POST /send/text`)."""

    def __init__(self, gateway_url: str, instance_token: str, timeout_s: float = 10.0) -> None:
        self._base_url = gateway_url.rstrip("/")
        self._headers = {"apikey": instance_token}
        self._timeout = timeout_s

    async def health_check(self) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            resp = await client.get("/server/ok")
            resp.raise_for_status()
            return resp.json()

    async def answer_call(self, call_id: str, call_creator: str = "") -> dict[str, Any]:
        payload: dict[str, Any] = {"callId": call_id}
        if call_creator:
            payload["callCreator"] = call_creator
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            resp = await client.post("/call/answer", json=payload, headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def reject_call(self, call_id: str, call_creator: str = "") -> dict[str, Any]:
        payload: dict[str, Any] = {"callId": call_id}
        if call_creator:
            payload["callCreator"] = call_creator
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            resp = await client.post("/call/reject", json=payload, headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def hangup_call(self, call_id: str) -> dict[str, Any]:
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            resp = await client.post("/call/hangup", json={"callId": call_id}, headers=self._headers)
            resp.raise_for_status()
            return resp.json()

    async def send_text(self, number: str, text: str) -> dict[str, Any]:
        """Envia texto pela rota real auditada em T01 (`POST /send/text`)."""
        clean_number = number.split("@")[0].split(":")[0] if "@" in number else number
        async with httpx.AsyncClient(base_url=self._base_url, timeout=self._timeout) as client:
            resp = await client.post(
                "/send/text",
                json={"number": clean_number, "text": text},
                headers=self._headers,
            )
            resp.raise_for_status()
            return resp.json()
