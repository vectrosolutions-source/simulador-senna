"""Adaptador Gemini configurável via SSE contra MockTransport (T07)."""

from __future__ import annotations

import codecs
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
from typing import Any, Literal, TypeGuard

import httpx

from app.dialogue.cancellation import Cancellation
from app.dialogue.contracts import Delta, DialogueError, End, Prompt, Usage

ALLOWED_GEMINI_MODEL = "gemini-3.8-flash"
_MAX_EVENT_BYTES = 65_536
_MAX_BODY_BYTES = 1_048_576
_SAFETY_FINISH_REASONS = frozenset(
    {
        "SAFETY",
        "RECITATION",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
    }
)
_ALLOWED_PART_KEYS = frozenset({"text", "thought"})
_GEMINI_HOST = "generativelanguage.googleapis.com"
_SUPPRESS_HTTPX_LOGS: ContextVar[bool] = ContextVar("_suppress_httpx_logs", default=False)


class _ScopedHttpxLogFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _SUPPRESS_HTTPX_LOGS.get() and _GEMINI_HOST in record.getMessage():
            return False
        return True


@contextmanager
def _suppress_httpx_logs() -> Iterator[None]:
    flt = _ScopedHttpxLogFilter()
    loggers = [logging.getLogger(name) for name in ("httpx", "httpcore")]
    for lgr in loggers:
        lgr.addFilter(flt)
    token = _SUPPRESS_HTTPX_LOGS.set(True)
    try:
        yield
    finally:
        _SUPPRESS_HTTPX_LOGS.reset(token)
        for lgr in loggers:
            lgr.removeFilter(flt)


def _is_non_neg_int(val: Any) -> TypeGuard[int]:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _validate_api_key(api_key: str) -> None:
    if not isinstance(api_key, str) or not api_key:
        raise DialogueError("CONFIG")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
        raise DialogueError("CONFIG")


class GeminiProvider:
    """Adaptador Gemini v1beta SSE estrito; V01 aceita exclusivamente httpx.MockTransport."""

    name: Literal["gemini"] = "gemini"

    def __init__(
        self,
        *,
        model_id: str,
        api_key: str,
        transport: httpx.MockTransport,
    ) -> None:
        if not isinstance(model_id, str) or not model_id:
            raise DialogueError("CONFIG")
        if model_id != ALLOWED_GEMINI_MODEL:
            raise DialogueError("MODEL_MISMATCH")
        _validate_api_key(api_key)
        if type(transport) is not httpx.MockTransport:
            raise DialogueError("LIVE_DISABLED")
        self.model_id = model_id
        self._api_key = api_key
        self._transport = transport

    def __repr__(self) -> str:
        return f"GeminiProvider(model_id={self.model_id!r})"

    async def stream(
        self, prompt: Prompt, cancel: Cancellation
    ) -> AsyncGenerator[Delta | End, None]:
        if not isinstance(prompt, Prompt):
            raise DialogueError("INVALID_INPUT")
        if cancel.cancelled:
            raise DialogueError("CANCELLED")

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_id}:streamGenerateContent?alt=sse"
        )
        headers = {
            "x-goog-api-key": self._api_key,
            "Accept": "text/event-stream",
            "Content-Type": "application/json",
        }
        body = {
            "systemInstruction": {"parts": [{"text": prompt.system}]},
            "contents": [
                {
                    "role": "model" if msg.role == "assistant" else "user",
                    "parts": [{"text": msg.text}],
                }
                for msg in prompt.messages
            ],
            "generationConfig": {
                "candidateCount": 1,
                "maxOutputTokens": prompt.max_output_tokens,
            },
        }

        timeout = httpx.Timeout(connect=5.0, read=10.0, write=10.0, pool=10.0)
        async with httpx.AsyncClient(
            transport=self._transport,
            trust_env=False,
            follow_redirects=False,
            timeout=timeout,
        ) as client:
            stream_cm = client.stream("POST", url, headers=headers, json=body)
            entered = False
            try:
                with _suppress_httpx_logs():
                    response = await stream_cm.__aenter__()
                    entered = True
                self._check_http_response(response)
                async for event in self._iter_sse_events(response, cancel):
                    yield event
            except DialogueError:
                raise
            except httpx.TimeoutException:
                raise DialogueError("TIMEOUT", retryable=True) from None
            except httpx.HTTPError:
                raise DialogueError("UNAVAILABLE", retryable=True) from None
            finally:
                if entered:
                    with _suppress_httpx_logs():
                        await stream_cm.__aexit__(None, None, None)

    def _check_http_response(self, response: httpx.Response) -> None:
        status = response.status_code
        if status == 429:
            raise DialogueError("QUOTA")
        if status in (401, 403):
            raise DialogueError("AUTH")
        if status == 404:
            raise DialogueError("MODEL_UNAVAILABLE")
        if status == 408:
            raise DialogueError("TIMEOUT", retryable=True)
        if 500 <= status < 600:
            raise DialogueError("UNAVAILABLE", retryable=True)
        if status != 200:
            raise DialogueError("PROTOCOL")

        content_type = response.headers.get("content-type", "")
        media_type = content_type.split(";", 1)[0].strip().lower()
        if media_type != "text/event-stream":
            raise DialogueError("PROTOCOL")

    async def _iter_sse_events(
        self, response: httpx.Response, cancel: Cancellation
    ) -> AsyncGenerator[Delta | End, None]:
        decoder = codecs.getincrementaldecoder("utf-8")("strict")
        total_bytes = 0
        pending_cr = False
        line_buf = ""
        data_lines: list[str] = []
        data_bytes = 0
        stop_seen = False
        last_usage: dict[str, Any] | None = None

        def _process_line(line: str) -> Delta | None:
            nonlocal data_lines, data_bytes, stop_seen, last_usage
            if line == "":
                if not data_lines:
                    return None
                raw_json = "\n".join(data_lines)
                data_lines = []
                data_bytes = 0
                delta, is_stop, usage_meta = self._parse_event_json(
                    raw_json, stop_seen=stop_seen
                )
                if is_stop:
                    stop_seen = True
                if usage_meta is not None:
                    last_usage = usage_meta
                return delta
            if line.startswith(":"):
                return None
            if line.startswith("data:"):
                payload = line[5:]
                if payload.startswith(" "):
                    payload = payload[1:]
                added = len(payload.encode("utf-8")) + (1 if data_lines else 0)
                data_bytes += added
                if data_bytes > _MAX_EVENT_BYTES:
                    raise DialogueError("PROTOCOL")
                data_lines.append(payload)
                return None
            return None

        async for raw_chunk in response.aiter_bytes():
            if cancel.cancelled:
                raise DialogueError("CANCELLED")
            total_bytes += len(raw_chunk)
            if total_bytes > _MAX_BODY_BYTES:
                raise DialogueError("PROTOCOL")
            try:
                text_chunk = decoder.decode(raw_chunk, final=False)
            except UnicodeDecodeError:
                raise DialogueError("PROTOCOL") from None

            if pending_cr:
                pending_cr = False
                if text_chunk.startswith("\n"):
                    text_chunk = text_chunk[1:]
                delta = _process_line(line_buf)
                line_buf = ""
                if delta is not None:
                    yield delta

            if text_chunk.endswith("\r"):
                pending_cr = True
                text_chunk = text_chunk[:-1]

            text_chunk = text_chunk.replace("\r\n", "\n").replace("\r", "\n")
            for ch in text_chunk:
                if ch == "\n":
                    delta = _process_line(line_buf)
                    line_buf = ""
                    if delta is not None:
                        yield delta
                else:
                    line_buf += ch
                    if len(line_buf.encode("utf-8")) > _MAX_EVENT_BYTES:
                        raise DialogueError("PROTOCOL")

        try:
            tail = decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            raise DialogueError("PROTOCOL") from None
        if tail:
            raise DialogueError("PROTOCOL")
        if pending_cr:
            delta = _process_line(line_buf)
            line_buf = ""
            if delta is not None:
                yield delta
        if line_buf or data_lines:
            raise DialogueError("PROTOCOL")
        if not stop_seen:
            raise DialogueError("PROTOCOL")

        usage = self._validate_usage(last_usage)
        yield End(usage)

    def _parse_event_json(
        self, raw_json: str, *, stop_seen: bool
    ) -> tuple[Delta | None, bool, dict[str, Any] | None]:
        try:
            obj = json.loads(raw_json)
        except json.JSONDecodeError:
            raise DialogueError("PROTOCOL") from None
        if not isinstance(obj, dict):
            raise DialogueError("PROTOCOL")

        if "error" in obj:
            err = obj["error"]
            status_val = err.get("status") if isinstance(err, dict) else None
            if status_val == "RESOURCE_EXHAUSTED":
                raise DialogueError("QUOTA")
            if status_val == "UNAVAILABLE":
                raise DialogueError("UNAVAILABLE", retryable=True)
            raise DialogueError("PROTOCOL")

        if obj.get("modelVersion") != self.model_id:
            raise DialogueError("MODEL_MISMATCH")

        prompt_feedback = obj.get("promptFeedback")
        if isinstance(prompt_feedback, dict) and prompt_feedback.get("blockReason"):
            raise DialogueError("BLOCKED")

        usage_meta = obj.get("usageMetadata")
        if usage_meta is not None and not isinstance(usage_meta, dict):
            raise DialogueError("PROTOCOL")

        candidates = obj.get("candidates")
        if candidates is None:
            return None, False, usage_meta
        if not isinstance(candidates, list) or len(candidates) > 1:
            raise DialogueError("PROTOCOL")
        if not candidates:
            return None, False, usage_meta

        cand = candidates[0]
        if not isinstance(cand, dict):
            raise DialogueError("PROTOCOL")
        idx = cand.get("index", 0)
        if not _is_non_neg_int(idx) or idx != 0:
            raise DialogueError("PROTOCOL")

        is_stop = False
        if "finishReason" in cand:
            finish_reason = cand["finishReason"]
            if not isinstance(finish_reason, str):
                raise DialogueError("PROTOCOL")
            if stop_seen:
                raise DialogueError("PROTOCOL")
            if finish_reason in _SAFETY_FINISH_REASONS:
                raise DialogueError("BLOCKED")
            if finish_reason == "STOP":
                is_stop = True
            else:
                raise DialogueError("PROTOCOL")

        content = cand.get("content")
        visible_parts: list[str] = []
        if content is not None:
            if not isinstance(content, dict):
                raise DialogueError("PROTOCOL")
            parts = content.get("parts", [])
            if not isinstance(parts, list):
                raise DialogueError("PROTOCOL")
            if stop_seen and parts:
                raise DialogueError("PROTOCOL")
            for part in parts:
                if not isinstance(part, dict):
                    raise DialogueError("PROTOCOL")
                if not set(part.keys()).issubset(_ALLOWED_PART_KEYS):
                    raise DialogueError("PROTOCOL")
                if part.get("thought") is True:
                    continue
                txt = part.get("text")
                if txt is not None:
                    if not isinstance(txt, str):
                        raise DialogueError("PROTOCOL")
                    if txt != "":
                        visible_parts.append(txt)

        delta = Delta("".join(visible_parts)) if visible_parts else None
        return delta, is_stop, usage_meta

    def _validate_usage(self, usage_meta: dict[str, Any] | None) -> Usage:
        if not isinstance(usage_meta, dict):
            raise DialogueError("PROTOCOL")
        prompt_tok = usage_meta.get("promptTokenCount")
        cand_tok = usage_meta.get("candidatesTokenCount")
        thought_tok = usage_meta.get("thoughtsTokenCount", 0)
        tool_tok = usage_meta.get("toolUsePromptTokenCount", 0)
        total_tok = usage_meta.get("totalTokenCount")
        cached_tok = usage_meta.get("cachedContentTokenCount", 0)

        for val in (prompt_tok, cand_tok, thought_tok, tool_tok, total_tok, cached_tok):
            if not _is_non_neg_int(val):
                raise DialogueError("PROTOCOL")

        if tool_tok != 0:
            raise DialogueError("PROTOCOL")
        output_tok = cand_tok + thought_tok
        if prompt_tok <= 0 or output_tok <= 0:
            raise DialogueError("PROTOCOL")
        if total_tok != prompt_tok + output_tok:
            raise DialogueError("PROTOCOL")
        if cached_tok > prompt_tok:
            raise DialogueError("PROTOCOL")
        return Usage(input_tokens=prompt_tok, output_tokens=output_tok)
