"""Contratos de domínio, erros e protocolos do núcleo de conversa (T07)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from app.dialogue.cancellation import Cancellation

Channel = Literal["text", "voice_note", "call"]
Role = Literal["user", "assistant"]
PastStatus = Literal["completed", "interrupted", "pending"]
ProviderName = Literal["fake", "gemini"]

_MAX_ID_LEN = 128


class DialogueError(Exception):
    """Única falha de domínio do núcleo de conversa; str/repr expõem apenas o código fixo."""

    def __init__(self, code: str, *, retryable: bool = False, partial: bool = False) -> None:
        super().__init__(code)
        self.code = code
        self.retryable = retryable
        self.partial = partial

    def __str__(self) -> str:
        return self.code

    def __repr__(self) -> str:
        return f"DialogueError({self.code!r})"


def _validate_id(value: str) -> None:
    if not isinstance(value, str) or not value or len(value) > _MAX_ID_LEN or "\x00" in value:
        raise DialogueError("INVALID_INPUT")


def _validate_non_neg_int(value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise DialogueError("INVALID_INPUT")


def _normalize_utc(dt: datetime) -> datetime:
    if not isinstance(dt, datetime) or dt.tzinfo is None or dt.utcoffset() is None:
        raise DialogueError("INVALID_INPUT")
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class Scope:
    instance: str = field(repr=False)
    contact_id: str = field(repr=False)
    conversation_id: str = field(repr=False)
    character_id: str
    version: str
    session_ref: str = field(repr=False)

    def __post_init__(self) -> None:
        _validate_id(self.instance)
        _validate_id(self.contact_id)
        _validate_id(self.conversation_id)
        _validate_id(self.character_id)
        _validate_id(self.version)
        _validate_id(self.session_ref)


@dataclass(frozen=True)
class Turn:
    scope: Scope = field(repr=False)
    turn_id: str = field(repr=False)
    channel: Channel
    generation: int
    text: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scope, Scope):
            raise DialogueError("INVALID_INPUT")
        _validate_id(self.turn_id)
        if self.channel not in ("text", "voice_note", "call"):
            raise DialogueError("INVALID_INPUT")
        _validate_non_neg_int(self.generation)
        if not isinstance(self.text, str):
            raise DialogueError("INVALID_INPUT")


@dataclass(frozen=True)
class Past:
    turn: Turn = field(repr=False)
    role: Role
    status: PastStatus
    occurred_at: datetime
    expires_at: datetime | None
    delivered: bool

    def __post_init__(self) -> None:
        if not isinstance(self.turn, Turn):
            raise DialogueError("INVALID_INPUT")
        if self.role not in ("user", "assistant"):
            raise DialogueError("INVALID_INPUT")
        if self.status not in ("completed", "interrupted", "pending"):
            raise DialogueError("INVALID_INPUT")
        if not isinstance(self.delivered, bool):
            raise DialogueError("INVALID_INPUT")
        object.__setattr__(self, "occurred_at", _normalize_utc(self.occurred_at))
        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", _normalize_utc(self.expires_at))


@dataclass(frozen=True)
class Context:
    scope: Scope = field(repr=False)
    allowed: bool
    deleted: bool
    memory_opt_in: bool
    first_turn: bool
    started_monotonic: float
    history: tuple[Past, ...] = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.scope, Scope):
            raise DialogueError("INVALID_INPUT")
        if not isinstance(self.allowed, bool) or not isinstance(self.deleted, bool):
            raise DialogueError("ACCESS_DENIED")
        if not isinstance(self.memory_opt_in, bool) or not isinstance(self.first_turn, bool):
            raise DialogueError("INVALID_INPUT")
        if not isinstance(self.history, tuple):
            raise DialogueError("INVALID_INPUT")


@dataclass(frozen=True)
class Message:
    role: Role
    text: str = field(repr=False)

    def __post_init__(self) -> None:
        if self.role not in ("user", "assistant") or not isinstance(self.text, str):
            raise DialogueError("INVALID_INPUT")


@dataclass(frozen=True)
class Prompt:
    system: str = field(repr=False)
    messages: tuple[Message, ...] = field(repr=False)
    max_output_tokens: int = 256

    def __post_init__(self) -> None:
        if not isinstance(self.system, str) or not isinstance(self.messages, tuple):
            raise DialogueError("INVALID_INPUT")
        _validate_non_neg_int(self.max_output_tokens)


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        _validate_non_neg_int(self.input_tokens)
        _validate_non_neg_int(self.output_tokens)


@dataclass(frozen=True)
class Delta:
    text: str = field(repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or self.text == "":
            raise DialogueError("PROTOCOL")


@dataclass(frozen=True)
class End:
    usage: Usage


@dataclass(frozen=True)
class Segment:
    turn_id: str = field(repr=False)
    generation: int
    seq: int
    text: str = field(repr=False)

    def __post_init__(self) -> None:
        _validate_id(self.turn_id)
        _validate_non_neg_int(self.generation)
        _validate_non_neg_int(self.seq)
        if not isinstance(self.text, str):
            raise DialogueError("PROTOCOL")


class DialogueProvider(Protocol):
    name: ProviderName
    model_id: str

    def stream(self, prompt: Prompt, cancel: Cancellation) -> AsyncGenerator[Delta | End, None]: ...
