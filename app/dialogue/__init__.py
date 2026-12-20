"""Pacote do núcleo de conversa (T07)."""

from app.dialogue.budget import (
    Budget,
    Hold,
    Tariff,
    calculate_cost_micro,
    parse_monthly_limit_micro,
)
from app.dialogue.cancellation import Cancellation
from app.dialogue.context import SENNA_BASE_SYSTEM, build_prompt, validate_access
from app.dialogue.contracts import (
    Channel,
    Context,
    Delta,
    DialogueError,
    DialogueProvider,
    End,
    Message,
    Past,
    PastStatus,
    Prompt,
    ProviderName,
    Role,
    Scope,
    Segment,
    Turn,
    Usage,
)
from app.dialogue.service import DialogueService

__all__ = [
    "Budget",
    "Cancellation",
    "Channel",
    "Context",
    "Delta",
    "DialogueError",
    "DialogueProvider",
    "DialogueService",
    "End",
    "Hold",
    "Message",
    "Past",
    "PastStatus",
    "Prompt",
    "ProviderName",
    "Role",
    "SENNA_BASE_SYSTEM",
    "Scope",
    "Segment",
    "Tariff",
    "Turn",
    "Usage",
    "build_prompt",
    "calculate_cost_micro",
    "parse_monthly_limit_micro",
    "validate_access",
]
