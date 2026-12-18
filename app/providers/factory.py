"""Fábrica isolada de provedores e composição do serviço (T07)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import timezone

import httpx

from app.clock import Clock
from app.config import Settings
from app.dialogue.budget import Budget, Tariff, parse_monthly_limit_micro
from app.dialogue.contracts import DialogueError
from app.dialogue.service import DialogueService
from app.providers.fake import FakeProvider
from app.providers.gemini import ALLOWED_GEMINI_MODEL, GeminiProvider


def build_service(
    settings: Settings,
    clock: Clock,
    *,
    env: Mapping[str, str],
    transport: httpx.MockTransport | None = None,
    tariff: Tariff | None = None,
) -> DialogueService:
    provider_name = env["DIALOGUE_PROVIDER"] if "DIALOGUE_PROVIDER" in env else "fake"
    if provider_name not in ("fake", "gemini"):
        raise DialogueError("CONFIG")

    if provider_name == "fake":
        budget = Budget(limit_micro=0, tariff=None, clock=clock)
        return DialogueService(provider=FakeProvider(), settings=settings, budget=budget, clock=clock)

    limit_micro = parse_monthly_limit_micro(env.get("MONTHLY_LIMIT"))
    if limit_micro == 0:
        raise DialogueError("BUDGET_DISABLED")

    model_id = env.get("GEMINI_MODEL")
    if not isinstance(model_id, str) or not model_id:
        raise DialogueError("CONFIG")
    if model_id != ALLOWED_GEMINI_MODEL:
        raise DialogueError("MODEL_MISMATCH")

    if tariff is None:
        raise DialogueError("CONFIG")
    if tariff.model_id != model_id:
        raise DialogueError("MODEL_MISMATCH")
    if tariff.effective_at > clock.now().astimezone(timezone.utc):
        raise DialogueError("CONFIG")

    api_key = env.get("GEMINI_API_KEY", "")
    if type(transport) is not httpx.MockTransport:
        raise DialogueError("LIVE_DISABLED")

    provider = GeminiProvider(model_id=model_id, api_key=api_key, transport=transport)
    budget = Budget(limit_micro=limit_micro, tariff=tariff, clock=clock)
    return DialogueService(provider=provider, settings=settings, budget=budget, clock=clock)
