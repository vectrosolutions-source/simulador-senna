"""Provedor falso determinístico offline (T07)."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from typing import Literal

from app.dialogue.cancellation import Cancellation
from app.dialogue.contracts import Delta, DialogueError, End, Prompt, Usage


class FakeProvider:
    """Provedor offline determinístico sem rede, tempo real ou reserva."""

    name: Literal["fake"] = "fake"
    model_id: str = "fake-v1"

    async def stream(
        self, prompt: Prompt, cancel: Cancellation
    ) -> AsyncGenerator[Delta | End, None]:
        if not isinstance(prompt, Prompt):
            raise DialogueError("INVALID_INPUT")
        for chunk in (
            Delta("Sou uma simulação por IA. "),
            Delta("Não tenho fontes para confirmar isso."),
            End(Usage(0, 0)),
        ):
            if cancel.cancelled:
                raise DialogueError("CANCELLED")
            yield chunk
