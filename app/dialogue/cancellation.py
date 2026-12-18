"""Token de cancelamento cooperativo por turno (T07)."""

from __future__ import annotations

import asyncio

from app.dialogue.contracts import _validate_non_neg_int


class Cancellation:
    """Token cooperativo local ao loop de eventos; sem reset."""

    def __init__(self, generation: int = 0) -> None:
        _validate_non_neg_int(generation)
        self.generation = generation
        self._cancelled = False
        self._event = asyncio.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def cancel(self) -> None:
        if not self._cancelled:
            self._cancelled = True
            self._event.set()

    async def wait(self) -> None:
        await self._event.wait()
