"""Serviço de coordenação do núcleo de conversa (T07)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator
import logging
from uuid import uuid4

from app.clock import Clock
from app.config import Settings
from app.dialogue.budget import Budget, Hold, calculate_cost_micro
from app.dialogue.cancellation import Cancellation
from app.dialogue.context import build_prompt, validate_access
from app.dialogue.contracts import (
    Context,
    Delta,
    DialogueError,
    DialogueProvider,
    End,
    Segment,
    Turn,
)

_LOGGER = logging.getLogger("app.dialogue")
_TURN_TIMEOUT_SECONDS = 30.0


async def _cancel_and_drain(task: asyncio.Task[object] | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    try:
        await task
    except BaseException:
        pass


class DialogueService:
    """Orquestra acesso, contexto, orçamento, exclusão mútua, streaming e cancelamento."""

    def __init__(
        self,
        provider: DialogueProvider,
        settings: Settings,
        budget: Budget,
        clock: Clock,
    ) -> None:
        self._provider = provider
        self._settings = settings
        self._budget = budget
        self._clock = clock
        self._active_contacts: set[tuple[str, str]] = set()

    def _log_event(
        self,
        *,
        trace_id: str,
        event: str,
        code: str,
        partial: bool,
        start_mono: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_micro: int | None = None,
    ) -> None:
        duration_ms = max(0, int((self._clock.monotonic() - start_mono) * 1000))
        extra: dict[str, object] = {
            "trace_id": trace_id,
            "event": event,
            "provider": self._provider.name,
            "code": code,
            "partial": partial,
            "duration_ms": duration_ms,
        }
        if input_tokens is not None:
            extra["input_tokens"] = input_tokens
        if output_tokens is not None:
            extra["output_tokens"] = output_tokens
        if cost_micro is not None:
            extra["cost_micro"] = cost_micro
        _LOGGER.info("dialogue_event", extra=extra)

    async def responder(
        self,
        contexto: Context,
        turno: Turn,
        cancelamento: Cancellation,
    ) -> AsyncGenerator[Segment, None]:
        trace_id = str(uuid4())
        start_mono = self._clock.monotonic()

        if cancelamento.cancelled or cancelamento.generation != turno.generation:
            self._log_event(
                trace_id=trace_id,
                event="error",
                code="CANCELLED",
                partial=False,
                start_mono=start_mono,
            )
            raise DialogueError("CANCELLED", retryable=False, partial=False)

        validate_access(contexto, turno, self._settings)

        deadline = start_mono + _TURN_TIMEOUT_SECONDS
        if turno.channel == "call":
            call_deadline = contexto.started_monotonic + self._settings.max_call_seconds
            deadline = min(deadline, call_deadline)

        if self._clock.monotonic() >= deadline:
            self._log_event(
                trace_id=trace_id,
                event="error",
                code="TIMEOUT",
                partial=False,
                start_mono=start_mono,
            )
            raise DialogueError("TIMEOUT", retryable=True, partial=False)

        contact_key = (turno.scope.instance, turno.scope.contact_id)
        if contact_key in self._active_contacts:
            self._log_event(
                trace_id=trace_id,
                event="error",
                code="BUSY",
                partial=False,
                start_mono=start_mono,
            )
            raise DialogueError("BUSY", retryable=False, partial=False)

        self._active_contacts.add(contact_key)
        hold: Hold | None = None
        hold_finished = False
        dispatched = False
        partial = False
        stream: AsyncGenerator[Delta | End, None] | None = None
        next_task: asyncio.Task[object] | None = None
        cancel_task: asyncio.Task[object] | None = None
        has_primary_error = False

        try:
            prompt = build_prompt(contexto, turno, self._settings, self._clock)
            if self._provider.name == "gemini":
                hold = await self._budget.reserve(turno.scope.session_ref, turno.turn_id)

            if cancelamento.cancelled or cancelamento.generation != turno.generation:
                raise DialogueError("CANCELLED", retryable=False, partial=False)
            if self._clock.monotonic() >= deadline:
                raise DialogueError("TIMEOUT", retryable=True, partial=False)

            self._log_event(
                trace_id=trace_id,
                event="start",
                code="START",
                partial=False,
                start_mono=start_mono,
            )

            stream = self._provider.stream(prompt, cancelamento)
            seq = 0
            has_non_whitespace = False
            end_event: End | None = None

            while True:
                if cancelamento.cancelled:
                    raise DialogueError("CANCELLED", retryable=False, partial=partial)
                remaining = deadline - self._clock.monotonic()
                if remaining <= 0:
                    raise DialogueError("TIMEOUT", retryable=not partial, partial=partial)

                dispatched = True
                next_task = asyncio.create_task(stream.__anext__())
                cancel_task = asyncio.create_task(cancelamento.wait())
                done, _ = await asyncio.wait(
                    {next_task, cancel_task},
                    timeout=remaining,
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if cancel_task in done:
                    await _cancel_and_drain(next_task)
                    next_task = None
                    await _cancel_and_drain(cancel_task)
                    cancel_task = None
                    raise DialogueError("CANCELLED", retryable=False, partial=partial)

                if next_task not in done:
                    await _cancel_and_drain(next_task)
                    next_task = None
                    await _cancel_and_drain(cancel_task)
                    cancel_task = None
                    raise DialogueError("TIMEOUT", retryable=not partial, partial=partial)

                await _cancel_and_drain(cancel_task)
                cancel_task = None
                completed_next = next_task
                next_task = None
                try:
                    item = completed_next.result()
                except StopAsyncIteration:
                    break

                if cancelamento.cancelled:
                    raise DialogueError("CANCELLED", retryable=False, partial=partial)
                if self._clock.monotonic() >= deadline:
                    raise DialogueError("TIMEOUT", retryable=not partial, partial=partial)

                if isinstance(item, Delta):
                    if end_event is not None:
                        raise DialogueError("PROTOCOL", retryable=False, partial=partial)
                    if item.text.strip():
                        has_non_whitespace = True
                    if cancelamento.cancelled:
                        raise DialogueError("CANCELLED", retryable=False, partial=partial)
                    if self._clock.monotonic() >= deadline:
                        raise DialogueError("TIMEOUT", retryable=not partial, partial=partial)
                    if seq == 0:
                        self._log_event(
                            trace_id=trace_id,
                            event="first_delta",
                            code="OK",
                            partial=False,
                            start_mono=start_mono,
                        )
                    seg = Segment(
                        turn_id=turno.turn_id,
                        generation=turno.generation,
                        seq=seq,
                        text=item.text,
                    )
                    seq += 1
                    partial = True
                    yield seg
                elif isinstance(item, End):
                    if end_event is not None:
                        raise DialogueError("PROTOCOL", retryable=False, partial=partial)
                    end_event = item
                else:
                    raise DialogueError("PROTOCOL", retryable=False, partial=partial)

            if cancelamento.cancelled:
                raise DialogueError("CANCELLED", retryable=False, partial=partial)
            if self._clock.monotonic() >= deadline:
                raise DialogueError("TIMEOUT", retryable=not partial, partial=partial)
            if end_event is None or not has_non_whitespace:
                raise DialogueError("PROTOCOL", retryable=False, partial=partial)

            cost_micro: int | None = None
            if hold is not None:
                hold_finished = True
                await self._budget.finish(hold, "settled", end_event.usage)
                if self._budget._tariff is not None:
                    cost_micro = calculate_cost_micro(
                        end_event.usage.input_tokens,
                        end_event.usage.output_tokens,
                        self._budget._tariff,
                    )

            self._log_event(
                trace_id=trace_id,
                event="end",
                code="OK",
                partial=partial,
                start_mono=start_mono,
                input_tokens=end_event.usage.input_tokens,
                output_tokens=end_event.usage.output_tokens,
                cost_micro=cost_micro,
            )
        except DialogueError as err:
            has_primary_error = True
            if hold is not None and not hold_finished:
                await self._budget.finish(hold, "uncertain" if dispatched else "released")
                hold_finished = True
            final_partial = partial or err.partial
            final_retryable = err.retryable and not final_partial
            self._log_event(
                trace_id=trace_id,
                event="error",
                code=err.code,
                partial=final_partial,
                start_mono=start_mono,
            )
            if err.partial != final_partial or err.retryable != final_retryable:
                raise DialogueError(
                    err.code, retryable=final_retryable, partial=final_partial
                ) from None
            raise
        except (asyncio.CancelledError, GeneratorExit):
            has_primary_error = True
            if hold is not None and not hold_finished:
                await self._budget.finish(hold, "uncertain" if dispatched else "released")
                hold_finished = True
            self._log_event(
                trace_id=trace_id,
                event="error",
                code="CANCELLED",
                partial=partial,
                start_mono=start_mono,
            )
            raise
        except Exception:
            has_primary_error = True
            if hold is not None and not hold_finished:
                await self._budget.finish(hold, "uncertain" if dispatched else "released")
                hold_finished = True
            self._log_event(
                trace_id=trace_id,
                event="error",
                code="INTERNAL",
                partial=partial,
                start_mono=start_mono,
            )
            raise DialogueError("INTERNAL", retryable=False, partial=partial) from None
        finally:
            try:
                await _cancel_and_drain(next_task)
                await _cancel_and_drain(cancel_task)
                if hold is not None and not hold_finished:
                    hold_finished = True
                    try:
                        await self._budget.finish(
                            hold, "uncertain" if dispatched else "released"
                        )
                    except Exception:
                        if not has_primary_error:
                            self._log_event(
                                trace_id=trace_id,
                                event="error",
                                code="INTERNAL",
                                partial=partial,
                                start_mono=start_mono,
                            )
                            raise DialogueError(
                                "INTERNAL", retryable=False, partial=partial
                            ) from None
                if stream is not None and hasattr(stream, "aclose"):
                    try:
                        await stream.aclose()
                    except (asyncio.CancelledError, GeneratorExit):
                        if not has_primary_error:
                            raise
                    except Exception:
                        if not has_primary_error:
                            self._log_event(
                                trace_id=trace_id,
                                event="error",
                                code="INTERNAL",
                                partial=partial,
                                start_mono=start_mono,
                            )
                            raise DialogueError(
                                "INTERNAL", retryable=False, partial=partial
                            ) from None
            finally:
                self._active_contacts.discard(contact_key)
