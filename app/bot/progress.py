"""Live progress reporting by editing a single Telegram message into a checklist.

Implements the pipeline's `PipelineProgress` protocol (optimist/critic/secretary)
plus the transcription and doc-creation stages owned by the handler.
"""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot
from aiogram.exceptions import TelegramBadRequest, TelegramRetryAfter

from app.bot import texts

logger = logging.getLogger(__name__)

_PENDING = "▫️"  # ▫️
_ACTIVE = "⏳"  # ⏳
_DONE = "✅"  # ✅


class ProgressReporter:
    """Renders an ordered checklist and advances it stage by stage."""

    def __init__(
        self,
        bot: Bot,
        chat_id: int,
        steps: list[tuple[str, str]],
        message_id: int | None = None,
    ) -> None:
        self._bot = bot
        self._chat_id = chat_id
        self._steps = steps
        self._state: dict[str, str] = {key: _PENDING for key, _ in steps}
        # When a message_id is supplied, the reporter edits that existing message
        # (e.g. the "checking memory" status) instead of sending a new one.
        self._message_id = message_id

    async def begin(self) -> None:
        if self._message_id is not None:
            await self._safe_edit(self._render())
            return
        message = await self._bot.send_message(self._chat_id, self._render())
        self._message_id = message.message_id

    async def complete(self, final_text: str) -> None:
        await self._safe_edit(final_text)

    async def fail(self, final_text: str) -> None:
        await self._safe_edit(final_text)

    # --- PipelineProgress protocol + handler-owned stages ---
    async def transcribing(self) -> None:
        await self._mark("transcribe")

    async def optimist(self) -> None:
        await self._mark("optimist")

    async def critic(self) -> None:
        await self._mark("critic")

    async def secretary(self) -> None:
        await self._mark("secretary")

    async def creating_doc(self) -> None:
        await self._mark("doc")

    # --- internals ---
    def _render(self) -> str:
        lines = [texts.PROGRESS_HEADER, ""]
        lines.extend(f"{self._state[key]} {label}" for key, label in self._steps)
        return "\n".join(lines)

    async def _mark(self, key: str) -> None:
        reached = False
        for step_key, _ in self._steps:
            if step_key == key:
                self._state[step_key] = _ACTIVE
                reached = True
                break
            self._state[step_key] = _DONE
        if not reached:
            logger.warning("Unknown progress step %r; ignoring.", key)
            return
        await self._safe_edit(self._render())

    async def _safe_edit(self, text: str) -> None:
        if self._message_id is None:
            await self.begin()
            return
        try:
            await self._bot.edit_message_text(
                text, chat_id=self._chat_id, message_id=self._message_id
            )
        except TelegramRetryAfter as exc:
            logger.warning("Flood control; retrying edit in %ss", exc.retry_after)
            await asyncio.sleep(exc.retry_after)
            try:
                await self._bot.edit_message_text(
                    text, chat_id=self._chat_id, message_id=self._message_id
                )
            except TelegramBadRequest as retry_exc:
                _ignore_not_modified(retry_exc)
        except TelegramBadRequest as exc:
            _ignore_not_modified(exc)


def _ignore_not_modified(exc: TelegramBadRequest) -> None:
    """Swallow only the benign 'message is not modified' error; re-raise others."""
    if "message is not modified" in str(exc).lower():
        logger.debug("Progress edit skipped: message not modified.")
        return
    raise exc
