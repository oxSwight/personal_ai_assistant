"""Access control: only whitelisted Telegram user ids may reach the handlers."""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from aiogram import BaseMiddleware
from aiogram.exceptions import TelegramBadRequest
from aiogram.types import CallbackQuery, Message, TelegramObject, User

from app.bot import texts

logger = logging.getLogger(__name__)


class AccessControlMiddleware(BaseMiddleware):
    def __init__(self, allowed_ids: frozenset[int]) -> None:
        super().__init__()
        self._allowed_ids = allowed_ids

    async def __call__(
        self,
        handler: Callable[[TelegramObject, dict[str, Any]], Awaitable[Any]],
        event: TelegramObject,
        data: dict[str, Any],
    ) -> Any:
        user: User | None = data.get("event_from_user")
        if user is None or user.id not in self._allowed_ids:
            logger.warning(
                "Blocked unauthorized access: id=%s username=%s",
                getattr(user, "id", None),
                getattr(user, "username", None),
            )
            try:
                if isinstance(event, Message):
                    await event.answer(texts.NOT_AUTHORIZED)
                elif isinstance(event, CallbackQuery):
                    await event.answer(texts.NOT_AUTHORIZED, show_alert=True)
            except TelegramBadRequest as exc:
                logger.debug("Could not send unauthorized notice: %s", exc)
            return None
        return await handler(event, data)
