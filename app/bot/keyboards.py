"""Inline keyboards for the bot."""

from __future__ import annotations

from aiogram.types import InlineKeyboardMarkup
from aiogram.utils.keyboard import InlineKeyboardBuilder

from app.bot import texts

# Callback data tokens for the duplicate-confirmation prompt.
DUP_OPEN = "dup:open"
DUP_PROCEED = "dup:proceed"
DUP_CANCEL = "dup:cancel"


def duplicate_keyboard() -> InlineKeyboardMarkup:
    builder = InlineKeyboardBuilder()
    builder.button(text=texts.BTN_OPEN_EXISTING, callback_data=DUP_OPEN)
    builder.button(text=texts.BTN_EVALUATE_ANYWAY, callback_data=DUP_PROCEED)
    builder.button(text=texts.BTN_CANCEL, callback_data=DUP_CANCEL)
    builder.adjust(1)
    return builder.as_markup()
