"""Application bootstrap: build dependencies, wire the dispatcher, start polling.

Google authorization happens first (it may open a browser on the very first run),
then the idea ledger is opened, so any credential/DB problem fails before the bot
starts polling.
"""

from __future__ import annotations

import asyncio
import logging

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode
from aiogram.fsm.storage.memory import MemoryStorage

from app.agents.client import AnthropicAgentClient
from app.agents.pipeline import IdeaEvaluationPipeline
from app.bot.handlers import router
from app.bot.middlewares import AccessControlMiddleware
from app.config import get_settings
from app.logging_setup import setup_logging
from app.memory.embeddings import OpenAIEmbedder
from app.memory.ledger import IdeaLedger
from app.storage.docs import GoogleDocStore
from app.storage.google_auth import load_credentials
from app.transcription.whisper import WhisperTranscriber

logger = logging.getLogger(__name__)


async def run() -> None:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_file)
    logger.info("Booting AI Idea Catcher…")

    logger.info("Authorizing Google Drive access…")
    credentials = await asyncio.to_thread(
        load_credentials,
        settings.google_oauth_client_secrets_file,
        settings.google_oauth_token_file,
    )
    doc_store = GoogleDocStore(credentials, settings.google_drive_folder_id)
    logger.info("Google Drive authorized.")

    ledger = IdeaLedger(settings.db_path, settings.embedding_dim)
    await ledger.init()
    total, pending = await ledger.stats()
    logger.info("Idea ledger: %d idea(s), %d pending /retry.", total, pending)

    transcriber = WhisperTranscriber(
        settings.openai_api_key.get_secret_value(), settings.whisper_model
    )
    embedder = OpenAIEmbedder(
        settings.openai_api_key.get_secret_value(), settings.embedding_model
    )
    agent_client = AnthropicAgentClient(
        settings.anthropic_api_key.get_secret_value(),
        settings.anthropic_model,
        settings.agent_max_tokens,
        cache_enabled=settings.anthropic_cache_enabled,
    )
    pipeline = IdeaEvaluationPipeline(
        agent_client,
        critic_model=settings.anthropic_critic_model,
        web_search_enabled=settings.web_search_enabled,
        web_search_max_uses=settings.web_search_max_uses,
        web_search_max_continuations=settings.web_search_max_continuations,
        critic_max_tokens=settings.critic_max_tokens,
        web_search_cost_per_request=settings.web_search_cost_per_request,
    )

    bot = Bot(
        token=settings.telegram_bot_token.get_secret_value(),
        default=DefaultBotProperties(parse_mode=ParseMode.HTML),
    )
    dispatcher = Dispatcher(storage=MemoryStorage())
    dispatcher["settings"] = settings
    dispatcher["transcriber"] = transcriber
    dispatcher["embedder"] = embedder
    dispatcher["ledger"] = ledger
    dispatcher["pipeline"] = pipeline
    dispatcher["doc_store"] = doc_store

    access_control = AccessControlMiddleware(settings.allowed_ids)
    dispatcher.message.middleware(access_control)
    dispatcher.callback_query.middleware(access_control)
    dispatcher.include_router(router)

    try:
        await bot.delete_webhook(drop_pending_updates=True)
        me = await bot.get_me()
        logger.info(
            "Bot @%s is polling. Allowed users: %s",
            me.username,
            sorted(settings.allowed_ids),
        )
        await dispatcher.start_polling(bot)
    finally:
        logger.info("Shutting down…")
        await agent_client.aclose()
        await transcriber.aclose()
        await embedder.aclose()
        await ledger.close()
        await bot.session.close()
