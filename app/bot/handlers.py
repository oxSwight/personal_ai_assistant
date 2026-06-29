"""Message & callback handlers.

Two cost tiers:
- Default (any text/voice idea): fast, cheap — Haiku throughout, no web search.
- /deep: premium — Sonnet Critic + web search for real competitors. Triggered by
  `/deep <idea>` (immediate) or `/deep` alone (arms the *next* message, so voice notes
  work too). Arming is one-shot and is consumed even by an empty/invalid idea, so a
  bad input never wastes a Sonnet call.

Flow per idea: (transcribe if voice) -> embed -> pre-flight duplicate check ->
[block & ask if near-duplicate] -> debate pipeline (tier per `deep`) -> persist ->
create Google Doc -> reply (with the run cost on the /deep path).

The ledger is a safety net, never a gatekeeper; the broad `except Exception` blocks
log full tracebacks and surface a message — they convert failures into feedback.
"""

from __future__ import annotations

import json
import logging
from io import BytesIO

from aiogram import Bot, F, Router
from aiogram.exceptions import TelegramBadRequest
from aiogram.filters import Command, CommandStart
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import CallbackQuery, Message

from app.agents.models import Evaluation
from app.agents.pipeline import IdeaEvaluationPipeline
from app.bot import texts
from app.bot.keyboards import DUP_CANCEL, DUP_OPEN, DUP_PROCEED, duplicate_keyboard
from app.bot.progress import ProgressReporter
from app.config import Settings
from app.errors import (
    AgentError,
    DocCreationError,
    EmbeddingError,
    GoogleAuthError,
    LedgerError,
    TranscriptionError,
)
from app.memory.embeddings import OpenAIEmbedder
from app.memory.ledger import IdeaLedger
from app.storage.docs import GoogleDocStore
from app.storage.html_render import render_evaluation_html
from app.transcription.whisper import WhisperTranscriber

logger = logging.getLogger(__name__)

router = Router(name="idea")


class IdeaStates(StatesGroup):
    confirm_duplicate = State()


def _eval_steps(deep: bool) -> list[tuple[str, str]]:
    return [
        ("optimist", texts.STEP_OPTIMIST),
        ("critic", texts.STEP_CRITIC_DEEP if deep else texts.STEP_CRITIC),
        ("secretary", texts.STEP_SECRETARY),
        ("doc", texts.STEP_DOC),
    ]


async def _consume_deep(state: FSMContext) -> bool:
    """Read (and clear) the one-shot deep-armed flag, dropping any stale state."""
    data = await state.get_data()
    deep = bool(data.get("deep_armed", False))
    await state.clear()
    return deep


# --------------------------------------------------------------------------- #
#  Commands                                                                    #
# --------------------------------------------------------------------------- #
@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    await message.answer(texts.START)


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(texts.HELP)


@router.message(Command("deep"))
async def cmd_deep(
    message: Message,
    bot: Bot,
    state: FSMContext,
    settings: Settings,
    embedder: OpenAIEmbedder,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
) -> None:
    if message.from_user is None:
        return
    await state.clear()
    if not settings.web_search_enabled:
        await message.answer(texts.DEEP_DISABLED)
        return

    idea = (message.text or "").partition(" ")[2].strip()
    if not idea:
        # Arm deep mode for the next message (handles voice notes).
        await state.update_data(deep_armed=True)
        await message.answer(texts.DEEP_ARMED)
        return

    status_msg = await message.answer(texts.CHECKING_MEMORY)
    await _gate_and_maybe_evaluate(
        bot=bot,
        state=state,
        settings=settings,
        embedder=embedder,
        ledger=ledger,
        pipeline=pipeline,
        doc_store=doc_store,
        chat_id=message.chat.id,
        user_id=message.from_user.id,
        idea=idea,
        source="text",
        transcript=None,
        status_msg=status_msg,
        deep=True,
    )


@router.message(Command("retry"))
async def cmd_retry(
    message: Message, state: FSMContext, ledger: IdeaLedger, doc_store: GoogleDocStore
) -> None:
    if message.from_user is None:
        return
    await state.clear()
    pending = await _ledger_try(
        ledger.pending_retries(message.from_user.id), "pending_retries"
    )
    if not pending:
        await message.answer(texts.RETRY_NONE)
        return

    await message.answer(texts.retry_start(len(pending)))
    for item in pending:
        try:
            evaluation = Evaluation.from_dict(json.loads(item.evaluation_json))
            html_doc = render_evaluation_html(evaluation)
            link = await doc_store.create_doc(evaluation.title, html_doc)
        except (DocCreationError, GoogleAuthError) as exc:
            logger.error("Retry failed for idea %d: %s", item.id, exc)
            await message.answer(texts.retry_failed(item.title))
            continue
        except Exception:
            logger.exception("Unexpected error retrying idea %d", item.id)
            await message.answer(texts.retry_failed(item.title))
            continue
        await _ledger_try(ledger.mark_done(item.id, link), "mark_done")
        await message.answer(texts.retry_created(item.title, link))


@router.message(Command("search"))
async def cmd_search(
    message: Message,
    state: FSMContext,
    settings: Settings,
    embedder: OpenAIEmbedder,
    ledger: IdeaLedger,
) -> None:
    if message.from_user is None:
        return
    await state.clear()
    query = (message.text or "").partition(" ")[2].strip()
    if not query:
        await message.answer(texts.SEARCH_USAGE)
        return
    embedding = await _embed_or_none(embedder, query)
    if embedding is None:
        await message.answer(texts.ERROR_GENERIC)
        return
    results = (
        await _ledger_try(
            ledger.search(message.from_user.id, embedding, settings.dedup_top_k),
            "search",
        )
        or []
    )
    if not results:
        await message.answer(texts.SEARCH_NONE)
        return
    await message.answer(texts.search_results(results))


# --------------------------------------------------------------------------- #
#  Idea ingestion                                                              #
# --------------------------------------------------------------------------- #
@router.message(F.text)
async def handle_text(
    message: Message,
    bot: Bot,
    state: FSMContext,
    settings: Settings,
    embedder: OpenAIEmbedder,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
) -> None:
    if message.from_user is None:
        await state.clear()
        return
    deep = await _consume_deep(state)  # consumed even if the idea turns out invalid
    idea = (message.text or "").strip()
    if not idea:
        await message.answer(texts.EMPTY_TEXT + (texts.DEEP_RESET if deep else ""))
        return
    if idea.startswith("/"):
        await message.answer(texts.UNSUPPORTED + (texts.DEEP_RESET if deep else ""))
        return

    status_msg = await message.answer(texts.CHECKING_MEMORY)
    await _gate_and_maybe_evaluate(
        bot=bot,
        state=state,
        settings=settings,
        embedder=embedder,
        ledger=ledger,
        pipeline=pipeline,
        doc_store=doc_store,
        chat_id=message.chat.id,
        user_id=message.from_user.id,
        idea=idea,
        source="text",
        transcript=None,
        status_msg=status_msg,
        deep=deep,
    )


@router.message(F.voice)
async def handle_voice(
    message: Message,
    bot: Bot,
    state: FSMContext,
    settings: Settings,
    transcriber: WhisperTranscriber,
    embedder: OpenAIEmbedder,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
) -> None:
    if message.from_user is None or message.voice is None:
        await state.clear()
        return
    deep = await _consume_deep(state)  # consumed before any paid work
    if message.voice.file_size and message.voice.file_size > settings.max_voice_bytes:
        await message.answer(texts.VOICE_TOO_LARGE + (texts.DEEP_RESET if deep else ""))
        return

    status_msg = await message.answer(texts.TRANSCRIBING_VOICE)
    try:
        buffer = BytesIO()
        await bot.download(message.voice, destination=buffer)
        transcript = await transcriber.transcribe(buffer.getvalue())
    except TranscriptionError as exc:
        logger.error("Transcription failed: %s", exc)
        await _safe_edit(status_msg, texts.ERROR_TRANSCRIPTION)
        return
    except Exception:
        logger.exception("Unexpected error downloading/transcribing voice")
        await _safe_edit(status_msg, texts.ERROR_TRANSCRIPTION)
        return

    await _safe_edit(status_msg, texts.CHECKING_MEMORY)
    await _gate_and_maybe_evaluate(
        bot=bot,
        state=state,
        settings=settings,
        embedder=embedder,
        ledger=ledger,
        pipeline=pipeline,
        doc_store=doc_store,
        chat_id=message.chat.id,
        user_id=message.from_user.id,
        idea=transcript,
        source="voice",
        transcript=transcript,
        status_msg=status_msg,
        deep=deep,
    )


@router.message()
async def handle_unsupported(message: Message) -> None:
    await message.answer(texts.UNSUPPORTED)


# --------------------------------------------------------------------------- #
#  Duplicate-confirmation callbacks                                            #
# --------------------------------------------------------------------------- #
@router.callback_query(IdeaStates.confirm_duplicate, F.data == DUP_PROCEED)
async def cb_dup_proceed(
    callback: CallbackQuery,
    bot: Bot,
    state: FSMContext,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
) -> None:
    data = await state.get_data()
    await state.clear()
    await callback.answer()
    idea = data.get("idea")
    if not idea or not isinstance(callback.message, Message) or callback.from_user is None:
        if isinstance(callback.message, Message):
            await _safe_edit(callback.message, texts.DUP_EXPIRED)
        return
    deep = bool(data.get("deep", False))
    reporter = ProgressReporter(
        bot, callback.message.chat.id, _eval_steps(deep), message_id=callback.message.message_id
    )
    await reporter.begin()
    await _evaluate_and_store(
        idea=idea,
        source=data.get("source", "text"),
        embedding=data.get("embedding"),
        transcript=data.get("transcript") or None,
        reporter=reporter,
        user_id=callback.from_user.id,
        ledger=ledger,
        pipeline=pipeline,
        doc_store=doc_store,
        deep=deep,
    )


@router.callback_query(IdeaStates.confirm_duplicate, F.data == DUP_OPEN)
async def cb_dup_open(callback: CallbackQuery, state: FSMContext) -> None:
    data = await state.get_data()
    await state.clear()
    await callback.answer()
    if isinstance(callback.message, Message):
        await _safe_edit(callback.message, texts.opened_existing(data.get("existing_link")))


@router.callback_query(IdeaStates.confirm_duplicate, F.data == DUP_CANCEL)
async def cb_dup_cancel(callback: CallbackQuery, state: FSMContext) -> None:
    await state.clear()
    await callback.answer()
    if isinstance(callback.message, Message):
        await _safe_edit(callback.message, texts.DUP_CANCELLED)


@router.callback_query(F.data.startswith("dup:"))
async def cb_dup_expired(callback: CallbackQuery, state: FSMContext) -> None:
    # A stale button press after the state was cleared (e.g. a newer idea was sent).
    await state.clear()
    await callback.answer(texts.DUP_EXPIRED, show_alert=True)


# --------------------------------------------------------------------------- #
#  Core flow                                                                   #
# --------------------------------------------------------------------------- #
async def _gate_and_maybe_evaluate(
    *,
    bot: Bot,
    state: FSMContext,
    settings: Settings,
    embedder: OpenAIEmbedder,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
    chat_id: int,
    user_id: int,
    idea: str,
    source: str,
    transcript: str | None,
    status_msg: Message,
    deep: bool,
) -> None:
    embedding = await _embed_or_none(embedder, idea)

    similar: list = []
    if settings.dedup_enabled and embedding is not None:
        similar = await _find_similar_or_empty(
            ledger, user_id, embedding, settings.dedup_top_k, settings.dedup_threshold
        )

    if similar:
        top = similar[0]
        await state.set_state(IdeaStates.confirm_duplicate)
        await state.update_data(
            idea=idea,
            source=source,
            embedding=embedding,
            transcript=transcript or "",
            existing_link=top.doc_link or "",
            deep=deep,
        )
        await _safe_edit(
            status_msg,
            texts.duplicate_prompt(top.title, top.viability_score, top.created_at, top.similarity),
            reply_markup=duplicate_keyboard(),
        )
        return

    reporter = ProgressReporter(bot, chat_id, _eval_steps(deep), message_id=status_msg.message_id)
    await reporter.begin()
    await _evaluate_and_store(
        idea=idea,
        source=source,
        embedding=embedding,
        transcript=transcript,
        reporter=reporter,
        user_id=user_id,
        ledger=ledger,
        pipeline=pipeline,
        doc_store=doc_store,
        deep=deep,
    )


async def _evaluate_and_store(
    *,
    idea: str,
    source: str,
    embedding: list[float] | None,
    transcript: str | None,
    reporter: ProgressReporter,
    user_id: int,
    ledger: IdeaLedger,
    pipeline: IdeaEvaluationPipeline,
    doc_store: GoogleDocStore,
    deep: bool,
) -> None:
    idea_id = await _ledger_try(
        ledger.add_idea(user_id, source, idea, embedding), "add_idea"
    )

    try:
        result = await pipeline.run(idea, progress=reporter, deep=deep)
    except AgentError as exc:
        logger.error("Agent pipeline failed: %s", exc)
        if idea_id is not None:
            await _ledger_try(ledger.mark_failed(idea_id, str(exc)), "mark_failed")
        await reporter.fail(texts.ERROR_AGENTS)
        return
    except Exception as exc:
        logger.exception("Unexpected error in the evaluation pipeline")
        if idea_id is not None:
            await _ledger_try(ledger.mark_failed(idea_id, repr(exc)), "mark_failed")
        await reporter.fail(texts.ERROR_AGENTS)
        return

    if idea_id is not None:
        await _ledger_try(
            ledger.save_evaluation(
                idea_id, result.evaluation, result.optimist_text, result.critic_text
            ),
            "save_evaluation",
        )

    await reporter.creating_doc()
    try:
        html_doc = render_evaluation_html(result.evaluation)
        link = await doc_store.create_doc(result.evaluation.title, html_doc)
    except (DocCreationError, GoogleAuthError) as exc:
        logger.error("Doc creation failed: %s", exc)
        await reporter.fail(
            texts.ERROR_DOC_RETRYABLE if idea_id is not None else texts.ERROR_DOC
        )
        return
    except Exception:
        logger.exception("Unexpected error creating the Google Doc")
        await reporter.fail(
            texts.ERROR_DOC_RETRYABLE if idea_id is not None else texts.ERROR_DOC
        )
        return

    if idea_id is not None:
        await _ledger_try(ledger.mark_done(idea_id, link), "mark_done")

    logger.info(
        "Idea stored: id=%s deep=%s title=%r score=%d cost=$%.6f",
        idea_id,
        deep,
        result.evaluation.title,
        result.evaluation.viability_score,
        result.run_usage.cost(),
    )
    # Cost is surfaced only on the premium (/deep) path.
    cost = result.run_usage.cost() if deep else None
    searches = result.run_usage.total.web_search_requests if deep else 0
    await reporter.complete(
        texts.result_message(
            result.evaluation.title,
            result.evaluation.viability_score,
            link,
            transcript,
            cost=cost,
            searches=searches,
        )
    )


# --------------------------------------------------------------------------- #
#  Best-effort helpers (log on failure, never crash the request)              #
# --------------------------------------------------------------------------- #
async def _embed_or_none(embedder: OpenAIEmbedder, text: str) -> list[float] | None:
    try:
        return await embedder.embed(text)
    except EmbeddingError as exc:
        logger.error("Embedding failed; continuing without memory: %s", exc)
        return None
    except Exception:
        logger.exception("Unexpected embedding error; continuing without memory")
        return None


async def _find_similar_or_empty(
    ledger: IdeaLedger, user_id: int, embedding: list[float], k: int, threshold: float
) -> list:
    try:
        return await ledger.find_similar(user_id, embedding, k, threshold)
    except LedgerError as exc:
        logger.error("Similarity search failed; skipping dedup: %s", exc)
        return []
    except Exception:
        logger.exception("Unexpected similarity error; skipping dedup")
        return []


async def _ledger_try(awaitable, action: str):
    try:
        return await awaitable
    except LedgerError as exc:
        logger.error("Ledger op '%s' failed: %s", action, exc)
        return None
    except Exception:
        logger.exception("Ledger op '%s' raised unexpectedly", action)
        return None


async def _safe_edit(message: Message, text: str, reply_markup=None) -> None:
    try:
        await message.edit_text(text, reply_markup=reply_markup)
    except TelegramBadRequest as exc:
        if "message is not modified" in str(exc).lower():
            return
        raise
