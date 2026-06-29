"""OpenAI Whisper transcription.

Telegram voice notes arrive as OGG/Opus (.oga). Whisper accepts that format
directly, so we stream the bytes in memory — no temp files, which keeps things
clean on Windows.
"""

from __future__ import annotations

import logging

from openai import AsyncOpenAI, OpenAIError

from app.errors import TranscriptionError

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    def __init__(self, api_key: str, model: str, *, max_retries: int = 3) -> None:
        self._client = AsyncOpenAI(api_key=api_key, max_retries=max_retries)
        self._model = model

    async def transcribe(self, audio: bytes, filename: str = "voice.oga") -> str:
        """Transcribe raw audio bytes into text (auto-detecting the language)."""
        if not audio:
            raise TranscriptionError("Received empty audio payload")
        try:
            response = await self._client.audio.transcriptions.create(
                model=self._model,
                file=(filename, audio),
            )
        except OpenAIError as exc:
            raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc

        text = (getattr(response, "text", "") or "").strip()
        if not text:
            raise TranscriptionError("Whisper returned an empty transcription")
        logger.info("Transcribed voice message (%d chars)", len(text))
        return text

    async def aclose(self) -> None:
        await self._client.close()
