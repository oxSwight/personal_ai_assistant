"""Text embeddings via the OpenAI API (multilingual — handles Russian ideas well).

Anthropic has no native embeddings endpoint, so we reuse the OpenAI key already
configured for Whisper. `text-embedding-3-small` is 1536-dim and cheap.
"""

from __future__ import annotations

import logging

from openai import AsyncOpenAI, OpenAIError

from app.errors import EmbeddingError

logger = logging.getLogger(__name__)


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, *, max_retries: int = 3) -> None:
        self._client = AsyncOpenAI(api_key=api_key, max_retries=max_retries)
        self._model = model

    @property
    def model(self) -> str:
        return self._model

    async def embed(self, text: str) -> list[float]:
        """Return the embedding vector for a piece of text."""
        cleaned = " ".join((text or "").split())
        if not cleaned:
            raise EmbeddingError("Cannot embed empty text")
        try:
            response = await self._client.embeddings.create(
                model=self._model, input=cleaned
            )
        except OpenAIError as exc:
            raise EmbeddingError(f"Embedding request failed: {exc}") from exc

        if not response.data or not response.data[0].embedding:
            raise EmbeddingError("Embedding response was empty")
        return list(response.data[0].embedding)

    async def aclose(self) -> None:
        await self._client.close()
