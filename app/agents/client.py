"""Thin async wrapper around the Anthropic Messages API.

Exposes two call shapes used by the pipeline:
- complete_text(): free-form text answer (Optimist, Critic).
- complete_tool(): forced tool use returning a validated dict (Secretary).

The SDK already retries transient errors (429/5xx/connection) with backoff; we set
`max_retries` and translate any remaining failure into a domain AgentError.
"""

from __future__ import annotations

import logging

from anthropic import AnthropicError, AsyncAnthropic

from app.errors import AgentError

logger = logging.getLogger(__name__)


def _extract_text(response: object) -> str:
    blocks = getattr(response, "content", None) or []
    chunks = [b.text for b in blocks if getattr(b, "type", None) == "text"]
    text = "".join(chunks).strip()
    if not text:
        raise AgentError("Anthropic response contained no text content")
    return text


class AnthropicAgentClient:
    """Shared Claude client for all three agents."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        *,
        max_retries: int = 3,
    ) -> None:
        self._client = AsyncAnthropic(api_key=api_key, max_retries=max_retries)
        self._model = model
        self._max_tokens = max_tokens

    async def complete_text(
        self, system: str, user: str, *, temperature: float | None = None
    ) -> str:
        """Return a free-form text completion."""
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        try:
            response = await self._client.messages.create(**kwargs)
        except AnthropicError as exc:
            raise AgentError(f"Anthropic request failed: {exc}") from exc
        return _extract_text(response)

    async def complete_tool(
        self,
        system: str,
        user: str,
        tool: dict,
        tool_name: str,
        *,
        temperature: float | None = None,
    ) -> dict:
        """Force a single tool call and return its `input` as a dict."""
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": system,
            "tools": [tool],
            "tool_choice": {"type": "tool", "name": tool_name},
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        try:
            response = await self._client.messages.create(**kwargs)
        except AnthropicError as exc:
            raise AgentError(f"Anthropic tool request failed: {exc}") from exc

        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                return dict(block.input)
        raise AgentError(f"Model did not return the expected '{tool_name}' tool call")

    async def aclose(self) -> None:
        await self._client.close()
