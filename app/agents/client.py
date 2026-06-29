"""Thin async wrapper around the Anthropic Messages API.

Two call shapes used by the pipeline:
- complete_text(): free-form text answer (Optimist, Critic).
- complete_tool(): forced tool use returning a validated dict (Secretary).

Prompt caching: the (static) system prompt — and, for tool calls, the tool
definitions, which render *before* the system block — are marked with
`cache_control`, so Anthropic serves them from cache on repeated runs. The cache
only *engages* once the cached prefix exceeds the model's minimum (4096 tokens on
Haiku 4.5); below that it is a silent, cost-free no-op. This keeps the wiring
correct and forward-compatible (it starts saving automatically once a cached
prefix grows past the threshold) without padding prompts, which would cost more
than it saves.

Every call's token usage (input / output / cache_creation / cache_read) is
captured so a run's true cost and cache savings can be logged.
"""

from __future__ import annotations

import logging

from anthropic import AnthropicError, AsyncAnthropic

from app.agents.usage import RunUsage, TokenUsage
from app.errors import AgentError

logger = logging.getLogger(__name__)

_CACHE_CONTROL = {"type": "ephemeral"}


def _extract_text(response: object) -> str:
    blocks = getattr(response, "content", None) or []
    chunks = [b.text for b in blocks if getattr(b, "type", None) == "text"]
    text = "".join(chunks).strip()
    if not text:
        raise AgentError("Anthropic response contained no text content")
    return text


def _record_usage(response: object, sink: RunUsage | None, label: str) -> None:
    usage = TokenUsage.from_response(getattr(response, "usage", None))
    logger.debug(
        "agent=%s tokens in=%d out=%d cache_write=%d cache_read=%d",
        label,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_creation_input_tokens,
        usage.cache_read_input_tokens,
    )
    if sink is not None:
        sink.record(label, usage)


class AnthropicAgentClient:
    """Shared Claude client for all three agents."""

    def __init__(
        self,
        api_key: str,
        model: str,
        max_tokens: int,
        *,
        max_retries: int = 3,
        cache_enabled: bool = True,
    ) -> None:
        self._client = AsyncAnthropic(api_key=api_key, max_retries=max_retries)
        self._model = model
        self._max_tokens = max_tokens
        self._cache_enabled = cache_enabled

    @property
    def model(self) -> str:
        return self._model

    def _system_param(self, system: str):
        """System prompt as a cacheable block (or a plain string if caching is off)."""
        if self._cache_enabled:
            return [{"type": "text", "text": system, "cache_control": dict(_CACHE_CONTROL)}]
        return system

    async def complete_text(
        self,
        system: str,
        user: str,
        *,
        temperature: float | None = None,
        usage: RunUsage | None = None,
        label: str = "agent",
    ) -> str:
        """Return a free-form text completion."""
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": self._system_param(system),
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        try:
            response = await self._client.messages.create(**kwargs)
        except AnthropicError as exc:
            raise AgentError(f"Anthropic request failed: {exc}") from exc
        _record_usage(response, usage, label)
        return _extract_text(response)

    async def complete_tool(
        self,
        system: str,
        user: str,
        tool: dict,
        tool_name: str,
        *,
        temperature: float | None = None,
        usage: RunUsage | None = None,
        label: str = "agent",
    ) -> dict:
        """Force a single tool call and return its `input` as a dict.

        The tool definitions render before the system block, so the `cache_control`
        marker on the system block caches the tools + system prefix together.
        """
        kwargs: dict = {
            "model": self._model,
            "max_tokens": self._max_tokens,
            "system": self._system_param(system),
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
        _record_usage(response, usage, label)

        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                return dict(block.input)
        raise AgentError(f"Model did not return the expected '{tool_name}' tool call")

    async def aclose(self) -> None:
        await self._client.close()
