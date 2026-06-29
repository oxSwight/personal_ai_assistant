"""Thin async wrapper around the Anthropic Messages API.

Call shapes used by the pipeline:
- complete_text(): free-form text answer (Optimist; the default/no-search Critic).
- complete_tool(): forced tool use returning a validated dict (Secretary).
- search_text(): free-form text with the native server-side web search tool, used by
  the Critic on the /deep path. Web search runs on Anthropic's side; we only own the
  `pause_turn` continuation loop and the deterministic extraction of cited sources.

Per call, the model and max_tokens can be overridden (the Critic uses a costlier model
and a tighter output cap than the default).

Prompt caching: the static system prompt — and, for tool calls, the tool definitions
that render before it — are marked with `cache_control`; it is a cost-free no-op below
the model's minimum cacheable prefix. Every call's token + web-search usage is captured
so a run's true cost and cache savings can be logged, priced per call's model.
"""

from __future__ import annotations

import logging

from anthropic import AnthropicError, AsyncAnthropic

from app.agents.models import Source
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


def _extract_sources(response: object) -> tuple[Source, ...]:
    """Collect web sources from in-text citation metadata, de-duplicated by URL.

    Using citations (not the raw result list) means we only surface sources the model
    actually cited, and the URLs come straight from the API — never retyped — so they
    cannot be hallucinated.
    """
    seen: set[str] = set()
    sources: list[Source] = []
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) != "text":
            continue
        for citation in getattr(block, "citations", None) or []:
            url = (getattr(citation, "url", None) or "").strip()
            if not url or url in seen:
                continue
            seen.add(url)
            title = (getattr(citation, "title", None) or url).strip()
            sources.append(Source(title=title, url=url))
    return tuple(sources)


def _log_search_errors(response: object, label: str) -> None:
    """Web search errors arrive as result blocks (HTTP 200), not exceptions — log them."""
    for block in getattr(response, "content", None) or []:
        if getattr(block, "type", None) != "web_search_tool_result":
            continue
        content = getattr(block, "content", None)
        if not isinstance(content, list):  # success content is a list; error is an object
            code = getattr(content, "error_code", None) or getattr(content, "type", "unknown")
            logger.warning("agent=%s web_search returned an error: %s", label, code)


def _record(response: object, sink: RunUsage | None, label: str, model: str) -> None:
    usage = TokenUsage.from_response(getattr(response, "usage", None))
    logger.debug(
        "agent=%s model=%s tokens in=%d out=%d cache_write=%d cache_read=%d searches=%d",
        label,
        model,
        usage.input_tokens,
        usage.output_tokens,
        usage.cache_creation_input_tokens,
        usage.cache_read_input_tokens,
        usage.web_search_requests,
    )
    if sink is not None:
        sink.record(label, usage, model)


class AnthropicAgentClient:
    """Shared Claude client for the agents (model + max_tokens overridable per call)."""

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
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        usage: RunUsage | None = None,
        label: str = "agent",
    ) -> str:
        """Return a free-form text completion."""
        active_model = model or self._model
        kwargs: dict = {
            "model": active_model,
            "max_tokens": max_tokens or self._max_tokens,
            "system": self._system_param(system),
            "messages": [{"role": "user", "content": user}],
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        try:
            response = await self._client.messages.create(**kwargs)
        except AnthropicError as exc:
            raise AgentError(f"Anthropic request failed: {exc}") from exc
        _record(response, usage, label, active_model)
        return _extract_text(response)

    async def complete_tool(
        self,
        system: str,
        user: str,
        tool: dict,
        tool_name: str,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        usage: RunUsage | None = None,
        label: str = "agent",
    ) -> dict:
        """Force a single tool call and return its `input` as a dict.

        The tool definitions render before the system block, so the `cache_control`
        marker on the system block caches the tools + system prefix together.
        """
        active_model = model or self._model
        kwargs: dict = {
            "model": active_model,
            "max_tokens": max_tokens or self._max_tokens,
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
        _record(response, usage, label, active_model)

        for block in getattr(response, "content", None) or []:
            if getattr(block, "type", None) == "tool_use" and block.name == tool_name:
                return dict(block.input)
        raise AgentError(f"Model did not return the expected '{tool_name}' tool call")

    async def search_text(
        self,
        system: str,
        user: str,
        *,
        model: str,
        tools: list[dict],
        max_continuations: int,
        max_tokens: int | None = None,
        temperature: float | None = None,
        usage: RunUsage | None = None,
        label: str = "agent",
    ) -> tuple[str, tuple[Source, ...]]:
        """Free-form completion with server-side web search.

        Server tools run a server-side sampling loop; if it hits its internal cap the
        response stops with `pause_turn` and we re-send to continue (no extra "continue"
        message — the API resumes from the trailing server_tool_use). Returns the text
        plus the de-duplicated sources cited in it.
        """
        messages: list[dict] = [{"role": "user", "content": user}]
        accumulated = TokenUsage()
        response: object | None = None

        for _ in range(max(1, max_continuations)):
            kwargs: dict = {
                "model": model,
                "max_tokens": max_tokens or self._max_tokens,
                "system": self._system_param(system),
                "tools": tools,
                "messages": messages,
            }
            if temperature is not None:
                kwargs["temperature"] = temperature
            try:
                response = await self._client.messages.create(**kwargs)
            except AnthropicError as exc:
                raise AgentError(f"Anthropic web-search request failed: {exc}") from exc

            accumulated = accumulated + TokenUsage.from_response(
                getattr(response, "usage", None)
            )
            if getattr(response, "stop_reason", None) == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue
            break

        if response is None:
            raise AgentError("Web-search loop produced no response")

        _log_search_errors(response, label)
        text = _extract_text(response)  # raises -> caller's graceful fallback handles it
        if usage is not None:
            usage.record(label, accumulated, model)
        logger.debug(
            "agent=%s model=%s tokens in=%d out=%d cache_write=%d cache_read=%d searches=%d (web search)",
            label,
            model,
            accumulated.input_tokens,
            accumulated.output_tokens,
            accumulated.cache_creation_input_tokens,
            accumulated.cache_read_input_tokens,
            accumulated.web_search_requests,
        )
        return text, _extract_sources(response)

    async def aclose(self) -> None:
        await self._client.close()
