"""Orchestrates the single-pass multi-agent debate: Optimist -> Critic -> Secretary.

The Critic runs with native web search on a model that supports the dynamic-filtering
variant (Sonnet 4.6). If the search path fails it degrades gracefully to the
no-search Critic on the default model — and the failure is logged with full context.

The pipeline reports progress through an optional `PipelineProgress` protocol and
accumulates per-agent token usage (priced per model) to log the run's cost and
cache savings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from app.agents import prompts
from app.agents.client import AnthropicAgentClient
from app.agents.models import Evaluation, Source
from app.agents.usage import RunUsage
from app.errors import AgentError

logger = logging.getLogger(__name__)

# The Secretary benefits from lower variance for consistent, well-calibrated scoring.
_SECRETARY_TEMPERATURE = 0.3


@dataclass(frozen=True, slots=True)
class PipelineResult:
    """The full output of one debate run — the structured evaluation plus the raw
    Optimist/Critic text, so the ledger can persist (and later replay) everything."""

    optimist_text: str
    critic_text: str
    evaluation: Evaluation


class PipelineProgress(Protocol):
    """Minimal surface the pipeline needs to report stage transitions."""

    async def optimist(self) -> None: ...
    async def critic(self) -> None: ...
    async def secretary(self) -> None: ...


class IdeaEvaluationPipeline:
    def __init__(
        self,
        client: AnthropicAgentClient,
        *,
        critic_model: str,
        web_search_enabled: bool,
        web_search_max_uses: int,
        web_search_max_continuations: int,
    ) -> None:
        self._client = client
        self._critic_model = critic_model
        self._web_search_enabled = web_search_enabled
        self._web_search_max_uses = web_search_max_uses
        self._web_search_max_continuations = web_search_max_continuations

    async def run(
        self, raw_idea: str, progress: PipelineProgress | None = None
    ) -> PipelineResult:
        idea = raw_idea.strip()
        if not idea:
            raise AgentError("Cannot evaluate an empty idea")

        logger.info("Pipeline start (idea length=%d chars)", len(idea))
        run_usage = RunUsage(default_model=self._client.model)

        if progress is not None:
            await progress.optimist()
        optimist_text = await self._client.complete_text(
            prompts.OPTIMIST_SYSTEM,
            prompts.optimist_user(idea),
            usage=run_usage,
            label="optimist",
        )
        logger.debug("Optimist done (%d chars)", len(optimist_text))

        if progress is not None:
            await progress.critic()
        critic_text, sources = await self._run_critic(idea, optimist_text, run_usage)
        logger.debug("Critic done (%d chars, %d sources)", len(critic_text), len(sources))

        if progress is not None:
            await progress.secretary()
        tool_input = await self._client.complete_tool(
            prompts.SECRETARY_SYSTEM,
            prompts.secretary_user(idea, optimist_text, critic_text),
            prompts.SECRETARY_TOOL,
            prompts.SECRETARY_TOOL_NAME,
            temperature=_SECRETARY_TEMPERATURE,
            usage=run_usage,
            label="secretary",
        )
        evaluation = Evaluation.from_tool_input(tool_input, raw_idea=idea, sources=sources)

        logger.info(
            "Pipeline done (title=%r, score=%d, flaws=%d, competitors=%d, sources=%d)",
            evaluation.title,
            evaluation.viability_score,
            len(evaluation.flaws),
            len(evaluation.competitors),
            len(evaluation.sources),
        )
        logger.info("Pipeline token usage — %s", run_usage.summary_line())
        return PipelineResult(
            optimist_text=optimist_text,
            critic_text=critic_text,
            evaluation=evaluation,
        )

    async def _run_critic(
        self, idea: str, optimist_text: str, run_usage: RunUsage
    ) -> tuple[str, tuple[Source, ...]]:
        """Run the Critic with web search; degrade to the no-search Critic on failure."""
        user = prompts.critic_user(idea, optimist_text)

        if self._web_search_enabled:
            try:
                return await self._client.search_text(
                    prompts.CRITIC_SYSTEM,
                    user,
                    model=self._critic_model,
                    tools=[prompts.web_search_tool(self._web_search_max_uses)],
                    max_continuations=self._web_search_max_continuations,
                    usage=run_usage,
                    label="critic",
                )
            except AgentError:
                # Explicit, logged degradation (full traceback + context) — never silent.
                logger.exception(
                    "Critic web-search path failed; falling back to the no-search "
                    "Critic (critic_model=%s, fallback_model=%s, idea_len=%d)",
                    self._critic_model,
                    self._client.model,
                    len(idea),
                )

        critic_text = await self._client.complete_text(
            prompts.CRITIC_SYSTEM, user, usage=run_usage, label="critic"
        )
        return critic_text, ()
