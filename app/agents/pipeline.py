"""Orchestrates the single-pass multi-agent debate: Optimist -> Critic -> Secretary.

The pipeline is decoupled from the bot: it reports progress through an optional
`PipelineProgress` protocol that the Telegram layer implements structurally. It
also accumulates token usage across the three agents and logs the run's cost and
cache savings.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

from app.agents import prompts
from app.agents.client import AnthropicAgentClient
from app.agents.models import Evaluation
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
    def __init__(self, client: AnthropicAgentClient) -> None:
        self._client = client

    async def run(
        self, raw_idea: str, progress: PipelineProgress | None = None
    ) -> PipelineResult:
        idea = raw_idea.strip()
        if not idea:
            raise AgentError("Cannot evaluate an empty idea")

        logger.info("Pipeline start (idea length=%d chars)", len(idea))
        run_usage = RunUsage(model=self._client.model)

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
        critic_text = await self._client.complete_text(
            prompts.CRITIC_SYSTEM,
            prompts.critic_user(idea, optimist_text),
            usage=run_usage,
            label="critic",
        )
        logger.debug("Critic done (%d chars)", len(critic_text))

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
        evaluation = Evaluation.from_tool_input(tool_input, raw_idea=idea)

        logger.info(
            "Pipeline done (title=%r, score=%d, flaws=%d)",
            evaluation.title,
            evaluation.viability_score,
            len(evaluation.flaws),
        )
        logger.info("Pipeline token usage — %s", run_usage.summary_line())
        return PipelineResult(
            optimist_text=optimist_text,
            critic_text=critic_text,
            evaluation=evaluation,
        )
