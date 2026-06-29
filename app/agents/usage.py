"""Token-usage accounting for the agent pipeline.

Captures per-call usage from the Anthropic response (including cache_creation /
cache_read) and turns it into an estimated USD cost and cache savings, so each run
can log exactly what it spent and what caching saved. Cost is computed per agent
using that agent's own model — the Critic may run on a costlier model than the
Optimist and Secretary.

Pricing is USD per 1M tokens. Cache writes cost 1.25x the input rate (5-min TTL),
cache reads cost 0.10x. Keep this table in sync with current API pricing.
"""

from __future__ import annotations

from dataclasses import dataclass, field

_MILLION = 1_000_000


@dataclass(frozen=True, slots=True)
class ModelPricing:
    input_per_mtok: float
    output_per_mtok: float

    @property
    def cache_write_per_mtok(self) -> float:
        return self.input_per_mtok * 1.25

    @property
    def cache_read_per_mtok(self) -> float:
        return self.input_per_mtok * 0.10


# USD per 1M tokens (input, output).
MODEL_PRICING: dict[str, ModelPricing] = {
    "claude-haiku-4-5": ModelPricing(1.0, 5.0),
    "claude-sonnet-4-6": ModelPricing(3.0, 15.0),
    "claude-opus-4-8": ModelPricing(5.0, 25.0),
}
_DEFAULT_PRICING = ModelPricing(1.0, 5.0)  # fall back to Haiku-tier rates


def pricing_for(model: str) -> ModelPricing:
    if model in MODEL_PRICING:
        return MODEL_PRICING[model]
    for key, pricing in MODEL_PRICING.items():
        if model.startswith(key):  # tolerate dated suffixes
            return pricing
    return _DEFAULT_PRICING


@dataclass(slots=True)
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0

    @classmethod
    def from_response(cls, usage: object) -> "TokenUsage":
        """Extract usage from an Anthropic response.usage object (None-safe)."""

        def field_value(name: str) -> int:
            return int(getattr(usage, name, 0) or 0)

        return cls(
            input_tokens=field_value("input_tokens"),
            output_tokens=field_value("output_tokens"),
            cache_creation_input_tokens=field_value("cache_creation_input_tokens"),
            cache_read_input_tokens=field_value("cache_read_input_tokens"),
        )

    def __add__(self, other: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_creation_input_tokens=self.cache_creation_input_tokens
            + other.cache_creation_input_tokens,
            cache_read_input_tokens=self.cache_read_input_tokens
            + other.cache_read_input_tokens,
        )

    @property
    def total_input_tokens(self) -> int:
        """All input tokens regardless of cache tier."""
        return (
            self.input_tokens
            + self.cache_creation_input_tokens
            + self.cache_read_input_tokens
        )

    def cost(self, pricing: ModelPricing) -> float:
        """Actual estimated cost, with cache tiers priced correctly."""
        return (
            self.input_tokens * pricing.input_per_mtok
            + self.cache_creation_input_tokens * pricing.cache_write_per_mtok
            + self.cache_read_input_tokens * pricing.cache_read_per_mtok
            + self.output_tokens * pricing.output_per_mtok
        ) / _MILLION

    def uncached_cost(self, pricing: ModelPricing) -> float:
        """What it would have cost if every input token were billed at full rate."""
        return (
            self.total_input_tokens * pricing.input_per_mtok
            + self.output_tokens * pricing.output_per_mtok
        ) / _MILLION

    def savings(self, pricing: ModelPricing) -> float:
        """Money saved by cache reads (negative while a cache is being written)."""
        return self.uncached_cost(pricing) - self.cost(pricing)


@dataclass(slots=True)
class AgentUsage:
    usage: TokenUsage
    model: str


@dataclass(slots=True)
class RunUsage:
    """Accumulates usage across the agents of a single pipeline run.

    Each agent is priced with its own model, since the Critic may run on a
    different (costlier) model than the Optimist and Secretary.
    """

    default_model: str
    per_agent: dict[str, AgentUsage] = field(default_factory=dict)
    total: TokenUsage = field(default_factory=TokenUsage)

    def record(self, agent: str, usage: TokenUsage, model: str | None = None) -> None:
        self.per_agent[agent] = AgentUsage(usage=usage, model=model or self.default_model)
        self.total = self.total + usage

    def cost(self) -> float:
        return sum(a.usage.cost(pricing_for(a.model)) for a in self.per_agent.values())

    def uncached_cost(self) -> float:
        return sum(
            a.usage.uncached_cost(pricing_for(a.model)) for a in self.per_agent.values()
        )

    def savings(self) -> float:
        return self.uncached_cost() - self.cost()

    def summary_line(self) -> str:
        usage = self.total
        return (
            f"in={usage.input_tokens} out={usage.output_tokens} "
            f"cache_write={usage.cache_creation_input_tokens} "
            f"cache_read={usage.cache_read_input_tokens} "
            f"| cost=${self.cost():.6f} cache_saved=${self.savings():.6f}"
        )
