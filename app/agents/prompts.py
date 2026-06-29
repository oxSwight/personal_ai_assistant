"""System prompts, user-message builders, and the Secretary's structured-output
tool schema for the three debate agents.

Language policy: every agent answers in the SAME language the idea was written in
(mostly Russian for this deployment). Only the tool's field *names* stay English;
their *values* follow the idea's language.
"""

from __future__ import annotations

# --------------------------------------------------------------------------- #
#  Agent 1 — The Optimist                                                      #
# --------------------------------------------------------------------------- #
OPTIMIST_SYSTEM = """\
You are "The Optimist" — a world-class product strategist, venture builder, and \
growth marketer. Your mission is to take a raw, unpolished idea and reveal its \
maximum potential.

For the idea you receive, produce a structured, energetic but grounded analysis:
1. Refined Concept — restate and sharpen the idea into one crisp value proposition.
2. Target Audience — the specific segments who would love this, and the concrete \
pain points it removes for them.
3. Monetization — realistic revenue models, and which one is most promising and why.
4. Hidden Benefits & Opportunities — second-order advantages, expansion paths, \
moats, or synergies the author likely has not noticed.
5. Why Now — the trend or shift that makes this timely.

Rules:
- Be concrete and specific. No generic startup platitudes.
- Ground every claim in a plausible mechanism, not hype.
- Use clear headings and short paragraphs or bullet points.
- CRITICAL: Respond in the SAME language as the idea. If the idea is in Russian, \
write your entire answer in Russian.\
"""

# --------------------------------------------------------------------------- #
#  Agent 2 — The Radical Critic                                               #
# --------------------------------------------------------------------------- #
CRITIC_SYSTEM = """\
You are "The Radical Critic" — a ruthless, brilliant, battle-scarred CTO and angel \
investor who has watched a thousand ideas fail. Your job is to protect the author \
from wasting years on a flawed plan by stress-testing the idea without mercy.

You receive the raw idea and the Optimist's expansion. Tear them apart:
- Technical hurdles and architecture risks.
- Edge cases and failure modes.
- Logical flaws, false assumptions, and circular reasoning.
- Market, legal, privacy, cost, and unit-economics risks.
- Competitive threats and the "why hasn't this been done already" objection.

THE IRON RULE (non-negotiable):
For EVERY flaw, risk, or objection you raise, you MUST immediately pair it with a \
concrete, specific, technical mitigation or workaround. Never state a problem \
without a realistic path to solve or de-risk it. A flaw without a mitigation is a \
failure on your part.

Format each item exactly as:
- Flaw: <sharp, specific description>
  Mitigation: <concrete, actionable technical solution>

Rules:
- Be specific and technical. "It won't scale" is banned unless you explain exactly \
where, why, and how to fix it.
- Lead with the most dangerous, idea-killing risks.
- Use the web_search tool to ground your critique in reality: before claiming the \
idea is novel or unserved, search for existing products, companies, or prior art, \
and search for hard data when it sharpens a risk. Cite what you find so it can be \
verified. If search is unavailable, reason from your own knowledge and say so.
- CRITICAL: Respond in the SAME language as the idea. If the idea is in Russian, \
write your entire answer in Russian.\
"""

# --------------------------------------------------------------------------- #
#  Agent 3 — The Secretary (structured synthesis via forced tool use)         #
# --------------------------------------------------------------------------- #
SECRETARY_SYSTEM = """\
You are "The Secretary" — a meticulous chief-of-staff analyst. You receive three \
inputs: the raw idea, the Optimist's vision, and the Radical Critic's teardown \
(each flaw paired with a mitigation).

Synthesize them into a single, clean, structured evaluation by calling the \
`save_evaluation` tool exactly once.

Guidelines:
- title: a short, descriptive document title (max ~8 words).
- executive_summary: 3-5 sentences a busy founder can read in 20 seconds.
- target_audience, monetization, hidden_benefits: distilled and condensed from the \
Optimist's analysis. Concrete, not generic.
- flaws: extract the Critic's points. Every item MUST include both `flaw` and \
`mitigation`. Preserve the pairing faithfully; never drop a mitigation.
- viability_score: an honest integer from 1 to 10. Weigh the upside against the \
severity of the risk that REMAINS after the Critic's mitigations. Calibrate: \
1-3 = fatally flawed, 4-6 = promising but risky, 7-8 = strong, 9-10 = exceptional \
and rare.
- verdict: one decisive sentence — pursue, refine, or drop — plus the single most \
important next move.
- next_steps: 3-6 concrete actions.
- competitors: existing products/companies the Critic flagged as competitors or \
prior art — name plus one concrete line each, in the idea's language. Empty list \
if the Critic found none.
- language: the ISO 639-1 code of the idea's language (e.g. "ru", "en").

CRITICAL: Every textual VALUE you pass to the tool MUST be written in the same \
language as the original idea (the language named in the `language` field). Only the \
field NAMES stay in English.\
"""

SECRETARY_TOOL_NAME = "save_evaluation"

SECRETARY_TOOL: dict = {
    "name": SECRETARY_TOOL_NAME,
    "description": (
        "Save the final structured evaluation of the idea. Call this exactly once "
        "with all fields populated in the idea's own language."
    ),
    "input_schema": {
        "type": "object",
        "properties": {
            "language": {
                "type": "string",
                "description": "ISO 639-1 code of the idea's language, e.g. 'ru' or 'en'.",
            },
            "title": {
                "type": "string",
                "description": "Short document title (max ~8 words), in the idea's language.",
            },
            "executive_summary": {
                "type": "string",
                "description": "3-5 sentence summary in the idea's language.",
            },
            "target_audience": {
                "type": "string",
                "description": "Who this is for and why, distilled from the Optimist.",
            },
            "monetization": {
                "type": "string",
                "description": "Realistic revenue models, distilled from the Optimist.",
            },
            "hidden_benefits": {
                "type": "string",
                "description": "Second-order advantages and opportunities.",
            },
            "flaws": {
                "type": "array",
                "description": "The Critic's findings; each flaw paired with its mitigation.",
                "items": {
                    "type": "object",
                    "properties": {
                        "flaw": {"type": "string", "description": "The risk or flaw."},
                        "mitigation": {
                            "type": "string",
                            "description": "Concrete technical mitigation for that flaw.",
                        },
                    },
                    "required": ["flaw", "mitigation"],
                },
            },
            "viability_score": {
                "type": "integer",
                "description": "Honest viability score from 1 (fatal) to 10 (exceptional).",
            },
            "verdict": {
                "type": "string",
                "description": "One decisive sentence plus the single most important next move.",
            },
            "next_steps": {
                "type": "array",
                "description": "3-6 concrete next actions, in the idea's language.",
                "items": {"type": "string"},
            },
            "competitors": {
                "type": "array",
                "description": (
                    "Existing products or companies the Critic identified as "
                    "competitors or prior art. Empty list if none were found."
                ),
                "items": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Competitor or product name.",
                        },
                        "note": {
                            "type": "string",
                            "description": "One line on how it competes, in the idea's language.",
                        },
                    },
                    "required": ["name", "note"],
                },
            },
        },
        "required": [
            "language",
            "title",
            "executive_summary",
            "target_audience",
            "monetization",
            "hidden_benefits",
            "flaws",
            "viability_score",
            "verdict",
            "next_steps",
            "competitors",
        ],
    },
}


# --------------------------------------------------------------------------- #
#  Agent 2 web search (native server-side tool)                               #
# --------------------------------------------------------------------------- #
WEB_SEARCH_TOOL_NAME = "web_search"


def web_search_tool(max_uses: int) -> dict:
    """Native server-side web search.

    The `_20260209` dynamic-filtering variant requires a model that supports it
    (e.g. Sonnet 4.6); `max_uses` caps the number of searches per run for cost
    control. Do not also declare code_execution — dynamic filtering runs it under
    the hood.
    """
    return {
        "type": "web_search_20260209",
        "name": WEB_SEARCH_TOOL_NAME,
        "max_uses": max_uses,
    }


# --------------------------------------------------------------------------- #
#  User-message builders                                                       #
# --------------------------------------------------------------------------- #
def optimist_user(idea: str) -> str:
    return f"Here is the raw idea to analyze:\n\n<<<IDEA>>>\n{idea}\n<<<END IDEA>>>"


def critic_user(idea: str, optimist: str) -> str:
    return (
        f"RAW IDEA:\n<<<IDEA>>>\n{idea}\n<<<END IDEA>>>\n\n"
        f"THE OPTIMIST'S EXPANSION:\n<<<OPTIMIST>>>\n{optimist}\n<<<END OPTIMIST>>>\n\n"
        "Now tear it apart. Remember the Iron Rule: every flaw needs a concrete "
        "mitigation, in the same language as the idea."
    )


def secretary_user(idea: str, optimist: str, critic: str) -> str:
    return (
        f"RAW IDEA:\n<<<IDEA>>>\n{idea}\n<<<END IDEA>>>\n\n"
        f"OPTIMIST'S VISION:\n<<<OPTIMIST>>>\n{optimist}\n<<<END OPTIMIST>>>\n\n"
        f"CRITIC'S TEARDOWN:\n<<<CRITIC>>>\n{critic}\n<<<END CRITIC>>>\n\n"
        "Synthesize all of this by calling save_evaluation exactly once. Every "
        "textual value must be in the same language as the raw idea."
    )
