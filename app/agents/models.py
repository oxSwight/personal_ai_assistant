"""Typed, validated data structures for the Secretary's structured output."""

from __future__ import annotations

from dataclasses import dataclass

from app.errors import AgentError


@dataclass(frozen=True, slots=True)
class Flaw:
    """A single criticism paired with its concrete mitigation."""

    flaw: str
    mitigation: str


@dataclass(frozen=True, slots=True)
class Competitor:
    """An existing product/company the Critic identified, synthesized by the Secretary."""

    name: str
    note: str


@dataclass(frozen=True, slots=True)
class Source:
    """A web source the Critic cited (extracted deterministically from citations)."""

    title: str
    url: str


@dataclass(frozen=True, slots=True)
class Evaluation:
    """The final, structured evaluation rendered into the Google Doc."""

    language: str
    title: str
    executive_summary: str
    target_audience: str
    monetization: str
    hidden_benefits: str
    flaws: tuple[Flaw, ...]
    viability_score: int
    verdict: str
    next_steps: tuple[str, ...]
    competitors: tuple[Competitor, ...]
    sources: tuple[Source, ...]
    raw_idea: str

    @classmethod
    def from_tool_input(
        cls, data: object, raw_idea: str, sources: tuple[Source, ...] = ()
    ) -> "Evaluation":
        """Build (and validate) an Evaluation from the model's tool-call input.

        `sources` are supplied separately by the pipeline (derived from the Critic's
        web-search citations), not by the Secretary — so URLs are never hallucinated.
        Raises AgentError if the output is structurally unusable.
        """
        if not isinstance(data, dict):
            raise AgentError("Secretary returned a non-object tool input")

        def text(key: str, *, required: bool) -> str:
            value = data.get(key, "")
            if value is None:
                value = ""
            if not isinstance(value, str):
                value = str(value)
            value = value.strip()
            if required and not value:
                raise AgentError(f"Secretary output missing required field: {key!r}")
            return value

        flaws_raw = data.get("flaws", [])
        if not isinstance(flaws_raw, list):
            raise AgentError("Secretary 'flaws' field must be a list")
        flaws: list[Flaw] = []
        for item in flaws_raw:
            if not isinstance(item, dict):
                continue
            flaw_text = str(item.get("flaw", "")).strip()
            mitigation_text = str(item.get("mitigation", "")).strip()
            if flaw_text and mitigation_text:
                flaws.append(Flaw(flaw=flaw_text, mitigation=mitigation_text))

        competitors: list[Competitor] = []
        competitors_raw = data.get("competitors", [])
        if isinstance(competitors_raw, list):
            for item in competitors_raw:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "")).strip()
                note = str(item.get("note", "")).strip()
                if name:
                    competitors.append(Competitor(name=name, note=note))

        score_raw = data.get("viability_score")
        try:
            score = int(score_raw)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise AgentError(f"Invalid viability_score: {score_raw!r}") from exc
        score = max(1, min(10, score))

        next_steps_raw = data.get("next_steps", [])
        if isinstance(next_steps_raw, list):
            next_steps = tuple(
                s.strip() for s in next_steps_raw if isinstance(s, str) and s.strip()
            )
        else:
            next_steps = ()

        language = (text("language", required=False) or "en").lower()[:5]

        return cls(
            language=language,
            title=text("title", required=True) or "Idea Evaluation",
            executive_summary=text("executive_summary", required=True),
            target_audience=text("target_audience", required=False),
            monetization=text("monetization", required=False),
            hidden_benefits=text("hidden_benefits", required=False),
            flaws=tuple(flaws),
            viability_score=score,
            verdict=text("verdict", required=False),
            next_steps=next_steps,
            competitors=tuple(competitors),
            sources=tuple(sources),
            raw_idea=raw_idea,
        )

    def to_dict(self) -> dict:
        """Serialize for the idea ledger (round-trips through from_dict)."""
        return {
            "language": self.language,
            "title": self.title,
            "executive_summary": self.executive_summary,
            "target_audience": self.target_audience,
            "monetization": self.monetization,
            "hidden_benefits": self.hidden_benefits,
            "flaws": [{"flaw": f.flaw, "mitigation": f.mitigation} for f in self.flaws],
            "viability_score": self.viability_score,
            "verdict": self.verdict,
            "next_steps": list(self.next_steps),
            "competitors": [{"name": c.name, "note": c.note} for c in self.competitors],
            "sources": [{"title": s.title, "url": s.url} for s in self.sources],
            "raw_idea": self.raw_idea,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Evaluation":
        """Rebuild an Evaluation from a stored ledger record (sources included)."""
        raw_idea = data.get("raw_idea", "") if isinstance(data, dict) else ""
        sources_raw = data.get("sources", []) if isinstance(data, dict) else []
        sources = tuple(
            Source(
                title=str(s.get("title", "")).strip() or str(s.get("url", "")).strip(),
                url=str(s.get("url", "")).strip(),
            )
            for s in sources_raw
            if isinstance(s, dict) and str(s.get("url", "")).strip()
        )
        return cls.from_tool_input(data, raw_idea=raw_idea, sources=sources)
