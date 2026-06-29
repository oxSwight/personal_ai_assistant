"""All user-facing bot strings in one place (easy to translate to Russian later).

Messages are sent with HTML parse mode, so any dynamic value is escaped via
aiogram's html.quote().
"""

from __future__ import annotations

from aiogram import html as tg_html

NOT_AUTHORIZED = "⛔ Access denied. This is a private bot."

START = (
    "\U0001f44b <b>AI Idea Catcher</b>\n\n"
    "Send me a project idea as <b>text</b> or a <b>voice message</b>.\n"
    "I'll run it through a multi-agent evaluation "
    "(Optimist → Critic → Secretary), save a structured Google Doc, "
    "and reply with the link.\n\n"
    "By default it's fast and cheap. For the heavy artillery:\n"
    "• <code>/deep &lt;idea&gt;</code> (or just <code>/deep</code>, then your next "
    "message) — premium eval with live web search for real competitors.\n\n"
    "I also remember your past ideas:\n"
    "• I warn you before re-evaluating a near-duplicate.\n"
    "• <code>/search &lt;query&gt;</code> — find past ideas by meaning.\n"
    "• <code>/retry</code> — finish any Doc that failed to save."
)
HELP = START

UNSUPPORTED = "\U0001f914 Please send your idea as a text or voice message."
EMPTY_TEXT = "✍️ Your message looks empty. Send me an idea to evaluate."
VOICE_TOO_LARGE = (
    "\U0001f6ab That voice message is too large (max 25 MB). Please send a shorter one."
)
TRANSCRIBING_VOICE = "\U0001f399 Transcribing your voice message…"
CHECKING_MEMORY = "\U0001f50e Checking for similar past ideas…"

# --- /deep (premium tier) ---
DEEP_ARMED = (
    "\U0001f52c Deep mode armed — send your idea (text or voice) and I'll run the "
    "premium evaluation (a stronger Critic + live web search for real competitors)."
)
DEEP_DISABLED = "Deep mode is currently disabled."
DEEP_RESET = "\n\n\U0001f52c Deep mode was reset — send /deep again when ready."

PROGRESS_HEADER = "<b>Evaluating your idea…</b>"
STEP_TRANSCRIBE = "Transcribing voice"
STEP_OPTIMIST = "Optimist — expanding the idea"
STEP_CRITIC = "Critic — stress-testing"
STEP_CRITIC_DEEP = "Critic — researching & stress-testing"
STEP_SECRETARY = "Secretary — synthesizing"
STEP_DOC = "Creating Google Doc"

ERROR_TRANSCRIPTION = (
    "❌ I couldn't transcribe that voice message. Please try again or send text."
)
ERROR_AGENTS = "❌ The evaluation pipeline failed. Please try again in a moment."
ERROR_DOC = (
    "❌ The evaluation is ready, but I couldn't create the Google Doc. "
    "Check the bot logs."
)


def result_message(
    title: str,
    score: int,
    link: str,
    transcript: str | None = None,
    cost: float | None = None,
    searches: int = 0,
) -> str:
    lines = [
        "✅ <b>Evaluation ready!</b>",
        "",
        f"<b>{tg_html.quote(title)}</b>",
        f"Viability: <b>{score}/10</b>",
        "",
        f"\U0001f4c4 {tg_html.link('Open Google Doc', link)}",
    ]
    if cost is not None:
        lines += [
            "",
            f"\U0001f52c <i>Deep eval · {searches} web search(es) · ≈ ${cost:.4f}</i>",
        ]
    if transcript:
        shown = transcript if len(transcript) <= 600 else transcript[:600] + "…"
        lines += ["", f"<i>Transcript:</i> {tg_html.quote(shown)}"]
    return "\n".join(lines)


# --- Duplicate-detection prompt ---------------------------------------------
BTN_OPEN_EXISTING = "\U0001f4c4 Open the similar idea"
BTN_EVALUATE_ANYWAY = "▶️ Evaluate anyway"
BTN_CANCEL = "✖️ Cancel"

DUP_EXPIRED = "⌛ This prompt expired. Please send your idea again."
DUP_CANCELLED = "✖️ Cancelled — nothing was evaluated."


def duplicate_prompt(
    title: str, score: int | None, created_at: str, similarity: float
) -> str:
    when = created_at[:10]  # YYYY-MM-DD
    pct = round(similarity * 100)
    score_txt = f"{score}/10" if score is not None else "—"
    return (
        "⚠️ <b>This looks similar to an idea you already logged.</b>\n\n"
        f"<b>{tg_html.quote(title)}</b>\n"
        f"Logged {when} · Viability {score_txt} · ~{pct}% similar\n\n"
        "Open the existing one, evaluate this anyway, or cancel?"
    )


def opened_existing(link: str | None) -> str:
    if link:
        return f"\U0001f4c4 {tg_html.link('Open the similar idea', link)}"
    return "That idea has no document link on file."


# --- /retry (outbox) --------------------------------------------------------
RETRY_NONE = "✅ Nothing to retry — no evaluations are waiting for a document."
ERROR_DOC_RETRYABLE = (
    "❌ The analysis is saved, but I couldn't create the Google Doc. "
    "Run /retry to finish it — your evaluation won't be lost."
)


def retry_start(count: int) -> str:
    return f"\U0001f504 Re-creating {count} pending document(s)…"


def retry_created(title: str, link: str) -> str:
    return f"\U0001f4c4 <b>{tg_html.quote(title)}</b> → {tg_html.link('open', link)}"


def retry_failed(title: str) -> str:
    return f"❌ Still couldn't create the Doc for <b>{tg_html.quote(title)}</b>. Try again later."


# --- /search ----------------------------------------------------------------
SEARCH_USAGE = "Usage: <code>/search your query here</code>"
SEARCH_NONE = "\U0001f50e No matching ideas in your history yet."


def search_results(items: list) -> str:
    lines = ["\U0001f50e <b>Closest ideas in your history:</b>", ""]
    for it in items:
        when = it.created_at[:10]
        pct = round(it.similarity * 100)
        score = f"{it.viability_score}/10" if it.viability_score is not None else "—"
        head = f"• <b>{tg_html.quote(it.title)}</b> — {score} · {when} · ~{pct}%"
        if it.doc_link:
            head += f"\n  {tg_html.link('open', it.doc_link)}"
        lines.append(head)
    return "\n".join(lines)
