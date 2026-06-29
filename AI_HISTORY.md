# Project History

A running development log of significant changes, maintained as part of the
workflow (newest first). Dates are absolute.

## 2026-06-29 — Pillar 1: web search for the Critic

- The Critic now runs with native server-side web search to find real, current
  competitors and prior art, on `claude-sonnet-4-6` (the dynamic-filtering
  `web_search_20260209` variant requires it; Optimist and Secretary stay on Haiku 4.5).
- Per-agent model override added to the client; usage/cost telemetry now prices each
  agent by its own model.
- `search_text()` owns only the `pause_turn` continuation loop (web search runs
  server-side). Sources are extracted deterministically from in-text citation
  metadata (URLs come from the API, never retyped) and de-duplicated by URL.
- Graceful degradation: if the search path fails, the run falls back to the no-search
  Critic on the default model and the failure is logged with full traceback + context.
- The Secretary gains a `competitors` field; the Doc gains "Competitive Landscape" and
  "Sources" sections (localized, with escaped links). Both persist in the ledger, so
  `/retry` rebuilds the Doc with competitors and links intact.
- Config: `ANTHROPIC_CRITIC_MODEL`, `WEB_SEARCH_ENABLED`, `WEB_SEARCH_MAX_USES` (5),
  `WEB_SEARCH_MAX_CONTINUATIONS`.

## 2026-06-29 — Prompt caching + token-cost telemetry

**Goal:** reduce token spend on the three-agent pipeline without degrading quality.

- **Prompt caching wired correctly.** Added `cache_control: {"type": "ephemeral"}`
  to the system prompt block of every agent call in `app/agents/client.py`. For the
  Secretary's tool call, the `save_evaluation` tool definitions render before the
  system block, so they are cached together with it.
- **No prompt padding.** Haiku 4.5's minimum cacheable prefix is **4096 tokens**;
  the current system prompts are ~500 tokens each, so the cache is a silent,
  cost-free no-op today. Padding to force a cache hit was rejected on purpose — it
  would cost more (1.25x write + 0.10x read on filler every call) than it saves.
  The wiring is forward-compatible: it begins saving automatically once a cached
  prefix exceeds 4096 tokens (e.g. when web-search tools or larger prompts land).
- **Token guardrails.** New `app/agents/usage.py` captures `input`, `output`,
  `cache_creation`, and `cache_read` tokens from each response and computes the
  run's estimated USD cost and cache savings. The pipeline now logs a per-run line:
  `Pipeline token usage — in=… out=… cache_write=… cache_read=… | cost=$… cache_saved=$…`
- **Config:** `ANTHROPIC_CACHE_ENABLED` (default `true`) toggles caching.
- **Note:** the Critic does not yet use web search (Pillar 1 deferred), so there are
  no web-search tool definitions to cache; only the Secretary's tool is cached today.

## (earlier) v2 — Pillar 2: RAG + durable idea ledger

- Pre-flight duplicate detection: ideas embedded with `text-embedding-3-small` and
  matched by cosine KNN (SQLite + `sqlite-vec`) before evaluation, with a
  block-and-ask confirmation to avoid redundant paid runs.
- Durable ledger (one SQLite file for records and vectors).
- Outbox/retry: evaluations persist before document creation; `/retry` re-creates a
  failed Doc with no agent re-run.
- `/search` for semantic recall over the idea history.
- Memory degrades gracefully — failures are logged, never blocking evaluation.

## (earlier) v1 — Foundation

- aiogram v3 bot (async, long-polling) with a Telegram user-ID whitelist.
- Voice transcription via the OpenAI Whisper API (`whisper-1`).
- Multi-agent debate (Optimist -> Radical Critic -> Secretary) with forced tool use
  for a structured result (1-10 viability score).
- Google Docs storage via Drive HTML import (OAuth 2.0 installed-app flow).
- Typed `pydantic-settings` config, rotating logs, language-aware output.
