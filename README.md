# AI Idea Catcher & Evaluator

A Telegram bot that captures your raw project ideas (text **or** voice), runs them
through a **multi-agent debate** pipeline, and saves a structured, readable
evaluation as a **Google Doc** in a specific Drive folder — then replies with a
link to the editable document.

```
Telegram (text / voice)
        │
        ▼
  Whisper (voice → text)          ← OpenAI Whisper API
        │
        ▼
  ┌────────────────────────────────────────────────┐
  │  Multi-Agent Debate (Claude Haiku 4.5)         │
  │   1. Optimist   → audience, monetization, …    │
  │   2. Radical Critic → flaws + a mitigation each│
  │   3. Secretary  → structured synthesis + score │
  └────────────────────────────────────────────────┘
        │
        ▼
  HTML → Google Doc (Drive import)  ← OAuth 2.0, owned by you
        │
        ▼
  Telegram reply with the Doc link
```

- **Framework:** aiogram v3 (async), long-polling.
- **Transcription:** OpenAI Whisper (`whisper-1`).
- **Agents:** Anthropic Claude **Haiku 4.5** (`claude-haiku-4-5`).
  > ⚠️ You asked for Claude 3.5 Haiku, but it was **retired on 2026-02-19** and now
  > returns `404`. `claude-haiku-4-5` is its official drop-in replacement (same
  > fast/cheap tier). Change `ANTHROPIC_MODEL` in `.env` to pin a different model.
- **Storage:** Google Docs via the Drive API, OAuth 2.0 installed-app flow.
- **Access control:** whitelist of Telegram user ids.
- **Semantic memory (v2.0):** a local SQLite + `sqlite-vec` ledger embeds every idea
  (OpenAI `text-embedding-3-small`) to warn about near-duplicates before spending
  tokens, enable `/search` over your history, and survive Doc-creation failures via
  `/retry`.

---

## 1. Prerequisites

- Python **3.11+**
- A Telegram account, an OpenAI API key, an Anthropic API key, and a Google account.

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1      # Windows PowerShell
# source .venv/bin/activate       # macOS/Linux
pip install -r requirements.txt
```

---

## 2. Telegram bot + your user id

1. Message **@BotFather** → `/newbot` → copy the **bot token** into
   `TELEGRAM_BOT_TOKEN`.
2. Message **@userinfobot** → copy your numeric id into `ALLOWED_TELEGRAM_IDS`
   (comma-separate several ids if needed).

## 3. OpenAI key

Create a key at <https://platform.openai.com/api-keys> → `OPENAI_API_KEY`.

## 4. Anthropic key

Create a key at <https://console.anthropic.com/> → `ANTHROPIC_API_KEY`.

## 5. Google Cloud (Drive/Docs) — OAuth setup

1. Go to <https://console.cloud.google.com/> and create (or pick) a project.
2. **APIs & Services → Library → enable “Google Drive API”.**
3. **APIs & Services → OAuth consent screen:**
   - User type **External**.
   - Add your Google account under **Test users**.
   - Scope needed: `.../auth/drive.file` (the bot adds it automatically; you don't
     have to list it here).
4. **APIs & Services → Credentials → Create credentials → OAuth client ID:**
   - Application type **Desktop app**.
   - Download the JSON and save it in the project root as **`credentials.json`**
     (matches `GOOGLE_OAUTH_CLIENT_SECRETS_FILE`).
5. The target Drive folder is pre-configured:
   `1rLsdSNA7M2WAJRzZ31lEI_QS0NPT-dqA`. Make sure it exists in **your** My Drive and
   you can open it.

> ⚠️ **Avoid the 7-day token death.** While the OAuth consent screen is in
> **“Testing”** status, Google expires refresh tokens after **7 days**, so the bot
> would stop working weekly. To run continuously, set the consent screen to
> **“In production”** (Publish app). For a personal app using the non-sensitive
> `drive.file` scope you can safely accept the “unverified app” notice — it stays
> your own data.

## 6. Configure `.env`

```powershell
Copy-Item .env.example .env
# then edit .env and fill in the real values
```

`.env`, `credentials.json`, and `token.json` are git-ignored — never commit them.

---

## 7. First run (one-time browser consent)

```powershell
python -m app
```

On the first launch a browser window opens for Google consent. Approve it; a
`token.json` is written and reused automatically afterwards. Then open Telegram and
send your bot a text or a voice message.

---

## 8. Usage

- **Text:** send any idea as a normal message.
- **Voice:** record a voice note; it's transcribed, then evaluated.
- The bot edits one message live through the stages and finishes with a link to the
  newly created, editable Google Doc.

### Semantic memory (v2.0)

- **Duplicate guard:** before evaluating, the bot checks whether the idea is close to
  one you already logged. If so, it pauses with buttons — *Open the similar idea /
  Evaluate anyway / Cancel* — so you don't pay for a redundant run. Tune sensitivity
  with `DEDUP_THRESHOLD` (cosine, 0–1), or turn it off with `DEDUP_ENABLED=false`.
- **`/search <query>`** — find past ideas by meaning (e.g. `/search fintech for students`).
- **`/retry`** — if a Doc failed to save *after* the agents ran, the analysis is kept;
  `/retry` re-creates the Doc with no agent re-run (and no extra cost).
- The ledger lives at `DB_PATH` (default `data/idea_catcher.db`). It contains your
  ideas — it's git-ignored; **back it up** and copy it when moving hosts.

---

## 9. Deploying to a Linux VPS (systemd)

OAuth's `run_local_server` needs a browser, so **do the first-run consent on your
local machine**, then copy `token.json` (and `credentials.json`, `.env`, plus the
`data/` ledger folder if you want to keep your idea history) to the server. Example unit:

```ini
# /etc/systemd/system/idea-catcher.service
[Unit]
Description=AI Idea Catcher Telegram bot
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=ideacatcher
WorkingDirectory=/opt/idea_catcher
ExecStart=/opt/idea_catcher/.venv/bin/python -m app
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now idea-catcher
journalctl -u idea-catcher -f
```

---

## 10. Project structure

```
idea_catcher/
├── app/
│   ├── __main__.py          # entry point: python -m app
│   ├── config.py            # typed settings (pydantic-settings)
│   ├── logging_setup.py     # rotating file + console logging
│   ├── errors.py            # domain exceptions
│   ├── agents/
│   │   ├── prompts.py       # the 3 agent system prompts + Secretary tool schema
│   │   ├── models.py        # Evaluation / Flaw dataclasses + validation
│   │   ├── client.py        # AsyncAnthropic wrapper (text + forced tool use)
│   │   └── pipeline.py      # Optimist → Critic → Secretary orchestration
│   ├── transcription/
│   │   └── whisper.py       # OpenAI Whisper client
│   ├── memory/              # v2.0 — semantic memory
│   │   ├── embeddings.py    # OpenAI text-embedding-3-small
│   │   └── ledger.py        # SQLite + sqlite-vec: ledger, dedup KNN, /retry, /search
│   ├── storage/
│   │   ├── google_auth.py   # OAuth installed-app flow + token.json
│   │   ├── html_render.py   # Evaluation → localized HTML
│   │   └── docs.py          # HTML → Google Doc (Drive import)
│   └── bot/
│       ├── runner.py        # build + wire + start polling
│       ├── middlewares.py   # whitelist access control (messages + callbacks)
│       ├── handlers.py      # text / voice / commands / dedup callbacks
│       ├── keyboards.py     # inline keyboards (duplicate prompt)
│       ├── progress.py      # live "checklist" message editor
│       └── texts.py         # all user-facing strings
├── data/                    # idea ledger DB (git-ignored, created at runtime)
├── requirements.txt
├── pyproject.toml           # ruff / mypy config
├── .env.example
└── .gitignore
```

---

## Notes & design choices

- **Single-pass debate** (Optimist → Critic → Secretary), as scoped, to conserve
  tokens. The pipeline is structured so adding rebuttal rounds later is trivial.
- **Structured output** is produced via Claude's **forced tool use**, guaranteeing a
  valid JSON shape (and a reliable 1–10 score) regardless of prose formatting.
- **No silenced errors:** every external failure is wrapped in a domain exception,
  logged with context, and surfaced to you in Telegram.
- **Least-privilege Google scope** (`drive.file`): the bot can only touch files it
  creates. If you ever need it to write into a folder it can't reach, broaden the
  scope to `drive` and delete `token.json` to re-consent.
- **Memory is a safety net, never a gatekeeper (v2.0):** if embeddings or the SQLite
  ledger fail, the bot logs it and still evaluates the idea and delivers the Doc — the
  core function is never blocked by the memory subsystem.
- **Outbox/retry:** the structured evaluation is persisted *before* the Doc is created,
  so a Google failure leaves the run at `evaluated` (recoverable via `/retry`) instead
  of discarding paid agent work.
