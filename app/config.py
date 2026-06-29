"""Typed application settings loaded from environment / `.env`.

Validation happens at startup, so a misconfiguration fails fast and loudly
instead of surfacing as a confusing runtime error later.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_id_string(raw: str) -> frozenset[int]:
    """Parse a comma-separated list of integer Telegram ids."""
    ids: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            ids.add(int(token))
        except ValueError as exc:
            raise ValueError(
                f"ALLOWED_TELEGRAM_IDS contains a non-numeric value: {token!r}"
            ) from exc
    return frozenset(ids)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Telegram ---
    telegram_bot_token: SecretStr
    # Kept as a raw string so pydantic-settings does not try to JSON-decode it;
    # parsed into a typed set via the `allowed_ids` property below.
    allowed_telegram_ids: str

    # --- OpenAI Whisper ---
    openai_api_key: SecretStr
    whisper_model: str = "whisper-1"
    # Whisper's hard upload limit is 25 MB; stay just under it.
    max_voice_bytes: int = Field(default=24 * 1024 * 1024, ge=1)

    # --- Anthropic agents ---
    anthropic_api_key: SecretStr
    # claude-3-5-haiku was retired 2026-02-19; claude-haiku-4-5 is its replacement.
    anthropic_model: str = "claude-haiku-4-5"
    agent_max_tokens: int = Field(default=4096, ge=512, le=8192)
    # Prompt caching (cache_control on system + tools). On Haiku 4.5 the cache only
    # engages above a 4096-token prefix; below that it is a harmless no-op.
    anthropic_cache_enabled: bool = True
    # Critic web search: the dynamic-filtering web_search tool needs a model that
    # supports it (Sonnet 4.6). Optimist and Secretary stay on the default model.
    anthropic_critic_model: str = "claude-sonnet-4-6"
    web_search_enabled: bool = True
    web_search_max_uses: int = Field(default=2, ge=1, le=20)
    web_search_max_continuations: int = Field(default=4, ge=1, le=10)
    web_search_cost_per_request: float = Field(default=0.01, ge=0.0)
    # Cap the Critic's output — the dominant cost on the deep path.
    critic_max_tokens: int = Field(default=2000, ge=256, le=8192)

    # --- Semantic memory (RAG + idea ledger) ---
    embedding_model: str = "text-embedding-3-small"
    # Must match the chosen model's output dimension (1536 for text-embedding-3-small).
    embedding_dim: int = Field(default=1536, ge=8, le=8192)
    db_path: Path = Path("data/idea_catcher.db")
    dedup_enabled: bool = True
    dedup_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    dedup_top_k: int = Field(default=5, ge=1, le=50)

    # --- Google Drive / Docs ---
    google_drive_folder_id: str = "1rLsdSNA7M2WAJRzZ31lEI_QS0NPT-dqA"
    google_oauth_client_secrets_file: Path = Path("credentials.json")
    google_oauth_token_file: Path = Path("token.json")

    # --- Logging ---
    log_level: str = "INFO"
    log_file: Path = Path("logs/idea_catcher.log")

    @field_validator("allowed_telegram_ids")
    @classmethod
    def _validate_allowed_ids(cls, value: str) -> str:
        if not _parse_id_string(value):
            raise ValueError(
                "ALLOWED_TELEGRAM_IDS must contain at least one numeric Telegram id"
            )
        return value

    @property
    def allowed_ids(self) -> frozenset[int]:
        """The whitelist of Telegram user ids permitted to use the bot."""
        return _parse_id_string(self.allowed_telegram_ids)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the singleton settings instance (raises ValidationError if invalid)."""
    return Settings()  # type: ignore[call-arg]
