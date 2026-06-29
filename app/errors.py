"""Domain-specific exceptions.

Every external failure (Telegram, Whisper, Claude, Google) is wrapped in one of
these with enough context to act on. We never swallow exceptions silently — they
are either handled here, logged with a traceback, or surfaced to the user.
"""

from __future__ import annotations


class IdeaCatcherError(Exception):
    """Base class for all application errors."""


class ConfigurationError(IdeaCatcherError):
    """Raised when configuration is missing or invalid."""


class TranscriptionError(IdeaCatcherError):
    """Raised when a voice message cannot be transcribed."""


class AgentError(IdeaCatcherError):
    """Raised when the Claude agent pipeline fails or returns malformed output."""


class GoogleAuthError(IdeaCatcherError):
    """Raised when Google OAuth credentials cannot be loaded or refreshed."""


class DocCreationError(IdeaCatcherError):
    """Raised when the Google Doc cannot be created."""


class EmbeddingError(IdeaCatcherError):
    """Raised when an idea cannot be embedded."""


class LedgerError(IdeaCatcherError):
    """Raised when the SQLite idea ledger / vector store fails."""
