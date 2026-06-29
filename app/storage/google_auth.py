"""Google OAuth 2.0 installed-app flow with local token persistence.

We use the least-privilege `drive.file` scope: the bot may create files and manage
only the files it creates. It can still drop a new Doc into your existing folder by
setting that folder as the parent. Because the authorising user owns the resulting
file, this sidesteps the "service accounts have no storage quota" problem on
personal Gmail accounts.

The first run opens a browser for consent; the refresh token is then saved to
`token.json` and reused (and silently refreshed) on every subsequent start.
"""

from __future__ import annotations

import logging
from pathlib import Path

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

from app.errors import GoogleAuthError

logger = logging.getLogger(__name__)

SCOPES = ["https://www.googleapis.com/auth/drive.file"]


def load_credentials(client_secrets_file: Path, token_file: Path) -> Credentials:
    """Load cached credentials, refreshing or re-authorising as needed.

    This is a blocking call (it may open a browser); run it via asyncio.to_thread.
    """
    creds: Credentials | None = None

    if token_file.exists():
        try:
            creds = Credentials.from_authorized_user_file(str(token_file), SCOPES)
        except (ValueError, OSError) as exc:
            logger.warning(
                "Could not read token file %s (%s); re-authorizing.", token_file, exc
            )
            creds = None

    if creds and creds.valid:
        return creds

    if creds and creds.expired and creds.refresh_token:
        try:
            creds.refresh(Request())
        except RefreshError as exc:
            logger.warning(
                "Token refresh failed (%s); falling back to interactive auth.", exc
            )
        else:
            _persist(creds, token_file)
            logger.info("Refreshed Google credentials.")
            return creds

    return _authorize_interactively(client_secrets_file, token_file)


def _authorize_interactively(client_secrets_file: Path, token_file: Path) -> Credentials:
    if not client_secrets_file.exists():
        raise GoogleAuthError(
            f"OAuth client secrets file '{client_secrets_file}' not found. "
            "Download it from Google Cloud Console (Credentials -> OAuth client ID, "
            "type 'Desktop app') and save it at that path. See README.md."
        )
    try:
        flow = InstalledAppFlow.from_client_secrets_file(str(client_secrets_file), SCOPES)
        creds = flow.run_local_server(port=0)
    except GoogleAuthError:
        raise
    except Exception as exc:  # noqa: BLE001 - wrapped with context, not silenced
        raise GoogleAuthError(f"Interactive Google authorization failed: {exc}") from exc

    _persist(creds, token_file)
    logger.info("Google authorization complete; token saved to %s", token_file)
    return creds


def _persist(creds: Credentials, token_file: Path) -> None:
    try:
        token_file.parent.mkdir(parents=True, exist_ok=True)
        token_file.write_text(creds.to_json(), encoding="utf-8")
    except OSError as exc:
        raise GoogleAuthError(f"Could not save token file '{token_file}': {exc}") from exc
