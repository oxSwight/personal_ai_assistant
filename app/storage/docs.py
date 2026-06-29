"""Create a Google Doc from HTML and drop it into the target Drive folder.

We upload `text/html` with the target MIME type set to a Google Doc, which makes
Drive convert it on import. The returned `webViewLink` is the editable document URL.

The googleapiclient stack is synchronous and not thread-safe, so each creation runs
inside a single `asyncio.to_thread` call guarded by a lock — fine for a personal,
low-volume bot and free of shared-state races.
"""

from __future__ import annotations

import asyncio
import io
import logging

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError
from googleapiclient.http import MediaIoBaseUpload

from app.errors import DocCreationError, GoogleAuthError

logger = logging.getLogger(__name__)

_GOOGLE_DOC_MIME = "application/vnd.google-apps.document"
_MAX_TITLE_LEN = 120


def _clean_title(title: str) -> str:
    cleaned = " ".join(title.split()).strip()
    if not cleaned:
        return "Idea Evaluation"
    return cleaned[:_MAX_TITLE_LEN]


class GoogleDocStore:
    def __init__(self, credentials: Credentials, folder_id: str) -> None:
        self._credentials = credentials
        self._folder_id = folder_id
        self._lock = asyncio.Lock()

    async def create_doc(self, title: str, html: str) -> str:
        """Create the Doc and return its editable web link."""
        safe_title = _clean_title(title)
        async with self._lock:
            return await asyncio.to_thread(self._create_sync, safe_title, html)

    def _create_sync(self, title: str, html: str) -> str:
        self._ensure_credentials()
        try:
            service = build(
                "drive", "v3", credentials=self._credentials, cache_discovery=False
            )
            media = MediaIoBaseUpload(
                io.BytesIO(html.encode("utf-8")),
                mimetype="text/html",
                resumable=False,
            )
            metadata = {
                "name": title,
                "mimeType": _GOOGLE_DOC_MIME,
                "parents": [self._folder_id],
            }
            created = (
                service.files()
                .create(
                    body=metadata,
                    media_body=media,
                    fields="id, webViewLink",
                    supportsAllDrives=True,
                )
                .execute(num_retries=3)
            )
        except HttpError as exc:
            raise DocCreationError(
                f"Google Drive rejected the document creation: {exc}"
            ) from exc
        except OSError as exc:
            raise DocCreationError(
                f"Network error while creating the document: {exc}"
            ) from exc

        link = created.get("webViewLink")
        if not link:
            raise DocCreationError("Drive API did not return a document link (webViewLink)")
        logger.info("Created Google Doc id=%s", created.get("id"))
        return link

    def _ensure_credentials(self) -> None:
        if self._credentials.valid:
            return
        if self._credentials.expired and self._credentials.refresh_token:
            try:
                self._credentials.refresh(Request())
            except RefreshError as exc:
                raise GoogleAuthError(
                    f"Google token refresh failed: {exc}. "
                    "Delete token.json and restart to re-authorize."
                ) from exc
            else:
                logger.info("Refreshed Google credentials before doc creation.")
                return
        raise GoogleAuthError(
            "Google credentials are invalid and cannot be refreshed. "
            "Delete token.json and restart to re-authorize."
        )
