"""Durable, searchable idea ledger backed by SQLite + the sqlite-vec extension.

One file holds both the transactional ledger (status, outputs, Doc link) and the
embeddings (a `vec0` virtual table), joined by row id. This gives us:
  - pre-flight duplicate detection (cosine KNN over past ideas),
  - an outbox/retry safety net (agent output survives a Google failure),
  - semantic search over the idea history.

SQLite is synchronous, so every operation runs inside `asyncio.to_thread` under a
lock — the same pattern the Google layer uses. Brute-force KNN is more than fast
enough at single-user scale.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import sqlite_vec

from app.agents.models import Evaluation
from app.errors import LedgerError

logger = logging.getLogger(__name__)

STATUS_EVALUATING = "evaluating"
STATUS_EVALUATED = "evaluated"  # agents done, Doc pending — the /retry queue
STATUS_DONE = "done"
STATUS_FAILED = "failed"
_COMPLETED = (STATUS_EVALUATED, STATUS_DONE)


@dataclass(frozen=True, slots=True)
class SimilarIdea:
    id: int
    title: str
    viability_score: int | None
    doc_link: str | None
    created_at: str
    similarity: float


@dataclass(frozen=True, slots=True)
class PendingIdea:
    id: int
    title: str
    evaluation_json: str


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class IdeaLedger:
    def __init__(self, db_path: Path, embedding_dim: int) -> None:
        self._db_path = db_path
        self._dim = embedding_dim
        self._conn: sqlite3.Connection | None = None
        self._lock = asyncio.Lock()

    # --- lifecycle ---
    async def init(self) -> None:
        await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        try:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self._db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            conn.enable_load_extension(True)
            sqlite_vec.load(conn)
            conn.enable_load_extension(False)
        except (sqlite3.Error, AttributeError, OSError) as exc:
            raise LedgerError(
                f"Could not open the database or load sqlite-vec: {exc}. "
                "Ensure your Python's sqlite3 supports loadable extensions."
            ) from exc

        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluations (
                    id               INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at       TEXT    NOT NULL,
                    updated_at       TEXT    NOT NULL,
                    telegram_user_id INTEGER NOT NULL,
                    source           TEXT    NOT NULL,
                    raw_idea         TEXT    NOT NULL,
                    language         TEXT,
                    status           TEXT    NOT NULL,
                    title            TEXT,
                    optimist_text    TEXT,
                    critic_text      TEXT,
                    evaluation_json  TEXT,
                    viability_score  INTEGER,
                    doc_link         TEXT,
                    error            TEXT
                )
                """
            )
            conn.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS vec_ideas USING "
                f"vec0(embedding float[{self._dim}] distance_metric=cosine)"
            )
            conn.commit()
        except sqlite3.Error as exc:
            conn.close()
            raise LedgerError(f"Could not initialize the database schema: {exc}") from exc

        self._conn = conn
        logger.info("Idea ledger ready at %s (dim=%d)", self._db_path, self._dim)

    async def close(self) -> None:
        async with self._lock:
            await asyncio.to_thread(self._close_sync)

    def _close_sync(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise LedgerError("Ledger used before init()")
        return self._conn

    def _check_dim(self, embedding: list[float]) -> None:
        if len(embedding) != self._dim:
            raise LedgerError(
                f"Embedding dimension {len(embedding)} does not match the configured "
                f"{self._dim}. Did EMBEDDING_MODEL change after the database was created?"
            )

    # --- writes ---
    async def add_idea(
        self, user_id: int, source: str, raw_idea: str, embedding: list[float] | None
    ) -> int:
        async with self._lock:
            return await asyncio.to_thread(
                self._add_idea_sync, user_id, source, raw_idea, embedding
            )

    def _add_idea_sync(
        self, user_id: int, source: str, raw_idea: str, embedding: list[float] | None
    ) -> int:
        conn = self._require_conn()
        if embedding is not None:
            self._check_dim(embedding)
        try:
            now = _now()
            cursor = conn.execute(
                "INSERT INTO evaluations "
                "(created_at, updated_at, telegram_user_id, source, raw_idea, status) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (now, now, user_id, source, raw_idea, STATUS_EVALUATING),
            )
            idea_id = int(cursor.lastrowid)
            if embedding is not None:
                conn.execute(
                    "INSERT INTO vec_ideas (rowid, embedding) VALUES (?, ?)",
                    (idea_id, sqlite_vec.serialize_float32(embedding)),
                )
            conn.commit()
            return idea_id
        except sqlite3.Error as exc:
            conn.rollback()
            raise LedgerError(f"Could not record idea: {exc}") from exc

    async def save_evaluation(
        self, idea_id: int, evaluation: Evaluation, optimist_text: str, critic_text: str
    ) -> None:
        async with self._lock:
            await asyncio.to_thread(
                self._save_evaluation_sync, idea_id, evaluation, optimist_text, critic_text
            )

    def _save_evaluation_sync(
        self, idea_id: int, evaluation: Evaluation, optimist_text: str, critic_text: str
    ) -> None:
        conn = self._require_conn()
        try:
            conn.execute(
                "UPDATE evaluations SET updated_at=?, status=?, title=?, language=?, "
                "optimist_text=?, critic_text=?, evaluation_json=?, viability_score=? "
                "WHERE id=?",
                (
                    _now(),
                    STATUS_EVALUATED,
                    evaluation.title,
                    evaluation.language,
                    optimist_text,
                    critic_text,
                    json.dumps(evaluation.to_dict(), ensure_ascii=False),
                    evaluation.viability_score,
                    idea_id,
                ),
            )
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise LedgerError(f"Could not save evaluation: {exc}") from exc

    async def mark_done(self, idea_id: int, doc_link: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._update_status_sync, idea_id, STATUS_DONE, doc_link, None)

    async def mark_failed(self, idea_id: int, error: str) -> None:
        async with self._lock:
            await asyncio.to_thread(self._update_status_sync, idea_id, STATUS_FAILED, None, error)

    def _update_status_sync(
        self, idea_id: int, status: str, doc_link: str | None, error: str | None
    ) -> None:
        conn = self._require_conn()
        try:
            conn.execute(
                "UPDATE evaluations SET updated_at=?, status=?, "
                "doc_link=COALESCE(?, doc_link), error=? WHERE id=?",
                (_now(), status, doc_link, error, idea_id),
            )
            conn.commit()
        except sqlite3.Error as exc:
            conn.rollback()
            raise LedgerError(f"Could not update idea {idea_id}: {exc}") from exc

    # --- reads ---
    async def find_similar(
        self, user_id: int, embedding: list[float], k: int, threshold: float
    ) -> list[SimilarIdea]:
        async with self._lock:
            return await asyncio.to_thread(
                self._knn_sync, user_id, embedding, k, threshold, False
            )

    async def search(
        self, user_id: int, embedding: list[float], k: int
    ) -> list[SimilarIdea]:
        async with self._lock:
            return await asyncio.to_thread(self._knn_sync, user_id, embedding, k, 0.0, True)

    def _knn_sync(
        self,
        user_id: int,
        embedding: list[float],
        k: int,
        threshold: float,
        require_doc: bool,
    ) -> list[SimilarIdea]:
        conn = self._require_conn()
        self._check_dim(embedding)
        try:
            rows = conn.execute(
                "WITH knn AS ("
                "  SELECT rowid AS id, distance FROM vec_ideas "
                "  WHERE embedding MATCH ? AND k = ?"
                ") "
                "SELECT knn.id, knn.distance, e.title, e.viability_score, e.doc_link, "
                "       e.created_at, e.status, e.telegram_user_id "
                "FROM knn JOIN evaluations e ON e.id = knn.id "
                "ORDER BY knn.distance",
                (sqlite_vec.serialize_float32(embedding), k),
            ).fetchall()
        except sqlite3.Error as exc:
            raise LedgerError(f"Similarity search failed: {exc}") from exc

        results: list[SimilarIdea] = []
        for row in rows:
            if row["telegram_user_id"] != user_id:
                continue
            if row["status"] not in _COMPLETED:
                continue
            if require_doc and not row["doc_link"]:
                continue
            similarity = 1.0 - float(row["distance"])
            if similarity < threshold:
                continue
            results.append(
                SimilarIdea(
                    id=row["id"],
                    title=row["title"] or "Untitled idea",
                    viability_score=row["viability_score"],
                    doc_link=row["doc_link"],
                    created_at=row["created_at"],
                    similarity=similarity,
                )
            )
        return results

    async def pending_retries(self, user_id: int) -> list[PendingIdea]:
        async with self._lock:
            return await asyncio.to_thread(self._pending_retries_sync, user_id)

    def _pending_retries_sync(self, user_id: int) -> list[PendingIdea]:
        conn = self._require_conn()
        try:
            rows = conn.execute(
                "SELECT id, title, evaluation_json FROM evaluations "
                "WHERE telegram_user_id=? AND status=? AND evaluation_json IS NOT NULL "
                "ORDER BY created_at",
                (user_id, STATUS_EVALUATED),
            ).fetchall()
        except sqlite3.Error as exc:
            raise LedgerError(f"Could not read the retry queue: {exc}") from exc
        return [
            PendingIdea(id=r["id"], title=r["title"] or "Untitled idea", evaluation_json=r["evaluation_json"])
            for r in rows
        ]

    async def stats(self) -> tuple[int, int]:
        """Return (total ideas, ideas pending a Doc) — for the startup log."""
        async with self._lock:
            return await asyncio.to_thread(self._stats_sync)

    def _stats_sync(self) -> tuple[int, int]:
        conn = self._require_conn()
        try:
            total = conn.execute("SELECT COUNT(*) FROM evaluations").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM evaluations WHERE status=?", (STATUS_EVALUATED,)
            ).fetchone()[0]
        except sqlite3.Error as exc:
            raise LedgerError(f"Could not read ledger stats: {exc}") from exc
        return int(total), int(pending)
