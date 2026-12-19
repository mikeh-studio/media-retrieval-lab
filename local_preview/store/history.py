"""One-time JSON imports and ordered snapshots shared by the server and CLI."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .database import Database

logger = logging.getLogger(__name__)


def write_private(path: Path, data: bytes) -> None:
    """Create a private file exclusively, removing a partial write on failure."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def imported(conn: sqlite3.Connection, domain: str) -> bool:
    return conn.execute("SELECT 1 FROM imports WHERE domain = ?", (domain,)).fetchone() is not None


def import_json_once(
    store: Database, domain: str, backups_dir: Path, *,
    source: Callable[[], Path | None], normalize: Callable,
    insert: Callable[[sqlite3.Connection, dict], int],
) -> bool:
    """Back up the exact bytes first. Return True only for the winning importer."""
    with store.read() as conn:
        if imported(conn, domain):
            return False

    records = {}
    backup = None
    path = None
    try:
        path = source()
        if path is not None:
            data = path.read_bytes()
            records = normalize(json.loads(data.decode("utf-8")))
    except Exception:
        logger.exception("Cannot import %s from %s. Will retry on next start.", domain, path)
        return False
    if path is not None:
        while True:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            backup = backups_dir / f"{stamp}-{domain}"
            try:
                backup.mkdir(mode=0o700, parents=True)
                break
            except FileExistsError:
                continue
        write_private(backup / path.name, data)

    with store.transaction() as conn:
        # Another process may have finished while we prepared the input.
        if not imported(conn, domain):
            # Claim the domain before reconciling deletions. The claim, rows
            # and final count roll back together on any failure.
            conn.execute("""
                INSERT INTO imports (domain, imported_at, backup_dir, source_files, row_count)
                VALUES (?, ?, ?, ?, 0)
            """, (domain, datetime.now(timezone.utc).isoformat(), str(backup) if backup else None,
                  json.dumps([str(path)] if path else [])))
            count = insert(conn, records)
            conn.execute("UPDATE imports SET row_count = ? WHERE domain = ?", (count, domain))
            return True

    if backup is not None:
        (backup / path.name).unlink()
        backup.rmdir()
    return False


def read_feedback(conn: sqlite3.Connection) -> dict[str, dict]:
    """Retain dict insertion order for timestamp ties and rerank accumulation."""
    return {key: json.loads(record) for key, record in conn.execute(
        "SELECT key, record FROM search_feedback ORDER BY seq"
    )}


def upsert_feedback(conn: sqlite3.Connection, record: dict) -> None:
    conn.execute("""
        INSERT INTO search_feedback (key, video_id, updated_at, record) VALUES (?, ?, ?, ?)
        ON CONFLICT(key) DO UPDATE SET video_id = excluded.video_id,
            updated_at = excluded.updated_at, record = excluded.record
    """, (record["key"], record["video_id"], record["updated_at"], json.dumps(record)))


def read_ask_history(conn: sqlite3.Connection) -> dict[str, list[dict]]:
    """Preserve video insertion order and newest-first rows within each video."""
    history = {}
    for video_id, record in conn.execute("""
        SELECT video_id, record FROM ask_history
        ORDER BY min(id) OVER (PARTITION BY video_id), created_at DESC, id DESC
    """):
        history.setdefault(video_id, []).append(json.loads(record))
    return history


def insert_history(conn: sqlite3.Connection, video_id: str, rows: list[dict], limit: int) -> None:
    """Insert oldest first so id DESC breaks ties in the original list order."""
    conn.executemany(
        "INSERT INTO ask_history (video_id, created_at, record) VALUES (?, ?, ?)",
        ((video_id, row["created_at"], json.dumps(row)) for row in reversed(rows)),
    )
    ids = [row[0] for row in conn.execute(
        "SELECT id FROM ask_history WHERE video_id = ? ORDER BY created_at DESC, id DESC",
        (video_id,),
    )]
    if len(ids) <= limit:
        return
    kept, expired = ids[:limit], ids[limit:]
    conn.executemany("DELETE FROM ask_history WHERE id = ?", [(i,) for i in expired])
    # Across videos, equal timestamps follow the original JSON dictionary
    # order. Keep the first slot for this video even when its first row ages
    # out. Moving only the smallest surviving id preserves all in-video ties.
    # The public Ask id lives in record and never changes.
    if min(expired) < min(kept):
        conn.execute("UPDATE ask_history SET id = ? WHERE id = ?", (min(expired), min(kept)))
