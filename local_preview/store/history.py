"""One-time JSON imports and ordered snapshots shared by the server and CLI."""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .database import Database, StoreError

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


class StoreUnavailableError(StoreError):
    """A domain cannot accept writes until its JSON import succeeds."""


def require_imported(conn: sqlite3.Connection, domain: str) -> None:
    """Recheck the ledger inside a write in case the database was replaced."""
    if not imported(conn, domain):
        raise StoreUnavailableError(
            f"{domain}: import pending. Please repair or move {domain}.json, then restart."
        )


def require_empty_domain(conn: sqlite3.Connection, domain: str) -> None:
    """Never combine untracked SQLite rows with JSON or omit them on export."""
    if domain not in {"search_feedback", "ask_history"}:
        raise ValueError(f"Unknown history domain: {domain}")
    if conn.execute(f"SELECT 1 FROM {domain} LIMIT 1").fetchone():
        raise StoreError(f"{domain} has SQLite rows without an import ledger entry")


def optional_record_int(value, default: int | None = None) -> int | None:
    """Keep legacy defaults for malformed integers, but reject non-finite numbers."""
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # A default would hide NaN or Infinity from validate_record.
        try:
            number = float(value)
        except (TypeError, ValueError):
            return default
        if not math.isfinite(number):
            raise ValueError("Expected a finite integer")
        return default


def validate_record(record: dict) -> None:
    """Require the same UTF-8 JSON representation used by HTTP and export."""
    try:
        json.dumps(record, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("Record must be encodable as UTF-8 JSON") from exc


def check_skipped_rows(domain: str, skipped: int, normalized: dict) -> None:
    """Distinguish an empty source from a failed normalization."""
    if skipped:
        logger.warning("%s: skipped %d invalid rows", domain, skipped)
        if not normalized:
            raise ValueError(f"No valid rows in {domain}")


def resolve_import_source(primary: Path, legacy: Path) -> Path | None:
    """Prefer the runtime entry even when it is a dangling symlink."""
    for path in (primary, legacy):
        try:
            path.lstat()
        except FileNotFoundError:
            continue
        except OSError:
            # Surface this path in doctor and let the importer report the read error.
            pass
        return path
    return None


def _new_backup_dir(parent: Path, domain: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    for _ in range(5):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        directory = parent / f"{stamp}-{domain}"
        try:
            directory.mkdir(mode=0o700)
        except FileExistsError:
            continue
        return directory
    raise FileExistsError(f"Could not reserve a backup directory under {parent}")


def import_json_once(
    store: Database, domain: str, backups_dir: Path, *,
    source: Callable[[], Path | None], normalize: Callable,
    insert: Callable[[sqlite3.Connection, dict], int],
) -> str | None:
    """Return a write-blocking message on source or permission failure, otherwise None."""
    with store.read() as conn:
        done = imported(conn, domain)
        if not done:
            require_empty_domain(conn, domain)
    # Check on every first load, not only the first import: a restored or
    # copied database may have lost its private mode.
    try:
        store.make_private()
    except OSError:
        # Never store new private records in a database others can read.
        # Committed rows stay readable; the message blocks writes only.
        logger.exception("Cannot restrict permissions on %s.", store.path)
        return f"{domain}: writes blocked. Please make {store.path} private (chmod 600), then restart."
    if done:
        return None

    records = {}
    backup = None
    path = None
    try:
        path = source()
        if path is not None:
            data = path.read_bytes()
            records = normalize(json.loads(data.decode("utf-8")))
    except Exception as exc:
        logger.exception("Cannot import %s from %s. Will retry on next start.", domain, path)
        source_name = path or getattr(exc, "filename", None) or f"{domain}.json"
        return f"{domain}: import pending. Please repair or move {source_name}, then restart."
    # Keep filesystem I/O outside the write lock. Only retain the backup
    # once this process has successfully committed its ledger entry.
    committed = False
    try:
        if path is not None:
            try:
                backup = _new_backup_dir(backups_dir, domain)
                write_private(backup / path.name, data)
            except OSError:
                logger.exception(
                    "Cannot back up %s under %s. Will retry on next start.", path, backups_dir
                )
                return f"{domain}: import pending. Please repair {backups_dir}, then restart."

        with store.transaction() as conn:
            # Another process may have finished while we prepared the input.
            if imported(conn, domain):
                return None
            require_empty_domain(conn, domain)
            # The insert helpers require a ledger entry. Commit it with the rows and count.
            conn.execute("""
                INSERT INTO imports (domain, imported_at, backup_dir, source_files, row_count)
                VALUES (?, ?, ?, ?, 0)
            """, (domain, datetime.now(timezone.utc).isoformat(), str(backup) if backup else None,
                  json.dumps([str(path)] if path else [])))
            count = insert(conn, records)
            conn.execute("UPDATE imports SET row_count = ? WHERE domain = ?", (count, domain))
        committed = True
    finally:
        if backup is not None and not committed:
            try:
                (backup / path.name).unlink(missing_ok=True)
                backup.rmdir()
            except OSError:
                logger.exception("Cannot remove unused backup %s", backup)
    return None


def read_feedback(conn: sqlite3.Connection) -> dict[str, dict]:
    """Retain dict insertion order for timestamp ties and rerank accumulation."""
    return {key: json.loads(record) for key, record in conn.execute(
        "SELECT key, record FROM search_feedback ORDER BY seq"
    )}


def upsert_feedback(conn: sqlite3.Connection, record: dict) -> None:
    require_imported(conn, "search_feedback")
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
    require_imported(conn, "ask_history")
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
