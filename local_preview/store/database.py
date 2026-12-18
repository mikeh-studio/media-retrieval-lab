"""Short-lived SQLite connections and versioned schema changes."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
import time
from contextlib import closing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from typing import Iterator


class StoreError(RuntimeError):
    """The store cannot safely perform the requested operation."""


class MigrationError(StoreError):
    """The packaged migrations and database history are incompatible."""


@dataclass(frozen=True)
class _Migration:
    version: int
    name: str
    checksum: str
    sql: str


def _load_migrations(directory: Path | None) -> list[_Migration]:
    if directory is None:
        directory = resources.files("local_preview.store") / "migrations"
    migrations = []
    files = (file for file in directory.iterdir() if file.name.endswith(".sql"))
    for version, file in enumerate(sorted(files, key=lambda f: f.name), start=1):
        match = re.fullmatch(r"([0-9]{4})_.+\.sql", file.name)
        if not match or int(match[1]) != version:
            raise MigrationError(
                f"Migrations must be contiguous from 1. Expected {version:04d}, got {file.name}"
            )
        data = file.read_bytes()
        migrations.append(
            _Migration(version, file.name, hashlib.sha256(data).hexdigest(), data.decode("utf-8"))
        )
    if not migrations:
        raise MigrationError("No migrations found. Expected version 0001")
    return migrations


def _schema(conn: sqlite3.Connection, migrations: list[_Migration]) -> tuple[int, str]:
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
    ).fetchone()
    if not table:
        return 0, "behind"
    rows = conn.execute(
        "SELECT version, checksum FROM schema_migrations ORDER BY version"
    ).fetchall()
    version = rows[-1][0] if rows else 0
    if version > len(migrations):
        return version, "newer"
    expected = [(m.version, m.checksum) for m in migrations[:version]]
    if rows != expected:
        return version, "mismatch"
    return version, "current" if version == len(migrations) else "behind"


def _statements(sql: str) -> Iterator[str]:
    # executescript would commit before running the migration. A semicolon can
    # also belong to a literal, a comment or the body of a trigger.
    start = 0
    for end, char in enumerate(sql, start=1):
        if char == ";" and sqlite3.complete_statement(sql[start:end]):
            yield sql[start:end]
            start = end
    if sql[start:].strip():
        yield sql[start:]


def _apply(conn: sqlite3.Connection, migration: _Migration) -> None:
    # Only the runner may end the transaction, after recording the version.
    def authorize(action, *_):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_TRANSACTION else sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)
    try:
        for statement in _statements(migration.sql):
            conn.execute(statement)
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH:
            raise MigrationError(f"{migration.name} cannot control its own transaction") from exc
        raise
    finally:
        conn.set_authorizer(None)

    applied_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
        (migration.version, migration.name, migration.checksum, applied_at),
    )


def _create_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))


@contextmanager
def _connect(path: Path, *, options: str = "mode=rw") -> Iterator[sqlite3.Connection]:
    uri = f"{path.absolute().as_uri()}?{options}"
    with closing(sqlite3.connect(uri, uri=True, isolation_level=None)) as conn:
        conn.execute("PRAGMA busy_timeout = 5000")
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA synchronous = NORMAL")
        yield conn


def _enable_wal(conn: sqlite3.Connection) -> None:
    # Two processes upgrading a fresh file's journal mode can get SQLITE_BUSY
    # immediately, without SQLite invoking the busy handler.
    deadline = time.monotonic() + 5
    while True:
        try:
            if conn.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                return
            if conn.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise StoreError("Could not enable SQLite WAL mode")
            return
        except sqlite3.OperationalError as exc:
            if exc.sqlite_errorcode != sqlite3.SQLITE_BUSY or time.monotonic() >= deadline:
                raise
            time.sleep(0.01)


def _migrate(conn: sqlite3.Connection, migrations: list[_Migration]) -> None:
    def checked_version() -> int:
        version, state = _schema(conn, migrations)
        if state == "newer":
            raise MigrationError(
                f"Database schema v{version} is newer than packaged v{len(migrations)}"
            )
        if state == "mismatch":
            raise MigrationError("Migration checksum or version history mismatch")
        return version

    # Reject incompatible files before changing journal mode. Readers of a
    # current database need not wait for an unrelated writer.
    version = checked_version()
    _enable_wal(conn)
    while version < len(migrations):
        with conn:
            conn.execute("BEGIN IMMEDIATE")
            # Another process may have advanced the schema while we waited.
            version = checked_version()
            if version == len(migrations):
                return
            if version == 0:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS schema_migrations ("
                    "version INTEGER PRIMARY KEY, name TEXT NOT NULL, "
                    "checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
                )
            _apply(conn, migrations[version])
            version += 1


_transaction = threading.local()


class Database:
    """Open the operational store lazily, using a separate connection per operation."""

    def __init__(self, path: Path | str, *, migrations_dir: Path | str | None = None):
        self.path = Path(path)
        self._migrations_dir = Path(migrations_dir) if migrations_dir is not None else None
        self._migration_lock = threading.RLock()
        self._migrated = False

    def _ensure_migrated(self) -> None:
        if self._migrated:
            return
        if getattr(_transaction, "active", False):
            raise StoreError("Cannot initialize another store inside a store transaction")
        with self._migration_lock:
            if not self._migrated:
                self.migrate()

    def migrate(self) -> None:
        """Verify the recorded history and commit each pending version separately."""
        if getattr(_transaction, "active", False):
            raise StoreError("Cannot migrate inside a store transaction")
        with self._migration_lock:
            self._migrated = False
            migrations = _load_migrations(self._migrations_dir)
            try:
                _create_file(self.path)
            except FileExistsError:
                pass
            with _connect(self.path) as conn:
                _migrate(conn, migrations)
            self._migrated = True

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Acquire the write lock up front and commit or roll back before closing."""
        if getattr(_transaction, "active", False):
            raise StoreError("Nested store transactions are not supported")
        self._ensure_migrated()
        _transaction.active = True
        try:
            with _connect(self.path) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                yield conn
        finally:
            _transaction.active = False

    @contextmanager
    def read(self) -> Iterator[sqlite3.Connection]:
        """Yield a query-only connection without taking the write lock."""
        self._ensure_migrated()
        with _connect(self.path) as conn:
            conn.execute("PRAGMA query_only = ON")
            yield conn

    def schema_status(self) -> dict:
        """Report schema compatibility without creating the database or migrating it."""
        migrations = _load_migrations(self._migrations_dir)
        exists = self.path.exists()
        version, state = 0, "missing"
        if exists:
            # Even mode=ro can create WAL sidecars. A checkpointed database
            # needs none, but immutable would hide commits in a live WAL.
            path = self.path.resolve()
            options = "mode=ro&immutable=1"
            if Path(f"{path}-wal").exists():
                if not Path(f"{path}-shm").exists():
                    raise StoreError("SQLite WAL needs recovery before schema inspection")
                options = "mode=ro"
            with _connect(path, options=options) as conn:
                version, state = _schema(conn, migrations)
        return {"exists": exists, "version": version, "latest": len(migrations), "state": state}

    def backup(self, dest_path: Path | str) -> None:
        """Copy the existing database as-is without overwriting a previous backup."""
        dest = Path(dest_path)
        with _connect(self.path, options="mode=ro") as source:
            _create_file(dest)
            try:
                with _connect(dest) as target:
                    source.backup(target)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
