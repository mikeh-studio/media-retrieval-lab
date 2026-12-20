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


class InspectionUnavailable(StoreError):
    """Doctor cannot safely inspect the store, but has no evidence of damage."""


class _StoreChanged(InspectionUnavailable):
    """The database or WAL changed during inspection."""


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


def _user_version(conn: sqlite3.Connection) -> int:
    return conn.execute("PRAGMA user_version").fetchone()[0]


def _inspect_imports(conn: sqlite3.Connection, version: int) -> tuple[list[str], list[str]]:
    """Read the ledger and check for untracked history in the same snapshot."""
    domains = [row[0] for row in conn.execute("SELECT domain FROM imports ORDER BY domain")]
    untracked = []
    if version >= 3:
        for domain in ("search_feedback", "ask_history"):
            if domain not in domains and conn.execute(f"SELECT 1 FROM {domain} LIMIT 1").fetchone():
                untracked.append(domain)
    return domains, untracked


def _schema(conn: sqlite3.Connection, migrations: list[_Migration]) -> tuple[int, str]:
    user_version = _user_version(conn)
    table = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
    ).fetchone()
    if not table:
        if user_version or conn.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone():
            return 0, "mismatch"
        return 0, "behind"

    history = conn.execute("SELECT * FROM schema_migrations ORDER BY 1")
    if tuple(col[0] for col in history.description) != ("version", "name", "checksum", "applied_at"):
        return 0, "mismatch"
    rows = []
    for version, name, checksum, applied_at in history:
        if not isinstance(version, int) or not all(
            isinstance(value, str) for value in (name, checksum, applied_at)
        ):
            return 0, "mismatch"
        rows.append((version, checksum))
    version = rows[-1][0] if rows else 0
    if version != user_version:
        return version, "mismatch"
    if not rows and conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type != 'table' OR name != 'schema_migrations' LIMIT 1"
    ).fetchone():
        return 0, "mismatch"
    if version > len(migrations):
        return version, "newer"
    expected = [(m.version, m.checksum) for m in migrations[:version]]
    if rows != expected:
        return version, "mismatch"
    return version, "current" if version == len(migrations) else "behind"


def _check_current(conn: sqlite3.Connection, migrations: list[_Migration]) -> None:
    # The file may have been replaced since this instance migrated it.
    _, state = _schema(conn, migrations)
    if state == "current":
        return
    version = _user_version(conn)
    latest = len(migrations)
    if version != latest:
        direction = "newer" if version > latest else "older"
        raise MigrationError(f"Database schema v{version} is {direction} than packaged v{latest}")
    raise MigrationError("Migration checksum or version history mismatch")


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


@contextmanager
def _guard_transaction(conn: sqlite3.Connection) -> Iterator[None]:
    # Savepoints may undo part of the work, but cannot end our outer BEGIN.
    def authorize(action, *_):
        if action == sqlite3.SQLITE_TRANSACTION or not conn.in_transaction:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(authorize)
    try:
        yield
        if not conn.in_transaction:
            raise StoreError("Store transaction ended or was rolled back")
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH and not conn.in_transaction:
            raise StoreError("Store transaction ended or was rolled back") from exc
        raise
    finally:
        conn.set_authorizer(None)


def _apply(conn: sqlite3.Connection, migration: _Migration) -> None:
    try:
        with _guard_transaction(conn):
            for statement in _statements(migration.sql):
                conn.execute(statement)
    except sqlite3.DatabaseError as exc:
        if getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_AUTH:
            raise MigrationError(f"{migration.name} cannot control its own transaction") from exc
        raise
    applied_at = datetime.now(timezone.utc).isoformat()
    conn.execute(
        "INSERT INTO schema_migrations (version, name, checksum, applied_at) VALUES (?, ?, ?, ?)",
        (migration.version, migration.name, migration.checksum, applied_at),
    )
    conn.execute(f"PRAGMA user_version = {migration.version}")
    # Check the whole database. A pre-existing violation must also block the migration.
    if conn.execute("PRAGMA foreign_key_check").fetchone() is not None:
        raise MigrationError(f"{migration.name} left a foreign key violation")


def _create_file(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.close(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))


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
            code = exc.sqlite_errorcode & 0xFF
            if code not in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or time.monotonic() >= deadline:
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
    with conn:
        conn.execute("BEGIN")  # Read the history and user_version from one snapshot.
        version = checked_version()
    _enable_wal(conn)
    # DROP TABLE during a rebuild must not cascade deletes into child tables.
    # This pragma only takes effect outside a transaction, on this connection.
    conn.execute("PRAGMA foreign_keys = OFF")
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
    """Open the operational store lazily, using a separate connection per operation.

    The nested-transaction guard applies per thread across all Database instances.
    A read() inside transaction() uses a second connection and cannot see the
    transaction's uncommitted writes.
    """

    def __init__(
        self, path: Path | str, *, migrations_dir: Path | str | None = None,
        busy_timeout_ms: int = 5000,
    ):
        self.path = Path(path)
        self._migrations_dir = Path(migrations_dir) if migrations_dir is not None else None
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._migration_lock = threading.RLock()
        self._migrations: list[_Migration] = []

    @contextmanager
    def _connect(
        self, path: Path | None = None, *, options: str = "mode=rw", cached_statements: int = 128
    ) -> Iterator[sqlite3.Connection]:
        uri = f"{(path or self.path).absolute().as_uri()}?{options}"
        with closing(sqlite3.connect(
            uri, uri=True, isolation_level=None, cached_statements=cached_statements
        )) as conn:
            conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms}")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = NORMAL")
            yield conn

    def _ensure_migrated(self) -> list[_Migration]:
        migrations = self._migrations
        if migrations:
            return migrations
        if getattr(_transaction, "active", False):
            raise StoreError("Cannot initialize another store inside a store transaction")
        with self._migration_lock:
            if not self._migrations:
                self.migrate()
            return self._migrations

    def migrate(self) -> None:
        """Verify the recorded history and commit each pending version separately."""
        if getattr(_transaction, "active", False):
            raise StoreError("Cannot migrate inside a store transaction")
        with self._migration_lock:
            self._migrations = []
            migrations = _load_migrations(self._migrations_dir)
            try:
                _create_file(self.path)
            except FileExistsError:
                pass
            with self._connect() as conn:
                _migrate(conn, migrations)
            self._migrations = migrations

    @contextmanager
    def transaction(self, *, wait: bool = True) -> Iterator[sqlite3.Connection]:
        """Own the outer transaction and write lock, allowing nested SQL savepoints.

        Use wait=False for best-effort writes that can defer on contention.
        Let sqlite3 errors propagate out of the transaction instead of catching them
        and continuing. If SQLite rolls back after OR ROLLBACK, RAISE(ROLLBACK),
        or an I/O error, executemany() can write the remaining rows from a generator
        in autocommit mode before transaction() raises StoreError.
        """
        if getattr(_transaction, "active", False):
            raise StoreError("Nested store transactions are not supported")
        migrations = self._ensure_migrated()
        _transaction.active = True
        try:
            # Authorization happens at prepare time. Reusing a prepared statement
            # after SQLite rolls back could otherwise write in autocommit mode.
            with self._connect(cached_statements=0) as conn, conn:
                if not wait:
                    conn.execute("PRAGMA busy_timeout = 0")
                conn.execute("BEGIN IMMEDIATE")
                _check_current(conn, migrations)
                with _guard_transaction(conn):
                    yield conn
        finally:
            _transaction.active = False

    @contextmanager
    def read(self, *, migrate: bool = True) -> Iterator[sqlite3.Connection]:
        """Hold a query-only snapshot of the validated schema without a write lock.

        Exporters can opt out of creation and migration when they also support
        earlier schemas. Still verify the full history up to the version on disk.
        """
        migrations = self._ensure_migrated() if migrate else _load_migrations(self._migrations_dir)
        with self._connect(options="mode=ro") as conn, conn:
            conn.execute("PRAGMA query_only = ON")
            conn.execute("BEGIN")
            if not migrate:
                version = _user_version(conn)
                if version > 0:
                    migrations = migrations[:version]
            _check_current(conn, migrations)
            with _guard_transaction(conn):
                yield conn

    @contextmanager
    def _inspection(self) -> Iterator[sqlite3.Connection]:
        """Inspect using SQLite's normal locking for a live WAL.

        A read-only open may create or update shared memory (-shm).
        Without a WAL, immutable mode avoids creating sidecars.
        """
        path = self.path.resolve()
        wal = Path(f"{path}-wal")
        shm = Path(f"{path}-shm")

        def signature(file):
            try:
                st = file.stat()
            except FileNotFoundError:
                return None
            return st.st_ino, st.st_size, st.st_mtime_ns

        def snapshot():
            return signature(path), signature(wal), shm.exists()

        before = snapshot()
        _, wal_state, has_shm = before
        try:
            if wal_state is not None and not has_shm:
                # Opening and closing the last connection briefly leaves a
                # WAL alone. Give the sidecars time to settle before rechecking.
                time.sleep(0.005)
                raise StoreError("SQLite WAL needs recovery before schema inspection")
            options = "mode=ro" if wal_state is not None else "mode=ro&immutable=1"
            with self._connect(path, options=options) as conn:
                yield conn
        except sqlite3.OperationalError as exc:
            code = getattr(exc, "sqlite_errorcode", 0) & 0xFF
            if code in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED) or (
                not code and ("locked" in str(exc).lower() or "busy" in str(exc).lower())
            ):
                raise _StoreChanged("Store busy; retry doctor") from exc
            raise
        finally:
            # A writer can start or close between the sidecar check and
            # opening the snapshot. Retry even an apparent schema error.
            if before != snapshot():
                raise _StoreChanged("Store busy; retry doctor")

    def schema_status(self, *, include_imports: bool = False) -> dict:
        """Report compatibility and optionally the ledger from one read-only snapshot."""
        migrations = _load_migrations(self._migrations_dir)
        exists = self.path.exists()
        version, state = 0, "missing"
        domains, untracked = [], []
        if exists:
            attempts = 5
            for attempt in range(attempts):
                try:
                    with self._inspection() as conn:
                        conn.execute("BEGIN")
                        version, state = _schema(conn, migrations)
                        domains, untracked = [], []
                        if include_imports and version and state in {"behind", "current"}:
                            domains, untracked = _inspect_imports(conn, version)
                    break
                except _StoreChanged:
                    if attempt == attempts - 1:
                        raise
                    time.sleep(0.005)
        report = {"exists": exists, "version": version, "latest": len(migrations), "state": state}
        if include_imports:
            report["imports"] = domains
            report["untracked"] = untracked
        return report

    def make_private(self) -> None:
        """Restrict an existing database and its sidecars to the owner.

        New databases are created 0600, but one created elsewhere may not be.
        SQLite creates new sidecars with the database file's mode.
        """
        # SQLite keeps sidecars beside the resolved file, not a symlink.
        target = self.path.resolve()
        for suffix in ("", "-wal", "-shm", "-journal"):
            path = Path(f"{target}{suffix}")
            try:
                if path.stat().st_mode & 0o077:
                    os.chmod(path, 0o600)
            except FileNotFoundError:
                continue

    def backup(self, dest_path: Path | str) -> None:
        """Copy the existing database as-is without overwriting a previous backup."""
        dest = Path(dest_path)
        with self._connect(options="mode=ro") as source:
            _create_file(dest)
            try:
                with self._connect(dest) as target:
                    source.backup(target)
            except BaseException:
                dest.unlink(missing_ok=True)
                raise
