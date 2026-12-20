"""SQLite store contracts, independent of the local API and service mixins."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
import hashlib
from importlib import resources
import os
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import threading
import time
from unittest.mock import Mock, patch

import pytest

from local_preview.store import Database, MigrationError, StoreError
from local_preview.store.database import _enable_wal


ROOT = Path(__file__).resolve().parents[1]
INSERT = "INSERT INTO imports VALUES ('example', '2026-01-01', NULL, '[]', 0)"
CREATE_LEDGER = (
    "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, "
    "name TEXT NOT NULL, checksum TEXT NOT NULL, applied_at TEXT NOT NULL)"
)


@pytest.fixture
def db(tmp_path):
    return Database(tmp_path / "runtime" / "mrl.sqlite3")


def test_store_import_is_independent():
    probe = """
import sys
import local_preview.store
assert not any(name.startswith("local_preview.services") for name in sys.modules)
assert "local_preview.local_api" not in sys.modules
assert "local_api" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], cwd=ROOT, check=True)


def test_packaged_migrations_use_lf():
    directory = resources.files("local_preview.store") / "migrations"
    for file in directory.iterdir():
        if file.name.endswith(".sql"):
            assert b"\r" not in file.read_bytes(), file.name


def test_first_read_migrates_and_repeat_migration_is_inert(db):
    assert not db.path.parent.exists()
    with db.read() as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []
        rows = conn.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall()
    directory = resources.files("local_preview.store") / "migrations"
    files = sorted(
        (f for f in directory.iterdir() if f.name.endswith(".sql")), key=lambda f: f.name
    )
    assert [row[:3] for row in rows] == [
        (i, file.name, hashlib.sha256(file.read_bytes()).hexdigest())
        for i, file in enumerate(files, start=1)
    ]
    assert rows[0][1] == "0001_imports_ledger.sql"
    assert all(row[3] for row in rows)
    db.migrate()
    with db.read() as conn:
        assert conn.execute("SELECT * FROM schema_migrations ORDER BY version").fetchall() == rows


def test_jobs_migration_preserves_existing_imports(db, tmp_path):
    first = resources.files("local_preview.store") / "migrations" / "0001_imports_ledger.sql"
    (tmp_path / first.name).write_bytes(first.read_bytes())
    with Database(db.path, migrations_dir=tmp_path).transaction() as conn:
        conn.execute(INSERT)
        original = conn.execute("SELECT * FROM schema_migrations").fetchone()
    assert db.schema_status()["state"] == "behind"
    with db.read() as conn:
        assert conn.execute("SELECT * FROM schema_migrations WHERE version = 1").fetchone() == original
        assert conn.execute("SELECT domain FROM imports").fetchall() == [("example",)]
        assert conn.execute("SELECT * FROM jobs").fetchall() == []
        assert conn.execute("SELECT * FROM job_claims").fetchall() == []


def test_concurrent_first_transactions_migrate_once(db):
    start = threading.Barrier(2, timeout=5)

    def first_use():
        start.wait()
        with db.transaction() as conn:
            return conn.execute("SELECT count(*) FROM imports").fetchone()

    with patch.object(db, "migrate", wraps=db.migrate) as migrate:
        with ThreadPoolExecutor(max_workers=2) as pool:
            calls = [pool.submit(first_use) for _ in range(2)]
            assert [call.result(timeout=10) for call in calls] == [(0,), (0,)]
        with db.read():
            pass
        migrate.assert_called_once_with()


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY_RECOVERY, sqlite3.SQLITE_LOCKED_SHAREDCACHE])
def test_enable_wal_retries_extended_lock_errors(code):
    conn = Mock()
    error = sqlite3.OperationalError("locked")
    error.sqlite_errorcode = code
    cursor = Mock()
    cursor.fetchone.return_value = ("wal",)
    conn.execute.side_effect = [error, cursor]
    _enable_wal(conn)
    assert conn.execute.call_count == 2


def test_concurrent_processes_apply_each_version_once(tmp_path):
    directory = tmp_path / "migrations"
    directory.mkdir()
    (directory / "0001_create.sql").write_text("CREATE TABLE entries(value TEXT);")
    (directory / "0002_insert.sql").write_text("INSERT INTO entries VALUES ('once');")
    path = tmp_path / "store.sqlite3"
    probe = """
import sys
from local_preview.store import database

schema = database._schema
def signal_initial_version(conn, migrations):
    assert conn.execute("PRAGMA busy_timeout").fetchone() == (60000,)
    result = schema(conn, migrations)
    database._schema = schema
    print(result[0], flush=True)
    return result

database._schema = signal_initial_version
database.Database(sys.argv[1], migrations_dir=sys.argv[2], busy_timeout_ms=60000).migrate()
"""
    with ExitStack() as stack, closing(sqlite3.connect(path)) as locker:
        # Both preflight checks must see v0 before either writer can advance it.
        locker.execute("PRAGMA journal_mode = WAL")
        locker.execute("BEGIN IMMEDIATE")
        processes = [
            stack.enter_context(subprocess.Popen(
                [sys.executable, "-c", probe, str(path), str(directory)],
                cwd=ROOT, stdout=subprocess.PIPE, text=True,
            ))
            for _ in range(2)
        ]
        for process in processes:
            assert process.stdout.readline() == "0\n"
        locker.commit()
        assert [process.wait(timeout=10) for process in processes] == [0, 0]

    with closing(sqlite3.connect(path)) as conn:
        rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version").fetchall()
        assert rows == [(1,), (2,)]
        assert conn.execute("SELECT * FROM entries").fetchall() == [("once",)]


@pytest.mark.parametrize("change, message", [
    ("checksum = 'tampered'", "checksum"),
    ("version = 9999", "newer"),
])
def test_incompatible_history_refuses_migration_and_first_use(db, change, message):
    with db.transaction() as conn:
        conn.execute(f"UPDATE schema_migrations SET {change} WHERE version = 1")
        if message == "newer":
            conn.execute("PRAGMA user_version = 9999")
    with pytest.raises(MigrationError, match=message):
        db.migrate()
    with pytest.raises(StoreError, match=message):
        with Database(db.path).read():
            pytest.fail("incompatible store was opened")


def test_read_keeps_validated_schema_during_migration(tmp_path):
    (tmp_path / "0001_create.sql").write_text(
        "CREATE TABLE entries(value TEXT); INSERT INTO entries VALUES ('original');"
    )
    first = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    with first.read() as reader:
        # No caller query should be needed to pin the validated schema.
        (tmp_path / "0002_rename.sql").write_text("ALTER TABLE entries RENAME value TO label;")
        second = Database(first.path, migrations_dir=tmp_path)
        second.migrate()
        assert reader.execute("SELECT value FROM entries").fetchall() == [("original",)]
        assert reader.execute("PRAGMA user_version").fetchone() == (1,)
    with second.read() as reader:
        assert reader.execute("SELECT label FROM entries").fetchall() == [("original",)]
        assert reader.execute("PRAGMA user_version").fetchone() == (2,)


def test_read_stays_readonly_with_query_only_off(db):
    db.migrate()
    with closing(sqlite3.connect(db.path, isolation_level=None)) as writer:
        writer.execute(INSERT.replace("example", "committed"))
        assert Path(f"{db.path}-wal").stat().st_size > 0
        assert Path(f"{db.path}-shm").is_file()
        with db.read() as reader:
            assert reader.execute("SELECT domain FROM imports").fetchall() == [("committed",)]
            reader.execute("PRAGMA query_only = OFF")
            with pytest.raises(sqlite3.OperationalError, match="readonly"):
                reader.execute(INSERT)
        assert writer.execute("SELECT domain FROM imports").fetchall() == [("committed",)]


@pytest.mark.parametrize("statement", ["COMMIT", "ROLLBACK"])
def test_read_cannot_release_validated_snapshot(db, statement):
    with db.read() as reader:
        with pytest.raises(sqlite3.DatabaseError) as error:
            reader.execute(statement)
        assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
        assert reader.in_transaction


def test_migration_accepts_empty_ledger_alone(db):
    db.path.parent.mkdir()
    with closing(sqlite3.connect(db.path)) as conn:
        conn.execute(CREATE_LEDGER)
    assert db.schema_status()["state"] == "behind"
    db.migrate()
    assert db.schema_status()["state"] == "current"


@pytest.mark.parametrize("empty_ledger", [False, True])
@pytest.mark.parametrize("ddl", ["CREATE TABLE notes(body TEXT)", "CREATE VIEW notes AS SELECT 1"])
def test_migration_refuses_unrelated_database(db, ddl, empty_ledger):
    db.path.parent.mkdir()
    with closing(sqlite3.connect(db.path)) as conn:
        conn.execute(ddl)
        if empty_ledger:
            conn.execute(CREATE_LEDGER)
        mode = conn.execute("PRAGMA journal_mode").fetchone()
        objects = conn.execute("SELECT * FROM sqlite_master").fetchall()
    before = db.path.read_bytes()
    status = db.schema_status()
    with pytest.raises(MigrationError, match="mismatch"):
        db.migrate()
    assert status["state"] == "mismatch"
    assert db.path.read_bytes() == before
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone() == mode
        assert conn.execute("PRAGMA user_version").fetchone() == (0,)
        assert conn.execute("SELECT * FROM sqlite_master").fetchall() == objects


@pytest.mark.parametrize("operation", ["transaction", "read"])
def test_instance_rejects_replaced_database(db, tmp_path, operation):
    db.migrate()
    replacement = Database(tmp_path / "replacement.sqlite3")
    with replacement.transaction() as conn:
        conn.execute("UPDATE schema_migrations SET checksum = 'different' WHERE version = 1")
    replacement.path.replace(db.path)
    before = db.path.read_bytes()
    with pytest.raises(MigrationError, match="checksum"):
        with getattr(db, operation)() as conn:
            if operation == "transaction":
                conn.execute(INSERT)
    assert db.path.read_bytes() == before
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []


@pytest.mark.parametrize("operation", ["transaction", "read"])
def test_stale_instance_rejects_newer_schema(tmp_path, operation):
    (tmp_path / "0001_create.sql").write_text("CREATE TABLE entries(value TEXT);")
    first = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    first.migrate()
    (tmp_path / "0002_add.sql").write_text("ALTER TABLE entries ADD COLUMN label TEXT;")
    Database(first.path, migrations_dir=tmp_path).migrate()

    with pytest.raises(MigrationError, match="newer"):
        with getattr(first, operation)():
            pytest.fail("stale store was opened")
    with closing(sqlite3.connect(first.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (2,)


@pytest.mark.parametrize("operation", ["transaction", "read"])
def test_instance_rejects_older_user_version(db, operation):
    db.migrate()
    with closing(sqlite3.connect(db.path)) as conn:
        conn.execute("PRAGMA user_version = 0")
    with pytest.raises(MigrationError, match="older"):
        with getattr(db, operation)():
            pytest.fail("older store was opened")


@pytest.mark.parametrize("version", [0, 4])
def test_user_version_must_match_history(db, version):
    with db.transaction() as conn:
        conn.execute(f"PRAGMA user_version = {version}")
    assert db.schema_status()["state"] == "mismatch"
    with pytest.raises(MigrationError, match="mismatch"):
        db.migrate()


@pytest.mark.parametrize("change", [
    "UPDATE schema_migrations SET version = '1'",
    "UPDATE schema_migrations SET version = NULL",
    "UPDATE schema_migrations SET name = NULL",
    "UPDATE schema_migrations SET checksum = NULL",
    "UPDATE schema_migrations SET applied_at = NULL",
    "ALTER TABLE schema_migrations ADD COLUMN extra TEXT",
])
def test_malformed_history_is_a_mismatch(db, change):
    with db.transaction() as conn:
        # Preserve the correct checksum but remove type affinities and constraints.
        conn.execute("ALTER TABLE schema_migrations RENAME TO original")
        conn.execute("CREATE TABLE schema_migrations(version, name, checksum, applied_at)")
        conn.execute("INSERT INTO schema_migrations SELECT * FROM original")
        conn.execute(change)
    assert db.schema_status()["state"] == "mismatch"
    with pytest.raises(MigrationError, match="mismatch"):
        db.migrate()


@pytest.mark.parametrize("versions", [(2,), (1, 3), (1, 1)])
def test_packaged_versions_must_be_contiguous(tmp_path, versions):
    for i, version in enumerate(versions):
        (tmp_path / f"{version:04d}_test{i}.sql").write_text("SELECT 1;")
    db = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    with pytest.raises(MigrationError, match="contiguous"):
        db.migrate()
    assert not db.path.exists()


def test_failed_first_migration_rolls_back_all_ddl_and_history(tmp_path):
    script = tmp_path / "0001_first.sql"
    script.write_text("CREATE TABLE partial(x); INSERT INTO missing VALUES (1);")
    db = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    with pytest.raises(sqlite3.OperationalError, match="missing"):
        with db.read():
            pytest.fail("migration failed to stop first use")
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall() == []
    script.write_text("CREATE TABLE complete(x);")
    with db.read() as conn:
        assert conn.execute("SELECT * FROM complete").fetchall() == []


def test_migration_cannot_commit_partial_changes(tmp_path):
    script = tmp_path / "0001_bad.sql"
    script.write_text("CREATE TABLE partial(x); COMMIT; SELECT * FROM missing;")
    db = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    with pytest.raises(MigrationError, match="transaction"):
        db.migrate()
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall() == []


def test_migration_boundaries_and_complete_statements(tmp_path):
    (tmp_path / "0001_first.sql").write_text("""
        CREATE TABLE events(x); CREATE TABLE log(x);
        CREATE TRIGGER record AFTER INSERT ON events BEGIN
            INSERT INTO log VALUES ('first;second');
            INSERT INTO log VALUES (new.x);
        END;
        INSERT INTO events VALUES ('committed'); -- end of migration
    """)
    (tmp_path / "0002_fail.sql").write_text("""
        INSERT INTO events VALUES ('rolled back');
        CREATE TABLE partial(x);
        INSERT INTO missing VALUES (1);
    """)
    db = Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)
    with pytest.raises(sqlite3.OperationalError, match="missing"):
        db.migrate()
    with closing(sqlite3.connect(db.path)) as conn:
        assert conn.execute("SELECT * FROM log ORDER BY rowid").fetchall() == [
            ("first;second",), ("committed",),
        ]
        assert conn.execute("SELECT version FROM schema_migrations").fetchall() == [(1,)]
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'partial'").fetchall()
    assert db.schema_status() == {"exists": True, "version": 1, "latest": 2, "state": "behind"}


@pytest.fixture
def parent_child_db(tmp_path):
    (tmp_path / "0001_create.sql").write_text("""
        CREATE TABLE parent(id INTEGER PRIMARY KEY);
        CREATE TABLE child(parent_id INTEGER REFERENCES parent(id) ON DELETE CASCADE);
        INSERT INTO parent VALUES (1);
        INSERT INTO child VALUES (1);
    """)
    return Database(tmp_path / "store.sqlite3", migrations_dir=tmp_path)


def test_rebuild_parent_preserves_children(parent_child_db, tmp_path):
    (tmp_path / "0002_rebuild.sql").write_text("""
        CREATE TABLE replacement(id INTEGER PRIMARY KEY, label TEXT);
        INSERT INTO replacement(id) SELECT id FROM parent;
        DROP TABLE parent;
        ALTER TABLE replacement RENAME TO parent;
    """)
    with parent_child_db.read() as conn:
        assert conn.execute("SELECT * FROM child").fetchall() == [(1,)]
        assert conn.execute("PRAGMA foreign_key_check").fetchall() == []


def test_migration_with_dangling_reference_rolls_back(parent_child_db, tmp_path):
    (tmp_path / "0002_invalid.sql").write_text("INSERT INTO child VALUES (2);")
    with pytest.raises(MigrationError, match="foreign key"):
        parent_child_db.migrate()
    with closing(sqlite3.connect(parent_child_db.path)) as conn:
        assert conn.execute("SELECT * FROM child").fetchall() == [(1,)]
        assert conn.execute("SELECT version FROM schema_migrations").fetchall() == [(1,)]
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)


def test_existing_foreign_key_violation_blocks_migration(parent_child_db, tmp_path):
    parent_child_db.migrate()
    with closing(sqlite3.connect(parent_child_db.path, isolation_level=None)) as conn:
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("INSERT INTO child VALUES (2)")
    (tmp_path / "0002_unrelated.sql").write_text("CREATE TABLE unrelated(x);")
    with pytest.raises(MigrationError, match="foreign key"):
        parent_child_db.migrate()
    with closing(sqlite3.connect(parent_child_db.path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone() == (1,)
        assert not conn.execute("SELECT 1 FROM sqlite_master WHERE name = 'unrelated'").fetchall()


@pytest.mark.parametrize("operation", ["read", "transaction"])
def test_connection_settings_and_lifetime(db, operation):
    with getattr(db, operation)() as conn:
        assert conn.isolation_level is None
        assert conn.in_transaction
        assert conn.execute("PRAGMA query_only").fetchone() == (int(operation == "read"),)
        assert conn.execute("PRAGMA journal_mode").fetchone() == ("wal",)
        assert conn.execute("PRAGMA foreign_keys").fetchone() == (1,)
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)
        assert conn.execute("PRAGMA synchronous").fetchone() == (1,)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")


def test_best_effort_transaction_does_not_change_default_timeout(db):
    with db.transaction(wait=False) as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (0,)
    with db.transaction() as conn:
        assert conn.execute("PRAGMA busy_timeout").fetchone() == (5000,)


def test_transaction_commits_and_rolls_back_on_base_exception(db):
    with db.transaction() as conn:
        conn.execute(INSERT)
    with pytest.raises(KeyboardInterrupt):
        with db.transaction() as conn:
            conn.execute("DELETE FROM imports")
            raise KeyboardInterrupt
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")
    with db.read() as conn:
        assert conn.execute("SELECT domain FROM imports").fetchall() == [("example",)]
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM imports")


def test_import_requires_domain(db):
    with db.transaction() as conn, pytest.raises(sqlite3.IntegrityError, match="domain"):
        conn.execute("""
            INSERT INTO imports(imported_at, source_files, row_count)
            VALUES ('2026-01-01', '[]', 0)
        """)


@pytest.mark.parametrize("operation", ["executescript", "COMMIT", "ROLLBACK"])
def test_body_cannot_end_transaction(db, operation):
    with pytest.raises(sqlite3.DatabaseError) as error:
        with db.transaction() as conn:
            conn.execute(INSERT)
            if operation == "executescript":
                conn.executescript("UPDATE imports SET row_count = 1;")
            else:
                conn.execute(operation)
    assert error.value.sqlite_errorcode == sqlite3.SQLITE_AUTH
    with db.read() as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []


@pytest.mark.parametrize("continue_writing", [False, True])
def test_caught_automatic_rollback_aborts_transaction(db, continue_writing):
    with pytest.raises(StoreError, match="rolled back"):
        with db.transaction() as conn:
            conn.execute(INSERT)
            with pytest.raises(sqlite3.IntegrityError):
                conn.execute(INSERT.replace("INSERT", "INSERT OR ROLLBACK"))
            if continue_writing:
                # Reuse the exact SQL to exercise SQLite's prepared statement cache.
                conn.execute(INSERT)
    with db.read() as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []


def test_savepoint_can_roll_back_part_of_transaction(db):
    with db.transaction() as conn:
        conn.execute(INSERT)
        conn.execute("SAVEPOINT part")
        conn.execute("DELETE FROM imports")
        conn.execute("ROLLBACK TO part")
        conn.execute("RELEASE part")
    with db.read() as conn:
        assert conn.execute("SELECT domain FROM imports").fetchall() == [("example",)]


def test_nested_transaction_is_rejected_before_taking_a_second_lock(db):
    with db.transaction() as conn:
        with pytest.raises(StoreError, match="Nested"):
            with db.transaction():
                pytest.fail("nested transaction started")
        conn.execute(INSERT)
    with db.transaction() as conn:
        assert conn.execute("SELECT count(*) FROM imports").fetchone() == (1,)


def test_transaction_guard_spans_instances_and_reads_are_isolated(db, tmp_path):
    other = Database(tmp_path / "other.sqlite3")
    other.migrate()
    with db.transaction() as writer:
        writer.execute(INSERT)
        with pytest.raises(StoreError, match="Nested"):
            with other.transaction():
                pytest.fail("nested transaction started on another store")
        with db.read() as reader:
            assert reader.execute("SELECT * FROM imports").fetchall() == []


def test_first_read_of_current_schema_can_run_during_a_write(db):
    db.migrate()
    with closing(sqlite3.connect(db.path, isolation_level=None)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        writer.execute(INSERT)
        with Database(db.path).read() as reader:
            assert reader.execute("SELECT count(*) FROM imports").fetchone() == (0,)


def test_concurrent_writers_serialize_read_modify_write(db):
    with db.transaction() as conn:
        conn.execute(INSERT)
    start = threading.Barrier(2, timeout=5)

    def update():
        start.wait()
        with db.transaction() as conn:
            count = conn.execute("SELECT row_count FROM imports").fetchone()[0]
            time.sleep(0.05)
            conn.execute("UPDATE imports SET row_count = ?", (count + 1,))
            return count

    with ThreadPoolExecutor(max_workers=2) as pool:
        writes = [pool.submit(update) for _ in range(2)]
        assert sorted(write.result(timeout=10) for write in writes) == [0, 1]
    with db.read() as conn:
        assert conn.execute("SELECT row_count FROM imports").fetchone() == (2,)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_private_database_and_sidecars(db):
    with db.transaction() as conn:
        conn.execute(INSERT)
        for suffix in ("", "-wal", "-shm"):
            path = Path(f"{db.path}{suffix}")
            assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_backup_copies_committed_rows_and_refuses_overwrite(db, tmp_path):
    dest = tmp_path / "backups" / "copy.sqlite3"
    with db.transaction() as conn:
        conn.execute(INSERT)
    with db.read() as conn:
        expected = conn.execute("SELECT * FROM imports").fetchall()
        db.backup(dest)
    if os.name == "posix":
        assert stat.S_IMODE(dest.stat().st_mode) == 0o600
    with db.transaction() as conn:
        conn.execute("DELETE FROM imports")
    with pytest.raises(FileExistsError):
        db.backup(dest)
    with closing(sqlite3.connect(dest)) as copy:
        assert copy.execute("SELECT * FROM imports").fetchall() == expected
        assert copy.execute("PRAGMA integrity_check").fetchone() == ("ok",)


def test_schema_status_missing_does_not_create_parent(db):
    assert db.schema_status() == {"exists": False, "version": 0, "latest": 3, "state": "missing"}
    assert not db.path.exists()
    assert not db.path.parent.exists()


@pytest.mark.parametrize("state, version", [
    ("behind", 0), ("current", 3), ("newer", 9999), ("mismatch", 3),
])
def test_schema_status_does_not_change_files(tmp_path, state, version):
    db = Database(tmp_path / "a space & #?.sqlite3")
    if state == "behind":
        db.path.touch()
    else:
        with db.transaction() as conn:
            if state == "newer":
                conn.execute("UPDATE schema_migrations SET version = 9999 WHERE version = 3")
                conn.execute("PRAGMA user_version = 9999")
            elif state == "mismatch":
                conn.execute("UPDATE schema_migrations SET checksum = 'tampered'")
    before = db.path.read_bytes()
    assert db.schema_status() == {"exists": True, "version": version, "latest": 3, "state": state}
    assert list(tmp_path.iterdir()) == [db.path]
    assert db.path.read_bytes() == before


def test_schema_status_sees_committed_wal(db):
    db.migrate()
    with closing(sqlite3.connect(db.path, isolation_level=None)) as conn:
        conn.execute("UPDATE schema_migrations SET checksum = 'tampered'")
        assert db.schema_status()["state"] == "mismatch"


def test_schema_status_does_not_rebuild_missing_shared_memory(db):
    db.migrate()
    Path(f"{db.path}-wal").touch()
    with pytest.raises(StoreError, match="recovery"):
        db.schema_status()
    assert not Path(f"{db.path}-shm").exists()


def test_read_without_migration_requires_existing_valid_schema(db):
    with pytest.raises(sqlite3.OperationalError):
        with db.read(migrate=False):
            pytest.fail("opened missing database")
    assert not db.path.parent.exists()
    with db.transaction() as conn:
        conn.execute("UPDATE schema_migrations SET checksum = 'tampered' WHERE version = 1")
    with pytest.raises(MigrationError, match="checksum"):
        with db.read(migrate=False):
            pytest.fail("opened tampered database")
