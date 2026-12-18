"""Job snapshot and single-flight guarantees."""

import json
import multiprocessing
import stat
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from unittest.mock import MagicMock, Mock

import pytest

from local_preview import job_store
from local_preview.job_store import InMemoryJobStore, JobBusyError, SqliteJobStore
from local_preview.runtime_paths import RuntimePaths
from local_preview.store import Database
from local_preview.store.owners import JobOwner


@dataclass
class Job:
    job_id: str
    created_at: str = "2026-01-01"
    updated_at: str = "2026-01-01"
    status: str = "queued"


def _sqlite_store(paths, *, kind="test", job_type=Job, **kwargs):
    return SqliteJobStore(
        Database(paths.database_file), kind=kind, job_type=job_type,
        owner=JobOwner(paths.job_owners_dir), **kwargs,
    )


@pytest.fixture
def paths(tmp_path):
    return RuntimePaths.for_data_dir(tmp_path)


@pytest.fixture(params=["memory", "sqlite"])
def make_store(request, paths):
    def create(*, kind="test", job_type=Job, **kwargs):
        if request.param == "memory":
            return InMemoryJobStore(**kwargs)
        return _sqlite_store(paths, kind=kind, job_type=job_type, **kwargs)

    return create


@pytest.fixture
def store(make_store):
    return make_store()


def _is_active(job):
    return job.status in {"queued", "running"}


def test_get_and_list_newest_first(store):
    oldest = Job("first")
    newest = Job("last", created_at="2026-01-03")
    middle = Job("middle", created_at="2026-01-02")
    for job in (oldest, newest, middle):
        store.put(job)

    assert store.get("missing") is None
    assert store.get("middle") == middle
    assert store.list() == [newest, middle, oldest]


def test_update_preserves_earlier_snapshot(store):
    store.put(Job("one"))
    before = store.get("one")
    after = store.update("one", status="running")

    assert after == store.get("one")
    assert after is not before
    assert before == Job("one")
    assert after.status == "running"
    assert after.updated_at != before.updated_at


def test_invalid_updates_leave_store_unchanged(store):
    store.put(Job("one"))
    with pytest.raises(KeyError):
        store.update("missing", status="running")
    with pytest.raises(TypeError):
        store.update("one", unknown_field="running")
    assert store.list() == [Job("one")]


def test_busy_claim_skips_builder_and_reports_latest_snapshot(store):
    store.claim_active(lambda: Job("one"), is_active=_is_active)
    running = store.update("one", status="running")
    build = Mock()
    with pytest.raises(JobBusyError) as error:
        store.claim_active(build, is_active=_is_active)
    assert error.value.active_job == running
    build.assert_not_called()


def test_finished_job_allows_new_claim_and_late_release_is_harmless(store):
    store.claim_active(lambda: Job("one"), is_active=_is_active)
    store.update("one", status="completed")
    second = store.claim_active(lambda: Job("two"), is_active=_is_active)
    store.release_active("one")
    with pytest.raises(JobBusyError) as error:
        store.claim_active(lambda: Job("three"), is_active=_is_active)
    assert error.value.active_job == second

    store.release_active("two")
    third = store.claim_active(lambda: Job("three"), is_active=_is_active)
    assert store.get("three") == third


def test_two_threads_only_one_claims_active(store):
    start = threading.Barrier(2, timeout=5)

    def claim(job_id):
        start.wait()
        try:
            return store.claim_active(lambda: Job(job_id), is_active=_is_active)
        except JobBusyError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["one", "two"]))
    assert results.count(None) == 1
    assert store.list() == [job for job in results if job is not None]


def test_all_operations_use_injected_lock():
    lock = MagicMock()
    store = InMemoryJobStore(lock=lock)
    store.put(Job("one"))
    store.get("one")
    store.list()
    store.update("one", status="completed")
    store.claim_active(lambda: Job("two"), is_active=_is_active)
    store.release_active("two")
    assert lock.__enter__.call_count == lock.__exit__.call_count == 6


def test_update_uses_injected_clock(make_store):
    store = make_store(clock=lambda: "2026-02-02T00:00:00+00:00")
    store.put(Job("one"))
    assert store.update("one", status="running").updated_at == "2026-02-02T00:00:00+00:00"


def test_job_store_does_not_import_the_service_layer():
    import subprocess
    import sys
    from pathlib import Path

    code = (
        "import sys; import local_preview.job_store; "
        "bad = sorted(m for m in sys.modules if m.startswith('local_preview.services')); "
        "assert not bad, bad"
    )
    subprocess.run(
        [sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[1], check=True
    )


def test_ties_keep_insertion_order_even_after_replacement(store):
    store.put(Job("z"))
    store.put(Job("a"))
    store.put(Job("z", status="running"))
    assert store.list() == [Job("z", status="running"), Job("a")]


def _eval_job(job_id):
    from local_preview.eval_generator import EvalGeneratorJob

    return EvalGeneratorJob(
        job_id=job_id, video_ids=["a", "b"], status="queued", step="queued",
        error_code=None, error_message=None, draft_id=None,
        created_at="2026-01-01", updated_at="2026-01-01",
    )


def _real_jobs():
    from local_preview.audio_ingest import IngestJob
    from local_preview.services.ocr import LocalVideoOCRJob

    return {
        "ingest": IngestJob(
            job_id="audio", video_id="pod", url="", language="ja", mode="local_file",
            status="running", attempts=1, error_code=None, error_message=None,
            created_at="2026-01-01", updated_at="2026-01-01",
            progress=0.4, transcription_seconds=2.75, source_type="local_audio",
        ),
        "ocr": LocalVideoOCRJob(
            job_id="ocr", video_id="abc", video_path="字幕.mp4", interval_sec=5,
            status="queued", step="queued", frame_count=0, ocr_count=0, vector_count=0,
            error_code=None, error_message=None, created_at="2026-01-01", updated_at="2026-01-01",
        ),
        "eval_generator": _eval_job("eval"),
    }


def test_real_jobs_round_trip(make_store):
    for kind, job in _real_jobs().items():
        store = make_store(kind=kind, job_type=type(job))
        assert store.put(job) == job
        assert store.get(job.job_id) == job
        assert store.list() == [job]


def test_fresh_instance_lists_own_running_jobs_and_isolates_kinds(paths):
    jobs = _real_jobs()
    for kind, job in jobs.items():
        _sqlite_store(paths, kind=kind, job_type=type(job)).put(job)
    for kind, job in jobs.items():
        reopened = _sqlite_store(paths, kind=kind, job_type=type(job))
        assert reopened.list() == [job]
        assert reopened.get("audio" if kind == "ocr" else "ocr") is None
    with Database(paths.database_file).read() as conn:
        owners = conn.execute("SELECT DISTINCT owner FROM jobs").fetchall()
    assert owners == [(JobOwner(paths.job_owners_dir).id,)]
    assert uuid.UUID(owners[0][0]).version == 4


def test_payload_schema_evolution(paths):
    store = _sqlite_store(paths)
    store.put(Job("saved"))
    db = Database(paths.database_file)
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET payload = ?", (json.dumps({"job_id": "saved", "old": 1}),))
    assert store.get("saved") == Job("saved")
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET payload = '{}'")
    with pytest.raises(ValueError, match="Job.*job_id"):
        store.get("saved")
    assert store.list() == []


def test_retention_preserves_claim_and_active_jobs(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 4)
    store = _sqlite_store(paths, clock=lambda: "2026-01-01")
    other = _sqlite_store(paths, kind="other")
    other.put(Job("separate", status="completed"))
    store.claim_active(lambda: Job("claimed"), is_active=_is_active)
    store.update("claimed", status="completed")
    store.put(Job("queued"))
    store.put(Job("running", status="running"))
    store.put(Job("new", status="completed", created_at="2026-02-01", updated_at="2026-02-01"))
    store.put(Job("old", status="failed", created_at="2026-01-02", updated_at="2026-01-02"))
    assert [job.job_id for job in store.list()] == ["new", "claimed", "queued", "running"]
    store.claim_active(lambda: Job("next"), is_active=_is_active)
    assert [job.job_id for job in store.list()] == ["new", "queued", "running", "next"]
    assert other.list() == [Job("separate", status="completed")]


def _claim_in_child(paths, job_id, pipe):
    job = _eval_job(job_id)
    store = _sqlite_store(paths, kind="eval_generator", job_type=type(job))
    store.list()
    pipe.send("ready")
    while (command := pipe.recv()) != "exit":
        if command in {"finish", "release"}:
            store.update(job_id, status="completed")
            if command == "release":
                store.release_active(job_id)
            pipe.send("finished")
            continue

        def build():
            if command == "hold":
                pipe.send("building")
                assert pipe.recv() == "commit"
            return replace(job, status="running")

        if command == "contend":
            # Signal from inside SQLite as the second BEGIN IMMEDIATE starts.
            connect = store._database._connect

            @contextmanager
            def traced_connect(**kwargs):
                with connect(**kwargs) as conn:
                    conn.set_trace_callback(
                        lambda sql: pipe.send("begin") if sql == "BEGIN IMMEDIATE" else None
                    )
                    yield conn

            store._database._connect = traced_connect
        try:
            store.claim_active(build, is_active=_is_active)
        except JobBusyError as exc:
            pipe.send(("busy", exc.active_job.job_id))
        else:
            pipe.send(("won", job_id))
        finally:
            if command == "contend":
                store._database._connect = connect


@contextmanager
def _contender(paths, job_id):
    ctx = multiprocessing.get_context("spawn")
    parent, child = ctx.Pipe()
    process = ctx.Process(target=_claim_in_child, args=(paths, job_id, child))
    process.start()
    child.close()
    try:
        assert parent.poll(15) and parent.recv() == "ready"
        yield parent
    finally:
        parent.close()
        process.join(timeout=10)
        if process.is_alive():
            process.kill()
            process.join()
    assert process.exitcode == 0


def test_two_processes_only_one_claims_active(paths):
    with _contender(paths, "one") as first, _contender(paths, "two") as second:
        first.send("hold")
        assert first.poll(10) and first.recv() == "building"
        second.send("contend")
        assert second.poll(10) and second.recv() == "begin"
        first.send("commit")
        assert first.poll(10) and first.recv() == ("won", "one")
        assert second.poll(10) and second.recv() == ("busy", "one")
        first.send("finish")
        assert first.poll(10) and first.recv() == "finished"
        second.send("claim")
        assert second.poll(10) and second.recv() == ("won", "two")
        second.send("exit")
        first.send("exit")


def test_live_then_dead_owner_recovery(paths):
    db = Database(paths.database_file)
    job = _eval_job("child")
    with _contender(paths, job.job_id) as pipe:
        pipe.send("claim")
        assert pipe.poll(10) and pipe.recv() == ("won", job.job_id)
        with db.read() as conn:
            owner, = conn.execute("SELECT owner FROM jobs").fetchone()
        assert owner != JobOwner(paths.job_owners_dir).id
        lock = paths.job_owners_dir / f"{owner}.lock"
        assert stat.S_IMODE(paths.job_owners_dir.stat().st_mode) == 0o700
        assert stat.S_IMODE(lock.stat().st_mode) == 0o600
        observer = _sqlite_store(paths, kind="eval_generator", job_type=type(job))
        running = observer.get(job.job_id)
        assert running.status == "running"
        with pytest.raises(JobBusyError):
            observer.claim_active(lambda: _eval_job("other"), is_active=_is_active)
        pipe.send("exit")

    assert lock.exists()
    assert observer.get(job.job_id) == running  # Still inside the read interval.
    # Even a store for a different kind recovers every interrupted job.
    assert _sqlite_store(paths, clock=lambda: "now").list() == []
    assert not lock.exists()
    assert observer.get(job.job_id) == replace(
        running, status="failed", step="interrupted", error_code="JOB_INTERRUPTED",
        error_message="The process running this job stopped before it finished.",
        updated_at="now", completed_at="now",
    )
    with db.read() as conn:
        assert conn.execute("SELECT * FROM job_claims").fetchall() == []
        assert conn.execute("SELECT status, updated_at FROM jobs").fetchone() == ("failed", "now")


def test_missing_lock_recovers_only_unfinished_jobs(paths):
    jobs = _real_jobs()
    for kind, job in jobs.items():
        _sqlite_store(paths, kind=kind, job_type=type(job)).put(job)
    _sqlite_store(paths).put(Job("done", status="completed"))
    db = Database(paths.database_file)
    with db.transaction() as conn:
        conn.execute("UPDATE jobs SET owner = ?", (str(uuid.uuid4()),))
    assert _sqlite_store(paths, clock=lambda: "now").list() == [Job("done", status="completed")]
    for kind, job in jobs.items():
        recovered = _sqlite_store(paths, kind=kind, job_type=type(job)).get(job.job_id)
        assert recovered.status == "failed"
        assert recovered.step == "interrupted"
        assert recovered.error_code == "JOB_INTERRUPTED"
        assert recovered.updated_at == "now"
        assert asdict(recovered).keys() == asdict(job).keys()


def test_warm_store_reclaims_exited_child_immediately(paths):
    store = _sqlite_store(paths, kind="eval_generator", job_type=type(_eval_job("child")))
    assert store.list() == []
    with _contender(paths, "child") as pipe:
        pipe.send("claim")
        assert pipe.poll(10) and pipe.recv() == ("won", "child")
        pipe.send("exit")
    new = store.claim_active(lambda: _eval_job("new"), is_active=_is_active)
    assert store.get("child").error_code == "JOB_INTERRUPTED"
    assert store.get("new") == new


@pytest.mark.parametrize("read", ["list", "get"])
def test_warm_store_recovers_after_interval(paths, monkeypatch, read):
    store = _sqlite_store(paths, kind="eval_generator", job_type=type(_eval_job("child")))
    with _contender(paths, "child") as pipe:
        pipe.send("claim")
        assert pipe.poll(10) and pipe.recv() == ("won", "child")
        running = store.get("child")
        pipe.send("exit")
    assert store.list() == [running]
    assert store.get("child") == running
    monkeypatch.setattr(job_store, "RECOVERY_INTERVAL_SECONDS", 0, raising=False)
    recovered = store.list()[0] if read == "list" else store.get("child")
    assert recovered.error_code == "JOB_INTERRUPTED"


def test_bad_owner_lock_is_skipped_and_warned_once(paths, monkeypatch, caplog):
    writer = _sqlite_store(paths)
    writer.claim_active(lambda: Job("blocked"), is_active=_is_active)
    owner = str(uuid.uuid4())
    lock = paths.job_owners_dir / f"{owner}.lock"
    lock.mkdir()
    with Database(paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET owner = ?", (owner,))
    monkeypatch.setattr(job_store, "RECOVERY_INTERVAL_SECONDS", 0, raising=False)
    reader = _sqlite_store(paths)
    assert reader.list() == [Job("blocked")]
    with pytest.raises(JobBusyError):
        reader.claim_active(lambda: Job("other"), is_active=_is_active)
    reader.put(Job("good"))
    assert reader.list() == [Job("blocked"), Job("good")]
    assert reader.get("good") == Job("good")
    assert lock.is_dir()
    assert sum(owner in record.message for record in caplog.records) == 1


@pytest.mark.parametrize("dead", [False, True])
def test_corrupt_payload_isolated(paths, caplog, dead):
    writer = _sqlite_store(paths)
    writer.put(Job("broken"))
    writer.put(Job("good"))
    with Database(paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET payload = '{' WHERE job_id = 'broken'")
        if dead:
            conn.execute("UPDATE jobs SET owner = ?", (str(uuid.uuid4()),))
    reader = _sqlite_store(paths)
    assert [job.job_id for job in reader.list()] == ["good"]
    assert "broken" in caplog.text
    reader.put(Job("new"))
    assert reader.get("new") == Job("new")
    assert reader.get("good").status == ("failed" if dead else "queued")
    with pytest.raises(ValueError, match="broken"):
        reader.get("broken")


def test_retention_uses_last_update(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 1)
    store = _sqlite_store(paths, clock=lambda: "2026-03-01")
    store.put(Job("long"))
    finished = store.update("long", status="completed")
    store.put(Job("short", created_at="2026-02-01", updated_at="2026-02-01", status="completed"))
    assert store.list() == [finished]


def test_terminal_update_prunes_overflow(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 1)
    store = _sqlite_store(paths)
    store.put(Job("one"))
    store.put(Job("two"))
    store.update("two", status="running")
    assert len(store.list()) == 2
    store.update("one", status="failed")
    assert [job.job_id for job in store.list()] == ["two"]


def test_release_prunes_former_claim(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 1)
    store = _sqlite_store(paths)
    store.claim_active(lambda: Job("one"), is_active=_is_active)
    store.update("one", status="completed")
    store.put(Job("two"))
    assert len(store.list()) == 2
    store.release_active("one")
    assert store.list() == [Job("two")]


def test_recovery_prunes_each_interrupted_kind(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 1)
    writer = _sqlite_store(paths)
    writer.put(Job("dead"))
    writer.put(Job("live"))
    with Database(paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET owner = ? WHERE job_id = 'dead'", (str(uuid.uuid4()),))
    _sqlite_store(paths, kind="other").list()
    assert writer.list() == [Job("live")]


def test_sweep_keeps_live_and_removes_exited_owner(paths):
    with _contender(paths, "child") as pipe:
        pipe.send("claim")
        assert pipe.poll(10) and pipe.recv() == ("won", "child")
        pipe.send("release")
        assert pipe.poll(10) and pipe.recv() == "finished"
        lock, = paths.job_owners_dir.glob("*.lock")
        _sqlite_store(paths).list()
        assert lock.exists()
        pipe.send("exit")
    assert lock.exists()
    _sqlite_store(paths).list()
    assert not lock.exists()


def test_interrupted_ocr_sets_completed_at(paths):
    job = _real_jobs()["ocr"]
    store = _sqlite_store(paths, kind="ocr", job_type=type(job))
    store.put(job)
    with Database(paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET owner = ?", (str(uuid.uuid4()),))
    _sqlite_store(paths, clock=lambda: "now").list()
    assert store.get(job.job_id).completed_at == "now"


def test_owner_reopens_lock_swept_before_first_flock(paths, monkeypatch):
    import fcntl

    owner = JobOwner(paths.job_owners_dir)
    path = paths.job_owners_dir / f"{owner.id}.lock"
    flock = fcntl.flock

    def sweep_before_lock(fd, operation):
        monkeypatch.setattr(fcntl, "flock", flock)
        with path.open("r+") as sweep:
            flock(sweep, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path.unlink()
        flock(fd, operation)

    monkeypatch.setattr(fcntl, "flock", sweep_before_lock)
    owner.hold()
    with path.open("r+") as probe, pytest.raises(BlockingIOError):
        flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_probe_does_not_unlink_replacement(paths):
    owner = JobOwner(paths.job_owners_dir)
    paths.job_owners_dir.mkdir(parents=True)
    foreign = str(uuid.uuid4())
    path = paths.job_owners_dir / f"{foreign}.lock"
    path.touch()
    with owner.check_dead(foreign) as dead:
        assert dead
        path.unlink()
        path.touch()
    assert path.exists()


@contextmanager
def _write_lock(paths):
    import sqlite3
    from contextlib import closing

    # An independent writer, outside Database's per-thread transaction guard.
    with closing(sqlite3.connect(paths.database_file)) as writer:
        writer.execute("BEGIN IMMEDIATE")
        yield writer


def _running_store(paths, job, *, kind="test"):
    store = SqliteJobStore(
        Database(paths.database_file, busy_timeout_ms=20),
        kind=kind, job_type=type(job), owner=JobOwner(paths.job_owners_dir),
    )
    store.put(job)
    return store


def test_list_retries_parked_completion(paths, caplog):
    store = _running_store(paths, Job("slow", status="running"))
    with _write_lock(paths) as writer:
        job_store.record_job_result(store.update, "slow", status="completed")
        failures = [str(record.exc_info[1]) for record in caplog.records if record.exc_info]
        assert failures == ["database is locked"] * 2
        assert writer.execute("SELECT status FROM jobs").fetchone() == ("running",)
        assert store.list()[0].status == "running"  # A failed flush keeps the result.
    assert store.list()[0].status == "completed"


def test_podcast_outcome_retries_parked_completion(paths):
    from local_preview.subscription_ingest import podcast_job_outcome
    from multilingual.source_model import make_rss_source_id

    job = _real_jobs()["ingest"]
    store = _running_store(paths, job, kind="ingest")
    feed = "https://example.org/feed"
    source_id = make_rss_source_id(feed, "episode")

    def update(job_id, **changes):
        store.update(job_id, **changes)

    with _write_lock(paths):
        job_store.record_job_result(
            update, job.job_id, status="completed", audio_duration_seconds=42,
        )
    outcome = podcast_job_outcome(
        {"url": feed, "min_duration_s": 0}, {"external_id": "episode", "published_at": None},
        job.job_id, library=Mock(videos={source_id: {"source": {}}}),
        write_lock=threading.Lock(), get_job=store.get,
    )
    assert outcome == {
        "status": "ingested", "source_id": source_id, "duration_seconds": 42, "reason": None,
    }


def test_other_kind_recovery_flushes_latest_result(paths):
    job = _real_jobs()["ingest"]
    store = _running_store(paths, job, kind="ingest")
    with _write_lock(paths):
        job_store.record_job_result(store.update, job.job_id, status="failed", error_code="OLD")
        job_store.record_job_result(store.update, job.job_id, status="completed", progress=1.0)
    assert _sqlite_store(paths, kind="other").list() == []
    # Inspect directly so another store operation cannot mask a missed flush.
    with Database(paths.database_file).read() as conn:
        status, payload = conn.execute("SELECT status, payload FROM jobs").fetchone()
    assert status == "completed"
    assert json.loads(payload)["progress"] == 1.0
    assert json.loads(payload)["error_code"] is None


def test_owner_retries_while_sweep_holds_lock(paths, monkeypatch):
    import fcntl

    owner = JobOwner(paths.job_owners_dir)
    path = paths.job_owners_dir / f"{owner.id}.lock"
    path.parent.mkdir(parents=True)
    path.touch()
    blocked = threading.Event()
    flock = fcntl.flock

    def signal_contention(fd, operation):
        try:
            flock(fd, operation)
        except BlockingIOError:
            blocked.set()
            raise

    with ThreadPoolExecutor(max_workers=1) as pool:
        with owner.check_dead(owner.id) as acquired:
            assert acquired
            monkeypatch.setattr(fcntl, "flock", signal_contention)
            future = pool.submit(owner.hold)
            assert blocked.wait(5)
        # The sweep unlinked the file before dropping the lock.
        future.result(timeout=5)
    with path.open("r+") as probe, pytest.raises(BlockingIOError):
        flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_memory_jobs_without_posix_locks(tmp_path):
    import subprocess
    import sys
    from pathlib import Path

    code = """
import os, sys, tempfile
from pathlib import Path
sys.modules["fcntl"] = None
if hasattr(os, "register_at_fork"):
    del os.register_at_fork
from local_preview.job_store import InMemoryJobStore, SqliteJobStore
from local_preview.eval_generator import EvalGeneratorJob, EvalGeneratorService
from local_preview.store import Database, StoreError
from local_preview.store.owners import JobOwner

root = Path(sys.argv[1])
service = EvalGeneratorService(root_dir=root, runtime_dir=root, video_getter=lambda _: None)
assert isinstance(service.job_store, InMemoryJobStore)
job = EvalGeneratorJob("one", [], "queued", "queued", None, None, None, "now", "now")
service.job_store.put(job)
service.job_store.update("one", status="completed")
assert service.get_job("one")["status"] == "completed"
store = SqliteJobStore(Database(root / "db"), kind="eval", job_type=type(job),
                       owner=JobOwner(root / "owners"))
try:
    store.put(job)
except StoreError as exc:
    assert "job ownership needs POSIX file locks" in str(exc)
else:
    raise AssertionError("ownership needs a lock")
"""
    subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)], cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def _corrupt_eval_claim(paths, *, status="running", dead=False):
    store = _sqlite_store(paths, kind="eval_generator", job_type=type(_eval_job("old")))
    store.claim_active(lambda: _eval_job("old"), is_active=_is_active)
    with Database(paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET payload = '{', status = ?", (status,))
        if dead:
            conn.execute("UPDATE jobs SET owner = ?", (str(uuid.uuid4()),))
    return store  # Already warm, so claim_active must resolve the claim itself.


def test_terminal_corrupt_claim_is_replaced(paths):
    store = _corrupt_eval_claim(paths, status="completed")
    new = store.claim_active(lambda: _eval_job("new"), is_active=_is_active)
    assert store.get("new") == new
    with Database(paths.database_file).read() as conn:
        assert conn.execute("SELECT status FROM jobs WHERE job_id = 'old'").fetchone() == ("completed",)
        assert conn.execute("SELECT job_id FROM job_claims").fetchall() == [("new",)]


def test_dead_corrupt_claim_is_recovered(paths, caplog):
    store = _corrupt_eval_claim(paths, dead=True)
    new = store.claim_active(lambda: _eval_job("new"), is_active=_is_active)
    assert store.get("new") == new
    assert "old" in caplog.text
    with Database(paths.database_file).read() as conn:
        assert conn.execute("SELECT status, payload FROM jobs WHERE job_id = 'old'").fetchone() == (
            "failed", "{",
        )
        assert conn.execute("SELECT job_id FROM job_claims").fetchall() == [("new",)]


def test_live_corrupt_claim_keeps_generator_busy(paths, caplog):
    from local_preview.eval_generator import EvalGeneratorError, EvalGeneratorService

    store = _corrupt_eval_claim(paths)
    service = EvalGeneratorService(
        root_dir=paths.data_dir, runtime_dir=paths.runtime_dir,
        video_getter=lambda _: {"chunks": ["text"]}, job_store=store,
    )
    service.capabilities = Mock(return_value={"available": True, "authenticated": True})
    with pytest.raises(EvalGeneratorError) as error:
        service.start_job(["video"])
    assert (error.value.code, error.value.status) == ("GENERATOR_BUSY", 409)
    assert isinstance(error.value.__cause__, JobBusyError)
    assert "old" in caplog.text
    with Database(paths.database_file).read() as conn:
        assert conn.execute("SELECT job_id FROM job_claims").fetchall() == [("old",)]


def test_owner_reports_persistent_contention(paths):
    from time import monotonic
    from local_preview.store import StoreError

    owner = JobOwner(paths.job_owners_dir)
    paths.job_owners_dir.mkdir(parents=True)
    (paths.job_owners_dir / f"{owner.id}.lock").touch()
    with owner.check_dead(owner.id) as acquired:
        assert acquired
        start = monotonic()
        with pytest.raises(StoreError, match="Timed out.*owner"):
            owner.hold()
        assert 1.5 <= monotonic() - start < 5
    owner.hold()


def test_new_status_supersedes_parked_result(paths):
    job = _real_jobs()["ingest"]
    store = _running_store(paths, job, kind="ingest")
    with _write_lock(paths):
        job_store.record_job_result(store.update, job.job_id, status="failed", error_code="OLD")
    completed = store.update(job.job_id, status="completed")
    assert completed.error_code is None
    assert store.list() == [completed]


def test_parked_results_isolate_databases(paths, tmp_path):
    other = RuntimePaths.for_data_dir(tmp_path / "other")
    job = Job("same", status="running")
    first = _running_store(paths, job)
    second = _running_store(other, job)
    with _write_lock(paths), _write_lock(other):
        job_store.record_job_result(first.update, job.job_id, status="completed")
        job_store.record_job_result(second.update, job.job_id, status="failed")
    _sqlite_store(paths, kind="unrelated").list()
    for location, status in [(paths, "completed"), (other, "failed")]:
        with Database(location.database_file).read() as conn:
            assert conn.execute("SELECT status FROM jobs").fetchone() == (status,)
