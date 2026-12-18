"""Job snapshot and single-flight guarantees."""

import json
import multiprocessing
import stat
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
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
        store.list()


def test_retention_preserves_claim_and_active_jobs(paths, monkeypatch):
    monkeypatch.setattr(job_store, "JOB_RETENTION_PER_KIND", 4)
    store = _sqlite_store(paths)
    other = _sqlite_store(paths, kind="other")
    other.put(Job("separate", status="completed"))
    store.claim_active(lambda: Job("claimed"), is_active=_is_active)
    store.update("claimed", status="completed")
    store.put(Job("queued"))
    store.put(Job("running", status="running"))
    store.put(Job("new", status="completed", created_at="2026-02-01"))
    store.put(Job("old", status="failed", created_at="2026-01-02"))
    assert [job.job_id for job in store.list()] == ["new", "claimed", "queued", "running"]
    store.claim_active(lambda: Job("next"), is_active=_is_active)
    assert [job.job_id for job in store.list()] == ["new", "queued", "running", "next"]
    assert other.list() == [Job("separate", status="completed")]


def _claim_in_child(paths, job_id, pipe):
    job = _eval_job(job_id)
    store = _sqlite_store(paths, kind="eval_generator", job_type=type(job))
    # Finish first-use recovery before the parent releases either contender.
    assert store.list() == []
    pipe.send("ready")
    assert pipe.recv() == "claim"
    try:
        store.claim_active(lambda: job, is_active=_is_active)
    except JobBusyError as exc:
        pipe.send(("busy", exc.active_job.job_id))
    else:
        store.update(job_id, status="running")
        pipe.send(("won", job_id))
    # The winner must remain live until the loser observes its claim.
    pipe.recv()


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
    with ExitStack() as stack:
        pipes = [stack.enter_context(_contender(paths, name)) for name in ("one", "two")]
        for pipe in pipes:
            pipe.send("claim")
        assert all(pipe.poll(10) for pipe in pipes)
        (busy, blocked_by), (won, winner) = sorted(pipe.recv() for pipe in pipes)
        assert (busy, won) == ("busy", "won")
        assert blocked_by == winner
        for pipe in pipes:
            pipe.send("exit")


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
    assert observer.get(job.job_id) == running  # Recovery runs once per instance.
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
