"""Job snapshot and single-flight guarantees."""

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from unittest.mock import MagicMock, Mock

import pytest

from local_preview.job_store import InMemoryJobStore, JobBusyError


@dataclass
class Job:
    job_id: str
    created_at: str = "2026-01-01"
    updated_at: str = "2026-01-01"
    status: str = "queued"


def _is_active(job):
    return job.status in {"queued", "running"}


def test_get_and_list_newest_first():
    store = InMemoryJobStore()
    oldest = Job("first")
    newest = Job("last", created_at="2026-01-03")
    middle = Job("middle", created_at="2026-01-02")
    for job in (oldest, newest, middle):
        store.put(job)

    assert store.get("missing") is None
    assert store.get("middle") is middle
    assert store.list() == [newest, middle, oldest]


def test_update_preserves_earlier_snapshot():
    store = InMemoryJobStore()
    store.put(Job("one"))
    before = store.get("one")
    after = store.update("one", status="running")

    assert after is store.get("one")
    assert after is not before
    assert before == Job("one")
    assert after.status == "running"
    assert after.updated_at != before.updated_at


def test_invalid_updates_leave_store_unchanged():
    store = InMemoryJobStore()
    store.put(Job("one"))
    with pytest.raises(KeyError):
        store.update("missing", status="running")
    with pytest.raises(TypeError):
        store.update("one", unknown_field="running")
    assert store.list() == [Job("one")]


def test_busy_claim_skips_builder_and_reports_latest_snapshot():
    store = InMemoryJobStore()
    store.claim_active(lambda: Job("one"), is_active=_is_active)
    running = store.update("one", status="running")
    build = Mock()
    with pytest.raises(JobBusyError) as error:
        store.claim_active(build, is_active=_is_active)
    assert error.value.active_job is running
    build.assert_not_called()


def test_finished_job_allows_new_claim_and_late_release_is_harmless():
    store = InMemoryJobStore()
    store.claim_active(lambda: Job("one"), is_active=_is_active)
    store.update("one", status="completed")
    second = store.claim_active(lambda: Job("two"), is_active=_is_active)
    store.release_active("one")
    with pytest.raises(JobBusyError) as error:
        store.claim_active(lambda: Job("three"), is_active=_is_active)
    assert error.value.active_job is second

    store.release_active("two")
    third = store.claim_active(lambda: Job("three"), is_active=_is_active)
    assert store.get("three") is third


def test_two_threads_only_one_claims_active():
    store = InMemoryJobStore()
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


def test_update_uses_injected_clock():
    store = InMemoryJobStore(clock=lambda: "2026-02-02T00:00:00+00:00")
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
