"""Background key-area jobs: queueing, progress, results and failures."""

import json
import re
import threading
import time
import uuid
from types import SimpleNamespace

import pytest

from local_preview import key_areas_jobs
from local_preview.codex_runner import CodexRunnerError
from local_preview.job_store import SqliteJobStore
from local_preview.key_areas_jobs import KeyAreasJob
from local_preview.runtime_paths import RuntimePaths
from local_preview.services.digest import DigestServiceMixin
from local_preview.store import Database
from local_preview.store.owners import JobOwner


JOB_FIELDS = {
    "job_id", "source_id", "language", "provider", "model", "status", "stage",
    "windows_done", "windows_total", "error", "created_at", "updated_at", "result",
}


class Host(DigestServiceMixin):
    """Only the state that DigestServiceMixin needs for key areas."""

    def __init__(self, data_dir, llm):
        self.paths = RuntimePaths.for_data_dir(data_dir)
        self.key_areas_job_store = SqliteJobStore(
            Database(self.paths.database_file), kind="key_areas", job_type=KeyAreasJob,
            owner=JobOwner(self.paths.job_owners_dir),
        )
        self.engine = SimpleNamespace(library=SimpleNamespace(videos={
            "short-a": _video(1), "short-b": _video(1), "short-c": _video(1), "long": _video(6),
        }))
        self._llm_text_response = llm

    def _resolve_llm_model(self, provider, model):
        if provider != "codex_cli":
            raise ValueError("provider must be one of: codex_cli")
        return model or "fixture-model"

    def _resolve_summary_full_transcript(self, *, video, preserve_line_ids):
        return video["full_transcript"], False

    def _study_episode_context_pack(self, *, context):
        return {"video_title": context["video"]["title"], "participants_from_title": []}


def _video(lines):
    return {"title": f"{lines} lines", "full_transcript": {"segments": [
        {"start": 100 * index, "end": 100 * index + 90, "text": "La " * 1000}
        for index in range(lines)
    ]}}


def _reply(first, last):
    return {"text": json.dumps({
        "overview": {"tldr": "Drums."},
        "sections": [{
            "title": "Practice", "summary": "They practice.",
            "start_line": first, "end_line": last,
            "key_points": [{"text": f"P{first}", "evidence_lines": [first], "speakers": []}],
        }],
    })}


def _answer(**kwargs):
    message = kwargs["user_message"]
    if "BEGIN WINDOW DRAFTS" in message:
        return _reply(1, 6)
    ids = [int(value) for value in re.findall(r"^\[(\d+)\]", message, re.M)]
    return _reply(ids[0], ids[-1])


def _start(host, source_id="short-a", **options):
    return host.start_key_areas_job(source_id, **{"provider": "codex_cli", **options})


def _wait(host, job_id, *statuses):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        job = host.get_key_areas_job(job_id)
        if job["status"] in (statuses or ("completed", "failed")):
            return job
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {statuses}: {job}")


def test_job_reports_progress_then_the_same_result_as_the_blocking_call(tmp_path):
    merging, release = threading.Event(), threading.Event()

    def llm(**kwargs):
        if "BEGIN WINDOW DRAFTS" in kwargs["user_message"]:
            merging.set()
            assert release.wait(5)
        return _answer(**kwargs)

    host = Host(tmp_path, llm)
    queued = _start(host, "long")
    assert set(queued) == JOB_FIELDS
    assert (queued["status"], queued["stage"], queued["result"]) == ("queued", None, None)
    assert (queued["source_id"], queued["language"], queued["model"]) == (
        "long", "en", "fixture-model",
    )
    assert merging.wait(5)
    running = host.get_key_areas_job(queued["job_id"])
    assert (running["status"], running["stage"]) == ("running", "merge")
    assert (running["windows_done"], running["windows_total"]) == (3, 3)
    assert running["result"] is running["error"] is None
    release.set()

    job = _wait(host, queued["job_id"])
    assert (job["status"], job["stage"], job["error"]) == ("completed", None, None)
    assert job["result"] == host.generate_key_areas("long", provider="codex_cli")
    assert "Drums." not in host.paths.database_file.read_bytes().decode("latin-1")


def test_cached_result_returns_a_completed_job_at_once(tmp_path):
    host = Host(tmp_path, _answer)
    host.generate_key_areas("short-a", provider="codex_cli")
    host._llm_text_response = None
    job = _start(host)
    assert job["status"] == "completed" and job["result"]["cached"] is True
    assert host.get_key_areas_job(job["job_id"]) == job


def test_one_job_runs_at_a_time_in_order_and_repeats_join_the_active_job(tmp_path):
    started = []
    release = threading.Semaphore(0)

    def llm(**kwargs):
        started.append(kwargs["model"])
        assert release.acquire(timeout=5)
        return _answer(**kwargs)

    host = Host(tmp_path, llm)
    jobs = [_start(host, f"short-{name}", model=name) for name in "abc"]
    _wait(host, jobs[0]["job_id"], "running")
    assert _start(host, "short-a", model="a")["job_id"] == jobs[0]["job_id"]
    assert _start(host, "short-b", model="b")["job_id"] == jobs[1]["job_id"]
    time.sleep(0.05)
    assert started == ["a"]
    assert [host.get_key_areas_job(job["job_id"])["status"] for job in jobs[1:]] == [
        "queued", "queued",
    ]
    other = _start(host, "short-a", model="a", language="ja")
    assert other["job_id"] not in {job["job_id"] for job in jobs}
    for _ in range(4):
        release.release()
    for job in (*jobs, other):
        assert _wait(host, job["job_id"])["status"] == "completed"
    assert started == ["a", "b", "c", "a"]


def test_a_changed_transcript_does_not_join_the_active_job(tmp_path):
    release = threading.Event()

    def llm(**kwargs):
        assert release.wait(5)
        return _answer(**kwargs)

    host = Host(tmp_path, llm)
    first = _start(host)
    host.engine.library.videos["short-a"] = _video(2)
    second = _start(host)
    assert second["job_id"] != first["job_id"]
    release.set()
    for job in (first, second):
        assert _wait(host, job["job_id"])["status"] == "completed"


def test_concurrent_starts_share_one_job(tmp_path):
    release = threading.Event()

    def llm(**kwargs):
        assert release.wait(5)
        return _answer(**kwargs)

    host = Host(tmp_path, llm)
    ids = []
    threads = [
        threading.Thread(target=lambda: ids.append(_start(host)["job_id"])) for _ in range(5)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    release.set()
    assert len(ids) == 5 and len(set(ids)) == 1
    assert _wait(host, ids[0])["status"] == "completed"


@pytest.mark.parametrize(
    ("failure", "code", "message"),
    [
        (CodexRunnerError("CODEX_TIMEOUT", "Codex timed out."), "CODEX_TIMEOUT", "Codex timed out."),
        (None, "KEY_AREAS_GENERATION_FAILED", "The provider returned invalid key-area JSON."),
        (ValueError("OPENAI_API_KEY is not set."), "INVALID_INPUT", "OPENAI_API_KEY is not set."),
        (
            RuntimeError("secret detail"), "INTERNAL_ERROR",
            "An internal error occurred. Check the local server log for details.",
        ),
    ],
)
def test_failed_jobs_explain_expected_errors_only(tmp_path, caplog, failure, code, message):
    def llm(**_kwargs):
        if failure is not None:
            raise failure
        return {"text": "not JSON"}

    host = Host(tmp_path, llm)
    job = _wait(host, _start(host)["job_id"])
    assert job["status"] == "failed" and job["result"] is None
    assert job["error"] == {"code": code, "message": message}
    assert ("secret detail" in caplog.text) is (code == "INTERNAL_ERROR")

    host._llm_text_response = _answer
    retry = _start(host)
    assert retry["job_id"] != job["job_id"]
    assert _wait(host, retry["job_id"])["status"] == "completed"


def test_completed_job_without_its_cache_entry_asks_for_a_new_run(tmp_path):
    host = Host(tmp_path, _answer)
    job = _wait(host, _start(host)["job_id"])
    (host.paths.key_areas_cache_dir / "short-a.json").unlink()
    missing = host.get_key_areas_job(job["job_id"])
    assert (missing["status"], missing["result"]) == ("failed", None)
    assert missing["error"]["code"] == "KEY_AREAS_RESULT_MISSING"
    assert _wait(host, _start(host)["job_id"])["status"] == "completed"


def test_completed_job_keeps_its_result_after_the_transcript_changes(tmp_path):
    host = Host(tmp_path, _answer)
    job = _wait(host, _start(host)["job_id"])
    host.engine.library.videos["short-a"] = _video(2)
    assert host.get_key_areas_job(job["job_id"]) == job


def test_progress_that_cannot_be_saved_does_not_stop_the_work(tmp_path, monkeypatch):
    host = Host(tmp_path, _answer)
    update = host.key_areas_job_store.update

    def flaky(job_id, **changes):
        if changes.get("stage"):
            raise OSError("disk full")
        return update(job_id, **changes)

    monkeypatch.setattr(host.key_areas_job_store, "update", flaky)
    assert _wait(host, _start(host, "long")["job_id"])["status"] == "completed"


def test_interrupted_job_is_reported_and_replaced_after_a_restart(tmp_path, monkeypatch):
    host = Host(tmp_path, _answer)
    with monkeypatch.context() as patch:
        patch.setattr(key_areas_jobs, "_run_next", lambda: None)
        job = _start(host)
    key_areas_jobs._PENDING.get_nowait()
    with Database(host.paths.database_file).transaction() as conn:
        conn.execute("UPDATE jobs SET owner = ?", (str(uuid.uuid4()),))

    restarted = Host(tmp_path, _answer)
    interrupted = restarted.get_key_areas_job(job["job_id"])
    assert interrupted["status"] == "failed"
    assert interrupted["error"]["code"] == "JOB_INTERRUPTED"
    replacement = _start(restarted)
    assert replacement["job_id"] != job["job_id"]
    assert _wait(restarted, replacement["job_id"])["status"] == "completed"


def test_invalid_requests_fail_before_a_job_exists(tmp_path):
    host = Host(tmp_path, None)
    with pytest.raises(KeyError):
        _start(host, "missing")
    with pytest.raises(ValueError):
        _start(host, "")
    with pytest.raises(ValueError):
        _start(host, language="fr")
    with pytest.raises(ValueError):
        _start(host, provider="unknown")
    assert host.key_areas_job_store.list() == []
    with pytest.raises(KeyError):
        host.get_key_areas_job("keyareas_missing")
