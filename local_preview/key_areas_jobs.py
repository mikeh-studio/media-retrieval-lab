"""Background key-area generation, one job at a time, on the shared job store."""

from __future__ import annotations

import logging
import queue
import threading
import uuid
from dataclasses import dataclass
from typing import Optional

from local_preview.codex_runner import CodexRunnerError
from local_preview.job_store import JobStore, record_job_result
from local_preview.key_areas import (
    KeyAreasGenerationError,
    cached_key_areas,
    key_areas_cache_key,
    load_key_areas,
)
from local_preview.services._shared import now_iso


logger = logging.getLogger(__name__)
_ACTIVE = ("queued", "running")
_START_LOCK = threading.Lock()
_RUN_LOCK = threading.Lock()
_PENDING: queue.SimpleQueue = queue.SimpleQueue()


@dataclass
class KeyAreasJob:
    job_id: str
    source_id: str
    language: str
    provider: str
    model: str
    status: str
    cache_key: str
    created_at: str
    updated_at: str
    stage: Optional[str] = None
    windows_done: int = 0
    windows_total: int = 0
    error_code: Optional[str] = None
    error_message: Optional[str] = None


def _payload(job: KeyAreasJob, result: Optional[dict] = None) -> dict:
    return {
        "job_id": job.job_id,
        "source_id": job.source_id,
        "language": job.language,
        "provider": job.provider,
        "model": job.model,
        "status": job.status,
        "stage": job.stage,
        "windows_done": job.windows_done,
        "windows_total": job.windows_total,
        "error": (
            {"code": job.error_code, "message": job.error_message}
            if job.error_code
            else None
        ),
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "result": result,
    }


def start_job(store: JobStore[KeyAreasJob], request: dict) -> dict:
    """Queue one ``cached_key_areas`` call, or return its cached or active job."""
    options = {name: request[name] for name in ("language", "provider", "model")}
    source_id = request["source_meta"]["source_id"]
    cache_key = key_areas_cache_key(
        request["segments"], source_meta=request["source_meta"],
        speakers=request.get("speakers"), **options
    )
    result = load_key_areas(request["cache_dir"], source_id, cache_key)
    created_at = now_iso()
    job = KeyAreasJob(
        job_id=f"keyareas_{uuid.uuid4()}",
        source_id=source_id,
        **options,
        status="queued" if result is None else "completed",
        cache_key=cache_key,
        created_at=created_at,
        updated_at=created_at,
    )
    if result is not None:
        return _payload(store.put(job), result)

    same = {"source_id": source_id, "cache_key": cache_key, **options}
    with _START_LOCK:
        for active in store.list():
            if active.status in _ACTIVE and all(
                getattr(active, name) == value for name, value in same.items()
            ):
                return _payload(active)
        store.put(job)
        _PENDING.put((store, job.job_id, request))
    threading.Thread(target=_run_next, name="key-areas", daemon=True).start()
    return _payload(job)


def get_job(store: JobStore[KeyAreasJob], job_id: str, *, cache_dir) -> dict:
    """Return one job, reading a completed job's result from the key-areas cache."""
    job = store.get(job_id)
    if job is None:
        raise KeyError(f"job_id not found: {job_id}")
    if job.status != "completed":
        return _payload(job)
    result = load_key_areas(cache_dir, job.source_id, job.cache_key)
    if result is not None:
        return _payload(job, result)
    return {
        **_payload(job),
        "status": "failed",
        "error": {
            "code": "KEY_AREAS_RESULT_MISSING",
            "message": "The saved key areas are no longer available. Generate them again.",
        },
    }


def _run_next() -> None:
    # Each thread takes the oldest job, whichever thread gets the lock first.
    with _RUN_LOCK:
        _run(*_PENDING.get())


def _run(store: JobStore[KeyAreasJob], job_id: str, request: dict) -> None:
    def report(stage, done, total):
        try:
            store.update(job_id, stage=stage, windows_done=done, windows_total=total)
        except Exception:
            logger.warning("Could not record progress for job %s", job_id, exc_info=True)

    try:
        store.update(job_id, status="running")
        cached_key_areas(**request, on_progress=report)
    except CodexRunnerError as exc:
        code, message = exc.code, str(exc)
    except KeyAreasGenerationError as exc:
        code, message = "KEY_AREAS_GENERATION_FAILED", str(exc)
    except ValueError as exc:
        # The LLM gateway's own messages: missing API key, truncated, declined.
        code, message = "INVALID_INPUT", str(exc)
    except Exception:
        logger.exception("Key-area job %s failed", job_id)
        code = "INTERNAL_ERROR"
        message = "An internal error occurred. Check the local server log for details."
    else:
        record_job_result(store.update, job_id, status="completed", stage=None)
        return
    record_job_result(
        store.update, job_id, status="failed", error_code=code, error_message=message
    )
