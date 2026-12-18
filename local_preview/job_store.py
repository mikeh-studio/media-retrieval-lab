"""Thread-safe storage for local job dataclasses."""

from __future__ import annotations

import threading
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Protocol, TypeVar


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Job(Protocol):
    @property
    def job_id(self) -> str: ...

    @property
    def created_at(self) -> str: ...


JobT = TypeVar("JobT", bound=_Job)


class JobBusyError(Exception):
    """A single-flight claim was blocked by the current job."""

    def __init__(self, active_job: _Job):
        super().__init__(f"Job {active_job.job_id} is active")
        self.active_job = active_job


class JobStore(Protocol[JobT]):
    """Store job snapshots. Callers must treat stored and returned jobs as read-only."""

    def put(self, job: JobT) -> None: ...
    def update(self, job_id: str, **changes) -> JobT: ...
    def get(self, job_id: str) -> Optional[JobT]: ...
    def list(self) -> List[JobT]: ...
    def claim_active(
        self, build_job: Callable[[], JobT], *, is_active: Callable[[JobT], bool]
    ) -> JobT: ...
    def release_active(self, job_id: str) -> None: ...


class InMemoryJobStore(JobStore[JobT]):
    """Keep one set of jobs and its active marker under the same lock."""

    def __init__(self, lock=None, *, clock: Callable[[], str] = _utc_now_iso):
        self._lock = threading.Lock() if lock is None else lock
        self._clock = clock
        self._jobs: Dict[str, JobT] = {}
        self._active_job_id: Optional[str] = None

    def put(self, job: JobT) -> None:
        with self._lock:
            self._jobs[job.job_id] = job

    def update(self, job_id: str, **changes) -> JobT:
        """Replace a job without modifying snapshots held by readers."""
        with self._lock:
            job = replace(self._jobs[job_id], **changes, updated_at=self._clock())
            self._jobs[job_id] = job
            return job

    def get(self, job_id: str) -> Optional[JobT]:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self) -> List[JobT]:
        """Return the stored snapshots, newest first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda job: job.created_at, reverse=True)

    def claim_active(
        self, build_job: Callable[[], JobT], *, is_active: Callable[[JobT], bool]
    ) -> JobT:
        """Check and claim atomically. Both callbacks run under the store lock."""
        with self._lock:
            if self._active_job_id is not None:
                active = self._jobs.get(self._active_job_id)
                if active is not None and is_active(active):
                    raise JobBusyError(active)
            job = build_job()
            self._jobs[job.job_id] = job
            self._active_job_id = job.job_id
            return job

    def release_active(self, job_id: str) -> None:
        """Leave a newer claim intact if an earlier worker finishes late."""
        with self._lock:
            if self._active_job_id == job_id:
                self._active_job_id = None
