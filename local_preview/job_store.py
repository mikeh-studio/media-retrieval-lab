"""Thread-safe storage for local job dataclasses."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import asdict, fields, replace
from datetime import datetime, timezone
from typing import Callable, Dict, List, Optional, Protocol, TypeVar

from local_preview.store import Database
from local_preview.store.owners import JobOwner


JOB_RETENTION_PER_KIND = 1000


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _Job(Protocol):
    @property
    def job_id(self) -> str: ...

    @property
    def created_at(self) -> str: ...

    @property
    def updated_at(self) -> str: ...

    @property
    def status(self) -> str: ...


JobT = TypeVar("JobT", bound=_Job)


class JobBusyError(Exception):
    """A single-flight claim was blocked by the current job."""

    def __init__(self, active_job: _Job):
        super().__init__(f"Job {active_job.job_id} is active")
        self.active_job = active_job


class JobStore(Protocol[JobT]):
    """Store job snapshots. Callers must treat stored and returned jobs as read-only."""

    def put(self, job: JobT) -> JobT: ...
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

    def put(self, job: JobT) -> JobT:
        with self._lock:
            self._jobs[job.job_id] = job
            return job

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


class SqliteJobStore(JobStore[JobT]):
    """Persist one kind of job. Callbacks run inside transactions and must not use the store."""

    def __init__(
        self, database: Database, *, kind: str, job_type: type[JobT], owner: JobOwner,
        clock: Callable[[], str] = _utc_now_iso,
    ):
        self._database = database
        self._kind = kind
        self._job_type = job_type
        self._fields = {field.name for field in fields(job_type) if field.init}
        self._owner = owner
        self._clock = clock
        self._recovery_lock = threading.Lock()
        self._recovered = False

    def _prepare(self, *, write: bool = False) -> None:
        """Finish recovery before the first operation, even when callers race."""
        if write:
            self._owner.hold()
        if self._recovered:
            return
        with self._recovery_lock:
            if self._recovered:
                return
            with self._database.transaction() as conn:
                owners = conn.execute(
                    "SELECT DISTINCT owner FROM jobs WHERE owner != ? "
                    "AND status IN ('queued', 'running')", (self._owner.id,),
                ).fetchall()
                for (owner,) in owners:
                    with self._owner.check_dead(owner) as dead:
                        if dead:
                            self._interrupt(conn, owner)
            self._recovered = True

    def _interrupt(self, conn: sqlite3.Connection, owner: str) -> None:
        # Recovery spans all kinds, including dataclasses this store doesn't know.
        now = self._clock()
        jobs = conn.execute(
            "SELECT job_id, kind, payload FROM jobs "
            "WHERE owner = ? AND status IN ('queued', 'running')", (owner,),
        ).fetchall()
        for job_id, kind, payload in jobs:
            data = json.loads(payload)
            data.update(
                status="failed", step="interrupted", updated_at=now,
                error_code="JOB_INTERRUPTED",
                error_message="The process running this job stopped before it finished.",
            )
            if kind == "eval_generator":
                data["completed_at"] = now
            conn.execute(
                "UPDATE jobs SET status = 'failed', updated_at = ?, payload = ? WHERE job_id = ?",
                (now, json.dumps(data), job_id),
            )
            conn.execute("DELETE FROM job_claims WHERE job_id = ?", (job_id,))

    def _load(self, payload: str) -> JobT:
        values = json.loads(payload)
        try:
            return self._job_type(**{k: v for k, v in values.items() if k in self._fields})
        except TypeError as exc:
            raise ValueError(f"Invalid stored {self._job_type.__name__}: {exc}") from exc

    def _get(self, conn: sqlite3.Connection, job_id: str) -> Optional[JobT]:
        row = conn.execute(
            "SELECT payload FROM jobs WHERE kind = ? AND job_id = ?", (self._kind, job_id),
        ).fetchone()
        return self._load(row[0]) if row else None

    def _put(self, conn: sqlite3.Connection, job: JobT) -> None:
        result = conn.execute("""
            INSERT INTO jobs (kind, job_id, status, created_at, updated_at, owner, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(job_id) DO UPDATE SET
                status = excluded.status, created_at = excluded.created_at,
                updated_at = excluded.updated_at, owner = excluded.owner, payload = excluded.payload
            WHERE jobs.kind = excluded.kind
        """, (self._kind, job.job_id, job.status, job.created_at, job.updated_at,
              self._owner.id, json.dumps(asdict(job))))
        if not result.rowcount:
            raise ValueError(f"Job {job.job_id} belongs to another kind")

    def _prune(self, conn: sqlite3.Connection) -> None:
        count, = conn.execute("SELECT count(*) FROM jobs WHERE kind = ?", (self._kind,)).fetchone()
        if count > JOB_RETENTION_PER_KIND:
            conn.execute("""
                DELETE FROM jobs WHERE seq IN (
                    SELECT seq FROM jobs
                    WHERE kind = ? AND status NOT IN ('queued', 'running')
                      AND job_id NOT IN (SELECT job_id FROM job_claims)
                    ORDER BY created_at ASC, seq ASC LIMIT ?
                )
            """, (self._kind, count - JOB_RETENTION_PER_KIND))

    def put(self, job: JobT) -> JobT:
        self._prepare(write=True)
        with self._database.transaction() as conn:
            self._put(conn, job)
            self._prune(conn)
            return job

    def update(self, job_id: str, **changes) -> JobT:
        """Read and replace one snapshot without losing concurrent updates."""
        self._prepare(write=True)
        with self._database.transaction() as conn:
            current = self._get(conn, job_id)
            if current is None:
                raise KeyError(job_id)
            job = replace(current, **changes, updated_at=self._clock())
            conn.execute(
                "UPDATE jobs SET status = ?, created_at = ?, updated_at = ?, payload = ? "
                "WHERE job_id = ?",
                (job.status, job.created_at, job.updated_at, json.dumps(asdict(job)), job_id),
            )
            return job

    def get(self, job_id: str) -> Optional[JobT]:
        self._prepare()
        with self._database.read() as conn:
            return self._get(conn, job_id)

    def list(self) -> List[JobT]:
        self._prepare()
        with self._database.read() as conn:
            rows = conn.execute(
                "SELECT payload FROM jobs WHERE kind = ? ORDER BY created_at DESC, seq ASC",
                (self._kind,),
            )
            return [self._load(payload) for (payload,) in rows]

    def claim_active(
        self, build_job: Callable[[], JobT], *, is_active: Callable[[JobT], bool]
    ) -> JobT:
        """Check and claim atomically. Neither callback may touch the store."""
        self._prepare(write=True)
        with self._database.transaction() as conn:
            claim = conn.execute(
                "SELECT job_id FROM job_claims WHERE kind = ?", (self._kind,),
            ).fetchone()
            if claim:
                active = self._get(conn, claim[0])
                if active is not None and is_active(active):
                    raise JobBusyError(active)
            job = build_job()
            self._put(conn, job)
            conn.execute(
                "INSERT INTO job_claims (kind, job_id) VALUES (?, ?) "
                "ON CONFLICT(kind) DO UPDATE SET job_id = excluded.job_id",
                (self._kind, job.job_id),
            )
            self._prune(conn)
            return job

    def release_active(self, job_id: str) -> None:
        self._prepare(write=True)
        with self._database.transaction() as conn:
            conn.execute(
                "DELETE FROM job_claims WHERE kind = ? AND job_id = ?", (self._kind, job_id),
            )
