"""Thread-safe storage for local job dataclasses."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from typing import Callable, Dict, List, Optional, Protocol, TypeVar

from local_preview.store import Database
from local_preview.store.owners import JobOwner


logger = logging.getLogger(__name__)
JOB_RETENTION_PER_KIND = 1000
RECOVERY_INTERVAL_SECONDS = 30


# The worker callback may wrap store.update(). Mark its last attempt so the
# SQLite store can park just the changes, without retaining the service callback.
_retrying_result: ContextVar[str | None] = ContextVar("retrying_result", default=None)
_outbox_lock = threading.Lock()
_outbox: dict[tuple[Path, str, str], tuple[SqliteJobStore, dict]] = {}


def _reset_outbox() -> None:
    # A child must never deliver its parent's results or inherit a locked mutex.
    global _outbox_lock
    _outbox_lock = threading.Lock()
    _outbox.clear()
    _retrying_result.set(None)


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_outbox)


def _flush_outbox() -> None:
    """Serialize replays and replacements, without waiting on busy databases."""
    with _outbox_lock:
        for key, (store, changes) in list(_outbox.items()):
            try:
                store._owner.hold()
                store._update(key[2], changes, wait=False)
            except Exception:
                continue  # Keep this result for the next operation.
            del _outbox[key]


def record_job_result(update: Callable, job_id: str, *, status: str, **changes) -> None:
    """Try twice, then defer a failed SQLite result without rerunning the work."""
    for attempt in range(2):
        token = _retrying_result.set(job_id if attempt else None)
        try:
            update(job_id, status=status, **changes)
            return
        except Exception:
            logger.warning(
                "Could not record %s for job %s (%s)", status, job_id,
                "retrying" if attempt == 0 else "retry failed", exc_info=True,
            )
        finally:
            _retrying_result.reset(token)


def _decode(job_id: str, payload: str) -> dict:
    try:
        data = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"Invalid stored payload for job {job_id}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Invalid stored payload for job {job_id}: expected an object")
    return data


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


@dataclass(frozen=True)
class _ClaimSnapshot:
    """Job metadata available even when the claimed payload is unreadable."""

    job_id: str
    status: str
    created_at: str
    updated_at: str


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
        self._database_path = database.path.resolve()
        self._kind = kind
        self._job_type = job_type
        self._fields = {field.name for field in fields(job_type) if field.init}
        self._owner = owner
        self._clock = clock
        self._recovery_lock = threading.Lock()
        self._last_recovery = None
        self._warned_owners: set[str] = set()

    @contextmanager
    def _recovery_transaction(self):
        # Logging handlers can take locks. Emit diagnostics after leaving SQLite.
        warnings = []
        try:
            with self._database.transaction() as conn:
                yield conn, warnings
        finally:
            for message in warnings:
                logger.warning("%s", message)

    def _prepare(self, *, write: bool = False) -> None:
        """Recover on first use and periodically on reads, even when callers race."""
        _flush_outbox()
        if write:
            self._owner.hold()
        with self._recovery_lock:
            if self._last_recovery is not None and (
                write or monotonic() - self._last_recovery < RECOVERY_INTERVAL_SECONDS
            ):
                return
            with self._recovery_transaction() as (conn, warnings):
                owners = {row[0] for row in conn.execute(
                    "SELECT DISTINCT owner FROM jobs WHERE status IN ('queued', 'running')"
                )}
                for owner in owners - {self._owner.id}:
                    self._recover_owner(conn, owner, warnings)
                for path in self._owner.directory.glob("*.lock"):
                    owner = path.name.removesuffix(".lock")
                    if owner != self._owner.id and owner not in owners:
                        self._recover_owner(conn, owner, warnings, sweep_only=True)
            self._last_recovery = monotonic()

    def _recover_owner(
        self, conn: sqlite3.Connection, owner: str, warnings: list[str], *, sweep_only=False,
    ) -> bool:
        """Return true only if a foreign owner is confirmed dead."""
        try:
            with self._owner.check_dead(owner) as dead:
                if dead and not sweep_only:
                    self._interrupt(conn, owner, warnings)
                return dead
        except OSError as exc:
            if owner not in self._warned_owners:
                self._warned_owners.add(owner)
                warnings.append(f"Cannot probe job owner {owner}, assuming alive: {exc}")
            return False

    def _interrupt(self, conn: sqlite3.Connection, owner: str, warnings: list[str]) -> None:
        # Recovery spans all kinds, including dataclasses this store doesn't know.
        now = self._clock()
        jobs = conn.execute(
            "SELECT job_id, kind, payload FROM jobs "
            "WHERE owner = ? AND status IN ('queued', 'running')", (owner,),
        ).fetchall()
        for job_id, kind, payload in jobs:
            try:
                data = _decode(job_id, payload)
            except ValueError as exc:
                # Keep the bad payload for diagnosis, but retire the dead claim.
                warnings.append(str(exc))
            else:
                data.update(
                    status="failed", step="interrupted", updated_at=now,
                    error_code="JOB_INTERRUPTED",
                    error_message="The process running this job stopped before it finished.",
                )
                if "completed_at" in data:
                    data["completed_at"] = now
                payload = json.dumps(data)
            conn.execute(
                "UPDATE jobs SET status = 'failed', updated_at = ?, payload = ? WHERE job_id = ?",
                (now, payload, job_id),
            )
            conn.execute("DELETE FROM job_claims WHERE job_id = ?", (job_id,))
        for kind in {row[1] for row in jobs}:
            self._prune(conn, kind)

    def _load(self, job_id: str, payload: str) -> JobT:
        values = _decode(job_id, payload)
        try:
            return self._job_type(**{k: v for k, v in values.items() if k in self._fields})
        except TypeError as exc:
            raise ValueError(f"Invalid stored {self._job_type.__name__} {job_id}: {exc}") from exc

    def _get(self, conn: sqlite3.Connection, job_id: str) -> Optional[JobT]:
        row = conn.execute(
            "SELECT payload FROM jobs WHERE kind = ? AND job_id = ?", (self._kind, job_id),
        ).fetchone()
        return self._load(job_id, row[0]) if row else None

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

    @staticmethod
    def _prune(conn: sqlite3.Connection, kind: str) -> None:
        count, = conn.execute("SELECT count(*) FROM jobs WHERE kind = ?", (kind,)).fetchone()
        if count > JOB_RETENTION_PER_KIND:
            conn.execute("""
                DELETE FROM jobs WHERE seq IN (
                    SELECT seq FROM jobs
                    WHERE kind = ? AND status NOT IN ('queued', 'running')
                      AND job_id NOT IN (SELECT job_id FROM job_claims)
                    ORDER BY updated_at ASC, seq ASC LIMIT ?
                )
            """, (kind, count - JOB_RETENTION_PER_KIND))

    @contextmanager
    def _writing(self, job_id: str, changes: dict | None = None):
        # A new snapshot or status supersedes the entire parked result. Don't
        # replay fields from it (e.g. a previous failure's error code) first.
        key = (self._database_path, self._kind, job_id)
        previous = None
        if changes is None or "status" in changes:
            with _outbox_lock:
                previous = _outbox.pop(key, None)
        try:
            self._prepare(write=True)
            yield
        except Exception:
            with _outbox_lock:
                if changes is not None and _retrying_result.get() == job_id:
                    _outbox[key] = (self, changes)
                elif previous is not None:
                    _outbox.setdefault(key, previous)
            raise

    def put(self, job: JobT) -> JobT:
        with self._writing(job.job_id), self._database.transaction() as conn:
            self._put(conn, job)
            self._prune(conn, self._kind)
            return job

    def update(self, job_id: str, **changes) -> JobT:
        """Read and replace one snapshot without losing concurrent updates."""
        with self._writing(job_id, changes):
            return self._update(job_id, changes)

    def _update(self, job_id: str, changes: dict, *, wait: bool = True) -> JobT:
        with self._database.transaction(wait=wait) as conn:
            current = self._get(conn, job_id)
            if current is None:
                raise KeyError(job_id)
            job = replace(current, **changes, updated_at=self._clock())
            conn.execute(
                "UPDATE jobs SET status = ?, created_at = ?, updated_at = ?, payload = ? "
                "WHERE job_id = ?",
                (job.status, job.created_at, job.updated_at, json.dumps(asdict(job)), job_id),
            )
            if job.status not in {"queued", "running"} and job.status != current.status:
                self._prune(conn, self._kind)
            return job

    def get(self, job_id: str) -> Optional[JobT]:
        self._prepare()
        with self._database.read() as conn:
            return self._get(conn, job_id)

    def list(self) -> List[JobT]:
        self._prepare()
        with self._database.read() as conn:
            rows = conn.execute(
                "SELECT job_id, payload FROM jobs WHERE kind = ? ORDER BY created_at DESC, seq ASC",
                (self._kind,),
            ).fetchall()
        jobs = []
        for job_id, payload in rows:
            try:
                jobs.append(self._load(job_id, payload))
            except ValueError as exc:
                logger.warning("Skipping job %s: %s", job_id, exc)
        return jobs

    def claim_active(
        self, build_job: Callable[[], JobT], *, is_active: Callable[[JobT], bool]
    ) -> JobT:
        """Check and claim atomically. Neither callback may touch the store."""
        self._prepare(write=True)
        with self._recovery_transaction() as (conn, warnings):
            claim = conn.execute(
                "SELECT job_id, owner, status, created_at, updated_at FROM job_claims "
                "JOIN jobs USING (kind, job_id) WHERE kind = ?", (self._kind,),
            ).fetchone()
            if claim:
                job_id, owner, status, created_at, updated_at = claim
                # The upsert below replaces stale claims. Only a live job needs decoding.
                if status in {"queued", "running"} and (
                    owner == self._owner.id or not self._recover_owner(conn, owner, warnings)
                ):
                    try:
                        active = self._get(conn, job_id)
                    except ValueError as exc:
                        warnings.append(f"Keeping active claim for job {job_id}: {exc}")
                        raise JobBusyError(
                            _ClaimSnapshot(job_id, status, created_at, updated_at)
                        ) from exc
                    if active is not None and is_active(active):
                        raise JobBusyError(active)
            job = build_job()
            self._put(conn, job)
            conn.execute(
                "INSERT INTO job_claims (kind, job_id) VALUES (?, ?) "
                "ON CONFLICT(kind) DO UPDATE SET job_id = excluded.job_id",
                (self._kind, job.job_id),
            )
            self._prune(conn, self._kind)
            return job

    def release_active(self, job_id: str) -> None:
        self._prepare(write=True)
        with self._database.transaction() as conn:
            conn.execute(
                "DELETE FROM job_claims WHERE kind = ? AND job_id = ?", (self._kind, job_id),
            )
            self._prune(conn, self._kind)
