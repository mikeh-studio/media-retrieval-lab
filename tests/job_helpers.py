"""Fault injection shared by job producers."""

import sqlite3


def fail_completion(monkeypatch, store, *, failures=1):
    """Fail the first N completion writes and record all terminal attempts."""
    update = store.update
    attempts = []

    def flaky_update(job_id, **changes):
        status = changes.get("status")
        if status in {"completed", "failed"}:
            attempts.append(status)
        if status == "completed" and len(attempts) <= failures:
            raise sqlite3.OperationalError("database is locked")
        return update(job_id, **changes)

    monkeypatch.setattr(store, "update", flaky_update)
    return attempts
