"""POSIX job liveness. Hold one lock per runtime directory until process exit."""

import os
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from .database import StoreError


_owner_id = str(uuid.uuid4())
_lock = threading.Lock()
_held: dict[Path, int] = {}


def _after_fork() -> None:
    # Close inherited descriptors without unlocking the parent's open files.
    global _owner_id, _lock
    for fd in _held.values():
        os.close(fd)
    _held.clear()
    _lock = threading.Lock()
    _owner_id = str(uuid.uuid4())


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def _file_locks():
    try:
        import fcntl
    except ImportError as exc:
        raise StoreError("job ownership needs POSIX file locks") from exc
    return fcntl


def _same_file(path: Path, fd: int) -> bool:
    try:
        return os.path.samestat(path.lstat(), os.fstat(fd))
    except FileNotFoundError:
        return False


class JobOwner:
    """Share a process UUID and its open lock across all hosts using this directory."""

    def __init__(self, directory: Path):
        self.directory = directory
        self._held_id = None

    @property
    def id(self) -> str:
        return _owner_id

    def hold(self) -> None:
        """Acquire once, before opening a job write transaction."""
        if self._held_id == self.id:
            return
        path = self.directory.resolve() / f"{self.id}.lock"
        with _lock:
            if path in _held:
                self._held_id = self.id
                return
            fcntl = _file_locks()
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            deadline = time.monotonic() + 2
            while True:
                fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    # A sweep may have removed the new file between open and flock.
                    if _same_file(path, fd):
                        _held[path] = fd
                        self._held_id = self.id
                        return
                except BlockingIOError:
                    # A sweep can still be holding the newly created file.
                    pass
                finally:
                    if path not in _held:
                        os.close(fd)
                if time.monotonic() >= deadline:
                    raise StoreError(f"Timed out acquiring job owner lock {path}")
                time.sleep(0.01)

    @contextmanager
    def check_dead(self, owner: str) -> Iterator[bool]:
        """Probe only foreign owners. Keep a successful lock through recovery."""
        if Path(owner).name != owner or "\0" in owner:
            raise OSError("Invalid job owner file name")
        fcntl = _file_locks()
        path = self.directory / f"{owner}.lock"
        try:
            fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        except FileNotFoundError:
            yield True
            return
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True
            if _same_file(path, fd):
                path.unlink(missing_ok=True)
        finally:
            os.close(fd)
