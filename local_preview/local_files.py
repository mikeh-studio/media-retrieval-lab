"""Atomic publication of local evaluation artifacts."""

import json
import logging
import tempfile
from pathlib import Path
from uuid import uuid4


logger = logging.getLogger(__name__)


def json_bytes(payload):
    return (json.dumps(payload, ensure_ascii=False, allow_nan=False) + "\n").encode(
        "utf-8"
    )


def write_atomic(path, content, *, overwrite=True):
    """Publish complete owner-only bytes, optionally requiring an unused path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            temp_path.chmod(0o600)
            temp.write(content)
            temp.close()
            if overwrite:
                temp_path.replace(path)
            else:
                path.hardlink_to(temp_path)
        finally:
            temp_path.unlink(missing_ok=True)


def read_rebuildable(path, field, kind, *, set_aside=False):
    """Return ``field`` of a JSON file that can be rebuilt, or an empty ``kind``.

    Writers pass ``set_aside`` while holding the file's lock, so that a damaged file is
    kept under another name before they replace it.
    """
    try:
        value = json.loads(path.read_bytes())[field]
        if isinstance(value, kind):
            return value
    except FileNotFoundError:
        return kind()
    except (KeyError, TypeError, ValueError, RecursionError):
        pass
    logger.warning("%s is damaged and will be rebuilt", path.name)
    if set_aside:
        path.replace(path.with_name(f"{path.name}.damaged-{uuid4().hex[:8]}"))
    return kind()
