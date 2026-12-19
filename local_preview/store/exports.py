"""Export operational records without constructing a service or loading models."""

import json
from pathlib import Path

from .database import Database
from .history import imported, read_ask_history, read_feedback, require_empty_domain, write_private


def export_json(store: Database, directory: Path) -> dict[str, Path | None]:
    """Export one snapshot, returning None for each domain still backed by JSON."""
    snapshots = {}
    destinations = {}
    with store.read(migrate=False) as conn:
        # Older, read-only snapshots predate the history tables.
        has_history = conn.execute("PRAGMA user_version").fetchone()[0] >= 3
        for domain, read in (("search_feedback", read_feedback), ("ask_history", read_ask_history)):
            if not imported(conn, domain):
                if has_history:
                    require_empty_domain(conn, domain)
                destinations[domain] = None
                continue
            path = directory / f"{domain}.json"
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {path}")
            destinations[domain] = path
            snapshots[path] = read(conn)

    if snapshots:
        directory.mkdir(parents=True, exist_ok=True)
    for path, snapshot in snapshots.items():
        data = json.dumps(snapshot, ensure_ascii=False, allow_nan=False, indent=2)
        write_private(path, data.encode("utf-8"))
    return destinations
