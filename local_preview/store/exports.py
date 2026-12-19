"""Export operational records without constructing a service or loading models."""

import json
from pathlib import Path

from .database import Database, StoreError
from .history import imported, read_ask_history, read_feedback, require_empty_domain, write_private


def export_json(store: Database, directory: Path) -> dict[str, Path | None]:
    """Export one snapshot, returning None for each domain still backed by JSON."""
    snapshots = {}
    destinations = {}
    with store.read(migrate=False) as conn:
        # Older, read-only snapshots predate both history and tombstones.
        has_history = conn.execute("PRAGMA user_version").fetchone()[0] >= 3
        pending = (
            has_history
            and conn.execute("SELECT 1 FROM deleted_sources LIMIT 1").fetchone() is not None
        )
        for domain, read in (("search_feedback", read_feedback), ("ask_history", read_ask_history)):
            if not imported(conn, domain):
                if has_history:
                    require_empty_domain(conn, domain)
                destinations[domain] = None
                continue
            if domain == "ask_history" and pending:
                continue
            path = directory / f"{domain}.json"
            if path.exists() or path.is_symlink():
                raise FileExistsError(f"Refusing to overwrite {path}")
            destinations[domain] = path
            snapshots[path] = read(conn)

    if snapshots:
        directory.mkdir(parents=True, exist_ok=True)
    for path, snapshot in snapshots.items():
        write_private(path, json.dumps(snapshot, ensure_ascii=False, indent=2).encode("utf-8"))
    if pending:
        feedback = destinations["search_feedback"]
        raise StoreError(
            (f"Exported {feedback}. " if feedback else "")
            + "Cannot export ask_history.json with a pending deletion. "
            "Start the server once and load Ask history to finish the deletion."
        )
    return destinations
