"""Summarize newly released episodes in the background and keep the results ready to read."""

import json
import logging
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

from local_preview.codex_runner import CodexRunnerError
from local_preview.key_areas import KeyAreasGenerationError
from local_preview.local_files import json_bytes, write_atomic
from local_preview.novelty import NoveltyError, release_date


logger = logging.getLogger(__name__)
CHECK_SECONDS = 30
MAX_ATTEMPTS = 3
RETRY_EVERY = timedelta(days=1)
ACTIVE = ("queued", "running")


class ReleaseSummaryService:
    """Keep one summary per source and build them one at a time.

    Subscriptions with ``auto_summarize`` queue each release they index from the
    moment the option is turned on. The digest itself is saved by the digest
    service. This file holds its ID, status and the text shown before opening it.
    """

    def __init__(self, runtime_dir, *, library, subscription_store, build_digest, latest_releases=None, clock=None):
        self.path = Path(runtime_dir) / "release_summaries.json"
        self.library = library
        self.subscription_store = subscription_store
        self.build_digest = build_digest
        self.latest_releases = latest_releases
        self.clock = clock or (lambda: datetime.now(timezone.utc))
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()

    def _rows(self):
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))["summaries"]
        except FileNotFoundError:
            return {}

    def _save(self, rows):
        write_atomic(self.path, json_bytes({"version": 1, "summaries": rows}))

    def _update(self, source_id, **changes):
        with self._lock:
            rows = self._rows()
            rows[source_id].update(changes, updated_at=self.clock().isoformat())
            self._save(rows)
            return rows[source_id]

    def _new_row(self, source_id, *, language, provider, model):
        record = self.library.videos[source_id]
        source = record.get("source") or {}
        published_at = release_date(record)
        now = self.clock().isoformat()
        return {
            "source_id": source_id,
            "title": record.get("title") or source_id,
            "show": (source.get("show") or source.get("channel") or {}).get("name"),
            "published_at": published_at.isoformat() if published_at else None,
            "status": "queued",
            "language": language,
            "provider": provider,
            "model": model,
            "attempts": 0,
            "digest_id": None,
            "tldr": None,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

    def list(self):
        """List summaries, newest release first."""
        return sorted(
            self._rows().values(),
            key=lambda row: (row["published_at"] or row["created_at"], row["source_id"]),
            reverse=True,
        )

    def request(self, payload):
        """Queue one source on request. Active and usable summaries are returned as they are."""
        source_id = payload.get("source_id")
        if not isinstance(source_id, str) or not source_id.strip():
            raise ValueError("source_id is required")
        source_id = source_id.strip()
        options = {
            "language": payload.get("language") or "en",
            "provider": payload.get("provider"),
            "model": payload.get("model"),
        }
        if options["language"] not in ("en", "ja"):
            raise ValueError("language must be one of: en, ja")
        if any(
            value is not None and not isinstance(value, str)
            for value in (options["provider"], options["model"])
        ):
            raise ValueError("provider and model must be strings")
        if source_id not in self.library.videos:
            raise KeyError(f"source_id not found: {source_id}")
        with self._lock:
            rows = self._rows()
            row = rows.get(source_id)
            # A finished summary is out of date once its episode is indexed again.
            if row is None or row["status"] == "failed" or (
                row["status"] == "ready"
                and self.latest_releases is not None
                and source_id not in self.latest_releases()
            ):
                row = rows[source_id] = self._new_row(source_id, **options)
                self._save(rows)
        self._wake.set()
        return row

    def queue_new(self):
        """Queue releases indexed since their subscription turned summaries on, and due retries."""
        store = self.subscription_store()
        subscriptions = {row["id"]: row for row in store.list() if row["auto_summarize"]}
        releases = []
        if subscriptions:
            # Podcast jobs finish between polls, so pick up their results here.
            store.reconcile(blocking=False)
            releases = store.list_releases()
        now = self.clock()
        with self._lock:
            rows = self._rows()
            changed = False
            for release in releases:
                subscription = subscriptions.get(release["subscription_id"])
                source_id = release["source_id"]
                if (
                    subscription is None
                    or release["status"] != "ingested"
                    or source_id in rows
                    or source_id not in self.library.videos
                    or datetime.fromisoformat(release["updated_at"])
                    < datetime.fromisoformat(subscription["summarize_since"])
                ):
                    continue
                rows[source_id] = self._new_row(
                    source_id,
                    language=subscription["summary_language"],
                    provider=subscription["summary_provider"],
                    model=subscription["summary_model"],
                )
                changed = True
            for row in rows.values():
                if (
                    row["status"] == "failed"
                    and row["attempts"] < MAX_ATTEMPTS
                    and now - datetime.fromisoformat(row["updated_at"]) >= RETRY_EVERY
                ):
                    row.update(status="queued", updated_at=now.isoformat())
                    changed = True
            if changed:
                self._save(rows)

    def recover(self):
        """Requeue a summary that was cut off when the server last stopped."""
        with self._lock:
            rows = self._rows()
            interrupted = [row for row in rows.values() if row["status"] == "running"]
            for row in interrupted:
                row["status"] = "queued"
            if interrupted:
                self._save(rows)

    def run_queued(self):
        """Build queued summaries, oldest request first."""
        while not self._stop.is_set():
            queued = [row for row in self._rows().values() if row["status"] == "queued"]
            if not queued:
                return
            self._build(min(queued, key=lambda row: row["created_at"]))

    def _build(self, row):
        source_id = row["source_id"]
        attempts = row["attempts"] + 1
        self._update(source_id, status="running", attempts=attempts, error=None)
        try:
            if source_id not in self.library.videos:
                attempts = MAX_ATTEMPTS
                raise ValueError("This episode is no longer in the library.")
            digest = self.build_digest({
                "source_ids": [source_id],
                "language": row["language"],
                # Leave unset options out so the digest applies its own defaults.
                **{key: row[key] for key in ("provider", "model") if row[key]},
            })
        except CodexRunnerError as exc:
            code, message = exc.code, str(exc)
        except (NoveltyError, KeyAreasGenerationError) as exc:
            code, message = "DIGEST_GENERATION_FAILED", str(exc)
        except ValueError as exc:
            # The LLM gateway's own messages: missing API key, truncated, declined.
            code, message = "INVALID_INPUT", str(exc)
        except Exception:
            logger.exception("Summary failed for %s", source_id)
            code = "INTERNAL_ERROR"
            message = "The summary could not be built. Check the local server log for details."
        else:
            self._update(
                source_id,
                status="ready",
                digest_id=digest["digest_id"],
                tldr=digest["releases"][0]["tldr"],
                provider=digest["provider"],
                model=digest["model"],
            )
            return
        self._update(
            source_id,
            status="failed",
            attempts=attempts,
            error={"code": code, "message": message},
        )

    def _run(self):
        recovered = False
        while not self._stop.is_set():
            self._wake.clear()
            try:
                if not recovered:
                    self.recover()
                    recovered = True
                self.queue_new()
                self.run_queued()
            except Exception:
                logger.exception("Release summaries failed")
            self._wake.wait(CHECK_SECONDS)

    def start(self):
        """Start the background worker. Call it once, from the server that owns the library."""
        threading.Thread(target=self._run, name="release-summaries", daemon=True).start()

    def stop(self):
        """Start no further summaries."""
        self._stop.set()
        self._wake.set()
