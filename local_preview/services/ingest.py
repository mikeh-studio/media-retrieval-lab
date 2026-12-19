"""Ingest jobs, audio queue, video library operations, and ingest logs."""

from __future__ import annotations

import json
import re
import time
import uuid
from html import unescape
from pathlib import Path
from typing import List, Optional
from urllib.parse import parse_qs, quote, urlparse
from urllib.request import Request, urlopen

from local_preview.audio_ingest import AudioIngestQueue, IngestJob
from local_preview.job_store import record_job_result
from local_preview.services import _shared
from local_preview.services._shared import now_iso
from local_preview.services.search import normalize_language
from local_preview.subscription_ingest import SubscriptionSourceSkipped
from multilingual.source_model import canonical_url, is_youtube, normalize_source
from multilingual.video_library import TranscriptRequestPaused
from multilingual.youtube_metadata import YOUTUBE_INGEST_PAUSE_SECONDS, canonical_youtube_url


VIDEO_ID_RE = re.compile(r"[a-zA-Z0-9_-]{11}")
PLAYLIST_VIDEO_RE = re.compile(r'"videoId":"([a-zA-Z0-9_-]{11})"')
TITLE_PLACEHOLDER_RE = re.compile(r"^Video [a-zA-Z0-9_-]{11}$")


def extract_video_id(value: str) -> Optional[str]:
    raw = (value or "").strip()

    patterns = [
        r"(?:youtube\.com/watch\?[^\s]*v=)([a-zA-Z0-9_-]{11})",
        r"(?:youtu\.be/)([a-zA-Z0-9_-]{11})",
        r"(?:youtube\.com/embed/)([a-zA-Z0-9_-]{11})",
    ]

    for pattern in patterns:
        m = re.search(pattern, raw)
        if m:
            return m.group(1)

    if VIDEO_ID_RE.fullmatch(raw):
        return raw
    return None


def expand_playlist_ids(url: str) -> List[str]:
    parsed = urlparse(url)
    params = parse_qs(parsed.query)
    playlist_id = (params.get("list") or [None])[0]
    if not playlist_id:
        raise ValueError("Playlist URL must include list=<id>")

    req = Request(
        f"https://www.youtube.com/playlist?list={playlist_id}",
        headers={"User-Agent": "Mozilla/5.0"},
    )

    with urlopen(req, timeout=25) as response:
        html = response.read().decode("utf-8", errors="ignore")

    ids = list(dict.fromkeys(PLAYLIST_VIDEO_RE.findall(html)))
    if not ids:
        raise ValueError("Could not parse video IDs from playlist page")
    return ids


def fetch_video_title(video_id: str) -> Optional[str]:
    watch_url = canonical_youtube_url(video_id)
    user_agent = {"User-Agent": "Mozilla/5.0"}

    # First try oEmbed (lightweight and usually reliable without API keys).
    oembed_url = (
        "https://www.youtube.com/oembed"
        f"?url={quote(watch_url, safe='')}"
        "&format=json"
    )
    try:
        with urlopen(Request(oembed_url, headers=user_agent), timeout=10) as response:
            payload = json.loads(response.read().decode("utf-8", errors="ignore"))
            title = str(payload.get("title", "")).strip()
            if title:
                return title
    except Exception:
        pass

    # Fallback to watch page OpenGraph title.
    try:
        with urlopen(Request(watch_url, headers=user_agent), timeout=12) as response:
            html = response.read().decode("utf-8", errors="ignore")
        m = re.search(r'<meta property="og:title" content="([^"]+)"', html)
        if m:
            title = unescape(m.group(1)).strip()
            if title:
                return title
    except Exception:
        pass

    return None


class IngestServiceMixin:
    """Ingest jobs, audio queue, video library operations, and ingest logs."""

    REQUIRES_HOST = (
        "_audio_ingest",
        "_delete_ask_history",
        "_ensure_ask_history_loaded",
        "_library_source",
        "_mark_video_router_stale",
        "ask_history_summary",
        "engine",
        "ingest_job_store",
        "library_write_lock",
        "lock",
        "log_lock",
        "paths",
        "store",
        "title_cache",
        "video_router_lock",
    )
    OPTIONAL_HOST = ()

    def list_jobs(self) -> List[IngestJob]:
        return self.ingest_job_store.list()

    def get_job(self, job_id: str) -> Optional[IngestJob]:
        return self.ingest_job_store.get(job_id)

    def _store_job(self, job: IngestJob) -> None:
        self.ingest_job_store.put(job)

    def _update_job(self, job_id: str, **updates) -> None:
        self.ingest_job_store.update(job_id, **updates)

    def start_audio_ingest(self, payload: dict) -> IngestJob:
        """Submit audio to the server's single background worker."""
        return self._audio_queue().submit(payload)

    def _audio_queue(self):
        with self.lock:
            if self._audio_ingest is None:
                self._audio_ingest = AudioIngestQueue(
                    library=self.engine.library,
                    write_lock=self.library_write_lock,
                    root_dir=_shared.ROOT_DIR,
                    clock=now_iso,
                    store_job=self._store_job,
                    update_job=self._update_job,
                    mark_router_stale=self._mark_video_router_stale,
                )
            return self._audio_ingest

    @staticmethod
    def _is_placeholder_title(video_id: str, title: Optional[str]) -> bool:
        value = str(title or "").strip()
        return (
            (not value)
            or (value == f"Video {video_id}")
            or bool(TITLE_PLACEHOLDER_RE.fullmatch(value))
        )

    def _resolve_video_title(self, video_id: str, fallback: str) -> str:
        if video_id in self.title_cache:
            return self.title_cache[video_id]
        resolved = fetch_video_title(video_id) or fallback
        self.title_cache[video_id] = resolved
        return resolved

    def _hydrate_video_title(self, video_id: str) -> None:
        video = self.engine.library.videos.get(video_id)
        if not video or not is_youtube(video.get("source")):
            return
        current = str(video.get("title") or "").strip() or f"Video {video_id}"
        if not self._is_placeholder_title(video_id, current):
            return
        resolved = self._resolve_video_title(video_id, current)
        video["title"] = resolved
        if resolved != current:
            self._mark_video_router_stale()

    def list_videos(self):
        results = []
        # Iterate over a snapshot: title hydration and the history summary can wait
        # (network, ask_history_lock) while an ingest adds or deletes videos.
        for video_id in list(self.engine.library.videos):
            self._hydrate_video_title(video_id)
            refreshed = self.engine.library.videos.get(video_id)
            if refreshed is None:
                # Deleted while listing: skip rather than mix stale fields with live defaults.
                continue
            source = normalize_source(
                video_id,
                refreshed.get("source"),
                legacy=not isinstance(refreshed.get("source"), dict),
            )
            chunking = self.engine.library.get_video_chunking_metadata(video_id)
            results.append(
                {
                    "video_id": video_id,
                    "title": refreshed.get("title", f"Video {video_id}"),
                    "url": refreshed.get("url") or canonical_url(source),
                    "source": source,
                    "source_type": source["platform"],
                    "language": refreshed.get("language", "ja"),
                    "num_chunks": len(refreshed.get("chunks", [])),
                    "chunking_version": chunking["version"],
                    "chunking_stale": self.engine.library.video_chunking_is_stale(
                        video_id
                    ),
                    **self.ask_history_summary(video_id),
                }
            )
        return results

    def delete_video(self, video_id: str):
        with self.library_write_lock:
            # Finish any recovery before creating our own tombstone. A
            # missing video must still raise without marking unrelated history.
            self._ensure_ask_history_loaded()
            if video_id in self.engine.library.videos:
                with self.store.transaction() as conn:
                    conn.execute("""
                        INSERT INTO deleted_sources (video_id, deleted_at) VALUES (?, ?)
                        ON CONFLICT(video_id) DO UPDATE SET deleted_at = excluded.deleted_at
                    """, (video_id, now_iso()))
            # Hold the router lock through the save so an in-flight router
            # build cannot write the deleted source's excerpts back.
            saved = False
            try:
                with self.video_router_lock:
                    self.engine.library.remove_video(video_id)
                    self.engine.library.save()
                    saved = True
            finally:
                if saved:
                    self._mark_video_router_stale()
                    self.title_cache.pop(video_id, None)
            # Keep a previous confirmation if a second deletion of the same
            # ID fails. Re-ingesting a video cannot restore its old questions.
            with self.store.transaction() as conn:
                conn.execute(
                    "UPDATE deleted_sources SET confirmed_at = ? WHERE video_id = ?",
                    (now_iso(), video_id),
                )
            self._delete_ask_history(video_id)

    def append_ingest_log(
        self, *, level: str, event: str, message: str, **context
    ) -> None:
        """Append a structured event to the configured ingest log."""
        record = {
            "ts": now_iso(),
            "level": str(level or "info").lower(),
            "event": event,
            "message": message,
            **context,
        }
        self.paths.ingest_log_file.parent.mkdir(parents=True, exist_ok=True)
        with self.log_lock:
            with self.paths.ingest_log_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False))
                fh.write("\n")

    def _existing_log_paths(self) -> List[Path]:
        paths: List[Path] = []
        seen = set()
        for candidate in (self.paths.ingest_log_file, self.paths.legacy_ingest_log_file):
            if candidate and candidate.exists():
                key = str(candidate.resolve())
                if key in seen:
                    continue
                seen.add(key)
                paths.append(candidate)
        return paths

    def list_ingest_logs(
        self,
        *,
        limit: int = 200,
        level: Optional[str] = None,
        job_id: Optional[str] = None,
        video_id: Optional[str] = None,
        since: Optional[str] = None,
    ) -> List[dict]:
        safe_limit = max(1, min(int(limit), 5000))
        scoped_level = str(level or "").strip().lower()
        scoped_job = str(job_id or "").strip()
        scoped_video = str(video_id or "").strip()
        scoped_since = str(since or "").strip()

        log_paths = self._existing_log_paths()
        if not log_paths:
            return []

        rows: List[dict] = []
        with self.log_lock:
            for log_path in log_paths:
                for line in log_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    if (
                        scoped_level
                        and str(row.get("level") or "").lower() != scoped_level
                    ):
                        continue
                    if scoped_job and str(row.get("job_id") or "") != scoped_job:
                        continue
                    if scoped_video and str(row.get("video_id") or "") != scoped_video:
                        continue
                    if scoped_since and str(row.get("ts") or "") < scoped_since:
                        continue

                    rows.append(row)

        rows.sort(key=lambda row: str(row.get("ts") or ""), reverse=True)
        return rows[:safe_limit]

    def rechunk_from_transcript(self, source_id: str):
        """Reindex stored source evidence without acquiring a new transcript."""
        with self.library_write_lock:
            source_id = self.engine.library.rechunk_from_transcript(source_id)
            self._mark_video_router_stale()
        return source_id

    def ingest(
        self, *, url: str, mode: str, language: str, force: bool,
        stop_on_throttle=False, prepare_record=None,
    ):
        started_at = time.time()
        mode = (mode or "single").strip().lower()
        language = normalize_language(language)

        if mode not in {"single", "playlist"}:
            raise ValueError("mode must be single or playlist")

        targets: List[str]
        if mode == "playlist":
            targets = expand_playlist_ids(url)
        else:
            source_id = (url or "").strip()
            existing = self.engine.library.videos.get(source_id)
            video_id = (
                source_id
                if existing and not is_youtube(existing.get("source"))
                else extract_video_id(url)
            )
            if not video_id:
                raise ValueError("Invalid YouTube URL or video ID")
            targets = [video_id]

        self.append_ingest_log(
            level="info",
            event="ingest.request",
            message="ingest request accepted",
            mode=mode,
            language=language,
            target_count=len(targets),
            force=bool(force),
        )

        created = []
        skipped = []

        for idx, video_id in enumerate(targets):
            with self.library_write_lock:
                video_exists = video_id in self.engine.library.videos
                source = self._library_source(video_id)
                youtube = is_youtube(source)
                job_language = (
                    language if youtube else self.engine.library.videos[video_id]["language"]
                )
                video_is_stale = (
                    video_exists and self.engine.library.video_chunking_is_stale(video_id)
                )
            if (not force) and video_exists and (not video_is_stale):
                skipped.append(
                    {
                        "video_id": video_id,
                        "reason": "already_indexed",
                    }
                )
                self.append_ingest_log(
                    level="info",
                    event="job.skipped",
                    message="video already indexed; skipped",
                    video_id=video_id,
                    mode=mode,
                    language=job_language,
                )
                continue
            if (not force) and video_is_stale:
                self.append_ingest_log(
                    level="info",
                    event="job.reingest.stale_chunking",
                    message=(
                        "video uses stale chunking; re-ingesting"
                        if youtube
                        else "source uses stale chunking; rebuilding from stored transcript"
                    ),
                    video_id=video_id,
                    mode=mode,
                    language=job_language,
                )

            job_id = f"job_{uuid.uuid4()}"
            job_started = time.time()
            job = IngestJob(
                job_id=job_id,
                video_id=video_id,
                url=canonical_url(source),
                language=job_language,
                mode=mode,
                status="running",
                attempts=1,
                error_code=None,
                error_message=None,
                created_at=now_iso(),
                updated_at=now_iso(),
            )
            self._store_job(job)
            self.append_ingest_log(
                level="info",
                event="job.created",
                message="ingestion job created",
                job_id=job_id,
                video_id=video_id,
                mode=mode,
                language=job_language,
                attempts=1,
                status="running",
            )

            try:
                with self.library_write_lock:
                    if youtube:
                        options = {"stop_on_throttle": True} if stop_on_throttle else {}
                        if prepare_record is not None:
                            options["prepare_record"] = prepare_record
                        self.engine.library.add_video(video_id, language=language, **options)
                        try:
                            self.engine.library.backfill_source_metadata(
                                [video_id],
                                persist=False,
                            )
                        except Exception as metadata_exc:
                            self.append_ingest_log(
                                level="warning",
                                event="video.metadata.backfill.failed",
                                message="YouTube source metadata backfill failed",
                                job_id=job_id,
                                video_id=video_id,
                                error_message=str(metadata_exc)[:300],
                            )
                        self._hydrate_video_title(video_id)
                        if hasattr(self.engine.library, "save"):
                            try:
                                self.engine.library.save()
                            except Exception as save_exc:
                                if prepare_record is not None:
                                    raise
                                self.append_ingest_log(
                                    level="warning",
                                    event="library.save.failed",
                                    message="library save failed after ingestion",
                                    job_id=job_id,
                                    video_id=video_id,
                                    mode=mode,
                                    language=language,
                                    error_message=str(save_exc)[:300],
                                )
                        self._mark_video_router_stale()
                    else:
                        self.rechunk_from_transcript(video_id)
            except SubscriptionSourceSkipped as exc:
                record_job_result(
                    self._update_job, job_id, status="skipped", step="skipped",
                    progress=1.0, error_code=str(exc),
                )
                raise
            except Exception as exc:
                record_job_result(
                    self._update_job, job_id,
                    status="failed",
                    error_code="INGESTION_FAILED",
                    error_message=str(exc)[:500],
                )
                self.append_ingest_log(
                    level="error",
                    event="job.failed",
                    message="ingestion job failed",
                    job_id=job_id,
                    video_id=video_id,
                    mode=mode,
                    language=job_language,
                    attempts=1,
                    status="failed",
                    error_code="INGESTION_FAILED",
                    error_message=str(exc)[:500],
                    duration_ms=int((time.time() - job_started) * 1000),
                )
                created.append(
                    {
                        "job_id": job_id,
                        "video_id": video_id,
                        "language": job_language,
                        "status": "failed",
                        "error": str(exc)[:200],
                    }
                )
                if stop_on_throttle and isinstance(exc, TranscriptRequestPaused):
                    raise
            else:
                record_job_result(self._update_job, job_id, status="completed")
                self.append_ingest_log(
                    level="info",
                    event="job.completed",
                    message="ingestion job completed",
                    job_id=job_id,
                    video_id=video_id,
                    mode=mode,
                    language=job_language,
                    attempts=1,
                    status="completed",
                    duration_ms=int((time.time() - job_started) * 1000),
                )
                created.append(
                    {
                        "job_id": job_id,
                        "video_id": video_id,
                        "language": job_language,
                        "status": "completed",
                        "title": self.engine.library.videos.get(video_id, {}).get(
                            "title", f"Video {video_id}"
                        ),
                    }
                )

            # Gentle pacing helps avoid YouTube 429 throttling on playlist ingestion.
            if mode == "playlist" and idx < len(targets) - 1:
                self.append_ingest_log(
                    level="debug",
                    event="playlist.pacing",
                    message="playlist pacing delay before next video",
                    video_id=video_id,
                    delay_ms=int(YOUTUBE_INGEST_PAUSE_SECONDS * 1000),
                )
                time.sleep(YOUTUBE_INGEST_PAUSE_SECONDS)

        response = {
            "mode": mode,
            "queued_count": len(created),
            "skipped_count": len(skipped),
            "jobs": created,
            "skipped": skipped,
        }
        self.append_ingest_log(
            level="info",
            event="ingest.complete",
            message="ingest request finished",
            mode=mode,
            language=language,
            queued_count=len(created),
            skipped_count=len(skipped),
            duration_ms=int((time.time() - started_at) * 1000),
        )
        return response
