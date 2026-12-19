"""Search feedback storage and feedback-based reranking."""

from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Dict, List, Optional

from local_preview.feedback_keys import (
    feedback_chunk_key,
    feedback_query_hash,
    feedback_record_key,
    normalize_feedback_query,
)
from local_preview.services._shared import _jaccard_similarity, now_iso
from local_preview.services.search import (
    RETRIEVAL_MODES,
    lexical_token_version,
    normalize_language,
)
from local_preview.store.history import (
    StoreUnavailableError,
    check_skipped_rows,
    import_json_once,
    optional_record_int,
    read_feedback,
    require_imported,
    resolve_import_source,
    upsert_feedback,
    validate_record,
)
from multilingual.source_model import timestamp_url

logger = logging.getLogger(__name__)


REVIEW_LABELS = {"relevant", "not_relevant"}
FEEDBACK_RECENCY_HALFLIFE_DAYS = 30.0

# Used by feedback scoring and reported in retrieval diagnostics.
FEEDBACK_ALPHA_QUERY = 0.30
FEEDBACK_BETA_GLOBAL = 0.10
FEEDBACK_MAX_ADJUST = 0.35
FEEDBACK_MIN_SIMILARITY = 0.20


class FeedbackServiceMixin:
    """Search feedback storage and feedback-based reranking."""

    REQUIRES_HOST = (
        "_chunk_identity",
        "_feedback_import_error",
        "_feedback_loaded",
        "_infer_query_language",
        "_library_source",
        "_tokenize_for_lexical",
        "engine",
        "feedback",
        "feedback_index",
        "feedback_lock",
        "feedback_tuning_enabled",
        "paths",
        "store",
    )
    OPTIONAL_HOST = ()

    def _feedback_tunables(self) -> dict:
        """Report the current scoring parameters in retrieval diagnostics."""
        return {
            "alpha_query": FEEDBACK_ALPHA_QUERY,
            "beta_global": FEEDBACK_BETA_GLOBAL,
            "max_adjust": FEEDBACK_MAX_ADJUST,
            "min_similarity": FEEDBACK_MIN_SIMILARITY,
        }

    def _ensure_feedback_loaded(self) -> None:
        if self._feedback_loaded:
            return
        with self.feedback_lock:
            if self._feedback_loaded:
                return
            self._feedback_import_error = import_json_once(
                self.store, "search_feedback", self.paths.backups_dir,
                source=lambda: resolve_import_source(
                    self.paths.feedback_file, self.paths.legacy_feedback_file
                ),
                normalize=self._normalize_feedback_file, insert=self._import_feedback,
            )
            # A domain that was never imported has no rows, so this is empty
            # unless the error only blocks writes to committed data.
            with self.store.read() as conn:
                records = read_feedback(conn)
            # The active lexical tokenizer can change between server starts.
            for key, record in records.items():
                if record.get("token_version") != lexical_token_version():
                    records[key] = self._normalize_feedback_record(record)
            self.feedback = records
            self._rebuild_feedback_index()
            self._feedback_loaded = True

    def _normalize_feedback_file(self, raw) -> dict:
        if not isinstance(raw, (dict, list)):
            raise ValueError("Expected a feedback object or list")
        normalized = {}
        source_rows = {}
        skipped = 0
        for row in raw.values() if isinstance(raw, dict) else raw:
            try:
                record = self._normalize_feedback_record(row)
            except (TypeError, ValueError, OverflowError):
                record = None
            if not record:
                skipped += 1
                continue
            # Resolve duplicates within this file using only source dates.
            # Generated defaults must not override file order.
            key = record["key"]
            if key in source_rows:
                previous = self._feedback_date(source_rows[key])
                current = self._feedback_date(row)
                if previous and current and previous > current:
                    continue
            source_rows[key] = row
            normalized[key] = record
        check_skipped_rows("search_feedback", skipped, normalized)
        return normalized

    @staticmethod
    def _import_feedback(conn, records: dict) -> int:
        for record in records.values():
            upsert_feedback(conn, record)
        return len(records)

    def _require_feedback_for_write(self) -> None:
        self._ensure_feedback_loaded()
        if self._feedback_import_error:
            raise StoreUnavailableError(self._feedback_import_error)

    @staticmethod
    def _coerce_optional_float(value):
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _feedback_key(
        video_id: str, chunk_index: Optional[int], start: float, end: float
    ) -> str:
        return feedback_chunk_key(video_id, chunk_index, start, end)

    @staticmethod
    def _normalize_feedback_query(query: str) -> str:
        return normalize_feedback_query(query)

    @staticmethod
    def _feedback_query_hash(query: str, retrieval_mode: str) -> str:
        return feedback_query_hash(query, retrieval_mode)

    @staticmethod
    def _feedback_record_key(chunk_key: str, query_hash: str) -> str:
        return feedback_record_key(chunk_key, query_hash)

    def _normalize_feedback_record(self, row: dict) -> Optional[dict]:
        if not isinstance(row, dict):
            return None

        video_id = str(row.get("video_id") or "").strip()
        if not video_id:
            return None

        label = str(row.get("label") or "").strip().lower()
        if label not in REVIEW_LABELS:
            return None

        try:
            chunk_index = optional_record_int(row.get("chunk_index"))
            start = float(row.get("start", 0.0))
            end = float(row.get("end", start))
        except Exception:
            return None

        chunk_key = str(
            row.get("chunk_key") or row.get("feedback_key") or ""
        ).strip() or self._feedback_key(video_id, chunk_index, start, end)
        created_at = str(row.get("created_at") or now_iso())
        updated_at = str(row.get("updated_at") or created_at)
        query = str(row.get("query") or "")
        retrieval_mode = str(row.get("retrieval_mode") or "hybrid").strip().lower()
        if retrieval_mode not in RETRIEVAL_MODES:
            retrieval_mode = "hybrid"
        query_hash = str(row.get("query_hash") or "").strip() or (
            self._feedback_query_hash(query, retrieval_mode)
        )
        key = self._feedback_record_key(chunk_key, query_hash)
        query_language = normalize_language(
            str(row.get("query_language") or ""),
            fallback=self._infer_query_language(query),
        )
        query_tokens = row.get("query_tokens")
        token_version = str(row.get("token_version") or "").strip()
        # Stored tokens are only comparable to freshly tokenized queries when
        # they were produced by the active tokenizer; otherwise recompute from
        # the persisted query text.
        if isinstance(query_tokens, list) and token_version == lexical_token_version():
            normalized_tokens = [
                str(tok).strip().lower() for tok in query_tokens if str(tok).strip()
            ]
        else:
            normalized_tokens = self._tokenize_for_lexical(
                query, language=query_language
            )

        record = {
            "id": str(row.get("id") or f"fb_{uuid.uuid4().hex[:12]}"),
            "key": key,
            "chunk_key": chunk_key,
            "query_hash": query_hash,
            "query": query,
            "query_language": query_language,
            "query_tokens": normalized_tokens,
            "token_version": lexical_token_version(),
            "retrieval_mode": retrieval_mode,
            "model": str(row.get("model") or row.get("retrieval_mode") or "hybrid"),
            "label": label,
            "video_id": video_id,
            "chunk_index": chunk_index,
            "start": start,
            "end": end,
            "url": str(
                row.get("url")
                or timestamp_url(self._library_source(video_id, row.get("source")), start)
            ),
            "video_title": str(row.get("video_title") or f"Video {video_id}"),
            "language": normalize_language(str(row.get("language") or ""), fallback="ja"),
            "score": self._coerce_optional_float(row.get("score")),
            "dense_score": self._coerce_optional_float(row.get("dense_score")),
            "lexical_score": self._coerce_optional_float(row.get("lexical_score")),
            "hybrid_score": self._coerce_optional_float(row.get("hybrid_score")),
            "rank": optional_record_int(row.get("rank")),
            "created_at": created_at,
            "updated_at": updated_at,
        }
        validate_record(record)
        return record

    @staticmethod
    def _parse_iso_datetime(value: str) -> Optional[datetime]:
        text = str(value or "").strip()
        if not text:
            return None
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except Exception:
            return None
        if parsed.tzinfo is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)

    def _feedback_date(self, record: dict) -> Optional[datetime]:
        return self._parse_iso_datetime(record.get("updated_at")) or self._parse_iso_datetime(
            record.get("created_at")
        )

    def _rebuild_feedback_index(self) -> None:
        index: Dict[str, dict] = {}
        for record in self.feedback.values():
            key = str(record.get("chunk_key") or record.get("key") or "").strip()
            label = str(record.get("label") or "").strip().lower()
            if not key or label not in REVIEW_LABELS:
                continue
            entry = index.setdefault(
                key,
                {
                    "relevant_count": 0,
                    "not_relevant_count": 0,
                    "entries": [],
                },
            )
            if label == "relevant":
                entry["relevant_count"] += 1
            else:
                entry["not_relevant_count"] += 1
            entry["entries"].append(record)
        self.feedback_index = index

    def _compute_feedback_adjustment(
        self, *, query_tokens: List[str], chunk_key: str
    ) -> dict:
        feedback = self.feedback_index.get(chunk_key)
        if not feedback:
            return {
                "adjustment": 0.0,
                "query_matches": 0,
                "relevant_count": 0,
                "not_relevant_count": 0,
                "applied": False,
            }

        relevant_count = int(feedback.get("relevant_count", 0))
        not_relevant_count = int(feedback.get("not_relevant_count", 0))
        query_weight_sum = 0.0
        query_signal_sum = 0.0
        query_matches = 0
        now_dt = datetime.now(timezone.utc)

        for record in feedback.get("entries", []):
            label = str(record.get("label") or "").strip().lower()
            if label not in REVIEW_LABELS:
                continue
            past_tokens = record.get("query_tokens")
            if not isinstance(past_tokens, list):
                continue
            similarity = _jaccard_similarity(
                query_tokens, [str(tok).strip().lower() for tok in past_tokens]
            )
            if similarity < FEEDBACK_MIN_SIMILARITY:
                continue
            updated_dt = self._feedback_date(record)
            if updated_dt is None:
                age_days = 0.0
            else:
                age_days = max(0.0, (now_dt - updated_dt).total_seconds() / 86400.0)
            recency_weight = math.exp(
                -math.log(2.0) * age_days / FEEDBACK_RECENCY_HALFLIFE_DAYS
            )
            weight = similarity * recency_weight
            if weight <= 0.0:
                continue
            label_value = 1.0 if label == "relevant" else -1.0
            query_signal_sum += label_value * weight
            query_weight_sum += weight
            query_matches += 1

        query_component = (
            (query_signal_sum / query_weight_sum) if query_weight_sum > 0.0 else 0.0
        )
        global_component = (relevant_count - not_relevant_count) / float(
            relevant_count + not_relevant_count + 2
        )
        adjustment = (FEEDBACK_ALPHA_QUERY * query_component) + (
            FEEDBACK_BETA_GLOBAL * global_component
        )
        adjustment = max(
            -FEEDBACK_MAX_ADJUST, min(FEEDBACK_MAX_ADJUST, adjustment)
        )
        return {
            "adjustment": float(adjustment),
            "query_matches": query_matches,
            "relevant_count": relevant_count,
            "not_relevant_count": not_relevant_count,
            "applied": (query_matches > 0) or (relevant_count + not_relevant_count > 0),
        }

    def _apply_feedback_rerank(
        self, *, query: str, rows: List[dict], enabled: Optional[bool] = None
    ) -> dict:
        tuning_enabled = self.feedback_tuning_enabled if enabled is None else bool(enabled)
        if not rows:
            return {"results": [], "adjusted_count": 0}
        if tuning_enabled:
            try:
                self._ensure_feedback_loaded()
            except Exception:
                # Search must not fail because feedback storage is busy or
                # broken. Return unadjusted results; the load retries later.
                logger.warning("Feedback unavailable; returning unadjusted results", exc_info=True)
                tuning_enabled = False

        query_language = self._infer_query_language(query)
        query_tokens = self._tokenize_for_lexical(query, language=query_language)
        annotated: List[dict] = []
        adjusted_count = 0
        for row in rows:
            item = dict(row)
            base_score = float(item.get("score", 0.0))
            item["base_score"] = base_score
            if tuning_enabled:
                feedback = self._compute_feedback_adjustment(
                    query_tokens=query_tokens, chunk_key=self._chunk_identity(item)
                )
                adjustment = float(feedback["adjustment"])
            else:
                feedback = {
                    "query_matches": 0,
                    "relevant_count": 0,
                    "not_relevant_count": 0,
                    "applied": False,
                }
                adjustment = 0.0
            item["feedback_adjustment"] = adjustment
            item["feedback_signal"] = {
                "applied": bool(feedback["applied"] and tuning_enabled),
                "query_matches": int(feedback["query_matches"]),
                "relevant_count": int(feedback["relevant_count"]),
                "not_relevant_count": int(feedback["not_relevant_count"]),
            }
            item["score"] = base_score + adjustment
            if abs(adjustment) > 1e-12:
                adjusted_count += 1
            annotated.append(item)

        annotated.sort(
            key=lambda row: (
                float(row.get("score", 0.0)),
                -int(row.get("rank", 10**9)),
            ),
            reverse=True,
        )
        for idx, row in enumerate(annotated, start=1):
            row["rank"] = idx
        return {
            "results": annotated,
            "adjusted_count": adjusted_count,
        }

    def save_search_feedback(self, payload: dict) -> dict:
        self._require_feedback_for_write()
        query = str(payload.get("query") or "").strip()
        retrieval_mode = str(payload.get("retrieval_mode") or "").strip().lower()
        model = str(payload.get("model") or "").strip().lower()
        label = str(payload.get("label") or "").strip().lower()
        video_id = str(payload.get("video_id") or "").strip()

        if not query:
            raise ValueError("query is required")
        if retrieval_mode not in RETRIEVAL_MODES:
            raise ValueError("retrieval_mode must be one of: dense, hybrid, lexical")
        if label not in REVIEW_LABELS:
            raise ValueError("label must be one of: relevant, not_relevant")
        if not video_id:
            raise ValueError("video_id is required")

        chunk_index = optional_record_int(payload.get("chunk_index"))
        start = float(payload.get("start", 0.0))
        end = float(payload.get("end", start))
        rank = optional_record_int(payload.get("rank"))
        chunk_key = self._feedback_key(video_id, chunk_index, start, end)
        query_hash = self._feedback_query_hash(query, retrieval_mode)
        identity = self._feedback_record_key(chunk_key, query_hash)
        now = now_iso()
        query_language = self._infer_query_language(query)
        query_tokens = self._tokenize_for_lexical(query, language=query_language)

        with self.feedback_lock:
            existing = self.feedback.get(identity)
            resolved_model = (
                model
                or (
                    str(existing.get("model") or "").strip().lower()
                    if isinstance(existing, dict)
                    else ""
                )
                or retrieval_mode
            )
            record = {
                "id": existing.get("id")
                if isinstance(existing, dict)
                else f"fb_{uuid.uuid4().hex[:12]}",
                "key": identity,
                "chunk_key": chunk_key,
                "query_hash": query_hash,
                "query": query,
                "query_language": query_language,
                "query_tokens": query_tokens,
                "retrieval_mode": retrieval_mode,
                "model": resolved_model,
                "label": label,
                "video_id": video_id,
                "chunk_index": chunk_index,
                "start": start,
                "end": end,
                "url": str(
                    payload.get("url")
                    or timestamp_url(self._library_source(video_id, payload.get("source")), start)
                ),
                "video_title": str(payload.get("video_title") or f"Video {video_id}"),
                "language": normalize_language(payload.get("language"), fallback="ja"),
                "score": self._coerce_optional_float(payload.get("score")),
                "dense_score": self._coerce_optional_float(payload.get("dense_score")),
                "lexical_score": self._coerce_optional_float(
                    payload.get("lexical_score")
                ),
                "hybrid_score": self._coerce_optional_float(
                    payload.get("hybrid_score")
                ),
                "rank": rank,
                "created_at": existing.get("created_at")
                if isinstance(existing, dict)
                else now,
                "updated_at": now,
            }
            with self.store.transaction() as conn:
                # Another process may have saved this review since our cache
                # loaded. Keep its identity, and its model unless one was given.
                row = conn.execute(
                    "SELECT record FROM search_feedback WHERE key = ?", (identity,)
                ).fetchone()
                if row:
                    committed = json.loads(row[0])
                    record["id"] = committed.get("id") or record["id"]
                    record["created_at"] = committed.get("created_at") or record["created_at"]
                    if not model:
                        record["model"] = (
                            str(committed.get("model") or "").strip().lower() or retrieval_mode
                        )
                else:
                    # Deleted elsewhere since our cache loaded: a new review.
                    record["id"] = f"fb_{uuid.uuid4().hex[:12]}"
                    record["created_at"] = now
                    record["model"] = model or retrieval_mode
                # The live save response predates token_version. Store the full
                # normalized shape that the JSON loader exposed after a restart.
                upsert_feedback(conn, self._normalize_feedback_record(record))
            self.feedback[identity] = record
            self._rebuild_feedback_index()
            return record

    def list_search_feedback(
        self,
        *,
        video_id: Optional[str] = None,
        label: Optional[str] = None,
        query: Optional[str] = None,
        limit: int = 500,
    ) -> List[dict]:
        self._ensure_feedback_loaded()
        scoped_video = str(video_id or "").strip()
        scoped_label = str(label or "").strip().lower()
        scoped_query = self._normalize_feedback_query(query or "")
        safe_limit = max(1, min(int(limit), 5000))

        with self.feedback_lock:
            rows = list(self.feedback.values())

        if scoped_video:
            rows = [
                row for row in rows if str(row.get("video_id") or "") == scoped_video
            ]
        if scoped_label in REVIEW_LABELS:
            rows = [
                row
                for row in rows
                if str(row.get("label") or "").lower() == scoped_label
            ]
        if scoped_query:
            rows = [
                row
                for row in rows
                if self._normalize_feedback_query(row.get("query") or "")
                == scoped_query
            ]

        rows.sort(key=lambda row: str(row.get("updated_at") or ""), reverse=True)
        return rows[:safe_limit]

    def delete_search_feedback(
        self,
        *,
        video_id: Optional[str] = None,
        label: Optional[str] = None,
    ) -> int:
        self._require_feedback_for_write()
        scoped_video = str(video_id or "").strip()
        scoped_label = str(label or "").strip().lower()

        if scoped_label and scoped_label not in REVIEW_LABELS:
            raise ValueError("label must be one of: relevant, not_relevant")
        if not scoped_video and not scoped_label:
            raise ValueError("at least one filter is required: video_id or label")

        def matches(row: dict) -> bool:
            return (not scoped_video or str(row.get("video_id") or "") == scoped_video) and (
                not scoped_label or str(row.get("label") or "").lower() == scoped_label
            )

        with self.feedback_lock:
            # Match against committed rows, not this process's cache, so a
            # stale cache can never delete a review that has since changed.
            with self.store.transaction() as conn:
                require_imported(conn, "search_feedback")
                keys = [
                    key for key, record in conn.execute("SELECT key, record FROM search_feedback")
                    if matches(json.loads(record))
                ]
                conn.executemany("DELETE FROM search_feedback WHERE key = ?", [(k,) for k in keys])
            if not keys:
                return 0
            for key in keys:
                self.feedback.pop(key, None)
            self._rebuild_feedback_index()
            return len(keys)

    def list_feedback_videos(self) -> List[dict]:
        self._ensure_feedback_loaded()
        with self.feedback_lock:
            rows = list(self.feedback.values())

        by_video: Dict[str, dict] = {}
        for row in rows:
            video_id = str(row.get("video_id") or "").strip()
            if not video_id:
                continue

            entry = by_video.setdefault(
                video_id,
                {
                    "video_id": video_id,
                    "title": str(row.get("video_title") or f"Video {video_id}"),
                    "video_title": str(row.get("video_title") or f"Video {video_id}"),
                    "review_count": 0,
                    "relevant_count": 0,
                    "not_relevant_count": 0,
                },
            )
            entry["review_count"] += 1
            if row.get("label") == "relevant":
                entry["relevant_count"] += 1
            elif row.get("label") == "not_relevant":
                entry["not_relevant_count"] += 1

        for video_id, video_data in self.engine.library.videos.items():
            if video_id not in by_video:
                continue
            title = str(video_data.get("title") or "").strip()
            if title:
                by_video[video_id]["title"] = title
                by_video[video_id]["video_title"] = title

        results = list(by_video.values())
        results.sort(key=lambda row: (-row["review_count"], row["video_id"]))
        return results
