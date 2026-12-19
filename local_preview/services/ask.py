"""Grounded answers and per-video Ask history."""

from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from copy import deepcopy
from typing import List, Optional

from local_preview import grounded_answer
from local_preview.ask_telemetry import AskTelemetry, time_stage
from local_preview.grounded_answer import (
    ANSWER_CONFIDENCE_LEVELS,
    ANSWER_STATUSES,
    build_citation_catalog,
    build_grounded_answer_messages,
    build_retrieved_chunks_payload,
    cap_confidence,
    default_error_answer,
    default_insufficient_answer,
    localize_evidence_warnings,
    normalize_grounded_answer_payload,
)
from local_preview.services._shared import (
    ASK_PROVIDERS,
    DEFAULT_ASK_PROVIDER,
    _extract_json_payload,
    _provider_error_message,
    now_iso,
)
from local_preview.services.search import normalize_language, strongest_evidence
from local_preview.store.history import (
    StoreUnavailableError,
    check_skipped_rows,
    imported,
    import_json_once,
    insert_history,
    read_ask_history,
    require_imported,
    resolve_import_source,
    validate_record,
)
from multilingual.source_model import canonical_url, normalize_source, timestamp_url


DEFAULT_MULTI_VECTOR_ASK_K = 10
ASK_MAX_TOKENS = 2000
# Grounded Q&A must return strict JSON with faithful, citation-backed claims.
# Keep sampling low so JSON stays parseable and answers stay grounded; higher
# temperatures raise both parse failures and hallucination risk on this task.
ASK_TEMPERATURE = 0.2
ASK_HISTORY_LIMIT_PER_VIDEO = 20
ASK_HISTORY_LIST_LIMIT_MAX = 100
# Row fields measured against a particular question.
QUERY_SCORE_KEYS = frozenset({
    "rank", "score", "scope_rank", "scope_score", "dense_score", "lexical_score",
    "multilingual_score", "feedback_adjustment",
})


def answer_grounding_kwargs(retrieval: dict) -> dict:
    """Return the ``ask_with_sources`` evidence arguments a retrieval asks for.

    Video-first retrieval records ``answer_grounding`` when its chunks come from
    language scopes. With one scope, the final evidence check uses that scope's
    question and query language instead of the original question. When several
    scopes were searched, ``scopes`` also lets the check judge each surviving
    scope's chunks on its own question, retrieval mode and ranks, and
    ``evidence`` carries routing's own decision on the kept chunks, which Ask
    reuses when it answers from exactly those chunks.
    """
    grounding = (retrieval.get("details") or {}).get("answer_grounding") or {}
    kwargs = {}
    if grounding.get("scopes"):
        kwargs["evidence_scopes"] = list(grounding["scopes"])
    if grounding.get("question"):
        kwargs["evidence_question"] = grounding["question"]
        kwargs["evidence_language"] = grounding.get("query_language")
    if grounding.get("evidence"):
        kwargs["evidence_assessment"] = grounding["evidence"]
    return kwargs


def answer_retrieval(service, question, retrieve, *, provider, model):
    """Run retrieval and grounding with one request-local telemetry scope."""
    with AskTelemetry() as trace:
        retrieval = retrieve()
        retrieved_at = time.perf_counter()
        answer = service.ask_with_sources(
            question, retrieval["results"], retrieval_mode=retrieval["retrieval_mode"],
            provider=provider, model=model, **answer_grounding_kwargs(retrieval),
        )
        answer.update(trace.finish(retrieval["details"], retrieved_at))
    return retrieval, answer


class _DeletionMarkPending(Exception):
    """A deletion mark appeared after the lock-free check; retry under the library lock."""


class AskServiceMixin:
    """Grounded answers and per-video Ask history."""

    REQUIRES_HOST = (
        "_ask_history_import_error",
        "_ask_history_loaded",
        "_chunk_identity",
        "_evidence_fingerprint",
        "_infer_query_language",
        "_library_source",
        "_llm_text_response",
        "_resolve_llm_model",
        "_tokenize_for_lexical",
        "ask_history",
        "ask_history_lock",
        "engine",
        "library_write_lock",
        "paths",
        "store",
    )
    OPTIONAL_HOST = ()

    def _ensure_ask_history_loaded(self) -> None:
        if self._ask_history_loaded:
            return
        with self.ask_history_lock:
            if self._ask_history_loaded:
                return
            self._ask_history_import_error = import_json_once(
                self.store, "ask_history", self.paths.backups_dir,
                source=lambda: resolve_import_source(
                    self.paths.ask_history_file, self.paths.legacy_ask_history_file
                ),
                normalize=self._normalize_ask_history_file, insert=self._import_ask_history,
            )
            if self._ask_history_import_error:
                self.ask_history = {}
            else:
                with self.store.read() as conn:
                    pending = conn.execute("SELECT 1 FROM deleted_sources LIMIT 1").fetchone()
                if pending:
                    with self.store.transaction() as conn:
                        for video_id in self._consume_history_deletions(conn):
                            conn.execute("DELETE FROM ask_history WHERE video_id = ?", (video_id,))
                with self.store.read() as conn:
                    self.ask_history = read_ask_history(conn)
            self._ask_history_loaded = True

    def _consume_history_deletions(self, conn) -> set[str]:
        """Resolve marks against the loaded library in the caller's transaction."""
        # Only an unconfirmed mark needs the saved library to resolve a crash.
        deleted = {
            video_id for video_id, confirmed in conn.execute(
                "SELECT video_id, confirmed_at FROM deleted_sources"
            )
            if confirmed is not None or video_id not in self.engine.library.videos
        }
        conn.execute("DELETE FROM deleted_sources")
        return deleted

    def ask_history_summary(self, video_id: str) -> dict:
        """Return the history fields for one video in the library listing."""
        self._ensure_ask_history_loaded()
        with self.ask_history_lock:
            rows = self.ask_history.get(video_id, [])
            return {
                "ask_history_count": len(rows),
                "last_ask_at": rows[0].get("created_at") if rows else None,
            }

    def _normalize_ask_history_sources(self, sources: List[dict]) -> List[dict]:
        normalized = []
        for row in sources or []:
            if not isinstance(row, dict):
                continue
            video_id = str(row.get("video_id") or "").strip()
            if not video_id:
                continue
            start = float(row.get("start", 0.0))
            end = float(row.get("end", start))
            chunk_index = row.get("chunk_index")
            source = self._library_source(video_id, row.get("source"))
            normalized.append(
                {
                    "video_id": video_id,
                    "video_title": str(row.get("video_title") or video_id).strip(),
                    "video_url": str(row.get("video_url") or canonical_url(source)).strip(),
                    "language": normalize_language(str(row.get("language") or ""), fallback="ja"),
                    "chunk_index": int(chunk_index)
                    if chunk_index is not None and str(chunk_index).strip() != ""
                    else None,
                    "text": str(row.get("text") or "").strip(),
                    "start": start,
                    "end": end,
                    "url": str(row.get("url") or timestamp_url(source, start)).strip(),
                }
            )
        return normalized

    @staticmethod
    def _normalize_ask_history_citations(citations: List[dict]) -> List[dict]:
        normalized = []
        for row in citations or []:
            if not isinstance(row, dict):
                continue
            video_id = str(row.get("video_id") or "").strip()
            if not video_id:
                continue
            start_seconds = float(row.get("start_seconds", row.get("start", 0.0)))
            end_seconds = float(row.get("end_seconds", row.get("end", start_seconds)))
            citation_id = row.get("citation_id")
            try:
                normalized_citation_id = int(citation_id)
            except (TypeError, ValueError):
                normalized_citation_id = len(normalized) + 1
            chunk_index = row.get("chunk_index")
            try:
                normalized_chunk_index = (
                    int(chunk_index)
                    if chunk_index is not None and str(chunk_index).strip() != ""
                    else None
                )
            except (TypeError, ValueError):
                normalized_chunk_index = None
            normalized.append(
                {
                    "citation_id": normalized_citation_id,
                    "video_id": video_id,
                    "video_title": str(row.get("video_title") or video_id).strip(),
                    "chunk_id": str(
                        row.get("chunk_id")
                        or f"{video_id}:{int(start_seconds * 1000)}:{int(end_seconds * 1000)}"
                    ).strip(),
                    "chunk_index": normalized_chunk_index,
                    "start_seconds": start_seconds,
                    "end_seconds": end_seconds,
                    "timestamp_label": str(row.get("timestamp_label") or "").strip(),
                    "timestamp_range_label": str(
                        row.get("timestamp_range_label") or ""
                    ).strip(),
                    "snippet": str(row.get("snippet") or "").strip(),
                    "reason": str(row.get("reason") or "").strip(),
                    "url": str(row.get("url") or "").strip(),
                }
            )
        return normalized

    @staticmethod
    def _ask_history_source_fingerprint(sources: List[dict]) -> str:
        payload = [
            {
                "video_id": str(row.get("video_id") or "").strip(),
                "chunk_index": row.get("chunk_index"),
                "start": round(float(row.get("start", 0.0)), 3),
                "end": round(float(row.get("end", row.get("start", 0.0))), 3),
            }
            for row in sources
        ]
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _normalize_ask_history_record(self, video_id: str, row: dict) -> Optional[dict]:
        if not isinstance(row, dict):
            return None
        scoped_video_id = str(video_id or row.get("video_id") or "").strip()
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not scoped_video_id or not question:
            return None

        video = self.engine.library.videos.get(scoped_video_id, {})
        title = str(
            row.get("video_title") or video.get("title") or f"Video {scoped_video_id}"
        ).strip()
        language = normalize_language(
            str(row.get("language") or ""),
            fallback=normalize_language(video.get("language"), fallback="ja"),
        )
        sources = self._normalize_ask_history_sources(row.get("sources") or [])
        citations = self._normalize_ask_history_citations(row.get("citations") or [])
        chunking = (
            self.engine.library.get_video_chunking_metadata(scoped_video_id)
            if hasattr(self.engine.library, "get_video_chunking_metadata")
            else {"version": "unknown"}
        )
        record = {
            "id": str(row.get("id") or f"ask_{uuid.uuid4()}").strip(),
            "video_id": scoped_video_id,
            "video_title": title,
            "url": str(
                row.get("url")
                or video.get("url")
                or canonical_url(normalize_source(scoped_video_id, video.get("source")))
            ).strip(),
            "language": language,
            "question": question,
            "k": max(1, int(row.get("k", 5) or 5)),
            "retrieval_mode": str(row.get("retrieval_mode") or "hybrid")
            .strip()
            .lower(),
            "provider": str(row.get("provider") or DEFAULT_ASK_PROVIDER)
            .strip()
            .lower(),
            "model": str(row.get("model") or "").strip(),
            "status": str(row.get("status") or "answered").strip().lower()
            if str(row.get("status") or "answered").strip().lower() in ANSWER_STATUSES
            else "answered",
            "confidence": str(row.get("confidence") or "low").strip().lower()
            if str(row.get("confidence") or "low").strip().lower()
            in ANSWER_CONFIDENCE_LEVELS
            else "low",
            "answer": answer,
            "sources": sources,
            "citations": citations,
            "warnings": [
                str(item).strip()
                for item in (row.get("warnings") or [])
                if str(item).strip()
            ],
            "retrieved_chunks": deepcopy(row.get("retrieved_chunks") or []),
            "retrieval_details": deepcopy(row.get("retrieval_details") or {}),
            "created_at": str(row.get("created_at") or now_iso()).strip(),
            "chunking_version": str(
                row.get("chunking_version") or chunking.get("version") or "unknown"
            ).strip(),
            "source_fingerprint": str(
                row.get("source_fingerprint")
                or self._ask_history_source_fingerprint(sources)
            ).strip(),
        }
        validate_record(record)
        return record

    def _normalize_ask_history_file(self, raw) -> dict:
        if not isinstance(raw, dict):
            raise ValueError("Expected an Ask history object")
        normalized = {}
        skipped = 0
        for video_id, rows in raw.items():
            if not isinstance(rows, list):
                skipped += 1
                continue
            items = []
            for row in rows:
                try:
                    record = self._normalize_ask_history_record(video_id, row)
                except (TypeError, ValueError, OverflowError):
                    record = None
                if record:
                    items.append(record)
                else:
                    skipped += 1
            if items:
                items.sort(key=lambda item: item["created_at"], reverse=True)
                normalized[str(video_id).strip()] = items[:ASK_HISTORY_LIMIT_PER_VIDEO]
        check_skipped_rows("ask_history", skipped, normalized)
        return normalized

    def _import_ask_history(self, conn, history: dict) -> int:
        deleted = self._consume_history_deletions(conn)
        written = 0
        for video_id, rows in history.items():
            if video_id not in deleted:
                insert_history(conn, video_id, rows, ASK_HISTORY_LIMIT_PER_VIDEO)
                written += len(rows)
        return written

    def _require_ask_history_import(self) -> None:
        self._ensure_ask_history_loaded()
        if self._ask_history_import_error:
            raise StoreUnavailableError(self._ask_history_import_error)

    def require_ask_history_writable(self) -> None:
        """Check the current ledger before spending time or tokens on a scoped answer."""
        self._require_ask_history_import()
        with self.store.read() as conn:
            require_imported(conn, "ask_history")

    def save_ask_history(self, payload: dict) -> dict:
        self._require_ask_history_import()
        record = self._normalize_ask_history_record(payload.get("video_id"), payload)
        if not record:
            raise ValueError("video_id and question are required")
        video_id = record["video_id"]
        with self.store.read() as conn:
            marked = conn.execute(
                "SELECT 1 FROM deleted_sources WHERE video_id = ?", (video_id,)
            ).fetchone()
        if not marked:
            # Common path: never wait on library_write_lock, which ingests
            # hold for a whole fetch and embed.
            try:
                with self.ask_history_lock:
                    return self._store_ask_history(record, resolve_mark=False)
            except _DeletionMarkPending:
                pass  # A delete started after the check. Resolve it below.
        # Rare path: judge a deletion mark only while no delete_video is saving
        # the library, so library membership is settled.
        with self.library_write_lock, self.ask_history_lock:
            return self._store_ask_history(record, resolve_mark=True)

    def _store_ask_history(self, record: dict, *, resolve_mark: bool) -> dict:
        video_id = record["video_id"]
        reset = False
        with self.store.transaction() as conn:
            mark = conn.execute(
                "SELECT confirmed_at FROM deleted_sources WHERE video_id = ?", (video_id,)
            ).fetchone()
            if mark:
                if not resolve_mark:
                    raise _DeletionMarkPending()  # Rolls back; nothing written.
                require_imported(conn, "ask_history")
                # Same rule as restart recovery: a confirmed deletion, or a
                # video that is gone, means the old rows were deleted by the
                # user. An unconfirmed mark for a present video is a failed
                # delete, so its history stays.
                if mark[0] is not None or video_id not in self.engine.library.videos:
                    conn.execute("DELETE FROM ask_history WHERE video_id = ?", (video_id,))
                    reset = True
                conn.execute("DELETE FROM deleted_sources WHERE video_id = ?", (video_id,))
            insert_history(conn, video_id, [record], ASK_HISTORY_LIMIT_PER_VIDEO)
        if reset:
            # Reinsert the video at its new position for cross-video ties.
            self.ask_history.pop(video_id, None)
        rows = list(self.ask_history.get(video_id, []))
        rows.insert(0, record)
        rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
        self.ask_history[video_id] = rows[:ASK_HISTORY_LIMIT_PER_VIDEO]
        return deepcopy(record)

    def list_ask_history(
        self,
        *,
        video_id: Optional[str] = None,
        limit: int = ASK_HISTORY_LIMIT_PER_VIDEO,
    ) -> List[dict]:
        self._ensure_ask_history_loaded()
        safe_limit = max(
            1,
            min(int(limit or ASK_HISTORY_LIMIT_PER_VIDEO), ASK_HISTORY_LIST_LIMIT_MAX),
        )
        scoped_video_id = str(video_id or "").strip()
        with self.ask_history_lock:
            if scoped_video_id:
                rows = list(self.ask_history.get(scoped_video_id, []))
            else:
                rows = [row for items in self.ask_history.values() for row in items]
        rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
        return deepcopy(rows[:safe_limit])

    def _delete_ask_history(self, video_id: str) -> None:
        self._ensure_ask_history_loaded()
        scoped_video_id = str(video_id or "").strip()
        if self._ask_history_import_error or not scoped_video_id:
            return
        with self.ask_history_lock:
            with self.store.transaction() as conn:
                if not imported(conn, "ask_history"):
                    return
                conn.execute("DELETE FROM ask_history WHERE video_id = ?", (scoped_video_id,))
                conn.execute("DELETE FROM deleted_sources WHERE video_id = ?", (scoped_video_id,))
            self.ask_history.pop(scoped_video_id, None)

    def ask_with_sources(
        self,
        question: str,
        sources: List[dict],
        provider: str = DEFAULT_ASK_PROVIDER,
        retrieval_mode: str = "hybrid",
        model: Optional[str] = None,
        evidence_question: Optional[str] = None,
        evidence_language: Optional[str] = None,
        max_output_tokens: int = ASK_MAX_TOKENS,
        strict_evidence: bool = False,
        output_language: Optional[str] = None,
        evidence_scopes: Optional[List[dict]] = None,
        evidence_assessment: Optional[dict] = None,
    ) -> dict:
        """Answer from ``sources`` after the grounded-evidence check.

        ``evidence_scopes`` (each a ``question``, ``query_language`` and
        ``video_ids``) checks each scope's sources against its own question, at
        the rank each source had in its own scope's search (``scope_rank``), as
        routing assessed them, in each scope's own retrieval mode. The scopes'
        rows are also judged together, so excerpts from different languages
        corroborate each other. The strongest passing assessment is the
        evidence, whatever order the scopes come in. If none passes and the
        scopes cover every source, that failed decision stands; otherwise the
        check falls back to every source against ``evidence_question`` or
        ``question``. ``evidence_assessment`` (``assessment`` and ``chunk_ids``)
        is routing's decision on the chunks it kept; it is reused as is when
        ``sources`` are exactly those chunks with the same text and times
        (``fingerprint``), so both checks always agree. Its ``question`` must
        match ``question``; otherwise all the grounding arguments are ignored.
        """
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        evidence_sources = sources
        if evidence_assessment and evidence_assessment.get("question") != question:
            # Grounding made for another question says nothing about this one.
            # Drop it, and judge the sources on their text alone: their ranks
            # and scores were measured against the other question.
            evidence_assessment = None
            evidence_scopes = None
            evidence_question = None
            evidence_language = None
            evidence_sources = [
                {key: value for key, value in row.items() if key not in QUERY_SCORE_KEYS}
                for row in sources
            ]

        answer_language = output_language or self._infer_query_language(question)
        selected_model = self._resolve_llm_model(scoped_provider, model)
        retrieved_chunks = build_retrieved_chunks_payload(sources)
        citations = build_citation_catalog(sources)

        if not sources:
            return {
                "status": "insufficient_evidence",
                "answer": default_insufficient_answer(answer_language),
                "confidence": "low",
                "citations": [],
                "retrieved_chunks": [],
                "warnings": [
                    "No transcript chunks matched the question."
                    if answer_language != "ja"
                    else "質問に合う書き起こしチャンクが見つかりませんでした。"
                ],
                "sources": [],
                "provider": scoped_provider,
                "model": selected_model,
            }

        # Explicitly selected canonical passages do not carry trusted retrieval
        # scores. Do not apply the retrieval-score gate to this separate flow;
        # ask the model to abstain when the selected evidence is insufficient.
        def assess(rows, scope_question, scope_language, scope_mode=None):
            return grounded_answer.assess_grounded_answer_evidence(
                question=scope_question,
                rows=rows,
                retrieval_mode=scope_mode or retrieval_mode,
                tokenize_fn=self._tokenize_for_lexical,
                answer_language=answer_language,
                query_language=scope_language,
            )

        evidence = None
        if strict_evidence:
            evidence = {"sufficient": True, "warnings": [], "confidence_cap": "medium"}
        elif (
            evidence_assessment
            and evidence_assessment.get("assessment")
            and evidence_assessment.get("fingerprint")
            == self._evidence_fingerprint(sources)
        ):
            # Same chunks with the same text and times: routing's decision holds,
            # with its warnings shown in this answer's language.
            evidence = dict(evidence_assessment["assessment"])
            evidence["warnings"] = localize_evidence_warnings(
                list(evidence.get("warnings") or []), answer_language
            )
        candidates = []
        scoped_evidence = []
        covered = set()
        for scope in [] if evidence is not None else evidence_scopes or []:
            scope_ids = set(scope.get("video_ids") or [])
            scope_rows = [
                {
                    **row,
                    "rank": row.get("scope_rank") or row.get("rank"),
                    **({"score": row["scope_score"]} if "scope_score" in row else {}),
                }
                for row in sources
                if row.get("video_id") in scope_ids
            ]
            if not scope_rows or not scope.get("question"):
                continue
            covered.update(self._chunk_identity(row) for row in scope_rows)
            scoped_evidence.append({
                "question": scope["question"],
                "rows": scope_rows,
                "retrieval_mode": scope.get("retrieval_mode") or retrieval_mode,
                "query_language": scope.get("query_language"),
            })
            candidates.append((
                scope.get("language") or "",
                assess(
                    scope_rows, scope["question"], scope.get("query_language"),
                    scope.get("retrieval_mode"),
                ),
            ))
        if len(scoped_evidence) > 1:
            # Excerpts from different languages can corroborate each other:
            # pool every scope's rows, each scored on its own scope's terms.
            candidates.append(("", grounded_answer.assess_scoped_evidence(
                scoped_evidence,
                tokenize_fn=self._tokenize_for_lexical,
                answer_language=answer_language,
            )))
        scoped_decision = strongest_evidence(candidates)
        if scoped_decision is not None and (
            scoped_decision.get("sufficient")
            or covered >= {self._chunk_identity(row) for row in sources}
        ):
            # A failed scoped decision stands when the scopes cover every
            # source: retrying unscoped would judge rows in a mode or language
            # that did not produce them.
            evidence = scoped_decision
        if evidence is None:
            evidence = assess(evidence_sources, evidence_question or question, evidence_language)
        if not evidence["sufficient"]:
            return {
                "status": "insufficient_evidence",
                "answer": default_insufficient_answer(answer_language),
                "confidence": "low",
                "citations": [],
                "retrieved_chunks": retrieved_chunks,
                "warnings": list(evidence["warnings"]),
                "sources": sources,
                "provider": scoped_provider,
                "model": selected_model,
            }

        system_prompt, user_message = build_grounded_answer_messages(
            question=question,
            citations=citations,
            answer_language=answer_language,
        )

        if strict_evidence:
            system_prompt += "\nUse only the selected excerpts. Return insufficient_evidence if they do not answer the question. Do not infer a speaker from the video title. If speaker attribution is not explicit in the selected evidence, state that it is unknown."

        try:
            with time_stage("generate_ms"):
                llm = self._llm_text_response(
                    provider=scoped_provider,
                    system_prompt=system_prompt,
                    user_message=user_message,
                    max_tokens=max_output_tokens,
                    temperature=ASK_TEMPERATURE,
                    model=selected_model,
                )
            parsed = _extract_json_payload(llm["text"])
            if not isinstance(parsed, dict):
                raise ValueError("Grounded answer response must be a JSON object.")
            if strict_evidence:
                valid_ids = {str(c["citation_id"]) for c in citations}
                raw_citations = parsed.get("citations", [])
                inline_ids = re.findall(r"\[(\d+)\]", str(parsed.get("answer") or ""))
                if (not isinstance(raw_citations, list) or
                    any(not isinstance(c, dict) or str(c.get("citation_id")) not in valid_ids for c in raw_citations) or
                    any(c not in valid_ids for c in inline_ids)):
                    raise ValueError("Answer references an unknown citation ID.")
            normalized = normalize_grounded_answer_payload(
                raw_payload=parsed,
                citations=citations,
                answer_language=answer_language,
            )
            model_name = llm["model"]
        except Exception as exc:
            return {
                "status": "error",
                "answer": default_error_answer(answer_language),
                "confidence": "low",
                "citations": [],
                "retrieved_chunks": retrieved_chunks,
                "warnings": [str(exc)],
                "sources": sources,
                "provider": scoped_provider,
                "model": selected_model,
            }

        warnings = list(evidence["warnings"])
        warnings.extend(
            warning for warning in normalized["warnings"] if warning not in warnings
        )
        confidence = cap_confidence(
            normalized["confidence"], evidence["confidence_cap"]
        )

        # Keep `sources` for compatibility with the existing local preview UI and history.
        return {
            "status": normalized["status"],
            "answer": normalized["answer"],
            "confidence": confidence
            if confidence in ANSWER_CONFIDENCE_LEVELS
            else "low",
            "citations": normalized["citations"],
            "retrieved_chunks": retrieved_chunks,
            "warnings": warnings,
            "sources": sources,
            "provider": scoped_provider,
            "model": model_name,
        }
