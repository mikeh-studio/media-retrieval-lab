"""Transcript retrieval, video routing, reranking, and chunking previews."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from copy import deepcopy
from functools import lru_cache
from typing import Dict, List, Optional

from local_preview import grounded_answer
from local_preview.agentic_retrieval import (
    heuristic_query_rewrite,
    normalize_query_for_compare,
    run_agentic_tool_search,
)
from local_preview.ask_telemetry import (
    record_translation_cache_hit,
    time_stage,
    track_translation_calls,
)
from local_preview.evidence_selection import EvidenceSelection, name_pattern, select_evidence
from local_preview.lexical_index import LexicalIndex
from local_preview.query_variant_routing import route_query_variants
from local_preview.retrieval_diagnostics import has_retrieval_failure
from local_preview.retrieval_tools import TranscriptRetrievalTools
from local_preview.services._shared import (
    DEFAULT_ASK_PROVIDER,
    JP_CHAR_RE,
    TOKEN_RE,
    _extract_json_payload,
    _jaccard_similarity,
)
from multilingual.reranker import (
    CrossEncoderReranker,
    DEFAULT_RERANK_CANDIDATES,
    default_reranker_mode,
)
from multilingual.source_model import canonical_url, normalize_source, timestamp_url
from multilingual.text_processing import LANGUAGE_CONFIG
from multilingual.video_routing import (
    MultiVectorVideoRouter,
    route_with_chunk_scores,
    source_backgrounds,
)


_LEXICAL_INDEX_LOCK = threading.Lock()
LEXICAL_TOKENIZER_MORPH_VERSION = "ja_morph_v1"
LEXICAL_TOKENIZER_BIGRAM_VERSION = "ja_bigram_v0"
RETRIEVAL_MODES = {"hybrid", "dense", "lexical"}
VIDEO_ROUTING_MODES = {"none", "multi_vector"}
DEFAULT_VIDEO_ROUTING_TOP_K = 5
# How the router scores videos: "hybrid" averages each video's profile score with
# the score of its best transcript chunks; "profile" uses the profile alone.
VIDEO_ROUTER_SCORE_ENV = "YT_RAG_VIDEO_ROUTER_SCORE"
VIDEO_ROUTER_SCORES = ("hybrid", "profile")
DEFAULT_VIDEO_ROUTER_SCORE = "hybrid"
MAX_VIDEO_ROUTING_TOP_K = 10
MAX_SEARCH_VIDEO_SCOPE = 500
# Most chunks one search returns and one answer reads.
MAX_ASK_K = 20
HYBRID_BASELINE_PROFILE = "baseline_rrf"
HYBRID_OPTIMIZED_PROFILE = "optimized_v1"
HYBRID_PROFILES = {HYBRID_BASELINE_PROFILE, HYBRID_OPTIMIZED_PROFILE}
HYBRID_PROFILE_ENV = "YT_RAG_HYBRID_PROFILE"
RERANKER_MODES = {"none", "cross_encoder"}
_RERANKER_INIT_LOCK = threading.Lock()
AGENTIC_RETRIEVAL_ENV = "YT_RAG_AGENTIC_RETRIEVAL"
# How chunks from different language searches are combined: "rrf" merges by rank
# alone; "dense" ranks every chunk by its cosine similarity to its own query.
MULTILINGUAL_CHUNK_MERGE_ENV = "YT_RAG_MULTILINGUAL_CHUNK_MERGE"
MULTILINGUAL_CHUNK_MERGES = ("rrf", "dense")
# Dense scores from different language searches are not on one scale, so chunks
# from several language searches are merged by rank unless set to "dense".
DEFAULT_MULTILINGUAL_CHUNK_MERGE = "rrf"
# Rank merge gives every language search an equal share of the k chunks, even one
# whose sources only reached the shortlist as near ties. A language whose best
# routed source scores more than this below the best language's (on the routing's
# pool-relative score) is ranked after the others. Off by default: at 0.02 the
# trailing language lost every slot in 18 of 32 bilingual dev questions, and
# cross-language gold passages retrieved fell from 7 of 10 to 4 of 10.
MULTILINGUAL_POOL_GAP_ENV = "YT_RAG_MULTILINGUAL_POOL_GAP"
DEFAULT_MULTILINGUAL_POOL_GAP: Optional[float] = None
# The gap is in relevance units, so it only applies to routing scores that shift
# relevance by a baseline; z-scored pools are left level.
POOL_GAP_FUSIONS = ("language_pool_percentile", "language_pool_median")
HYBRID_OPTIMIZED_WEIGHTS = {
    "dense": 0.475,
    "lexical": 0.475,
    "dual_signal": 0.05,
}
EVIDENCE_CAP_ORDER = {"high": 0, "medium": 1, "low": 2}


def multilingual_pool_gap(environ=None) -> Optional[float]:
    """Return the configured pool gap, or None when languages stay level."""
    setting = (os.environ if environ is None else environ).get(
        MULTILINGUAL_POOL_GAP_ENV, ""
    ).strip().lower()
    if setting in ("off", "none"):
        return None
    if not setting:
        return DEFAULT_MULTILINGUAL_POOL_GAP
    try:
        pool_gap = float(setting)
    except ValueError:
        pool_gap = math.nan
    if not math.isfinite(pool_gap) or pool_gap < 0:
        raise ValueError(
            "Multilingual pool gap must be a finite, non-negative number "
            f"(or off): {setting!r}"
        )
    return pool_gap


def strongest_evidence(candidates) -> Optional[dict]:
    """Return the strongest of ``(label, assessment)`` pairs, or ``None``.

    A passing assessment beats a failing one; then the higher confidence cap,
    then fewer warnings, then support for the whole question over support for
    only part of it. The label only breaks exact ties, so the order the
    candidates come in never decides.
    """
    candidates = [(label or "", assessment) for label, assessment in candidates if assessment]
    if not candidates:
        return None
    return min(
        candidates,
        key=lambda item: (
            not item[1].get("sufficient"),
            EVIDENCE_CAP_ORDER.get(item[1].get("confidence_cap"), 3),
            len(item[1].get("warnings") or []),
            item[1].get("reason_code") == "partial_question_support",
            item[0],
        ),
    )[1]


def _parse_search_video_scope(value) -> Optional[List[str]]:
    """Validate the optional /v1/search video scope; None means the whole library."""
    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError("video_ids must be a list of video ID strings")
    scoped = list(dict.fromkeys(item.strip() for item in value if item.strip()))
    if len(scoped) > MAX_SEARCH_VIDEO_SCOPE:
        raise ValueError(
            f"video_ids accepts at most {MAX_SEARCH_VIDEO_SCOPE} videos"
        )
    return scoped


def normalize_language(value: Optional[str], fallback: str = "ja") -> str:
    language = (value or fallback).strip().lower()
    return language if language in LANGUAGE_CONFIG else fallback


@lru_cache(maxsize=1)
def _ja_lexical_tokenizer():
    """Lazy fugashi-backed tokenizer shared by all lexical tokenization calls.

    Returns None when fugashi (or its dictionary) is unavailable, which
    switches lexical tokenization back to the character-bigram fallback.
    """
    try:
        from multilingual.text_processing import JapaneseTokenizer

        return JapaneseTokenizer()
    except Exception:
        return None


def lexical_token_version() -> str:
    if _ja_lexical_tokenizer() is not None:
        return LEXICAL_TOKENIZER_MORPH_VERSION
    return LEXICAL_TOKENIZER_BIGRAM_VERSION


def tokenize_for_lexical(text: str, language: Optional[str] = None) -> List[str]:
    cleaned = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    if not cleaned:
        return []

    inferred = language or ("ja" if JP_CHAR_RE.search(cleaned) else "en")
    lang = normalize_language(inferred, fallback="ja" if inferred == "ja" else "en")

    tokens: List[str] = []
    if lang == "ja" or JP_CHAR_RE.search(cleaned):
        tokenizer = _ja_lexical_tokenizer()
        if tokenizer is not None:
            # Drop punctuation-only morphemes; they carry no lexical signal.
            tokens.extend(
                tok
                for tok in tokenizer.tokenize(cleaned).lower().split(" ")
                if tok.strip()
                and (TOKEN_RE.search(tok) or JP_CHAR_RE.search(tok))
            )
            # Keep latin/numeric tokens so mixed ja/en text (loanwords,
            # model names, numbers) still matches English-tokenized queries.
            # Skip ones the morphological pass already emitted so BM25 term
            # frequencies are not double-counted.
            morph_tokens = set(tokens)
            tokens.extend(
                tok for tok in TOKEN_RE.findall(cleaned) if tok not in morph_tokens
            )
        else:
            compact = cleaned.replace(" ", "")
            if len(compact) == 1:
                tokens.append(compact)
            else:
                tokens.extend(compact[i : i + 2] for i in range(len(compact) - 1))
            tokens.extend([part for part in cleaned.split(" ") if part])
    else:
        tokens.extend(TOKEN_RE.findall(cleaned))

    return [tok for tok in tokens if tok]


class SearchServiceMixin:
    """Transcript retrieval, video routing, reranking, and chunking previews."""

    CHUNKING_STRATEGIES = {"time", "sentence", "token"}

    REQUIRES_HOST = (
        "_apply_feedback_rerank",
        "_feedback_tunables",
        "_llm_text_response",
        "engine",
        "feedback_tuning_enabled",
        "video_router_lock",
    )
    OPTIONAL_HOST = (
        "_evidence_reranker",
        "_lexical_index_state",
        "_reranker",
        "_transcript_retrieval_tools",
        "query_translation_cache",
        "source_background_cache",
        "video_router",
    )

    def _mark_video_router_stale(self) -> None:
        """Force the video router to re-check persisted artifacts on next use."""
        with self.video_router_lock:
            self.video_router = None
            self.source_background_cache = {}

    def _get_video_router(self) -> MultiVectorVideoRouter:
        """Load or rebuild the separate video-level routing index lazily."""
        with self.video_router_lock:
            router = getattr(self, "video_router", None)
            if router is None:
                library = self.engine.library
                router = MultiVectorVideoRouter(
                    library.processor,
                    data_dir=library.data_dir,
                    artifact_dir=library._index_dir(),
                )
                loaded = router.load()
                if loaded and router.is_stale(library.videos):
                    current_embedding = library.processor.embedding_metadata()
                    saved_backend = str(
                        (router.manifest or {}).get("embedding_backend") or ""
                    )
                    current_backend = str(current_embedding.get("backend") or "")
                    if current_backend == "hashing" and saved_backend not in {
                        "",
                        "hashing",
                    }:
                        raise RuntimeError(
                            "video router embedding backend is unavailable; "
                            "preserving the saved model-built router artifacts"
                        )
                    router.build(library.videos)
                elif not loaded:
                    router.build(library.videos)
                self.video_router = router
            return router

    def route_videos(
        self,
        query: str,
        *,
        top_k: int = DEFAULT_VIDEO_ROUTING_TOP_K,
        language: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
        rank_by_relevance: bool = False,
    ) -> dict:
        """Return a best-effort video shortlist without blocking Ask fallback."""
        started_at = time.perf_counter()
        router_score = (
            os.environ.get(VIDEO_ROUTER_SCORE_ENV, "").strip().lower()
            or DEFAULT_VIDEO_ROUTER_SCORE
        )
        if router_score not in VIDEO_ROUTER_SCORES:
            raise ValueError(f"Unknown video router score: {router_score!r}")
        try:
            router = self._get_video_router()
            if router_score == "hybrid":
                routed = route_with_chunk_scores(
                    router,
                    self.engine.library,
                    query,
                    top_k=top_k,
                    language=language,
                    video_ids=video_ids,
                )
            else:
                routed = router.search(
                    query,
                    top_k=top_k,
                    language=language,
                    video_ids=video_ids,
                    rank_by_relevance=rank_by_relevance,
                )
        except Exception as exc:
            routed = {
                "video_ids": [],
                "results": [],
                "used_fallback": True,
                "fallback_reason": "router_unavailable",
                "dense_available": False,
                "lexical_available": False,
                "fusion": "relevance" if rank_by_relevance else "rrf",
                "error": str(exc),
            }
        routed["latency_ms"] = round((time.perf_counter() - started_at) * 1000, 3)
        return routed

    @staticmethod
    def _canonical_video_language(value: Optional[str], fallback: str = "en") -> str:
        scoped = str(value or "").strip().lower().replace("_", "-")
        primary = scoped.split("-", 1)[0]
        return primary if primary in LANGUAGE_CONFIG else fallback

    def _validated_video_ids(self, video_ids) -> List[str]:
        """Clean a source scope, raising ``KeyError`` for sources not in the library."""
        if isinstance(video_ids, (str, bytes)):
            raise TypeError("video_ids must be an iterable of video IDs.")
        scoped = list(
            dict.fromkeys(
                normalized
                for value in video_ids
                for normalized in [str(value or "").strip()]
                if normalized
            )
        )
        missing = sorted(set(scoped) - set(self.engine.library.videos)) if scoped else []
        if missing:
            raise KeyError(f"video_id not found: {', '.join(missing)}")
        return scoped

    def _video_ids_by_language(
        self, query_language: str, video_ids: Optional[List[str]] = None
    ) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        videos = self.engine.library.videos
        for video_id in videos if video_ids is None else video_ids:
            video = videos[video_id]
            video_language = self._canonical_video_language(
                video.get("language"),
                fallback=query_language,
            )
            grouped.setdefault(video_language, []).append(video_id)
        return grouped

    @track_translation_calls()
    def _expand_query_for_video_languages(
        self,
        question: str,
        *,
        provider: str,
        model: Optional[str],
        language: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
    ) -> dict:
        """Translate a query once per corpus language without duplicating transcripts.

        ``video_ids`` limits the variants to those sources and their languages.
        """
        query_language = self._canonical_video_language(
            language or self._infer_query_language(question),
            fallback=self._infer_query_language(question),
        )
        video_ids_by_language = self._video_ids_by_language(query_language, video_ids)
        variants = [
            {
                "query": question,
                "language": query_language,
                "query_language": query_language,
                "kind": "original",
                "video_ids": list(video_ids_by_language.get(query_language) or []),
            }
        ]
        target_languages = sorted(
            current
            for current in video_ids_by_language
            if current != query_language and current in LANGUAGE_CONFIG
        )
        if not target_languages:
            variants[0]["video_ids"] = list(
                self.engine.library.videos if video_ids is None else video_ids
            )
            return {
                "query_language": query_language,
                "variants": variants,
                "translation_applied": False,
                "translation_error": None,
            }

        cache = getattr(self, "query_translation_cache", None)
        if cache is None:
            cache = {}
            self.query_translation_cache = cache
        cache_key = (
            question,
            query_language,
            tuple(target_languages),
            str(provider or DEFAULT_ASK_PROVIDER).strip().lower(),
            str(model or ""),
        )
        translations = cache.get(cache_key)
        translation_error = None
        if translations is None:
            try:
                llm = self._llm_text_response(
                    provider=provider,
                    model=model,
                    max_tokens=240,
                    temperature=0.0,
                    system_prompt=(
                        "You translate search queries for multilingual transcript "
                        "retrieval. Preserve names, titles, franchises, and other "
                        "entities. Return JSON only with this schema: "
                        '{"translations":{"<language code>":"<translated query>"}}.'
                    ),
                    user_message=json.dumps(
                        {
                            "query": question,
                            "source_language": query_language,
                            "target_languages": target_languages,
                        },
                        ensure_ascii=False,
                    ),
                )
                parsed = _extract_json_payload(llm["text"])
                raw_translations = (
                    parsed.get("translations") if isinstance(parsed, dict) else {}
                )
                translations = {
                    target: str((raw_translations or {}).get(target) or "").strip()
                    for target in target_languages
                }
                translations = {
                    target: translated
                    for target, translated in translations.items()
                    if translated
                }
                if not translations:
                    raise ValueError("query translation returned no usable variants")
                cache[cache_key] = translations
            except Exception as exc:
                translations = {}
                # The browser shows this: provider messages may expose configuration.
                translation_error = f"Query translation failed ({type(exc).__name__})."
        elif any(translations.get(target) for target in target_languages):
            record_translation_cache_hit()

        for target_language in target_languages:
            translated = translations.get(target_language)
            variants.append(
                {
                    "query": translated or question,
                    "language": target_language,
                    "query_language": (
                        target_language if translated else query_language
                    ),
                    "kind": "translated" if translated else "untranslated_fallback",
                    "video_ids": list(video_ids_by_language[target_language]),
                }
            )
        return {
            "query_language": query_language,
            "variants": variants,
            "translation_applied": any(
                variant["kind"] == "translated" for variant in variants
            ),
            "translation_error": translation_error,
        }

    def _source_backgrounds(
        self, language: str, video_ids: List[str], query_language: Optional[str] = None
    ) -> dict:
        """Return cached background relevance for sources in one language.

        Computed on first use from the background queries, so only libraries
        with a small language pool pay for it. The cache is cleared whenever the
        router is marked stale, and a source's entry also lapses when its chunk
        count changes. ``query_language`` is the language of the query that
        searches this pool; it differs from ``language`` when translation failed.
        """
        cache = getattr(self, "source_background_cache", None)
        if cache is None:
            cache = self.source_background_cache = {}
        videos = self.engine.library.videos

        query_language = query_language or language

        def key(video_id):
            chunks = len((videos.get(video_id) or {}).get("chunks") or [])
            return (video_id, language, query_language, chunks)

        missing = [video_id for video_id in video_ids if key(video_id) not in cache]
        if missing:
            found = source_backgrounds(
                self.route_videos, language, missing, query_language=query_language
            )
            for video_id, value in found.items():
                cache[key(video_id)] = value
        return {video_id: cache[key(video_id)] for video_id in video_ids if key(video_id) in cache}

    def _route_query_variants(self, expansion: dict, *, top_k: int) -> dict:
        """Return the video shortlist for the expanded query."""
        return route_query_variants(
            expansion,
            top_k=top_k,
            route_videos=self.route_videos,
            max_results=MAX_VIDEO_ROUTING_TOP_K,
            source_backgrounds=self._source_backgrounds,
        )

    # ------------------------------------------------------------------
    # Chunking comparison (ephemeral re-chunk + search)
    # ------------------------------------------------------------------

    def _get_video_with_transcript(self, video_id: str):
        """Return video data dict, raising ValueError if missing transcript."""
        video_id = str(video_id or "").strip()
        if not video_id:
            raise ValueError("video_id is required")
        video = self.engine.library.videos.get(video_id)
        if not video:
            raise KeyError(f"Video {video_id} not found in library")
        ft = video.get("full_transcript")
        if not ft or not ft.get("segments"):
            raise ValueError(
                f"Video {video_id} has no full_transcript. "
                "Re-ingest this video to generate one."
            )
        return video, ft

    @classmethod
    def chunking_strategies(cls) -> List[str]:
        """List supported strategies in the order used by validation messages."""
        return sorted(cls.CHUNKING_STRATEGIES)

    def preview_chunking(self, video_id, strategy, params):
        """Re-chunk a video in memory and return chunk preview (no embeddings)."""
        video, ft = self._get_video_with_transcript(video_id)
        language = video.get("language", "ja")
        processor = self.engine.library.processor

        lines = processor.reconstruct_lines_from_transcript(ft, language)
        chunks = self._apply_chunking_strategy(
            processor, lines, strategy, params, language
        )

        chunk_list = []
        for i, c in enumerate(chunks):
            chunk_list.append(
                {
                    "index": i,
                    "start": c["start"],
                    "end": c["end"],
                    "raw_text": c["raw_text"],
                    "char_count": len(c["raw_text"]),
                }
            )

        char_counts = [c["char_count"] for c in chunk_list] or [0]
        return {
            "chunk_count": len(chunk_list),
            "chunks": chunk_list,
            "stats": {
                "total_chars": sum(char_counts),
                "avg_chunk_chars": round(
                    sum(char_counts) / max(1, len(char_counts)), 1
                ),
                "min_chunk_chars": min(char_counts),
                "max_chunk_chars": max(char_counts),
            },
        }

    def search_with_chunking(
        self, video_id, strategy, params, query, k, language_override
    ):
        """Re-chunk, embed, build temp FAISS index, search, return ranked results."""
        import faiss as _faiss

        video, ft = self._get_video_with_transcript(video_id)
        language = language_override or video.get("language", "ja")
        processor = self.engine.library.processor

        lines = processor.reconstruct_lines_from_transcript(ft, language)
        chunks = self._apply_chunking_strategy(
            processor, lines, strategy, params, language
        )
        if not chunks:
            return {
                "chunk_count": 0,
                "results": [],
                "embedding_time_ms": 0,
                "search_time_ms": 0,
            }

        t0 = time.monotonic()
        embeddings = processor.generate_embeddings(chunks)
        embedding_time_ms = round((time.monotonic() - t0) * 1000, 1)

        _faiss.omp_set_num_threads(1)
        dim = embeddings.shape[1]
        index = _faiss.IndexFlatIP(dim)
        index.add(embeddings)

        t1 = time.monotonic()
        query_emb = processor.encode_query(query, language=language)
        safe_k = min(k, len(chunks))
        scores, indices = index.search(query_emb, safe_k)
        search_time_ms = round((time.monotonic() - t1) * 1000, 1)

        results = []
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < 0:
                continue
            c = chunks[idx]
            results.append(
                {
                    "rank": rank + 1,
                    "score": round(float(score), 4),
                    "chunk_index": int(idx),
                    "start": c["start"],
                    "end": c["end"],
                    "text": c["raw_text"],
                }
            )

        return {
            "chunk_count": len(chunks),
            "results": results,
            "embedding_time_ms": embedding_time_ms,
            "search_time_ms": search_time_ms,
        }

    @staticmethod
    def _apply_chunking_strategy(processor, lines, strategy, params, language):
        """Dispatch to the appropriate chunking method."""
        if strategy == "time":
            window = max(10, min(int(params.get("window", 60)), 300))
            overlap = max(0, min(int(params.get("overlap", 15)), window - 1))
            return processor.chunk_by_time_with_overlap(
                lines, window=window, overlap=overlap
            )
        elif strategy == "sentence":
            max_chars = max(100, min(int(params.get("max_chars", 1000)), 5000))
            return processor.chunk_by_sentence_boundary(lines, max_chars=max_chars)
        elif strategy == "token":
            token_count = max(32, min(int(params.get("token_count", 256)), 1024))
            overlap_fraction = max(
                0.0, min(float(params.get("overlap_fraction", 0.25)), 0.5)
            )
            return processor.chunk_by_token_count(
                lines,
                token_count=token_count,
                overlap_fraction=overlap_fraction,
                language=language,
            )
        else:
            raise ValueError(
                f"Unknown strategy: {strategy}. Must be one of: time, sentence, token"
            )

    @staticmethod
    def _effective_retrieval_mode(retrieval: dict, default: str) -> str:
        """Return the mode a retrieval's rows were actually scored in.

        A hybrid search that found matches in only one index reports
        ``hybrid`` with a ``fallback``; judging its BM25 scores as dense
        similarity would inflate the evidence.
        """
        mode = retrieval.get("retrieval_mode", default)
        fallback = (retrieval.get("details") or {}).get("fallback")
        if mode == "hybrid" and fallback == "lexical_only":
            return "lexical"
        if mode == "hybrid" and fallback == "dense_only":
            return "dense"
        return mode

    @staticmethod
    def _chunk_identity(row: dict) -> str:
        video_id = row.get("video_id", "")
        chunk_index = row.get("chunk_index")
        if chunk_index is not None:
            return f"{video_id}:{chunk_index}"
        start_ms = int(float(row.get("start", 0.0)) * 1000)
        end_ms = int(float(row.get("end", 0.0)) * 1000)
        return f"{video_id}:{start_ms}:{end_ms}"

    @classmethod
    def _evidence_fingerprint(cls, rows: List[dict]) -> str:
        """Hash the chunks an evidence decision was made on: identity, text, times.

        A chunk can keep its identity while its text or scores change (an
        agentic context read widens it, a new search rescored it), so a decision
        is only reused for identical content and assessment inputs.
        """
        parts = sorted(
            json.dumps(
                [
                    cls._chunk_identity(row),
                    str(row.get("text") or ""),
                    row.get("start"),
                    row.get("end"),
                    # A missing score and an explicit null score are scored
                    # differently, so key presence is part of the fingerprint.
                    *(
                        [key in row, row.get(key)]
                        for key in ("language", "dense_score", "lexical_score")
                    ),
                    # The scope's own rank and score, which the decision used,
                    # not the merge's rewritten display values.
                    row.get("scope_rank") or row.get("rank"),
                    ["scope_score" in row or "score" in row,
                     row.get("scope_score", row.get("score"))],
                ],
                ensure_ascii=False,
                default=str,
            )
            for row in rows
        )
        return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()

    @staticmethod
    def _infer_query_language(query: str) -> str:
        return "ja" if JP_CHAR_RE.search(query or "") else "en"

    @staticmethod
    def _tokenize_for_lexical(text: str, language: Optional[str] = None) -> List[str]:
        return tokenize_for_lexical(text, language=language)

    def _all_chunks(
        self,
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
    ) -> List[dict]:
        rows: List[dict] = []
        scoped_video_id = str(video_id or "").strip()
        if scoped_video_id and video_ids is not None:
            raise ValueError("Use either video_id or video_ids, not both.")
        scoped_video_ids = (
            {
                str(value or "").strip()
                for value in video_ids
                if str(value or "").strip()
            }
            if video_ids is not None
            else None
        )
        for current_video_id, video_data in self.engine.library.videos.items():
            if scoped_video_id and current_video_id != scoped_video_id:
                continue
            if scoped_video_ids is not None and current_video_id not in scoped_video_ids:
                continue
            title = video_data.get("title", f"Video {current_video_id}")
            source = normalize_source(
                current_video_id,
                video_data.get("source"),
                legacy=not isinstance(video_data.get("source"), dict),
            )
            video_url = video_data.get("url") or canonical_url(source)
            language = video_data.get("language", "ja")
            chunks = video_data.get("chunks", [])
            for chunk_idx, chunk in enumerate(chunks):
                start = float(chunk.get("start", 0.0))
                rows.append(
                    {
                        "video_id": current_video_id,
                        "video_title": title,
                        "video_url": video_url,
                        "source": source,
                        "language": language,
                        "chunk_index": chunk_idx,
                        "text": chunk.get("raw_text", ""),
                        "start": start,
                        "end": float(chunk.get("end", start)),
                        "url": timestamp_url(source, start),
                    }
                )
        return rows

    def _dense_search(
        self,
        query: str,
        k: int,
        language: Optional[str],
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
    ) -> List[dict]:
        if video_ids is not None:
            dense_rows = self.engine.library.search(
                query,
                k=k,
                language=language,
                video_ids=video_ids,
            )
        elif video_id is None:
            dense_rows = self.engine.search(query, k=k, language=language)
        else:
            dense_rows = self.engine.search(
                query,
                k=k,
                language=language,
                video_id=video_id,
            )
        results: List[dict] = []
        for rank, row in enumerate(dense_rows, start=1):
            item = dict(row)
            item["rank"] = rank
            item["dense_score"] = float(row.get("score", 0.0))
            item["score"] = float(row.get("score", 0.0))
            results.append(item)
        return results

    def _lexical_bm25_search(
        self,
        query: str,
        k: int,
        language: Optional[str],
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
    ) -> List[dict]:
        candidates = self._all_chunks(video_id=video_id, video_ids=video_ids)
        if not candidates:
            return []

        query_language = normalize_language(
            language, fallback=self._infer_query_language(query)
        )
        query_tokens = self._tokenize_for_lexical(query, language=query_language)
        if not query_tokens:
            return []

        # Cache statistics only; current candidate rows retain fresh metadata.
        tokenizer = self._tokenize_for_lexical
        with _LEXICAL_INDEX_LOCK:
            cached = getattr(self, "_lexical_index_state", None)
            if cached is None or cached[0] != tokenizer:
                cached = (tokenizer, LexicalIndex(tokenizer))
                self._lexical_index_state = cached
        return cached[1].search(
            candidates, query_tokens, k=k, token_version=lexical_token_version()
        )

    def _rrf_fuse(
        self,
        dense_results: List[dict],
        lexical_results: List[dict],
        limit: Optional[int] = None,
        rrf_k: int = 60,
    ) -> List[dict]:
        merged: Dict[str, dict] = {}

        for dense_rank, row in enumerate(dense_results, start=1):
            key = self._chunk_identity(row)
            entry = merged.setdefault(key, dict(row))
            entry["dense_rank"] = min(dense_rank, entry.get("dense_rank", dense_rank))
            entry["dense_score"] = float(row.get("dense_score", row.get("score", 0.0)))
            entry["hybrid_score"] = float(entry.get("hybrid_score", 0.0)) + (
                1.0 / (rrf_k + dense_rank)
            )

        for lexical_rank, row in enumerate(lexical_results, start=1):
            key = self._chunk_identity(row)
            entry = merged.setdefault(key, dict(row))
            entry["lexical_rank"] = min(
                lexical_rank, entry.get("lexical_rank", lexical_rank)
            )
            entry["lexical_score"] = float(
                row.get("lexical_score", row.get("score", 0.0))
            )
            entry["hybrid_score"] = float(entry.get("hybrid_score", 0.0)) + (
                1.0 / (rrf_k + lexical_rank)
            )

        fused = list(merged.values())
        fused.sort(
            key=lambda row: (
                float(row.get("hybrid_score", 0.0)),
                float(row.get("dense_score", 0.0)),
                float(row.get("lexical_score", 0.0)),
            ),
            reverse=True,
        )

        for rank, row in enumerate(fused, start=1):
            row["rank"] = rank
            row["score"] = float(row.get("hybrid_score", 0.0))

        if limit is None:
            return fused
        return fused[: max(1, int(limit))]

    @staticmethod
    def _default_reranker_mode() -> str:
        return default_reranker_mode()

    @classmethod
    def _normalize_reranker_mode(cls, value: Optional[str]) -> str:
        scoped = str(value or "").strip().lower()
        if not scoped:
            return cls._default_reranker_mode()
        if scoped in {"1", "true", "yes", "on"}:
            return "cross_encoder"
        if scoped in {"0", "false", "no", "off"}:
            return "none"
        if scoped in RERANKER_MODES:
            return scoped
        raise ValueError(
            f"reranker must be one of: {', '.join(sorted(RERANKER_MODES))}"
        )

    def _get_reranker(self) -> CrossEncoderReranker:
        reranker = getattr(self, "_reranker", None)
        if reranker is None:
            with _RERANKER_INIT_LOCK:
                reranker = getattr(self, "_reranker", None)
                if reranker is None:
                    reranker = CrossEncoderReranker()
                    self._reranker = reranker
        return reranker

    def _get_evidence_reranker(self, options: EvidenceSelection) -> CrossEncoderReranker:
        spec = (options.reranker_model, options.reranker_revision)
        with _RERANKER_INIT_LOCK:
            # Keep a single Ask model resident even when requests vary the checkpoint.
            current = getattr(self, "_evidence_reranker", None)
            if current is None or current[0] != spec:
                current = (spec, CrossEncoderReranker(spec[0], revision=spec[1]))
                self._evidence_reranker = current
        return current[1]

    @classmethod
    def _default_hybrid_profile(cls) -> str:
        configured = os.getenv(HYBRID_PROFILE_ENV, HYBRID_BASELINE_PROFILE)
        return cls._normalize_hybrid_profile(
            configured, fallback=HYBRID_BASELINE_PROFILE
        )

    @staticmethod
    def _normalize_hybrid_profile(
        value: Optional[str],
        *,
        fallback: Optional[str] = None,
    ) -> str:
        profile = str(value or fallback or HYBRID_BASELINE_PROFILE).strip().lower()
        if not profile:
            return fallback or HYBRID_BASELINE_PROFILE
        if profile not in HYBRID_PROFILES:
            raise ValueError(
                f"retrieval_profile must be one of: {', '.join(sorted(HYBRID_PROFILES))}"
            )
        return profile

    def _normalized_scores_by_key(
        self, rows: List[dict], score_key: str
    ) -> Dict[str, float]:
        keyed_scores: Dict[str, float] = {}
        low: Optional[float] = None
        high: Optional[float] = None
        for row in rows:
            key = self._chunk_identity(row)
            value = float(row.get(score_key, row.get("score", 0.0)))
            keyed_scores[key] = value
            low = value if low is None else min(low, value)
            high = value if high is None else max(high, value)

        if not keyed_scores or low is None or high is None:
            return {}
        if abs(high - low) <= 1e-12:
            return {key: 1.0 if high > 0.0 else 0.0 for key in keyed_scores}
        scale = high - low
        # This normalization is local to the returned candidate pool. The worst
        # returned item maps to 0.0, which is also the value for an absent item,
        # so benchmark comparisons should keep candidate_k and corpus scope fixed.
        for key, value in list(keyed_scores.items()):
            keyed_scores[key] = (value - low) / scale
        return keyed_scores

    def _weighted_hybrid_fuse(
        self,
        dense_results: List[dict],
        lexical_results: List[dict],
        limit: Optional[int] = None,
    ) -> List[dict]:
        dense_norm = self._normalized_scores_by_key(dense_results, "dense_score")
        lexical_norm = self._normalized_scores_by_key(lexical_results, "lexical_score")
        merged: Dict[str, dict] = {}

        for dense_rank, row in enumerate(dense_results, start=1):
            key = self._chunk_identity(row)
            entry = merged.setdefault(key, dict(row))
            entry["dense_rank"] = min(dense_rank, entry.get("dense_rank", dense_rank))
            entry["dense_score"] = float(row.get("dense_score", row.get("score", 0.0)))

        for lexical_rank, row in enumerate(lexical_results, start=1):
            key = self._chunk_identity(row)
            entry = merged.setdefault(key, dict(row))
            entry["lexical_rank"] = min(
                lexical_rank, entry.get("lexical_rank", lexical_rank)
            )
            entry["lexical_score"] = float(
                row.get("lexical_score", row.get("score", 0.0))
            )

        weights = HYBRID_OPTIMIZED_WEIGHTS

        fused = []
        for key, row in merged.items():
            dense_component = dense_norm.get(key, 0.0)
            lexical_component = lexical_norm.get(key, 0.0)
            dual_signal = 1.0 if key in dense_norm and key in lexical_norm else 0.0
            hybrid_score = (
                (weights["dense"] * dense_component)
                + (weights["lexical"] * lexical_component)
                + (weights["dual_signal"] * dual_signal)
            )
            item = dict(row)
            item["hybrid_score"] = float(hybrid_score)
            fused.append(item)

        fused.sort(
            key=lambda row: (
                float(row.get("hybrid_score", 0.0)),
                float(row.get("lexical_score", 0.0)),
                float(row.get("dense_score", 0.0)),
                -int(row.get("lexical_rank", 10**9)),
                -int(row.get("dense_rank", 10**9)),
                -int(row.get("chunk_index", 10**9)),
            ),
            reverse=True,
        )
        for rank, row in enumerate(fused, start=1):
            row["rank"] = rank
            row["score"] = float(row.get("hybrid_score", 0.0))

        if limit is None:
            return fused
        return fused[: max(1, int(limit))]

    def _rows_near_duplicate(self, left: dict, right: dict) -> bool:
        if str(left.get("video_id") or "") != str(right.get("video_id") or ""):
            return False

        left_start = float(left.get("start", 0.0))
        right_start = float(right.get("start", 0.0))
        if abs(left_start - right_start) <= 8.0:
            return True

        left_tokens = self._tokenize_for_lexical(
            str(left.get("text") or ""), language=left.get("language")
        )
        right_tokens = self._tokenize_for_lexical(
            str(right.get("text") or ""), language=right.get("language")
        )
        return _jaccard_similarity(left_tokens, right_tokens) >= 0.85

    def _apply_diversity_selection(self, rows: List[dict], top_k: int) -> dict:
        if not rows:
            return {
                "results": [],
                "diversity_applied": False,
                "max_per_video": max(2, math.ceil(max(1, int(top_k)) / 2)),
            }

        limit = max(1, int(top_k))
        max_per_video = max(2, math.ceil(limit / 2))

        selected: List[dict] = []
        fallback_rows: List[dict] = []
        seen_keys = set()
        per_video_counts: Dict[str, int] = {}
        diversity_applied = False

        for row in rows:
            item = dict(row)
            key = self._chunk_identity(item)
            if key in seen_keys:
                continue

            video_id = str(item.get("video_id") or "")
            if per_video_counts.get(video_id, 0) >= max_per_video:
                fallback_rows.append(item)
                diversity_applied = True
                continue

            if any(self._rows_near_duplicate(item, existing) for existing in selected):
                fallback_rows.append(item)
                diversity_applied = True
                continue

            selected.append(item)
            seen_keys.add(key)
            per_video_counts[video_id] = per_video_counts.get(video_id, 0) + 1
            if len(selected) >= limit:
                break

        if len(selected) < limit:
            for item in fallback_rows:
                key = self._chunk_identity(item)
                if key in seen_keys:
                    continue
                selected.append(item)
                seen_keys.add(key)
                if len(selected) >= limit:
                    break

        for idx, row in enumerate(selected, start=1):
            row["rank"] = idx

        return {
            "results": selected[:limit],
            "diversity_applied": diversity_applied,
            "max_per_video": max_per_video,
        }

    def _total_chunk_count(
        self,
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
    ) -> int:
        engine = getattr(self, "engine", None)
        library = getattr(engine, "library", None)
        videos = getattr(library, "videos", None)
        if not isinstance(videos, dict):
            return 0

        scoped_video_id = str(video_id or "").strip()
        scoped_video_ids = (
            {
                str(value or "").strip()
                for value in video_ids
                if str(value or "").strip()
            }
            if video_ids is not None
            else None
        )
        total = 0
        for current_video_id, video_data in videos.items():
            if scoped_video_id and current_video_id != scoped_video_id:
                continue
            if scoped_video_ids is not None and current_video_id not in scoped_video_ids:
                continue
            total += len(video_data.get("chunks", []))
        return total

    def retrieve(
        self,
        query: str,
        k: int = 5,
        language: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
        retrieval_profile: Optional[str] = None,
        reranker: Optional[str] = None,
        feedback_tuning: Optional[bool] = None,
        evidence_options: Optional[EvidenceSelection] = None,
    ) -> dict:
        """Retrieve ranked chunks with per-stage diagnostics and optional feedback tuning."""
        started = time.perf_counter()
        stages = {
            name: {"status": "skipped", "duration_ms": 0.0, "error_type": None}
            for name in ("dense", "lexical")
        }

        def run_stage(name, search, **kwargs):
            stage_started = time.perf_counter()
            try:
                rows = search(query, **kwargs)
                stages[name]["status"] = "ok" if rows else "no_matches"
                return rows
            except Exception as exc:
                # Return exception types only: messages may expose configuration.
                stages[name].update(status="error", error_type=type(exc).__name__)
                return []
            finally:
                stages[name]["duration_ms"] = (
                    time.perf_counter() - stage_started
                ) * 1000

        mode = (retrieval_mode or "hybrid").strip().lower()
        if mode not in RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval_mode must be one of: {', '.join(sorted(RETRIEVAL_MODES))}"
            )
        reranker_mode = self._normalize_reranker_mode(reranker)
        hybrid_profile = None
        if mode == "hybrid":
            hybrid_profile = (
                self._normalize_hybrid_profile(retrieval_profile)
                if retrieval_profile is not None
                else self._default_hybrid_profile()
            )
        scoped_video_id = str(video_id or "").strip()
        if scoped_video_id and video_ids is not None:
            raise ValueError("Use either video_id or video_ids, not both.")
        scoped_video_ids = None
        if video_ids is not None:
            scoped_video_ids = self._validated_video_ids(video_ids)
            if not scoped_video_ids:
                return {
                    "retrieval_mode": mode,
                    "details": {
                        "video_id_filter": None,
                        "video_ids_filter": [],
                        "fallback": "empty_video_scope",
                        "status": "no_matches",
                        "duration_ms": (time.perf_counter() - started) * 1000,
                        "stages": stages,
                    },
                    "results": [],
                }
        if scoped_video_id and scoped_video_id not in self.engine.library.videos:
            raise KeyError(f"video_id not found: {scoped_video_id}")

        top_k = max(1, min(int(k), MAX_ASK_K))
        total_chunks = self._total_chunk_count(
            video_id=scoped_video_id or None,
            video_ids=scoped_video_ids,
        )
        candidate_k = max(30, top_k * 8)
        if total_chunks > 0:
            # Inspect the scoped ranking before taking the bounded scoring pool.
            # Cutting it here could hide every chunk from a lower-ranked source.
            candidate_k = total_chunks if evidence_options else min(candidate_k, total_chunks)

        dense_results: List[dict] = []
        lexical_results: List[dict] = []
        candidate_rows: List[dict] = []

        search_kwargs = {"k": candidate_k, "language": language}
        if scoped_video_id:
            search_kwargs["video_id"] = scoped_video_id
        elif scoped_video_ids is not None:
            search_kwargs["video_ids"] = scoped_video_ids
        if mode in {"dense", "hybrid"}:
            dense_results = run_stage("dense", self._dense_search, **search_kwargs)
        if mode in {"lexical", "hybrid"}:
            lexical_results = run_stage(
                "lexical", self._lexical_bm25_search, **search_kwargs
            )

        if mode == "dense":
            candidate_rows = dense_results
        elif mode == "lexical":
            candidate_rows = lexical_results
        else:
            if dense_results and lexical_results:
                if hybrid_profile == HYBRID_BASELINE_PROFILE:
                    candidate_rows = self._rrf_fuse(
                        dense_results, lexical_results, limit=None
                    )
                else:
                    candidate_rows = self._weighted_hybrid_fuse(
                        dense_results,
                        lexical_results,
                        limit=None,
                    )
            elif dense_results:
                candidate_rows = dense_results
            else:
                candidate_rows = lexical_results

        reranker_details = {
            "requested": reranker_mode,
            "applied": False,
            "model": None,
            "scored_count": 0,
            "error": None,
        }
        if reranker_mode == "cross_encoder" and candidate_rows:
            with time_stage("rerank_ms"):
                rerank_outcome = self._get_reranker().rerank(
                    query, candidate_rows, top_n=DEFAULT_RERANK_CANDIDATES
                )
            candidate_rows = rerank_outcome["rows"]
            reranker_details.update(
                {
                    "applied": bool(rerank_outcome["applied"]),
                    "model": rerank_outcome["model"],
                    "scored_count": int(rerank_outcome["scored_count"]),
                    "error": rerank_outcome["error"],
                }
            )

        pre_rerank_count = len(candidate_rows)
        tuning_enabled = (
            self.feedback_tuning_enabled
            if feedback_tuning is None
            else bool(feedback_tuning)
        )
        with time_stage("rerank_ms", enabled=tuning_enabled and bool(candidate_rows)):
            reranked = self._apply_feedback_rerank(
                query=query, rows=candidate_rows, enabled=tuning_enabled
            )
        reranked_rows = reranked["results"]
        post_feedback_count = len(reranked_rows)

        diverse = self._apply_diversity_selection(reranked_rows, top_k=top_k)
        results = diverse["results"]

        fusion_name = "none"
        if mode == "hybrid":
            fusion_name = (
                "rrf"
                if hybrid_profile == HYBRID_BASELINE_PROFILE
                else "weighted_normalized"
            )

        failed = any(stage["status"] == "error" for stage in stages.values())
        details = {
            "status": ("degraded" if results else "error")
            if failed
            else ("ok" if results else "no_matches"),
            "duration_ms": (time.perf_counter() - started) * 1000,
            "stages": stages,
            "fusion": fusion_name,
            "fusion_profile": hybrid_profile if mode == "hybrid" else None,
            "fusion_weights": (
                HYBRID_OPTIMIZED_WEIGHTS
                if mode == "hybrid" and hybrid_profile == HYBRID_OPTIMIZED_PROFILE
                else None
            ),
            "reranker": reranker_details,
            "dense_candidates": len(dense_results),
            "lexical_candidates": len(lexical_results),
            "candidate_k": candidate_k,
            "pre_rerank_candidate_count": pre_rerank_count,
            "post_feedback_candidate_count": post_feedback_count,
            "diversity_applied": bool(diverse["diversity_applied"]),
            "selected_per_video_cap": int(diverse["max_per_video"]),
            "feedback_tuning": {
                "enabled": tuning_enabled,
                "adjusted_results": int(reranked["adjusted_count"]),
                **self._feedback_tunables(),
            },
            "video_id_filter": scoped_video_id or None,
            "video_ids_filter": scoped_video_ids,
            "fallback": (
                "dense_only"
                if mode == "hybrid" and dense_results and not lexical_results
                else "lexical_only"
                if mode == "hybrid" and lexical_results and not dense_results
                else None
            ),
        }

        return {
            "retrieval_mode": mode,
            "details": details,
            "results": results,
            **({"_evidence_candidates": candidate_rows} if evidence_options else {}),
        }

    def _rewrite_query_for_retrieval(
        self,
        *,
        previous_query: str,
        attempted_queries: set,
        language: str,
    ) -> Optional[str]:
        """Produce a deterministic retrieval-focused rewrite of a weak query."""
        candidate = heuristic_query_rewrite(previous_query, language=language)
        if not candidate:
            return None
        if normalize_query_for_compare(candidate) in attempted_queries:
            return None
        return candidate

    def _get_transcript_retrieval_tools(self) -> TranscriptRetrievalTools:
        tools = getattr(self, "_transcript_retrieval_tools", None)
        if tools is None:
            engine = getattr(self, "engine", None)
            tools = TranscriptRetrievalTools(
                library=getattr(engine, "library", None),
                retrieve_fn=self.retrieve,
            )
            self._transcript_retrieval_tools = tools
        return tools

    def read_context(
        self,
        video_id: str,
        timestamp: float,
        window: float = 30.0,
    ) -> dict:
        """Read canonical raw transcript segments near a timestamp."""
        return self._get_transcript_retrieval_tools().read_context(
            video_id=video_id,
            timestamp=timestamp,
            window=window,
        )

    def retrieve_agentic(
        self,
        question: str,
        k: int = 5,
        language: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        video_id: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
        retrieval_profile: Optional[str] = None,
        reranker: Optional[str] = None,
        feedback_tuning: Optional[bool] = None,
        evidence_options: Optional[EvidenceSelection] = None,
    ) -> dict:
        """Use semantic, keyword, and transcript-context tools for retrieval."""
        answer_language = self._infer_query_language(question)
        tools = self._get_transcript_retrieval_tools()
        retrieve_options = (
            {} if feedback_tuning is None else {"feedback_tuning": feedback_tuning}
        )
        if evidence_options:
            retrieve_options["evidence_options"] = evidence_options

        def semantic_search_fn(*, query: str, k: int) -> dict:
            return tools.semantic_search(
                query,
                k=k,
                language=language,
                video_id=video_id,
                video_ids=video_ids,
                retrieval_profile=retrieval_profile,
                reranker=reranker,
                **retrieve_options,
            )

        def keyword_search_fn(*, query: str, k: int) -> dict:
            return tools.keyword_search(
                query,
                k=k,
                language=language,
                video_id=video_id,
                video_ids=video_ids,
                retrieval_profile=retrieval_profile,
                reranker=reranker,
                **retrieve_options,
            )

        def assess_fn(*, rows: List[dict], retrieval_mode: str) -> dict:
            return grounded_answer.assess_grounded_answer_evidence(
                question=question,
                rows=rows,
                retrieval_mode=retrieval_mode,
                tokenize_fn=self._tokenize_for_lexical,
                answer_language=answer_language,
            )

        def rewrite_fn(*, query: str, attempted_queries: set) -> Optional[str]:
            return self._rewrite_query_for_retrieval(
                previous_query=query,
                attempted_queries=attempted_queries,
                language=answer_language,
            )

        outcome = run_agentic_tool_search(
            question=question,
            semantic_search_fn=semantic_search_fn,
            keyword_search_fn=keyword_search_fn,
            read_context_fn=tools.read_context,
            assess_fn=assess_fn,
            rewrite_fn=rewrite_fn,
            k=k,
            language=answer_language,
        )
        details = outcome["retrieval"].setdefault("details", {})
        details["agentic_retrieval"] = {
            "enabled": True,
            "applied": bool(outcome["agentic_applied"]),
            "sufficient": bool(outcome["sufficient"]),
            "stopped_reason": outcome["stopped_reason"],
            "final_query": outcome["final_query"],
            "final_retrieval_mode": outcome["final_mode"],
            "final_tool": outcome["final_tool"],
            "final_k": outcome["final_k"],
            "policy": "deterministic_tool_policy_v1",
            "requested_retrieval_mode": retrieval_mode,
            "rewrite_method": "deterministic_heuristic",
            "attempts": outcome["attempts"],
        }
        return outcome

    def retrieve_video_first(
        self,
        question: str,
        *,
        k: int = 5,
        language: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        retrieval_profile: Optional[str] = None,
        reranker: Optional[str] = None,
        video_top_k: int = DEFAULT_VIDEO_ROUTING_TOP_K,
        agentic: bool = False,
        provider: str = DEFAULT_ASK_PROVIDER,
        model: Optional[str] = None,
        video_ids: Optional[List[str]] = None,
        evidence_options: Optional[EvidenceSelection] = None,
    ) -> dict:
        """Route across videos first, then retrieve chunks inside the shortlist.

        ``video_ids`` limits every stage, including the fallbacks, to those
        sources. A scope no larger than the shortlist is searched whole,
        without routing.
        """
        k = min(int(k), MAX_ASK_K)
        video_top_k = max(
            1,
            min(int(video_top_k), MAX_VIDEO_ROUTING_TOP_K),
        )
        source_scope = None if video_ids is None else self._validated_video_ids(video_ids)
        search_whole_scope = source_scope is not None and len(source_scope) <= video_top_k
        with time_stage("route_ms"):
            expansion = self._expand_query_for_video_languages(
                question,
                provider=provider,
                model=model,
                language=language,
                video_ids=source_scope,
            )
        initial_route = (
            {"video_ids": source_scope}
            if search_whole_scope
            else self._route_query_variants(expansion, top_k=video_top_k)
        )
        selected_ids = list(initial_route.get("video_ids") or [])
        # Every source this request may use.
        all_video_ids = (
            list(self.engine.library.videos) if source_scope is None else source_scope
        )
        routing_stages = []
        final_outcome = None
        variants_by_language = {
            variant["language"]: variant for variant in expansion["variants"]
        }
        original_variant = expansion["variants"][0]
        cross_encoder = (
            evidence_options is not None
            and evidence_options.evidence_selection == "cross_encoder"
        )
        candidate_options = (
            {"evidence_options": evidence_options, "feedback_tuning": False}
            if cross_encoder else {}
        )
        untranslated_languages = (
            {variant["language"] for variant in expansion["variants"]
             if variant["kind"] == "untranslated_fallback"}
            if cross_encoder else set()
        )
        pattern = None
        prepare_pattern = cross_encoder and evidence_options.rerank_query_mode == "strip_names"

        chunk_merge = (
            os.environ.get(MULTILINGUAL_CHUNK_MERGE_ENV, "").strip().lower()
            or DEFAULT_MULTILINGUAL_CHUNK_MERGE
        )
        if chunk_merge not in MULTILINGUAL_CHUNK_MERGES:
            raise ValueError(f"Unknown multilingual chunk merge: {chunk_merge!r}")
        pool_gap = multilingual_pool_gap()

        def weak_scopes(strengths, preferred):
            """Flag language scopes whose routed sources trail the best scope's.

            Needs a comparable routing score for every scope. A trailing scope is
            kept level when its evidence passed and no leading scope's did.
            """
            if (
                pool_gap is None
                or len(strengths) < 2
                or any(strength is None for strength in strengths)
            ):
                return [False] * len(strengths)
            best = max(strengths)
            # A pool exactly at the gap stays level despite float rounding.
            weak = [best - strength > pool_gap + 1e-9 for strength in strengths]
            if any(w and p for w, p in zip(weak, preferred)) and not any(
                p and not w for w, p in zip(weak, preferred)
            ):
                return [False] * len(strengths)
            return weak

        def merge_retrievals(retrievals, preferred=None, strengths=None, apply_gap=True):
            """Merge language searches; ``preferred`` flags scopes whose evidence passed.

            At the k cut, ties go to chunks from a preferred scope, so rank fusion
            cannot keep an unrelated chunk over the one that passed the check.
            ``strengths`` holds each scope's best routing pool score; under rank
            merge, a scope trailing the best by more than the pool gap only fills
            slots the other scopes leave empty.
            """
            if len(retrievals) == 1:
                return retrievals[0]
            preferred = list(preferred or [False] * len(retrievals))
            strengths = list(strengths or [None] * len(retrievals))
            merged: Dict[str, dict] = {}
            from_preferred = set()
            from_weak = set()
            # Dense scores only compare languages when every search produced them;
            # lexical mode, or a hybrid search that fell back to lexical, ranks by rank.
            # A cross-encoder order is not reflected in dense scores, so a reranked
            # search keeps rank fusion too.
            effective_merge = chunk_merge
            if chunk_merge == "dense" and (
                not all(
                    any(
                        row.get("dense_score") is not None
                        for row in scoped_retrieval.get("results") or []
                    )
                    for scoped_retrieval in retrievals
                    if scoped_retrieval.get("results")
                )
                or any(
                    ((scoped_retrieval.get("details") or {}).get("reranker") or {}).get(
                        "applied"
                    )
                    for scoped_retrieval in retrievals
                )
            ):
                effective_merge = "rrf"
            # Dense scores already weigh each language's own evidence.
            weak = (
                weak_scopes(strengths, preferred)
                if effective_merge == "rrf" and apply_gap
                else [False] * len(retrievals)
            )
            for scoped_retrieval, scope_preferred, scope_weak in zip(
                retrievals, preferred, weak
            ):
                for rank, row in enumerate(
                    scoped_retrieval.get("results") or [],
                    start=1,
                ):
                    key = self._chunk_identity(row)
                    if scope_preferred:
                        from_preferred.add(key)
                    if scope_weak:
                        from_weak.add(key)
                    if key not in merged:
                        merged[key] = dict(row)
                        # The merge renumbers ranks; Ask's per-scope evidence
                        # check needs the rank routing assessed this chunk at.
                        merged[key]["scope_rank"] = int(row.get("rank") or rank)
                        # The merge also rewrites ``score``; rows without a dense
                        # score are judged on it, so keep the scope's own value.
                        merged[key]["scope_score"] = row.get("score")
                    entry = merged[key]
                    if effective_merge == "dense":
                        # Cosine similarity is comparable across language searches;
                        # rank is not. Lexical-only hits carry no dense score.
                        # Stored relevance feedback still moves a chunk up or down.
                        dense = row.get("dense_score")
                        entry["multilingual_score"] = max(
                            float(entry.get("multilingual_score", 0.0)),
                            (float(dense) if dense is not None else 0.0)
                            + float(row.get("feedback_adjustment") or 0.0),
                        )
                    else:
                        entry["multilingual_score"] = float(
                            entry.get("multilingual_score", 0.0)
                        ) + (1.0 / (60 + rank))
            rows = sorted(
                merged.values(),
                key=lambda row: (
                    self._chunk_identity(row) in from_weak,
                    -float(row.get("multilingual_score", 0.0)),
                    self._chunk_identity(row) not in from_preferred,
                    self._chunk_identity(row),
                ),
            )[:k]
            for rank, row in enumerate(rows, start=1):
                row["rank"] = rank
                row["score"] = float(row.get("multilingual_score", 0.0))
            language_details = [
                {
                    "language": retrieval.get("_query_language"),
                    **deepcopy(retrieval.get("details") or {}),
                }
                for retrieval in retrievals
            ]
            failed = any(has_retrieval_failure(details) for details in language_details)
            stages = {}
            for name in ("dense", "lexical"):
                parts = [
                    (details.get("stages") or {}).get(name, {})
                    for details in language_details
                ]
                statuses = {part.get("status", "skipped") for part in parts}
                status = next(
                    (
                        value
                        for value in ("error", "degraded", "ok", "no_matches")
                        if value in statuses
                    ),
                    "skipped",
                )
                stages[name] = {
                    "status": status,
                    "duration_ms": sum(part.get("duration_ms", 0.0) for part in parts),
                    "error_type": next(
                        (
                            part["error_type"]
                            for part in parts
                            if part.get("error_type")
                        ),
                        None,
                    ),
                }
            return {
                "retrieval_mode": retrieval_mode,
                "details": {
                    "status": ("degraded" if rows else "error")
                    if failed
                    else ("ok" if rows else "no_matches"),
                    "duration_ms": sum(
                        details.get("duration_ms", 0.0) for details in language_details
                    ),
                    "stages": stages,
                    "multilingual_retrieval": {
                        "language_details": language_details,
                        "enabled": True,
                        "languages": [
                            retrieval.get("_query_language") for retrieval in retrievals
                        ],
                        "result_sets": len(retrievals),
                        "fusion": effective_merge,
                        "requested_fusion": chunk_merge,
                        "pool_strengths": strengths,
                        "pool_gap": pool_gap,
                        "trailing_languages": [
                            retrieval.get("_query_language")
                            for retrieval, scope_weak in zip(retrievals, weak)
                            if scope_weak
                        ],
                    },
                },
                "results": rows,
            }

        def pool_strength(row):
            """Return a routed source's pool score before any translated-query penalty.

            The penalty only shapes the shortlist; a source that made it should
            not have its language's chunks ranked last for it as well.
            """
            hits = [
                float(hit["pool_score"])
                for hit in row.get("variant_hits") or []
                if hit.get("pool_score") is not None
            ]
            if hits:
                return max(hits)
            return float(row["score"]) if row.get("score") is not None else None

        def run_scope(scope_ids, scope_label, route=None):
            """Retrieve inside one scope; ``route`` is the routing that chose it."""
            nonlocal final_outcome, pattern, prepare_pattern
            # Only shift-based pool scores compare across languages on the gap's
            # scale; z-scores are in standard deviations.
            route_scores = (
                {
                    row["video_id"]: score
                    for row in route.get("results") or []
                    for score in [pool_strength(row)]
                    if score is not None
                }
                if route and route.get("fusion") in POOL_GAP_FUSIONS
                else {}
            )
            if scope_ids is None and len(expansion["variants"]) == 1 and not cross_encoder:
                grouped_scopes = [
                    (
                        original_variant["language"],
                        original_variant["query"],
                        original_variant["query_language"],
                        None,
                    )
                ]
            else:
                scoped_ids = all_video_ids if scope_ids is None else list(scope_ids)
                grouped: Dict[str, List[str]] = {}
                for video_id in scoped_ids:
                    video = self.engine.library.videos.get(video_id) or {}
                    video_language = self._canonical_video_language(
                        video.get("language"),
                        fallback=original_variant["language"],
                    )
                    grouped.setdefault(video_language, []).append(video_id)
                grouped_scopes = []
                for video_language, grouped_ids in sorted(grouped.items()):
                    variant = variants_by_language.get(
                        video_language,
                        original_variant,
                    )
                    grouped_scopes.append(
                        (
                            video_language,
                            variant["query"],
                            variant["query_language"],
                            grouped_ids,
                        )
                    )

            retrievals = []
            agentic_outcomes = []
            deterministic_assessments = []
            language_stages = []
            scope_checks = []
            scope_terms = []
            scope_strengths = []
            candidate_scopes = []
            for (
                retrieval_language,
                scoped_query,
                query_language,
                grouped_ids,
            ) in grouped_scopes:
                if agentic:
                    outcome = self.retrieve_agentic(
                        scoped_query,
                        k=k,
                        language=retrieval_language,
                        retrieval_mode=retrieval_mode,
                        retrieval_profile=retrieval_profile,
                        video_ids=grouped_ids,
                        reranker="none" if cross_encoder else reranker,
                        **candidate_options,
                    )
                    scoped_retrieval = outcome["retrieval"]
                    agentic_outcomes.append(outcome)
                    scoped_sufficient = bool(outcome.get("sufficient"))

                    def reassess(rows, scoped_query=scoped_query, retrieval=scoped_retrieval):
                        # Same check retrieve_agentic applies to its own rows.
                        # Scored in the language inferred from the query, as
                        # retrieve_agentic scores it; warnings in Ask's language.
                        return grounded_answer.assess_grounded_answer_evidence(
                            question=scoped_query,
                            rows=rows,
                            retrieval_mode=self._effective_retrieval_mode(
                                retrieval, retrieval_mode
                            ),
                            tokenize_fn=self._tokenize_for_lexical,
                            answer_language=expansion["query_language"],
                            query_language=self._infer_query_language(scoped_query),
                        )
                else:
                    scoped_retrieval = self.retrieve(
                        scoped_query,
                        k=k,
                        language=retrieval_language,
                        retrieval_mode=retrieval_mode,
                        retrieval_profile=retrieval_profile,
                        video_ids=grouped_ids,
                        reranker="none" if cross_encoder else reranker,
                        **candidate_options,
                    )
                    assessment = grounded_answer.assess_grounded_answer_evidence(
                        question=scoped_query,
                        rows=scoped_retrieval.get("results") or [],
                        retrieval_mode=self._effective_retrieval_mode(
                            scoped_retrieval, retrieval_mode
                        ),
                        tokenize_fn=self._tokenize_for_lexical,
                        answer_language=expansion["query_language"],
                        query_language=query_language,
                    )
                    deterministic_assessments.append(assessment)
                    scoped_sufficient = bool(assessment.get("sufficient"))

                    def reassess(
                        rows,
                        scoped_query=scoped_query,
                        query_language=query_language,
                        retrieval=scoped_retrieval,
                    ):
                        return grounded_answer.assess_grounded_answer_evidence(
                            question=scoped_query,
                            rows=rows,
                            retrieval_mode=self._effective_retrieval_mode(
                                retrieval, retrieval_mode
                            ),
                            tokenize_fn=self._tokenize_for_lexical,
                            answer_language=expansion["query_language"],
                            query_language=query_language,
                        )

                scope_checks.append((scoped_sufficient, reassess))
                if cross_encoder:
                    candidates = scoped_retrieval.pop("_evidence_candidates", [])
                    # Agentic retrieval may expand a candidate with transcript context.
                    if agentic:
                        contexts = {
                            self._chunk_identity(row): row
                            for row in scoped_retrieval.get("results") or []
                            if "context_segments" in row
                        }
                        candidates = [
                            {**contexts[key], "rank": row["rank"], "score": row["score"]}
                            if (key := self._chunk_identity(row)) in contexts else row
                            for row in candidates
                        ]
                    candidate_scopes.append([
                        (row, scoped_query, retrieval_language) for row in candidates
                    ])
                # The terms ``reassess`` judges this scope on, for the pooled check.
                scope_terms.append(
                    {
                        "question": scoped_query,
                        "query_language": (
                            self._infer_query_language(scoped_query)
                            if agentic
                            else query_language
                        ),
                        "retrieval_mode": self._effective_retrieval_mode(
                            scoped_retrieval, retrieval_mode
                        ),
                    }
                )
                scope_scores = [
                    route_scores[video_id]
                    for video_id in grouped_ids or []
                    if video_id in route_scores
                ]
                scope_strengths.append(max(scope_scores) if scope_scores else None)
                scoped_retrieval["_query_language"] = retrieval_language
                retrievals.append(scoped_retrieval)
                language_stages.append(
                    {
                        "language": retrieval_language,
                        "query_language": query_language,
                        "video_ids": grouped_ids,
                        "result_count": len(scoped_retrieval.get("results") or []),
                        # The mode this scope's rows were scored in; an agentic
                        # keyword search is lexical even under a hybrid request.
                        "retrieval_mode": self._effective_retrieval_mode(
                            scoped_retrieval, retrieval_mode
                        ),
                        # The query language this scope's evidence was judged in.
                        "assessment_language": scope_terms[-1]["query_language"],
                        "sufficient": scoped_sufficient,
                        "pool_strength": scope_strengths[-1],
                        "reason_code": (
                            None
                            if agentic
                            else deterministic_assessments[-1].get("reason_code")
                        ),
                    }
                )

            def decide(merged, *, selected=False):
                """Decide once on the chunks a merge kept.

                Each scope's kept chunks are rechecked on its own terms, at their
                own ranks and scores, even if the scope failed before the cut;
                the kept chunks of all scopes are also judged together, so
                excerpts that corroborate each other across languages count.
                Ask reuses this decision for the same chunks.
                """
                kept = {self._chunk_identity(row) for row in merged.get("results") or []}
                row_sets = (
                    [sorted((row for row, _, _ in scope), key=lambda row: row["rank"])
                     for scope in candidate_scopes]
                    if selected
                    else [scoped.get("results") or [] for scoped in retrievals]
                )
                kept_by_scope = [
                    [row for row in rows if self._chunk_identity(row) in kept]
                    for rows in row_sets
                ]
                candidates = [
                    (stage["language"], check(rows))
                    for (_, check), rows, stage in zip(
                        scope_checks, kept_by_scope, language_stages
                    )
                    if rows
                ]
                pooled = None
                if sum(1 for rows in kept_by_scope if rows) > 1:
                    pooled = grounded_answer.assess_scoped_evidence(
                        [
                            {**terms, "rows": rows}
                            for terms, rows in zip(scope_terms, kept_by_scope)
                        ],
                        tokenize_fn=self._tokenize_for_lexical,
                        answer_language=expansion["query_language"],
                    )
                    candidates.append(("", pooled))
                evidence = strongest_evidence(candidates)
                passed = bool(evidence and evidence.get("sufficient"))
                by_pooling = bool(
                    passed
                    and pooled is not None
                    and pooled.get("sufficient")
                    and not any(
                        assessment.get("sufficient")
                        for language, assessment in candidates
                        if language
                    )
                )
                return passed, by_pooling, evidence

            preferred_scopes = [passed for passed, _ in scope_checks]
            retrieval = merge_retrievals(
                retrievals,
                preferred=preferred_scopes,
                strengths=scope_strengths,
            )
            retrieval.pop("_query_language", None)
            selection_trace = None
            rerank_applied = False
            if cross_encoder:
                has_candidates = any(candidate_scopes)
                with time_stage("rerank_ms", enabled=has_candidates):
                    if has_candidates and prepare_pattern:
                        pattern = name_pattern(self.engine.library.videos)
                        prepare_pattern = False
                    selected_rows, selection_trace = select_evidence(
                        candidate_scopes,
                        source_ids=all_video_ids if scope_ids is None else scope_ids,
                        options=evidence_options,
                        k=k,
                        reranker=self._get_evidence_reranker(evidence_options),
                        chunk_identity=self._chunk_identity,
                        pattern=pattern,
                        untranslated_languages=untranslated_languages,
                    )
                rerank_applied = selection_trace["effective_mode"] == "cross_encoder"
                if rerank_applied:
                    retrieval = {**retrieval, "results": selected_rows}
                    fusion = retrieval.get("details", {}).get("multilingual_retrieval")
                    if fusion is not None:
                        fusion.update(fusion="cross_encoder", trailing_languages=[])
            sufficient_before_merge = any(passed for passed, _ in scope_checks)
            sufficient = sufficient_before_merge
            sufficient_by_pooling = False
            retained_evidence = None
            gate_lifted = False
            if rerank_applied:
                sufficient, sufficient_by_pooling, retained_evidence = decide(
                    retrieval, selected=True
                )
            elif len(retrievals) == 1:
                # One scope: its own check is the decision, in its effective
                # mode; Ask reuses it for the same chunks.
                retained_evidence = (
                    scope_checks[0][1](retrieval.get("results") or [])
                    if agentic
                    else deterministic_assessments[0]
                )
            else:
                sufficient, sufficient_by_pooling, retained_evidence = decide(retrieval)
                gated = (
                    (retrieval.get("details") or {}).get("multilingual_retrieval") or {}
                ).get("trailing_languages")
                scope_covers_library = set(
                    all_video_ids if scope_ids is None else scope_ids
                ) >= set(all_video_ids)
                if not sufficient and gated and scope_covers_library:
                    # No wider scope is left to fall back to, so a pool gap that
                    # cost the evidence would end in an abstention. Merge the same
                    # rows again with every language level.
                    ungated = merge_retrievals(
                        retrievals,
                        preferred=preferred_scopes,
                        strengths=scope_strengths,
                        apply_gap=False,
                    )
                    ungated.pop("_query_language", None)
                    retry = decide(ungated)
                    if retry[0]:
                        retrieval = ungated
                        sufficient, sufficient_by_pooling, retained_evidence = retry
                        gate_lifted = True
            if agentic:
                if len(agentic_outcomes) == 1:
                    final_outcome = agentic_outcomes[0]
                    if rerank_applied:
                        final_outcome = {
                            **final_outcome,
                            "retrieval": retrieval,
                            "rows": retrieval["results"],
                            "assessment": retained_evidence,
                            "sufficient": sufficient,
                        }
                else:
                    flattened_attempts = []
                    language_outcomes = []
                    for language_stage, outcome in zip(
                        language_stages, agentic_outcomes
                    ):
                        trace = (
                            (outcome.get("retrieval") or {})
                            .get("details", {})
                            .get("agentic_retrieval", {})
                        )
                        annotated_attempts = []
                        for attempt in trace.get("attempts") or []:
                            annotated = dict(attempt)
                            annotated["tool_attempt"] = annotated.get("attempt")
                            annotated["attempt"] = len(flattened_attempts) + 1
                            annotated["language"] = language_stage["language"]
                            annotated["query_language"] = language_stage[
                                "query_language"
                            ]
                            annotated_attempts.append(annotated)
                            flattened_attempts.append(annotated)
                        language_outcomes.append(
                            {
                                "language": language_stage["language"],
                                "query_language": language_stage["query_language"],
                                "video_ids": language_stage["video_ids"],
                                "trace": {
                                    **trace,
                                    "attempts": annotated_attempts,
                                },
                            }
                        )

                    languages = [stage["language"] for stage in language_stages]
                    flattened_attempts.append(
                        {
                            "attempt": len(flattened_attempts) + 1,
                            "strategy": "multilingual_fusion",
                            "tool": "multilingual_fusion",
                            "query": question,
                            "retrieval_mode": retrieval.get("retrieval_mode"),
                            "k": k,
                            "result_count": len(retrieval.get("results") or []),
                            "sufficient": sufficient,
                            "reason_code": "multilingual_fusion",
                            "confidence_cap": "medium" if sufficient else "low",
                            "languages": languages,
                        }
                    )
                    retrieval.setdefault("details", {})["agentic_retrieval"] = {
                        "enabled": True,
                        "applied": True,
                        "sufficient": sufficient,
                        "stopped_reason": "multilingual_fusion",
                        "final_query": question,
                        "final_retrieval_mode": retrieval.get("retrieval_mode"),
                        "final_tool": "multilingual_fusion",
                        "final_k": k,
                        "policy": "deterministic_tool_policy_v1",
                        "requested_retrieval_mode": retrieval_mode,
                        "rewrite_method": "deterministic_heuristic",
                        "attempts": flattened_attempts,
                        "language_outcomes": language_outcomes,
                    }
                    final_outcome = {
                        "retrieval": retrieval,
                        "sufficient": sufficient,
                        "language_outcomes": agentic_outcomes,
                    }
            if selection_trace is not None:
                selection_trace["selected"] = [
                    {
                        "chunk_id": self._chunk_identity(row),
                        "video_id": row["video_id"],
                        "rank": row["rank"],
                        "rerank_score": row.get("rerank_score"),
                    }
                    for row in retrieval["results"]
                ]
            routing_stages.append(
                {
                    "scope": scope_label,
                    "video_ids": list(scope_ids) if scope_ids is not None else None,
                    "result_count": len(retrieval.get("results") or []),
                    "sufficient": sufficient,
                    "sufficient_before_merge": sufficient_before_merge,
                    "sufficient_by_pooling": sufficient_by_pooling,
                    "pool_gap_lifted": gate_lifted,
                    "language_stages": language_stages,
                    **({"evidence_selection": selection_trace} if cross_encoder else {}),
                    **(
                        {
                            "evidence": retained_evidence,
                            "evidence_chunk_ids": sorted(
                                self._chunk_identity(row)
                                for row in retrieval.get("results") or []
                            ),
                            "evidence_fingerprint": self._evidence_fingerprint(
                                retrieval.get("results") or []
                            ),
                        }
                        if retained_evidence is not None
                        else {}
                    ),
                }
            )
            return retrieval, sufficient

        route_is_usable = bool(selected_ids) and not bool(
            initial_route.get("used_fallback")
        )
        if search_whole_scope:
            retrieval, sufficient = run_scope(source_scope, "selected_sources")
        elif route_is_usable:
            retrieval, sufficient = run_scope(
                selected_ids, "routed_top_k", route=initial_route
            )
        else:
            retrieval, sufficient = run_scope(source_scope, "global_fallback")

        expanded_route = None
        if route_is_usable and not sufficient:
            expanded_top_k = min(
                MAX_VIDEO_ROUTING_TOP_K,
                max(video_top_k + 1, video_top_k * 2),
                max(1, len(all_video_ids)),
            )
            if expanded_top_k > len(selected_ids):
                expanded_route = self._route_query_variants(
                    expansion,
                    top_k=expanded_top_k,
                )
                expanded_ids = list(expanded_route.get("video_ids") or [])
                if (
                    expanded_ids
                    and not expanded_route.get("used_fallback")
                    and expanded_ids != selected_ids
                ):
                    retrieval, sufficient = run_scope(
                        expanded_ids,
                        "routed_expanded",
                        route=expanded_route,
                    )

        final_scope = routing_stages[-1].get("video_ids")
        if (
            route_is_usable
            and not sufficient
            and final_scope is not None
            and set(final_scope) != set(all_video_ids)
        ):
            retrieval, _sufficient = run_scope(source_scope, "global_fallback")

        routing_details = {
            "enabled": True,
            "mode": "multi_vector",
            "requested_video_top_k": video_top_k,
            "selected_video_ids": selected_ids,
            "candidates": initial_route.get("results") or [],
            "used_fallback": bool(initial_route.get("used_fallback"))
            or routing_stages[-1]["scope"] == "global_fallback",
            "fallback_reason": (
                initial_route.get("fallback_reason")
                or (
                    "insufficient_routed_evidence"
                    if routing_stages[-1]["scope"] == "global_fallback"
                    and route_is_usable
                    else None
                )
            ),
            "dense_available": bool(initial_route.get("dense_available")),
            "lexical_available": bool(initial_route.get("lexical_available")),
            "fusion": initial_route.get("fusion"),
            "latency_ms": initial_route.get("latency_ms"),
            "query_expansion": {
                "query_language": expansion["query_language"],
                "translation_applied": bool(expansion["translation_applied"]),
                "variants": [
                    {
                        "language": variant["language"],
                        "query_language": variant["query_language"],
                        "kind": variant["kind"],
                        "query": variant["query"],
                        "video_count": len(variant["video_ids"]),
                    }
                    for variant in expansion["variants"]
                ],
                "error": expansion.get("translation_error"),
            },
            "route_attempts": initial_route.get("route_attempts") or [],
            "background_languages": initial_route.get("background_languages") or [],
            "stages": routing_stages,
        }
        if initial_route.get("error"):
            routing_details["error"] = initial_route["error"]
        if expanded_route is not None:
            routing_details["expanded_selected_video_ids"] = list(
                expanded_route.get("video_ids") or []
            )
            routing_details["expanded_latency_ms"] = expanded_route.get("latency_ms")
        retrieval_details = retrieval.setdefault("details", {})
        retrieval_details["video_routing"] = routing_details
        if cross_encoder:
            traces = [stage["evidence_selection"] for stage in routing_stages]
            retrieval_details["evidence_selection"] = {
                **traces[-1],
                "total_latency_ms": round(sum(trace["latency_ms"] for trace in traces), 3),
                "untranslated_variant": any(trace["untranslated_variant"] for trace in traces),
            }
        final_language_stages = routing_stages[-1].get("language_stages") or []
        grounding_language = None
        grounding_scopes = None
        final_rerank_applied = cross_encoder and traces[-1]["effective_mode"] == "cross_encoder"
        if len(final_language_stages) == 1 and not final_rerank_applied:
            grounding_language = final_language_stages[0]["language"]
        elif final_language_stages:
            # The merge can keep chunks from one language only, for example when
            # the other scope found nothing or trailed. Those chunks are checked
            # against that language's question, as routing checked them.
            stage_language = {
                video_id: stage["language"]
                for stage in final_language_stages
                for video_id in stage.get("video_ids") or []
            }
            retained = {
                stage_language.get(row.get("video_id"))
                for row in retrieval.get("results") or []
            }
            if len(retained) == 1 and None not in retained:
                grounding_language = next(iter(retained))
            if None not in retained:
                # Chunks from several languages survived. Each scope's chunks
                # are checked against that scope's question, as routing did, so
                # a merge that kept a minority of one scope's chunks cannot
                # fail the check its evidence passed. The original language
                # goes first.
                scopes = sorted(
                    (stage for stage in final_language_stages if stage["language"] in retained),
                    key=lambda stage: stage["language"] != original_variant["language"],
                )
                # Scopes carry each search's mode and ranks; with one survivor
                # they also keep Ask's check on that search's own terms.
                grounding_scopes = {
                    "answer_language": expansion["query_language"],
                    "scopes": [
                        {
                            "language": stage["language"],
                            "question": variants_by_language.get(
                                stage["language"], original_variant
                            )["query"],
                            "query_language": stage.get("assessment_language")
                            or variants_by_language.get(
                                stage["language"], original_variant
                            )["query_language"],
                            "video_ids": list(stage.get("video_ids") or []),
                            "retrieval_mode": stage.get("retrieval_mode"),
                        }
                        for stage in scopes
                    ],
                }
        if grounding_language is not None:
            grounding_variant = variants_by_language.get(
                grounding_language,
                original_variant,
            )
            grounding_stage = next(
                (stage for stage in final_language_stages if stage["language"] == grounding_language),
                {},
            )
            retrieval_details["answer_grounding"] = {
                "question": grounding_variant["query"],
                "query_language": grounding_stage.get("assessment_language")
                or grounding_variant["query_language"],
                "answer_language": expansion["query_language"],
                **({"scopes": grounding_scopes["scopes"]} if grounding_scopes else {}),
            }
        elif grounding_scopes:
            retrieval_details["answer_grounding"] = grounding_scopes
        final_stage = routing_stages[-1] if routing_stages else {}
        if final_stage.get("evidence") is not None and "answer_grounding" in retrieval_details:
            retrieval_details["answer_grounding"]["evidence"] = {
                # The decision only holds for the question it was made for.
                "question": question,
                "assessment": final_stage["evidence"],
                "chunk_ids": final_stage["evidence_chunk_ids"],
                "fingerprint": final_stage["evidence_fingerprint"],
            }
        return {
            "retrieval": retrieval,
            "agentic_outcome": final_outcome,
        }
