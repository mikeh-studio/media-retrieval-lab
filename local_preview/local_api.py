#!/usr/bin/env python3
"""Local-first web preview API for Japanese YouTube RAG v2.

Runs a local HTTP server that serves both:
- Static web UI (`/`)
- JSON API routes (`/v1/*`)

This is intentionally local-only and does not require Cloudflare bindings.
"""

from __future__ import annotations

import json
import math
import os
import re
import socket
import sys
import threading
import time
import traceback
import uuid
from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html import unescape
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import parse_qs, quote, urlparse, unquote
from urllib.request import Request, urlopen

_root_path = str(Path(__file__).resolve().parent.parent)
if _root_path not in sys.path:
    sys.path.insert(0, _root_path)

from local_preview.environment import load_app_environment  # noqa: E402
from local_preview.services import _shared  # noqa: E402
from local_preview.services._shared import (  # noqa: E402
    ASK_PROVIDERS,
    DEFAULT_ASK_PROVIDER,
    JP_CHAR_RE,
    STUDY_DEFAULT_CARD_COUNT,
    STUDY_DEFAULT_FOCUS_PRESET,
    SUMMARY_ALLOWED_POINTS,
    SUMMARY_LANGUAGES,
    SUMMARY_MAX_POINTS,
    TOKEN_RE,
    _chmod_private,
    _extract_json_payload,
    _provider_error_message,
    now_iso,
)

_SKIP_GLOBAL_SERVICE = os.environ.get("YT_RAG_SKIP_GLOBAL_SERVICE", "").strip().lower()
load_app_environment(_shared.ROOT_DIR)

from browser_boundary import BrowserBoundary  # noqa: E402
from local_preview.ask_telemetry import (  # noqa: E402
    AskTelemetry, begin_provider_call, provider_usage, record_translation_cache_hit,
    time_stage, track_translation_calls,
)
from local_preview.audio_ingest import AudioIngestQueue, IngestJob  # noqa: E402
from local_preview.audio_media import VIDEO_TYPES, serve_media  # noqa: E402
from local_preview.collection_summary import CollectionSummaryError  # noqa: E402
from local_preview.feeds import preview_feed  # noqa: E402
from local_preview.key_areas import KeyAreasGenerationError, cached_key_areas  # noqa: E402
from local_preview.digest import DigestNotFound, DigestService  # noqa: E402
from local_preview.evidence_selection import (  # noqa: E402
    EvidenceSelection,
    name_pattern,
    select_evidence,
)
from local_preview.novelty import NoveltyError  # noqa: E402
from local_preview.lexical_index import LexicalIndex  # noqa: E402
from local_preview.query_variant_routing import route_query_variants  # noqa: E402
from local_preview.retrieval_diagnostics import has_retrieval_failure  # noqa: E402
from local_preview.stt.base import capabilities as stt_capabilities  # noqa: E402
from local_preview.subscription_ingest import (  # noqa: E402
    SubscriptionSourceSkipped,
    ingest_podcast,
    ingest_youtube,
    podcast_job_outcome,
)
from local_preview.subscriptions import (  # noqa: E402
    FeedPollError,
    SubscriptionNotFound,
    SubscriptionStore,
    library_writer,
    start_poller,
)

_LEXICAL_INDEX_LOCK = threading.Lock()

from multilingual.rag_engine import RAGEngine  # noqa: E402
from multilingual.reranker import (  # noqa: E402
    CrossEncoderReranker,
    DEFAULT_RERANK_CANDIDATES,
    RERANKER_ENV,
    default_reranker_mode,
)
from multilingual.source_model import (  # noqa: E402
    canonical_url,
    is_youtube,
    normalize_source,
    timestamp_url,
)
from multilingual.text_processing import LANGUAGE_CONFIG  # noqa: E402
from multilingual.video_routing import (  # noqa: E402
    MultiVectorVideoRouter,
    route_with_chunk_scores,
    source_backgrounds,
)
from multilingual.video_library import TranscriptRequestPaused  # noqa: E402
from multilingual.youtube_metadata import (  # noqa: E402
    YOUTUBE_INGEST_PAUSE_SECONDS,
    canonical_youtube_url,
)
from pipelines.embed_ocr import embed_ocr  # noqa: E402
from pipelines.extract_frames import extract_frames  # noqa: E402
from pipelines.run_ocr import run_ocr  # noqa: E402
from pipelines.video_ocr_common import (  # noqa: E402
    ocr_index_metadata_path,
    ocr_index_path,
    ocr_output_path,
    frames_metadata_path,
    validate_video_id as validate_local_video_id,
)
from retrieval.ocr_retriever import OCREvidenceRetriever  # noqa: E402
from retrieval.search_multimodal import merge_evidence  # noqa: E402
from local_preview.feedback_keys import (  # noqa: E402
    feedback_chunk_key,
    feedback_query_hash,
    feedback_record_key,
    normalize_feedback_query,
)
from local_preview.agentic_retrieval import (  # noqa: E402
    heuristic_query_rewrite,
    normalize_query_for_compare,
    run_agentic_tool_search,
)
from local_preview.retrieval_tools import TranscriptRetrievalTools  # noqa: E402
from local_preview.grounded_answer import (  # noqa: E402
    ANSWER_CONFIDENCE_LEVELS,
    ANSWER_STATUSES,
    assess_grounded_answer_evidence,
    assess_scoped_evidence,
    localize_evidence_warnings,
    build_citation_catalog,
    build_grounded_answer_messages,
    build_retrieved_chunks_payload,
    cap_confidence,
    default_error_answer,
    default_insufficient_answer,
    normalize_grounded_answer_payload,
)
from local_preview.eval_generator import EvalGeneratorError, EvalGeneratorService  # noqa: E402
from local_preview import cli_llm  # noqa: E402
from local_preview.cli_llm import CLI_MODELS, resolve_cli_model  # noqa: E402
from local_preview.codex_runner import CodexRunnerError  # noqa: E402
from local_preview.label_drafts import LabelDraftError, LabelDraftService  # noqa: E402

# Keep domain definitions and the timestamp helper available to API callers.
from local_preview.services.study import (  # noqa: E402, F401
    SAKANA_STUDY_MIN_MAX_TOKENS,
    STUDY_CARD_COUNT_MAX,
    STUDY_CARD_COUNT_MIN,
    STUDY_CARD_TYPES,
    STUDY_EXPLAIN_TOPIC_MIN_MAX_TOKENS,
    STUDY_FOCUS_PRESETS,
    STUDY_MODEL_PROFILES,
    STUDY_MODES,
    STUDY_SCOPES,
    STUDY_SECTION_CACHE_VERSION,
    STUDY_SHOW_BRAND_STOPWORDS,
    STUDY_TOPIC_DETAIL_LEVELS,
    StudyServiceMixin,
)
from local_preview.services.summaries import (  # noqa: E402, F401
    SUMMARY_ANCHOR_MIN_CHARS,
    SUMMARY_ANCHOR_TOKEN_MATCH_THRESHOLD,
    SUMMARY_CACHE_KEY_PREFIX,
    SUMMARY_CACHE_VERSION,
    SUMMARY_COMPACT_TARGET_CHARS,
    SUMMARY_MAP_POINTS,
    SUMMARY_MAX_SENTENCES,
    SUMMARY_MAX_TOKENS,
    SUMMARY_MIN_SENTENCES,
    SUMMARY_PROMPT_VERSION,
    SUMMARY_RELAXED_MAX_SENTENCES,
    SUMMARY_RELAXED_MIN_SENTENCES,
    SUMMARY_RETRY_ATTEMPTS,
    SUMMARY_SINGLE_PASS_MAX_CHARS,
    SUMMARY_TEMPERATURE,
    SUMMARY_WINDOW_MAX_CHARS,
    SummaryGenerationError,
    SummaryServiceMixin,
    parse_summary_timestamp,
)


VIDEO_ID_RE = re.compile(r"[a-zA-Z0-9_-]{11}")
PLAYLIST_VIDEO_RE = re.compile(r'"videoId":"([a-zA-Z0-9_-]{11})"')
LEXICAL_TOKENIZER_MORPH_VERSION = "ja_morph_v1"
LEXICAL_TOKENIZER_BIGRAM_VERSION = "ja_bigram_v0"
RETRIEVAL_MODES = {"hybrid", "dense", "lexical"}
VIDEO_ROUTING_MODES = {"none", "multi_vector"}
DEFAULT_MULTI_VECTOR_ASK_K = 10
DEFAULT_VIDEO_ROUTING_TOP_K = 5
# How the router scores videos: "hybrid" averages each video's profile score with
# the score of its best transcript chunks; "profile" uses the profile alone.
VIDEO_ROUTER_SCORE_ENV = "YT_RAG_VIDEO_ROUTER_SCORE"
VIDEO_ROUTER_SCORES = ("hybrid", "profile")
DEFAULT_VIDEO_ROUTER_SCORE = "hybrid"
MAX_VIDEO_ROUTING_TOP_K = 10
MAX_SEARCH_VIDEO_SCOPE = 500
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
HYBRID_OPTIMIZED_WEIGHTS = {
    "dense": 0.475,
    "lexical": 0.475,
    "dual_signal": 0.05,
}
REVIEW_LABELS = {"relevant", "not_relevant"}
TITLE_PLACEHOLDER_RE = re.compile(r"^Video [a-zA-Z0-9_-]{11}$")
SAKANA_DEFAULT_MODEL = "fugu"
SAKANA_DEFAULT_BASE_URL = "https://api.sakana.ai/v1"
# Selectable models per provider for the QA and TLDR tabs. Requests may also
# use the env-configured default even when it is not listed here.
LLM_MODEL_OPTIONS = {
    "claude": [
        {"id": "claude-haiku-4-5", "label": "Claude Haiku 4.5"},
        {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6"},
        {"id": "claude-opus-4-8", "label": "Claude Opus 4.8"},
    ],
    "chatgpt": [
        {"id": "gpt-5.4-nano", "label": "GPT-5.4 nano"},
        {"id": "gpt-5.4-mini", "label": "GPT-5.4 mini"},
        {"id": "gpt-5.5", "label": "GPT-5.5"},
    ],
    "sakana": [
        {"id": "fugu", "label": "Sakana Fugu"},
        {"id": "fugu-ultra", "label": "Sakana Fugu Ultra"},
        {"id": "fugu-ultra-20260615", "label": "Sakana Fugu Ultra 20260615"},
    ],
}


def _normalize_openai_compatible_base_url(value: Optional[str]) -> str:
    base_url = str(value or SAKANA_DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url:
        base_url = SAKANA_DEFAULT_BASE_URL
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return base_url


def _model_supports_temperature(provider: str, model: str) -> bool:
    scoped = str(model or "").strip().lower()
    if provider == "claude":
        # Opus 4.7+ and Fable-tier models reject sampling parameters (400).
        return not scoped.startswith(
            ("claude-opus-4-7", "claude-opus-4-8", "claude-fable")
        )
    if provider == "sakana":
        # Sakana's OpenAI-compatible Chat Completions endpoint accepts
        # temperature, though Fugu currently ignores sampling controls.
        return True
    # OpenAI reasoning families reject temperature in chat completions.
    return not scoped.startswith(("gpt-5", "o1", "o3", "o4"))
ASK_MAX_TOKENS = 2000
# Grounded Q&A must return strict JSON with faithful, citation-backed claims.
# Keep sampling low so JSON stays parseable and answers stay grounded; higher
# temperatures raise both parse failures and hallucination risk on this task.
ASK_TEMPERATURE = 0.2
FEEDBACK_ALPHA_QUERY = 0.30
FEEDBACK_BETA_GLOBAL = 0.10
FEEDBACK_MAX_ADJUST = 0.35
FEEDBACK_MIN_SIMILARITY = 0.20
FEEDBACK_RECENCY_HALFLIFE_DAYS = 30.0
ASK_HISTORY_LIMIT_PER_VIDEO = 20
ASK_HISTORY_LIST_LIMIT_MAX = 100
LOCALHOST_CORS_HOSTS = {"127.0.0.1", "localhost", "::1"}
LOCAL_VIDEO_EXTENSIONS = VIDEO_TYPES.keys()
EVIDENCE_INCLUDED_TRUE = {"1", "true", "yes", "included", "eligible"}
EVIDENCE_INCLUDED_FALSE = {"0", "false", "no", "excluded", "ineligible"}


def _allowed_local_origin(origin: Optional[str]) -> Optional[str]:
    text = str(origin or "").strip()
    if not text:
        return None
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"}:
        return None
    if parsed.hostname not in LOCALHOST_CORS_HOSTS:
        return None
    return text


EVIDENCE_CAP_ORDER = {"high": 0, "medium": 1, "low": 2}
# Row fields measured against a particular question.
QUERY_SCORE_KEYS = frozenset({
    "rank", "score", "scope_rank", "scope_score", "dense_score", "lexical_score",
    "multilingual_score", "feedback_adjustment",
})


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


RELEVANCE_AUDIT_TRANSPORT_LIMIT = 64_000_000


def _env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name) or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}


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


def _coerce_request_flag(value: Any, default: bool = False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    scoped = str(value).strip().lower()
    if scoped in {"1", "true", "yes", "on"}:
        return True
    if scoped in {"0", "false", "no", "off"}:
        return False
    return bool(default)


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


@dataclass
class LocalVideoOCRJob:
    job_id: str
    video_id: str
    video_path: str
    interval_sec: int
    status: str
    step: str
    frame_count: int
    ocr_count: int
    vector_count: int
    error_code: Optional[str]
    error_message: Optional[str]
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class LocalRAGService(StudyServiceMixin, SummaryServiceMixin):
    def __init__(self, *, engine=None, data_dir=None):
        self.lock = threading.Lock()
        self.library_write_lock = threading.RLock()
        self._audio_ingest = None
        self.engine = RAGEngine() if engine is None else engine
        self.openai_model = (
            str(os.environ.get("OPENAI_MODEL") or "gpt-5.4-mini").strip()
            or "gpt-5.4-mini"
        )
        self.sakana_model = (
            str(os.environ.get("SAKANA_MODEL") or SAKANA_DEFAULT_MODEL).strip()
            or SAKANA_DEFAULT_MODEL
        )
        self.sakana_base_url = _normalize_openai_compatible_base_url(
            os.environ.get("SAKANA_BASE_URL") or os.environ.get("FUGU_BASE_URL")
        )
        self._openai_client = None
        self._sakana_client = None
        self.jobs: Dict[str, IngestJob] = {}
        self.ocr_jobs: Dict[str, LocalVideoOCRJob] = {}
        self.ocr_lock = threading.Lock()
        self.title_cache: Dict[str, str] = {}
        self.feedback_lock = threading.Lock()
        self.video_router_lock = threading.Lock()
        self.video_router = None
        data_dir = _shared.ROOT_DIR / "data" if data_dir is None else Path(data_dir)
        self.runtime_data_dir = data_dir / "runtime"
        self.cache_data_dir = data_dir / "cache"
        self.summary_cache_dir = self.cache_data_dir / "summaries"
        self.study_section_cache_dir = self.cache_data_dir / "study_sections"
        self.legacy_data_dir = Path(__file__).resolve().parent / "data"
        self.feedback_path = self.runtime_data_dir / "search_feedback.json"
        self.legacy_feedback_path = self.legacy_data_dir / "search_feedback.json"
        self.feedback: Dict[str, dict] = {}
        self.feedback_index: Dict[str, dict] = {}
        self.feedback_tuning_enabled = str(
            os.environ.get("YT_RAG_FEEDBACK_TUNING", "1")
        ).strip().lower() not in {"0", "false", "off", "no"}
        self.ask_history_lock = threading.Lock()
        self.ask_history_path = self.runtime_data_dir / "ask_history.json"
        self.legacy_ask_history_path = self.legacy_data_dir / "ask_history.json"
        self.ask_history: Dict[str, List[dict]] = {}
        self.log_lock = threading.Lock()
        self.ingest_log_path = self.runtime_data_dir / "ingest_jobs.log"
        self.legacy_ingest_log_path = self.legacy_data_dir / "ingest_jobs.log"
        self._load_feedback()
        self._load_ask_history()
        # Pre-warm the cross-encoder off the request path when reranking is
        # enabled globally, so the first reranked request doesn't stall on a
        # model download.
        if engine is None and self._default_reranker_mode() == "cross_encoder":
            threading.Thread(
                target=lambda: self._get_reranker()._ensure_score_fn(),
                daemon=True,
            ).start()

    @property
    def openai_client(self):
        if _shared.OpenAI is None:
            raise ValueError(
                "openai package is not installed. Install dependencies to use provider='chatgpt'."
            )

        if self._openai_client is None:
            api_key = str(os.environ.get("OPENAI_API_KEY") or "").strip()
            if not api_key:
                raise ValueError(
                    "OPENAI_API_KEY environment variable is not set. "
                    "Set it to use provider='chatgpt'."
                )
            self._openai_client = _shared.OpenAI(api_key=api_key)
        return self._openai_client

    @property
    def sakana_client(self):
        if _shared.OpenAI is None:
            raise ValueError(
                "openai package is not installed. Install dependencies to use provider='sakana'."
            )

        if self._sakana_client is None:
            api_key = str(
                os.environ.get("SAKANA_API_KEY")
                or os.environ.get("FUGU_API_KEY")
                or ""
            ).strip()
            if not api_key:
                raise ValueError(
                    "SAKANA_API_KEY environment variable is not set. "
                    "Set it to use provider='sakana'."
                )
            self._sakana_client = _shared.OpenAI(
                api_key=api_key,
                base_url=getattr(self, "sakana_base_url", SAKANA_DEFAULT_BASE_URL),
            )
        return self._sakana_client

    def list_jobs(self) -> List[IngestJob]:
        with self.lock:
            return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    def get_job(self, job_id: str) -> Optional[IngestJob]:
        with self.lock:
            return self.jobs.get(job_id)

    def _store_job(self, job: IngestJob) -> None:
        with self.lock:
            self.jobs[job.job_id] = job

    def _update_job(self, job_id: str, **updates) -> None:
        with self.lock:
            self.jobs[job_id] = replace(self.jobs[job_id], updated_at=now_iso(), **updates)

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

    def subscription_store(self, *, wait_for_audio=False):
        """Bind feed polling to the same library and ingest jobs as the API."""
        return SubscriptionStore(
            self.runtime_data_dir,
            ingest_youtube=lambda *args: ingest_youtube(
                *args, library=self.engine.library, write_lock=self.library_write_lock,
                ingest=self.ingest,
            ),
            ingest_podcast=lambda *args: ingest_podcast(
                *args, library=self.engine.library, write_lock=self.library_write_lock,
                get_queue=self._audio_queue, get_job=self.get_job, wait=wait_for_audio,
            ),
            podcast_status=lambda *args: podcast_job_outcome(
                *args, library=self.engine.library, write_lock=self.library_write_lock,
                get_job=self.get_job,
            ),
        )

    def _ensure_ocr_job_state(self) -> None:
        if not hasattr(self, "ocr_lock"):
            self.ocr_lock = threading.Lock()
        if not hasattr(self, "ocr_jobs") or not isinstance(self.ocr_jobs, dict):
            self.ocr_jobs = {}

    def list_ocr_jobs(self) -> List[LocalVideoOCRJob]:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            return sorted(
                self.ocr_jobs.values(),
                key=lambda job: job.created_at,
                reverse=True,
            )

    def get_ocr_job(self, job_id: str) -> Optional[LocalVideoOCRJob]:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            return self.ocr_jobs.get(job_id)

    def _store_ocr_job(self, job: LocalVideoOCRJob) -> None:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            self.ocr_jobs[job.job_id] = job

    def _update_ocr_job(self, job_id: str, **updates) -> None:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            job = self.ocr_jobs[job_id]
            for key, value in updates.items():
                setattr(job, key, value)
            job.updated_at = now_iso()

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
        self._ensure_ask_history_state()
        results = []
        for video_id, data in self.engine.library.videos.items():
            self._hydrate_video_title(video_id)
            refreshed = self.engine.library.videos.get(video_id, data)
            source = normalize_source(
                video_id,
                refreshed.get("source"),
                legacy=not isinstance(refreshed.get("source"), dict),
            )
            chunking = self.engine.library.get_video_chunking_metadata(video_id)
            history_rows = self.ask_history.get(video_id, [])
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
                    "ask_history_count": len(history_rows),
                    "last_ask_at": history_rows[0].get("created_at")
                    if history_rows
                    else None,
                }
            )
        return results

    def _eval_generator_service(self) -> EvalGeneratorService:
        """Return the lazy local Codex evaluation generator service."""
        service = getattr(self, "eval_generator", None)
        if service is None:
            def generator_video(video_id: str):
                video = self.engine.library.videos.get(video_id)
                if not isinstance(video, dict):
                    return None
                return {
                    **video,
                    "chunking": self.engine.library.get_video_chunking_metadata(
                        video_id
                    ),
                }

            service = EvalGeneratorService(
                root_dir=_shared.ROOT_DIR,
                runtime_dir=self.runtime_data_dir,
                video_getter=generator_video,
            )
            self.eval_generator = service
        return service

    def _label_draft_service(self) -> LabelDraftService:
        """Return the single label workflow service for this server."""
        with self.lock:
            service = getattr(self, "label_drafts", None)
            if service is None:
                workspace = os.environ.get("YT_RAG_LABEL_WORKSPACE")
                label_workspace = Path(workspace) if workspace else _shared.ROOT_DIR / "data"
                service = LabelDraftService(
                    root_dir=_shared.ROOT_DIR,
                    runtime_dir=label_workspace / "runtime" if workspace else self.runtime_data_dir,
                    eval_dir=label_workspace / "evaluation",
                    source_getter=lambda source_id: self.engine.library.videos.get(source_id),
                    drafter=cli_llm.CLI_LLM.text_response,
                    clock=now_iso,
                    digest_getter=lambda digest_id: self._digest_service().get_digest(digest_id),
                )
                self.label_drafts = service
            return service

    def delete_video(self, video_id: str):
        if not hasattr(self, "video_router_lock"):
            self.video_router_lock = threading.Lock()
        with self.library_write_lock:
            # Hold the router lock through the save so an in-flight router
            # build cannot write the deleted source's excerpts back.
            with self.video_router_lock:
                self.engine.library.remove_video(video_id)
                self.engine.library.save()
            self._mark_video_router_stale()
            self._delete_ask_history(video_id)

    def _mark_video_router_stale(self) -> None:
        """Force the video router to re-check persisted artifacts on next use."""
        if not hasattr(self, "video_router_lock"):
            self.video_router_lock = threading.Lock()
        with self.video_router_lock:
            self.video_router = None
            self.source_background_cache = {}

    def _get_video_router(self) -> MultiVectorVideoRouter:
        """Load or rebuild the separate video-level routing index lazily."""
        if not hasattr(self, "video_router_lock"):
            self.video_router_lock = threading.Lock()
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

    def _video_ids_by_language(self, query_language: str) -> Dict[str, List[str]]:
        grouped: Dict[str, List[str]] = {}
        for video_id, video in self.engine.library.videos.items():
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
    ) -> dict:
        """Translate a query once per corpus language without duplicating transcripts."""
        query_language = self._canonical_video_language(
            language or self._infer_query_language(question),
            fallback=self._infer_query_language(question),
        )
        video_ids_by_language = self._video_ids_by_language(query_language)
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
            variants[0]["video_ids"] = list(self.engine.library.videos)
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
                translation_error = str(exc)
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

    @staticmethod
    def _normalize_local_video_path(video_path: str) -> Path:
        raw = str(video_path or "").strip()
        if not raw:
            raise ValueError("video_path is required")
        parsed = urlparse(raw)
        if parsed.scheme in {"http", "https"}:
            raise ValueError(
                "Local video OCR accepts local files only; do not provide public video URLs."
            )
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = _shared.ROOT_DIR / path
        path = path.resolve()
        if not path.exists():
            raise ValueError(f"video_path does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"video_path must be a file: {path}")
        if path.suffix.lower() not in LOCAL_VIDEO_EXTENSIONS:
            extensions = ", ".join(sorted(LOCAL_VIDEO_EXTENSIONS))
            raise ValueError(f"video_path must be a supported video file: {extensions}")
        return path

    def _local_ocr_data_dir(self) -> Path:
        return _shared.ROOT_DIR / "data"

    def start_local_video_ocr_job(
        self,
        *,
        video_id: str,
        video_path: str,
        interval_sec: int = 10,
    ) -> dict:
        scoped_video_id = validate_local_video_id(video_id)
        scoped_path = self._normalize_local_video_path(video_path)
        interval = max(1, int(interval_sec or 10))
        job_id = f"ocr_{uuid.uuid4()}"
        job = LocalVideoOCRJob(
            job_id=job_id,
            video_id=scoped_video_id,
            video_path=str(scoped_path),
            interval_sec=interval,
            status="queued",
            step="queued",
            frame_count=0,
            ocr_count=0,
            vector_count=0,
            error_code=None,
            error_message=None,
            created_at=now_iso(),
            updated_at=now_iso(),
        )
        self._store_ocr_job(job)
        self._append_ingest_log(
            level="info",
            event="local_ocr.job.created",
            message="local video OCR job created",
            job_id=job_id,
            video_id=scoped_video_id,
            interval_sec=interval,
        )

        thread = threading.Thread(
            target=self._run_local_video_ocr_job,
            args=(job_id,),
            daemon=True,
        )
        thread.start()
        return {"job": asdict(job)}

    def _run_local_video_ocr_job(self, job_id: str) -> None:
        job = self.get_ocr_job(job_id)
        if not job:
            return
        data_dir = self._local_ocr_data_dir()
        started_at = time.time()
        try:
            self._update_ocr_job(job_id, status="running", step="extract_frames")
            frames = extract_frames(
                video_path=job.video_path,
                video_id=job.video_id,
                interval_sec=job.interval_sec,
                data_dir=data_dir,
            )
            self._update_ocr_job(
                job_id,
                frame_count=len(frames),
                step="run_ocr",
            )

            ocr_rows = run_ocr(
                frames_path=frames_metadata_path(data_dir, job.video_id),
                output_path=ocr_output_path(data_dir, job.video_id),
            )
            self._update_ocr_job(
                job_id,
                ocr_count=len(ocr_rows),
                step="embed_ocr",
            )

            records = embed_ocr(
                video_id=job.video_id,
                ocr_path=ocr_output_path(data_dir, job.video_id),
                index_path=ocr_index_path(data_dir, job.video_id),
                metadata_path=ocr_index_metadata_path(data_dir, job.video_id),
                processor=self.engine.library.processor,
            )
            completed_at = now_iso()
            self._update_ocr_job(
                job_id,
                status="completed",
                step="completed",
                vector_count=len(records),
                completed_at=completed_at,
            )
            self._append_ingest_log(
                level="info",
                event="local_ocr.job.completed",
                message="local video OCR job completed",
                job_id=job_id,
                video_id=job.video_id,
                frame_count=len(frames),
                ocr_count=len(ocr_rows),
                vector_count=len(records),
                duration_ms=int((time.time() - started_at) * 1000),
            )
        except Exception as exc:
            self._update_ocr_job(
                job_id,
                status="failed",
                step="failed",
                error_code="LOCAL_VIDEO_OCR_FAILED",
                error_message=str(exc)[:500],
                completed_at=now_iso(),
            )
            self._append_ingest_log(
                level="error",
                event="local_ocr.job.failed",
                message="local video OCR job failed",
                job_id=job_id,
                video_id=job.video_id,
                error_code="LOCAL_VIDEO_OCR_FAILED",
                error_message=str(exc)[:500],
                duration_ms=int((time.time() - started_at) * 1000),
            )

    def local_video_ocr_summary(self, video_id: str) -> dict:
        scoped_video_id = validate_local_video_id(video_id)
        data_dir = self._local_ocr_data_dir()

        def _count_jsonl(path: Path) -> int:
            if not path.exists():
                return 0
            return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

        frame_meta = frames_metadata_path(data_dir, scoped_video_id)
        ocr_meta = ocr_output_path(data_dir, scoped_video_id)
        index_meta = ocr_index_metadata_path(data_dir, scoped_video_id)
        index_file = ocr_index_path(data_dir, scoped_video_id)
        return {
            "video_id": scoped_video_id,
            "frames_metadata_path": str(frame_meta),
            "ocr_metadata_path": str(ocr_meta),
            "ocr_index_path": str(index_file),
            "ocr_index_metadata_path": str(index_meta),
            "frame_count": _count_jsonl(frame_meta),
            "ocr_count": _count_jsonl(ocr_meta),
            "vector_count": _count_jsonl(index_meta),
            "index_exists": index_file.exists(),
        }

    def search_multimodal(
        self,
        *,
        query: str,
        k: int = 5,
        language: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        retrieval_profile: Optional[str] = None,
        video_id: Optional[str] = None,
        source_mode: str = "both",
    ) -> dict:
        scoped_source = str(source_mode or "both").strip().lower()
        if scoped_source not in {"both", "transcript", "ocr"}:
            raise ValueError("source_mode must be one of: both, transcript, ocr")

        top_k = max(1, min(int(k), 12))
        candidate_k = max(30, top_k * 8)
        transcript_results: List[dict] = []
        ocr_results: List[dict] = []
        retrieval_details = {}

        if scoped_source in {"both", "transcript"}:
            try:
                retrieval = self.retrieve(
                    query,
                    k=candidate_k,
                    language=language,
                    retrieval_mode=retrieval_mode,
                    retrieval_profile=retrieval_profile,
                    video_id=video_id,
                )
                transcript_results = retrieval["results"]
                retrieval_details = retrieval["details"]
            except KeyError:
                if scoped_source == "transcript":
                    raise
                transcript_results = []

        if scoped_source in {"both", "ocr"}:
            retriever = OCREvidenceRetriever(
                data_dir=self._local_ocr_data_dir(),
                processor=self.engine.library.processor,
            )
            ocr_results = retriever.search(
                query,
                video_id=video_id,
                top_k=candidate_k,
                language=language,
            )

        evidence = merge_evidence(
            transcript_results=transcript_results,
            ocr_results=ocr_results,
            top_k=top_k,
        )
        return {
            "query": query,
            "k": top_k,
            "source_mode": scoped_source,
            "retrieval_mode": retrieval_mode,
            "video_id_filter": video_id,
            "result_count": len(evidence),
            "results": evidence,
            "evidence": evidence,
            "details": {
                "transcript_candidates": len(transcript_results),
                "ocr_candidates": len(ocr_results),
                "transcript_retrieval": retrieval_details,
            },
        }

    def _ensure_ask_history_state(self) -> None:
        if not hasattr(self, "ask_history_lock"):
            self.ask_history_lock = threading.Lock()
        if not hasattr(self, "ask_history_path"):
            self.ask_history_path = (
                Path(__file__).resolve().parent / "data" / "ask_history.json"
            )
        if not hasattr(self, "ask_history") or not isinstance(self.ask_history, dict):
            self.ask_history = {}

    def _library_source(self, video_id: str, source=None) -> dict:
        if not isinstance(source, dict):
            library = getattr(getattr(self, "engine", None), "library", None)
            source = getattr(library, "videos", {}).get(video_id, {}).get("source")
        return normalize_source(video_id, source)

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
                    "language": normalize_language(row.get("language"), fallback="ja"),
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
            row.get("language"),
            fallback=normalize_language(video.get("language"), fallback="ja"),
        )
        sources = self._normalize_ask_history_sources(row.get("sources") or [])
        citations = self._normalize_ask_history_citations(row.get("citations") or [])
        chunking = (
            self.engine.library.get_video_chunking_metadata(scoped_video_id)
            if hasattr(self.engine.library, "get_video_chunking_metadata")
            else {"version": "unknown"}
        )
        return {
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

    @staticmethod
    def _resolve_existing_path(*paths: Optional[Path]) -> Optional[Path]:
        for path in paths:
            if path and path.exists():
                return path
        return None

    def _load_ask_history(self) -> None:
        self._ensure_ask_history_state()
        self.ask_history_path.parent.mkdir(parents=True, exist_ok=True)
        source_path = self._resolve_existing_path(
            self.ask_history_path, self.legacy_ask_history_path
        )
        if source_path is None:
            return
        try:
            raw = json.loads(source_path.read_text(encoding="utf-8"))
        except Exception:
            self.ask_history = {}
            return

        normalized: Dict[str, List[dict]] = {}
        if isinstance(raw, dict):
            iterable = raw.items()
        else:
            iterable = []

        for video_id, rows in iterable:
            if not isinstance(rows, list):
                continue
            items = []
            for row in rows:
                record = self._normalize_ask_history_record(video_id, row)
                if record:
                    items.append(record)
            items.sort(key=lambda row: row.get("created_at", ""), reverse=True)
            if items:
                normalized[str(video_id).strip()] = items[:ASK_HISTORY_LIMIT_PER_VIDEO]

        self.ask_history = normalized

    def _persist_ask_history(self) -> None:
        self._ensure_ask_history_state()
        self.ask_history_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.ask_history_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(self.ask_history, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _chmod_private(temp_path)
        temp_path.replace(self.ask_history_path)
        _chmod_private(self.ask_history_path)

    def save_ask_history(self, payload: dict) -> dict:
        self._ensure_ask_history_state()
        record = self._normalize_ask_history_record(payload.get("video_id"), payload)
        if not record:
            raise ValueError("video_id and question are required")
        video_id = record["video_id"]
        with self.ask_history_lock:
            rows = list(self.ask_history.get(video_id, []))
            rows.insert(0, record)
            rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
            self.ask_history[video_id] = rows[:ASK_HISTORY_LIMIT_PER_VIDEO]
            self._persist_ask_history()
        return deepcopy(record)

    def list_ask_history(
        self,
        *,
        video_id: Optional[str] = None,
        limit: int = ASK_HISTORY_LIMIT_PER_VIDEO,
    ) -> List[dict]:
        self._ensure_ask_history_state()
        safe_limit = max(
            1,
            min(int(limit or ASK_HISTORY_LIMIT_PER_VIDEO), ASK_HISTORY_LIST_LIMIT_MAX),
        )
        scoped_video_id = str(video_id or "").strip()
        if scoped_video_id:
            rows = list(self.ask_history.get(scoped_video_id, []))
        else:
            rows = [row for items in self.ask_history.values() for row in items]
        rows.sort(key=lambda row: row.get("created_at", ""), reverse=True)
        return deepcopy(rows[:safe_limit])

    def _delete_ask_history(self, video_id: str) -> None:
        self._ensure_ask_history_state()
        scoped_video_id = str(video_id or "").strip()
        if not scoped_video_id:
            return
        with self.ask_history_lock:
            if scoped_video_id not in self.ask_history:
                return
            del self.ask_history[scoped_video_id]
            self._persist_ask_history()

    def _load_feedback(self) -> None:
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        source_path = self._resolve_existing_path(
            self.feedback_path, self.legacy_feedback_path
        )
        if source_path is None:
            return
        try:
            raw = json.loads(source_path.read_text(encoding="utf-8"))
            normalized: Dict[str, dict] = {}

            if isinstance(raw, dict):
                iterable = raw.values()
            elif isinstance(raw, list):
                iterable = raw
            else:
                iterable = []

            for row in iterable:
                record = self._normalize_feedback_record(row)
                if not record:
                    continue
                existing = normalized.get(record["key"])
                if existing:
                    # Query-less legacy rows for the same chunk/mode collapse to one
                    # query-aware key. Keep the newest parseable timestamp; if both
                    # timestamps are malformed, later file order intentionally wins.
                    existing_dt = self._parse_iso_datetime(
                        existing.get("updated_at")
                    ) or self._parse_iso_datetime(existing.get("created_at"))
                    record_dt = self._parse_iso_datetime(
                        record.get("updated_at")
                    ) or self._parse_iso_datetime(record.get("created_at"))
                    if existing_dt and record_dt and existing_dt > record_dt:
                        continue
                normalized[record["key"]] = record

            self.feedback = normalized
        except Exception:
            self.feedback = {}
        self._rebuild_feedback_index()

    def _persist_feedback(self) -> None:
        self.feedback_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.feedback_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(self.feedback, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _chmod_private(temp_path)
        temp_path.replace(self.feedback_path)
        _chmod_private(self.feedback_path)

    @staticmethod
    def _coerce_optional_float(value):
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _coerce_optional_int(value):
        if value is None or value == "":
            return None
        try:
            return int(value)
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
            chunk_index = self._coerce_optional_int(row.get("chunk_index"))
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
            row.get("query_language"),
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

        return {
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
            "language": normalize_language(row.get("language"), fallback="ja"),
            "score": self._coerce_optional_float(row.get("score")),
            "dense_score": self._coerce_optional_float(row.get("dense_score")),
            "lexical_score": self._coerce_optional_float(row.get("lexical_score")),
            "hybrid_score": self._coerce_optional_float(row.get("hybrid_score")),
            "rank": self._coerce_optional_int(row.get("rank")),
            "created_at": created_at,
            "updated_at": updated_at,
        }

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

    @staticmethod
    def _jaccard_similarity(left: List[str], right: List[str]) -> float:
        left_set = {tok for tok in left if tok}
        right_set = {tok for tok in right if tok}
        if not left_set or not right_set:
            return 0.0
        union = left_set | right_set
        if not union:
            return 0.0
        return len(left_set & right_set) / len(union)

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
            similarity = self._jaccard_similarity(
                query_tokens, [str(tok).strip().lower() for tok in past_tokens]
            )
            if similarity < FEEDBACK_MIN_SIMILARITY:
                continue
            updated_dt = self._parse_iso_datetime(
                record.get("updated_at")
            ) or self._parse_iso_datetime(record.get("created_at"))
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
        adjustment = max(-FEEDBACK_MAX_ADJUST, min(FEEDBACK_MAX_ADJUST, adjustment))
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

    def _append_ingest_log(
        self, *, level: str, event: str, message: str, **context
    ) -> None:
        record = {
            "ts": now_iso(),
            "level": str(level or "info").lower(),
            "event": event,
            "message": message,
            **context,
        }
        self.ingest_log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_lock:
            with self.ingest_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False))
                fh.write("\n")

    def _existing_log_paths(self) -> List[Path]:
        paths: List[Path] = []
        seen = set()
        for candidate in (self.ingest_log_path, self.legacy_ingest_log_path):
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

    # ------------------------------------------------------------------
    # Evidence curation artifacts (read-only)
    # ------------------------------------------------------------------

    def _evidence_artifact_paths(self) -> Dict[str, Path]:
        return {
            "pipeline_runs": self.runtime_data_dir / "pipeline_runs.jsonl",
            "model_inference_results": self.runtime_data_dir
            / "model_inference_results.jsonl",
            "manifest": self.runtime_data_dir / "curated_evidence_manifest.jsonl",
            "quality_report": self.runtime_data_dir / "evidence_quality_report.json",
        }

    @staticmethod
    def _read_jsonl_file(path: Path) -> List[dict]:
        if not path.exists():
            return []
        rows: List[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict):
                rows.append(row)
        return rows

    @staticmethod
    def _count_jsonl_file(path: Path) -> int:
        if not path.exists():
            return 0
        return sum(
            1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
        )

    @staticmethod
    def _read_json_file(path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return payload if isinstance(payload, dict) else None

    @staticmethod
    def _coerce_evidence_bool_filter(value: Optional[str]) -> Optional[bool]:
        scoped = str(value or "").strip().lower()
        if not scoped:
            return None
        if scoped in EVIDENCE_INCLUDED_TRUE:
            return True
        if scoped in EVIDENCE_INCLUDED_FALSE:
            return False
        raise ValueError("included must be one of: true, false, included, excluded")

    def evidence_curation_summary(self) -> dict:
        paths = self._evidence_artifact_paths()
        report = self._read_json_file(paths["quality_report"]) or {}
        runs = self._read_jsonl_file(paths["pipeline_runs"])
        latest_run = runs[-1] if runs else None
        artifacts = {
            name: {
                "path": str(path),
                "exists": path.exists(),
                "row_count": self._count_jsonl_file(path)
                if path.suffix == ".jsonl"
                else (1 if path.exists() else 0),
            }
            for name, path in paths.items()
        }
        return {
            "available": bool(report or artifacts["manifest"]["row_count"]),
            "report": report,
            "latest_run": latest_run,
            "artifacts": artifacts,
        }

    def list_evidence_curation_runs(self, *, limit: int = 25) -> List[dict]:
        safe_limit = max(1, min(int(limit), 500))
        rows = self._read_jsonl_file(self._evidence_artifact_paths()["pipeline_runs"])
        rows.sort(key=lambda row: str(row.get("started_at") or ""), reverse=True)
        return rows[:safe_limit]

    def list_evidence_manifest(
        self,
        *,
        video_id: Optional[str] = None,
        quality_label: Optional[str] = None,
        included: Optional[str] = None,
        topic: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> dict:
        safe_limit = max(1, min(int(limit), 5000))
        safe_offset = max(0, int(offset))
        scoped_video = str(video_id or "").strip()
        scoped_quality = str(quality_label or "").strip()
        scoped_topic = str(topic or "").strip().lower()
        scoped_query = str(q or "").strip().lower()
        scoped_included = self._coerce_evidence_bool_filter(included)

        rows = self._read_jsonl_file(self._evidence_artifact_paths()["manifest"])
        if scoped_video:
            rows = [
                row for row in rows if str(row.get("video_id") or "") == scoped_video
            ]
        if scoped_quality:
            rows = [
                row
                for row in rows
                if str(row.get("quality_label") or "") == scoped_quality
            ]
        if scoped_included is not None:
            rows = [
                row
                for row in rows
                if bool(
                    row.get("included")
                    if "included" in row
                    else row.get("retrieval_eligible")
                )
                is scoped_included
            ]
        if scoped_topic:
            rows = [
                row
                for row in rows
                if scoped_topic
                in {str(tag).lower() for tag in row.get("topic_tags") or []}
            ]
        if scoped_query:
            rows = [
                row
                for row in rows
                if scoped_query
                in " ".join(
                    [
                        str(row.get("evidence_id") or ""),
                        str(row.get("video_id") or ""),
                        str(row.get("video_title") or ""),
                        str(row.get("text") or ""),
                    ]
                ).lower()
            ]

        total = len(rows)
        paged_rows = rows[safe_offset : safe_offset + safe_limit]
        return {
            "count": len(paged_rows),
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
            "rows": paged_rows,
        }

    def list_evidence_inferences(
        self,
        *,
        evidence_id: Optional[str] = None,
        pipeline_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[dict]:
        safe_limit = max(1, min(int(limit), 1000))
        scoped_evidence_id = str(evidence_id or "").strip()
        scoped_pipeline_run_id = str(pipeline_run_id or "").strip()
        rows = self._read_jsonl_file(
            self._evidence_artifact_paths()["model_inference_results"]
        )
        if scoped_evidence_id:
            rows = [
                row
                for row in rows
                if str(row.get("evidence_id") or "") == scoped_evidence_id
            ]
        if scoped_pipeline_run_id:
            rows = [
                row
                for row in rows
                if str(row.get("pipeline_run_id") or "") == scoped_pipeline_run_id
            ]
        rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
        return rows[:safe_limit]

    # ------------------------------------------------------------------
    # Chunking comparison (ephemeral re-chunk + search)
    # ------------------------------------------------------------------

    CHUNKING_STRATEGIES = {"time", "sentence", "token"}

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

    def save_search_feedback(self, payload: dict) -> dict:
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

        chunk_index = self._coerce_optional_int(payload.get("chunk_index"))
        start = float(payload.get("start", 0.0))
        end = float(payload.get("end", start))
        rank = self._coerce_optional_int(payload.get("rank"))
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
            self.feedback[identity] = record
            self._persist_feedback()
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
        scoped_video = str(video_id or "").strip()
        scoped_label = str(label or "").strip().lower()

        if scoped_label and scoped_label not in REVIEW_LABELS:
            raise ValueError("label must be one of: relevant, not_relevant")
        if not scoped_video and not scoped_label:
            raise ValueError("at least one filter is required: video_id or label")

        with self.feedback_lock:
            keys = [
                key
                for key, row in self.feedback.items()
                if (not scoped_video or str(row.get("video_id") or "") == scoped_video)
                and (
                    not scoped_label
                    or str(row.get("label") or "").lower() == scoped_label
                )
            ]
            if not keys:
                return 0
            for key in keys:
                self.feedback.pop(key, None)
            self._persist_feedback()
            self._rebuild_feedback_index()
            return len(keys)

    def list_feedback_videos(self) -> List[dict]:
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
    def _evidence_fingerprint(rows: List[dict]) -> str:
        """Hash the chunks an evidence decision was made on: identity, text, times.

        A chunk can keep its identity while its text or scores change (an
        agentic context read widens it, a new search rescored it), so a decision
        is only reused for identical content and assessment inputs.
        """
        parts = sorted(
            json.dumps(
                [
                    LocalRAGService._chunk_identity(row),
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
    def _chunk_identity(row: dict) -> str:
        video_id = row.get("video_id", "")
        chunk_index = row.get("chunk_index")
        if chunk_index is not None:
            return f"{video_id}:{chunk_index}"
        start_ms = int(float(row.get("start", 0.0)) * 1000)
        end_ms = int(float(row.get("end", 0.0)) * 1000)
        return f"{video_id}:{start_ms}:{end_ms}"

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

    @staticmethod
    def _normalize_reranker_mode(value: Optional[str]) -> str:
        scoped = str(value or "").strip().lower()
        if not scoped:
            return LocalRAGService._default_reranker_mode()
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

    @staticmethod
    def _default_hybrid_profile() -> str:
        configured = os.getenv(HYBRID_PROFILE_ENV, HYBRID_BASELINE_PROFILE)
        return LocalRAGService._normalize_hybrid_profile(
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
        return self._jaccard_similarity(left_tokens, right_tokens) >= 0.85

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
            if isinstance(video_ids, (str, bytes)):
                raise TypeError("video_ids must be an iterable of video IDs.")
            scoped_video_ids = list(
                dict.fromkeys(
                    normalized
                    for value in video_ids
                    for normalized in [str(value or "").strip()]
                    if normalized
                )
            )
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
        if scoped_video_ids:
            missing = sorted(set(scoped_video_ids) - set(self.engine.library.videos))
            if missing:
                raise KeyError(f"video_id not found: {', '.join(missing)}")

        top_k = max(1, min(int(k), 12))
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
                "alpha_query": FEEDBACK_ALPHA_QUERY,
                "beta_global": FEEDBACK_BETA_GLOBAL,
                "max_adjust": FEEDBACK_MAX_ADJUST,
                "min_similarity": FEEDBACK_MIN_SIMILARITY,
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
            return assess_grounded_answer_evidence(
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
        evidence_options: Optional[EvidenceSelection] = None,
    ) -> dict:
        """Route across videos first, then retrieve chunks inside the shortlist."""
        video_top_k = max(
            1,
            min(int(video_top_k), MAX_VIDEO_ROUTING_TOP_K),
        )
        with time_stage("route_ms"):
            expansion = self._expand_query_for_video_languages(
                question,
                provider=provider,
                model=model,
                language=language,
            )
        initial_route = self._route_query_variants(
            expansion,
            top_k=video_top_k,
        )
        selected_ids = list(initial_route.get("video_ids") or [])
        all_video_ids = list(self.engine.library.videos)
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
                        return assess_grounded_answer_evidence(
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
                    assessment = assess_grounded_answer_evidence(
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
                        return assess_grounded_answer_evidence(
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
                    pooled = assess_scoped_evidence(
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
        if route_is_usable:
            retrieval, sufficient = run_scope(
                selected_ids, "routed_top_k", route=initial_route
            )
        else:
            retrieval, sufficient = run_scope(None, "global_fallback")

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
            retrieval, _sufficient = run_scope(None, "global_fallback")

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

    def _resolve_llm_model(self, provider: str, model: Optional[str]) -> str:
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider in CLI_MODELS:
            return resolve_cli_model(scoped_provider, model)
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        if scoped_provider == "claude":
            default_model = self.engine.model
        elif scoped_provider == "sakana":
            default_model = getattr(self, "sakana_model", SAKANA_DEFAULT_MODEL)
        else:
            default_model = self.openai_model
        scoped_model = str(model or "").strip()
        if not scoped_model:
            return default_model
        allowed = {option["id"] for option in LLM_MODEL_OPTIONS[scoped_provider]}
        allowed.add(default_model)
        if scoped_model not in allowed:
            raise ValueError(
                f"model for provider '{scoped_provider}' must be one of: "
                f"{', '.join(sorted(allowed))}"
            )
        return scoped_model

    def _llm_text_response(
        self,
        *,
        provider: str,
        system_prompt: str,
        user_message: str,
        max_tokens: int,
        temperature: float,
        model: Optional[str] = None,
    ) -> dict:
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        resolved_model = self._resolve_llm_model(scoped_provider, model)
        if scoped_provider in CLI_MODELS:
            return cli_llm.CLI_LLM.text_response(
                provider=scoped_provider, system_prompt=system_prompt,
                user_message=user_message, model=resolved_model,
            )
        supports_temperature = _model_supports_temperature(
            scoped_provider, resolved_model
        )

        if scoped_provider == "claude":
            request_kwargs = {
                "model": resolved_model,
                "max_tokens": max_tokens,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_message}],
            }
            if supports_temperature:
                request_kwargs["temperature"] = temperature
            usage = begin_provider_call()
            response = self.engine.client.messages.create(**request_kwargs)
            if usage is not None:
                usage.update(provider_usage(getattr(response, "usage", None), scoped_provider))
            text = "".join(
                block.text
                for block in (response.content or [])
                if getattr(block, "type", "") == "text"
            )
            if getattr(response, "stop_reason", None) == "max_tokens":
                raise ValueError(
                    f"Claude response was truncated at max_tokens={max_tokens}; "
                    "increase the token budget for this call."
                )
            model = resolved_model
        else:
            client = (
                self.sakana_client
                if scoped_provider == "sakana"
                else self.openai_client
            )
            provider_label = "Sakana" if scoped_provider == "sakana" else "OpenAI"
            request_kwargs = {
                "model": resolved_model,
                "max_completion_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            }
            if supports_temperature:
                request_kwargs["temperature"] = temperature
            if scoped_provider == "sakana":
                request_kwargs["response_format"] = {"type": "json_object"}
            usage = begin_provider_call()
            response = client.chat.completions.create(**request_kwargs)
            if usage is not None:
                usage.update(provider_usage(getattr(response, "usage", None), scoped_provider))
            text = ""
            finish_reason = ""
            if response.choices:
                text = str(response.choices[0].message.content or "")
                finish_reason = str(response.choices[0].finish_reason or "")
            if finish_reason == "length":
                raise ValueError(
                    f"{provider_label} response was truncated at max_tokens={max_tokens}; "
                    "increase the token budget for this call."
                )
            if not text.strip():
                raise ValueError(f"{provider_label} response missing content.")
            model = resolved_model

        if not str(text or "").strip():
            raise ValueError("LLM response missing content.")

        return {
            "provider": scoped_provider,
            "model": model,
            "text": text,
        }

    def generate_key_areas(
        self,
        source_id: str,
        language: str = "en",
        provider: str = DEFAULT_ASK_PROVIDER,
        model: Optional[str] = None,
    ) -> dict:
        """Generate or load cited episode sections for one stored source."""
        source_id = str(source_id or "").strip()
        if not source_id:
            raise ValueError("source_id or video_id is required")
        video = self.engine.library.videos.get(source_id)
        if video is None:
            raise KeyError(f"video_id not found: {source_id}")
        language = str(language or "en").strip().lower()
        if language not in SUMMARY_LANGUAGES:
            raise ValueError("language must be one of: en, ja")
        provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        model = self._resolve_llm_model(provider, model)
        transcript, _ = self._resolve_summary_full_transcript(
            video=video, preserve_line_ids=True
        )
        episode = self._study_episode_context_pack(context={"video": video})
        return cached_key_areas(
            transcript["segments"],
            cache_dir=self.cache_data_dir / "key_areas",
            language=language,
            source_meta={
                "source_id": source_id,
                "title": episode["video_title"],
                "source": video.get("source"),
            },
            participants=episode["participants_from_title"],
            llm=self._llm_text_response,
            provider=provider,
            model=model,
        )

    def _digest_service(self):
        """Return the digest workflow and its single feedback writer."""
        with self.lock:
            service = getattr(self, "digest_service", None)
            if service is None:
                service = DigestService(
                    self.runtime_data_dir,
                    library=self.engine.library,
                    retrieve_fn=self.retrieve,
                    key_areas_fn=self.generate_key_areas,
                    llm=self._llm_text_response,
                    clock=now_iso,
                    ingest_log_paths=self._existing_log_paths,
                )
                self.digest_service = service
            return service

    def build_digest(self, payload):
        """Validate model options and build a local novelty digest."""
        language = payload.get("language", "en")
        if not isinstance(language, str) or language not in SUMMARY_LANGUAGES:
            raise ValueError("language must be one of: en, ja")
        provider = payload.get("provider", DEFAULT_ASK_PROVIDER)
        model = payload.get("model")
        if not isinstance(provider, str) or (model is not None and not isinstance(model, str)):
            raise ValueError("provider and model must be strings")
        provider = provider.strip().lower() or DEFAULT_ASK_PROVIDER
        return self._digest_service().build_digest(
            window=payload.get("window"), source_ids=payload.get("source_ids"),
            language=language, provider=provider, model=self._resolve_llm_model(provider, model),
        )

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
            return assess_grounded_answer_evidence(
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
            candidates.append(("", assess_scoped_evidence(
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

        self._append_ingest_log(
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
                self._append_ingest_log(
                    level="info",
                    event="job.skipped",
                    message="video already indexed; skipped",
                    video_id=video_id,
                    mode=mode,
                    language=job_language,
                )
                continue
            if (not force) and video_is_stale:
                self._append_ingest_log(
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
            self._append_ingest_log(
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
                            self._append_ingest_log(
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
                                self._append_ingest_log(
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
                self._update_job(job_id, status="completed")
                self._append_ingest_log(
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
            except SubscriptionSourceSkipped as exc:
                self._update_job(job_id, status="skipped", step="skipped", progress=1.0,
                                 error_code=str(exc))
                raise
            except Exception as exc:
                self._update_job(
                    job_id,
                    status="failed",
                    error_code="INGESTION_FAILED",
                    error_message=str(exc)[:500],
                )
                self._append_ingest_log(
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

            # Gentle pacing helps avoid YouTube 429 throttling on playlist ingestion.
            if mode == "playlist" and idx < len(targets) - 1:
                self._append_ingest_log(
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
        self._append_ingest_log(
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


SERVICE = (
    None
    if __name__ == "__main__"
    or {_SKIP_GLOBAL_SERVICE, os.environ.get("YT_RAG_SKIP_GLOBAL_SERVICE", "").strip().lower()}
    & {"1", "true", "yes", "on"}
    else LocalRAGService()
)
WEB_DIR = Path(__file__).resolve().parent / "web"


class Handler(BrowserBoundary, BaseHTTPRequestHandler):
    server_version = "YouTubeRAGLocal/0.1"

    def _set_headers(self, status=200, content_type="application/json; charset=utf-8"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"
        )
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()

    def _json(self, payload, status=200):
        self._set_headers(status)
        self.wfile.write(
            json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
        )

    def _label_json(self, key, action, *args, status=200, **kwargs):
        try:
            result = action(*args, **kwargs)
        except LabelDraftError as exc:
            self._json({"ok": False, "error": {"code": exc.code, "message": str(exc)}}, exc.status)
        else:
            self._json({"ok": True, key: result}, status)

    def _digest_json(self, key, action, *args, status=200):
        try:
            result = action(*args)
        except DigestNotFound as exc:
            self._json({"ok": False, "error": {"code": "DIGEST_NOT_FOUND", "message": str(exc)}}, 404)
        except (NoveltyError, KeyAreasGenerationError) as exc:
            self._json({"ok": False, "error": {"code": "DIGEST_GENERATION_FAILED", "message": str(exc)}}, 502)
        except CodexRunnerError as exc:
            self._json({"ok": False, "error": {"code": exc.code, "message": str(exc)}}, exc.status)
        else:
            self._json({"ok": True, key: result}, status)

    def _subscription_json(self, key, action, *args, status=200, **kwargs):
        try:
            result = action(*args, **kwargs)
        except SubscriptionNotFound:
            self._json({"ok": False, "error": {"code": "SUBSCRIPTION_NOT_FOUND",
                                               "message": "Subscription not found"}}, 404)
        except FeedPollError as exc:
            self._json({"ok": False, "error": {"code": "FEED_POLL_FAILED", "message": str(exc)}}, 502)
        else:
            self._json({"ok": True, key: result}, status)

    def _download(self, payload: bytes, filename: str):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Disposition", f'attachment; filename="{filename}"'
        )
        self.send_header("Content-Length", str(len(payload)))
        self.send_header(
            "Cache-Control", "no-store, no-cache, must-revalidate, max-age=0"
        )
        self.end_headers()
        self.wfile.write(payload)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, path: str):
        rel = "index.html" if path in {"/", ""} else path.lstrip("/")
        file_path = (WEB_DIR / rel).resolve()

        if WEB_DIR not in file_path.parents and file_path != WEB_DIR:
            self._json(
                {"ok": False, "error": {"code": "NOT_FOUND", "message": "Not found"}},
                404,
            )
            return

        if not file_path.exists() or not file_path.is_file():
            self._json(
                {"ok": False, "error": {"code": "NOT_FOUND", "message": "Not found"}},
                404,
            )
            return

        suffix = file_path.suffix.lower()
        content_type = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".json": "application/json; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".ico": "image/x-icon",
        }.get(suffix, "application/octet-stream")

        self._set_headers(200, content_type)
        self.wfile.write(file_path.read_bytes())

    def do_OPTIONS(self):
        self._set_headers(204)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path == "/v1/digests":
                self._digest_json("digests", SERVICE._digest_service().list_digests)
                return

            if path.startswith("/v1/digest/") and (match := re.fullmatch(r"/v1/digest/([^/]+)", path)):
                self._digest_json("digest", SERVICE._digest_service().get_digest, unquote(match[1]))
                return

            if path == "/v1/subscriptions":
                self._json({"ok": True, "subscriptions": SERVICE.subscription_store().list()})
                return

            if path == "/v1/releases":
                since = parse_qs(parsed.query, keep_blank_values=True).get("since", [None])[0]
                try:
                    store = SERVICE.subscription_store()
                    # Never make a page load wait behind a running poll.
                    store.reconcile(blocking=False)
                    releases = store.list_releases(since)
                except ValueError as exc:
                    self._json({"ok": False, "error": {"code": "INVALID_INPUT", "message": str(exc)}}, 400)
                else:
                    self._json({"ok": True, "releases": releases})
                return

            if path == "/v1/stt/capabilities":
                self._json({"ok": True, "capabilities": stt_capabilities()})
                return

            if path.startswith("/v1/sources/") and (
                match := re.fullmatch(r"/v1/sources/([^/]+)/media", path)
            ):
                if not serve_media(
                    self, SERVICE.engine.library, SERVICE.library_write_lock, unquote(match[1])
                ):
                    self._json(
                        {"ok": False, "error": {"code": "NOT_FOUND", "message": "Media not found"}},
                        404,
                    )
                return

            if path == "/v1/evaluation/reports" or path.startswith("/v1/evaluation/reports/"):
                from local_preview.evaluation_reports import EvaluationReportStore
                store = EvaluationReportStore(SERVICE.runtime_data_dir / "evaluation_reports")
                if path == "/v1/evaluation/reports":
                    self._json({"ok": True, "reports": store.list_reports()})
                else:
                    report = store.get_report(unquote(path.rsplit("/", 1)[-1]))
                    if report is None:
                        self._json({"ok": False, "error": {"code": "NOT_FOUND", "message": "Report not found"}}, 404)
                    else:
                        self._json({"ok": True, "report": report})
                return

            if path == "/v1/workspace/settings":
                from local_preview.evidence_workspace import settings
                self._json({"ok": True, **settings(SERVICE, LLM_MODEL_OPTIONS)})
                return

            if path.startswith("/v1/catalog/"):
                from local_preview.catalog_client import CatalogClientError, fetch_catalog

                try:
                    self._json(fetch_catalog(path, parsed.query, self.client_address[0]))
                except CatalogClientError as error:
                    self._json({"error": str(error)}, error.status)
                return

            if path == "/v1/eval-generator/capabilities":
                capabilities = SERVICE._eval_generator_service().capabilities()
                self._json({"ok": True, "capabilities": capabilities})
                return

            if path == "/v1/labels/tasks":
                self._label_json("tasks", SERVICE._label_draft_service().list_tasks)
                return

            if path.startswith("/v1/labels/jobs/") and (
                match := re.fullmatch(r"/v1/labels/jobs/([^/]+)", path)
            ):
                self._label_json("job", SERVICE._label_draft_service().get_job, unquote(match[1]))
                return

            if path == "/v1/labels/drafts":
                self._label_json("drafts", SERVICE._label_draft_service().list_drafts)
                return

            if path.startswith("/v1/labels/drafts/") and (
                match := re.fullmatch(r"/v1/labels/drafts/([^/]+)(/context)?", path)
            ):
                labels = SERVICE._label_draft_service()
                draft_id = unquote(match[1])
                if match[2]:
                    item_id = parse_qs(parsed.query).get("item", [""])[0]
                    self._label_json("context", labels.context, draft_id, item_id)
                else:
                    self._label_json("draft", labels.get_draft, draft_id)
                return

            if path == "/v1/labels/datasets":
                self._label_json("datasets", SERVICE._label_draft_service().list_datasets)
                return

            if path == "/v1/eval-generator/jobs":
                jobs = SERVICE._eval_generator_service().list_jobs()
                self._json({"ok": True, "count": len(jobs), "jobs": jobs})
                return

            if path.startswith("/v1/eval-generator/jobs/"):
                job_id = unquote(path.rsplit("/", 1)[-1])
                job = SERVICE._eval_generator_service().get_job(job_id)
                if not job:
                    raise EvalGeneratorError(
                        "JOB_NOT_FOUND", "Generator job was not found.", 404
                    )
                self._json({"ok": True, "job": job})
                return

            if path == "/v1/eval-generator/drafts":
                drafts = SERVICE._eval_generator_service().list_drafts()
                self._json({"ok": True, "count": len(drafts), "drafts": drafts})
                return

            if path.startswith("/v1/eval-generator/drafts/"):
                draft_id = unquote(path.rsplit("/", 1)[-1])
                draft = SERVICE._eval_generator_service().get_draft(draft_id)
                self._json({"ok": True, "draft": draft})
                return

            if path == "/v1/eval-generator/datasets":
                datasets = SERVICE._eval_generator_service().list_datasets()
                self._json(
                    {"ok": True, "count": len(datasets), "datasets": datasets}
                )
                return

            if (
                path.startswith("/v1/eval-generator/datasets/")
                and path.endswith("/export")
            ):
                parts = [part for part in path.split("/") if part]
                if len(parts) != 5:
                    raise EvalGeneratorError(
                        "DATASET_NOT_FOUND", "Dataset was not found.", 404
                    )
                dataset_id = unquote(parts[3])
                filename, payload = SERVICE._eval_generator_service().export_dataset(
                    dataset_id
                )
                self._download(payload, filename)
                return


            if path.startswith("/v1/eval-generator/datasets/"):
                dataset_id = unquote(path.rsplit("/", 1)[-1])
                dataset = SERVICE._eval_generator_service().get_dataset(dataset_id)
                result = SERVICE._eval_generator_service()._finalize_response(dataset)
                self._json({"ok": True, **result})
                return

            if path == "/v1/health":
                self._json(
                    {
                        "ok": True,
                        "mode": "local_preview",
                        "services": {
                            "rag_engine": "ok",
                            "storage": "local_filesystem",
                        },
                    }
                )
                return

            if path == "/v1/llm-options":
                providers = {}
                model_options = {
                    **LLM_MODEL_OPTIONS,
                    **dict.fromkeys(cli_llm.CLI_LLM.installed(), ()),
                }
                for provider_id, options in model_options.items():
                    default_model = SERVICE._resolve_llm_model(provider_id, None)
                    models = list(options)
                    if default_model not in {row["id"] for row in models}:
                        models = [
                            {"id": default_model, "label": f"{default_model} (default)"}
                        ] + models
                    providers[provider_id] = {
                        "default": default_model,
                        "models": models,
                    }
                self._json({"ok": True, "providers": providers})
                return

            if path == "/v1/local-video-ocr/jobs":
                jobs = [asdict(j) for j in SERVICE.list_ocr_jobs()[:100]]
                self._json({"ok": True, "jobs": jobs})
                return

            if path.startswith("/v1/local-video-ocr/jobs/"):
                job_id = unquote(path.rsplit("/", 1)[-1])
                job = SERVICE.get_ocr_job(job_id)
                if not job:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "JOB_NOT_FOUND",
                                "message": "OCR job not found",
                            },
                        },
                        404,
                    )
                    return
                self._json({"ok": True, "job": asdict(job)})
                return

            if path.startswith("/v1/local-video-ocr/videos/"):
                video_id = unquote(path.rsplit("/", 1)[-1])
                summary = SERVICE.local_video_ocr_summary(video_id)
                self._json({"ok": True, "summary": summary})
                return

            if path == "/v1/ingest/jobs":
                jobs = [asdict(j) for j in SERVICE.list_jobs()[:100]]
                SERVICE._append_ingest_log(
                    level="info",
                    event="jobs.list",
                    message="jobs list requested",
                    count=len(jobs),
                )
                self._json({"ok": True, "jobs": jobs})
                return

            if path.startswith("/v1/ingest/jobs/"):
                job_id = unquote(path.rsplit("/", 1)[-1])
                job = SERVICE.get_job(job_id)
                if not job:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "JOB_NOT_FOUND",
                                "message": "Job not found",
                            },
                        },
                        404,
                    )
                    return
                self._json({"ok": True, "job": asdict(job)})
                return

            if path == "/v1/videos":
                videos = SERVICE.list_videos()
                SERVICE._append_ingest_log(
                    level="debug",
                    event="videos.list",
                    message="videos list requested",
                    count=len(videos),
                )
                self._json({"ok": True, "videos": videos})
                return

            if path == "/v1/history/ask":
                params = parse_qs(parsed.query or "")
                video_id = (params.get("video_id") or [None])[0]
                limit_raw = (params.get("limit") or [ASK_HISTORY_LIMIT_PER_VIDEO])[0]
                try:
                    limit = int(limit_raw)
                except (TypeError, ValueError):
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "limit must be an integer",
                            },
                        },
                        400,
                    )
                    return
                items = SERVICE.list_ask_history(video_id=video_id, limit=limit)
                self._json({"ok": True, "count": len(items), "items": items})
                return

            if path == "/v1/logs/ingest-jobs":
                params = parse_qs(parsed.query or "")
                limit_raw = (params.get("limit") or [200])[0]
                level = (params.get("level") or [None])[0]
                job_id = (params.get("job_id") or [None])[0]
                video_id = (params.get("video_id") or [None])[0]
                since = (params.get("since") or [None])[0]
                try:
                    limit = int(limit_raw)
                except (TypeError, ValueError):
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "limit must be an integer",
                            },
                        },
                        400,
                    )
                    return

                rows = SERVICE.list_ingest_logs(
                    limit=limit,
                    level=level,
                    job_id=job_id,
                    video_id=video_id,
                    since=since,
                )
                self._json({"ok": True, "count": len(rows), "logs": rows})
                return

            if path == "/v1/evidence-curation/summary":
                summary = SERVICE.evidence_curation_summary()
                self._json({"ok": True, **summary})
                return

            if path == "/v1/evidence-curation/runs":
                params = parse_qs(parsed.query or "")
                limit_raw = (params.get("limit") or [25])[0]
                try:
                    limit = int(limit_raw)
                except (TypeError, ValueError):
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "limit must be an integer",
                            },
                        },
                        400,
                    )
                    return
                runs = SERVICE.list_evidence_curation_runs(limit=limit)
                self._json({"ok": True, "count": len(runs), "runs": runs})
                return

            if path == "/v1/evidence-curation/manifest":
                params = parse_qs(parsed.query or "")
                try:
                    limit = int((params.get("limit") or [500])[0])
                    offset = int((params.get("offset") or [0])[0])
                    result = SERVICE.list_evidence_manifest(
                        video_id=(params.get("video_id") or [None])[0],
                        quality_label=(params.get("quality_label") or [None])[0],
                        included=(params.get("included") or [None])[0],
                        topic=(params.get("topic") or [None])[0],
                        q=(params.get("q") or [None])[0],
                        limit=limit,
                        offset=offset,
                    )
                except (TypeError, ValueError) as exc:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": str(exc),
                            },
                        },
                        400,
                    )
                    return
                self._json({"ok": True, **result})
                return

            if path == "/v1/evidence-curation/inferences":
                params = parse_qs(parsed.query or "")
                try:
                    limit = int((params.get("limit") or [100])[0])
                except (TypeError, ValueError):
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "limit must be an integer",
                            },
                        },
                        400,
                    )
                    return
                rows = SERVICE.list_evidence_inferences(
                    evidence_id=(params.get("evidence_id") or [None])[0],
                    pipeline_run_id=(params.get("pipeline_run_id") or [None])[0],
                    limit=limit,
                )
                self._json({"ok": True, "count": len(rows), "inferences": rows})
                return

            if path == "/v1/feedback/search-review":
                params = parse_qs(parsed.query or "")
                video_id = (params.get("video_id") or [None])[0]
                label = (params.get("label") or [None])[0]
                query_filter = (params.get("query") or [None])[0]
                limit_raw = (params.get("limit") or [500])[0]
                try:
                    limit = int(limit_raw)
                except (TypeError, ValueError):
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "limit must be an integer",
                            },
                        },
                        400,
                    )
                    return
                reviews = SERVICE.list_search_feedback(
                    video_id=video_id,
                    label=label,
                    query=query_filter,
                    limit=limit,
                )
                self._json({"ok": True, "count": len(reviews), "reviews": reviews})
                return

            if path == "/v1/feedback/videos":
                videos = SERVICE.list_feedback_videos()
                self._json({"ok": True, "count": len(videos), "videos": videos})
                return

            if path.startswith("/v1/"):
                self._json(
                    {
                        "ok": False,
                        "error": {"code": "NOT_FOUND", "message": "Route not found"},
                    },
                    404,
                )
                return

            self._serve_static(path)
        except EvalGeneratorError as exc:
            self._json(
                {
                    "ok": False,
                    "error": {"code": exc.code, "message": str(exc)},
                },
                exc.status,
            )
        except Exception:
            traceback.print_exc()
            self._json(
                {
                    "ok": False,
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "An internal error occurred. Check the local server log for details.",
                    },
                },
                500,
            )

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path.startswith("/v1/subscriptions/") and (
                match := re.fullmatch(r"/v1/subscriptions/([^/]+)", path)
            ):
                subscription_id = unquote(match[1])
                self._subscription_json("deleted", SERVICE.subscription_store().delete, subscription_id)
                return

            if path == "/v1/feedback/search-review":
                params = parse_qs(parsed.query or "")
                video_id = (params.get("video_id") or [None])[0]
                label = (params.get("label") or [None])[0]
                deleted_count = SERVICE.delete_search_feedback(
                    video_id=video_id,
                    label=label,
                )
                self._json({"ok": True, "deleted_count": deleted_count})
                return

            if path.startswith("/v1/videos/"):
                video_id = unquote(path.rsplit("/", 1)[-1])
                SERVICE.delete_video(video_id)
                self._json({"ok": True, "deleted": {"video_id": video_id}})
                return

            self._json(
                {
                    "ok": False,
                    "error": {"code": "NOT_FOUND", "message": "Route not found"},
                },
                404,
            )
        except SummaryGenerationError as exc:
            self._json(
                {
                    "ok": False,
                    "error": {"code": "SUMMARY_GENERATION_FAILED", "message": str(exc)},
                },
                502,
            )
        except ValueError as exc:
            self._json(
                {"ok": False, "error": {"code": "INVALID_INPUT", "message": str(exc)}},
                400,
            )
        except KeyError as exc:
            self._json(
                {
                    "ok": False,
                    "error": {"code": "VIDEO_NOT_FOUND", "message": str(exc)},
                },
                404,
            )
        except Exception:
            traceback.print_exc()
            self._json(
                {
                    "ok": False,
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "An internal error occurred. Check the local server log for details.",
                    },
                },
                500,
            )

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            if path in {"/v1/evaluation/reports", "/v1/labels/judge-audits"} and int(self.headers.get("Content-Length", "0") or "0") > 10_000_000:
                raise ValueError("Report exceeds the 10 MB limit")
            # The 10 MB sample limit applies to the decoded text; JSON escaping can
            # expand it up to about 6x, so the request body gets a larger transport cap.
            if path == "/v1/labels/retrieval-relevance-audits" and int(self.headers.get("Content-Length", "0") or "0") > RELEVANCE_AUDIT_TRANSPORT_LIMIT:
                raise ValueError("Audit sample request is too large")
            if path.startswith("/v1/evidence/") and int(self.headers.get("Content-Length", "0") or "0") > 2_500_000:
                raise ValueError("Evidence request is too large")
            body = self._read_json_body()
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")

            if path == "/v1/digest/whats-new":
                self._digest_json("digest", SERVICE.build_digest, body, status=201)
                return

            if path.startswith("/v1/digest/") and (match := re.fullmatch(r"/v1/digest/([^/]+)/feedback", path)):
                self._digest_json(
                    "feedback", SERVICE._digest_service().save_feedback,
                    unquote(match[1]), body, status=201,
                )
                return

            if path == "/v1/subscriptions":
                store = SERVICE.subscription_store()
                if "id" in body:
                    subscription_id = body.pop("id")
                    if not isinstance(subscription_id, str) or not subscription_id:
                        raise ValueError("id must be a non-empty string.")
                    self._subscription_json("subscription", store.update, subscription_id, body)
                else:
                    self._json({"ok": True, "subscription": store.create(body)}, 201)
                return

            if path == "/v1/subscriptions/poll-all" or (
                path.startswith("/v1/subscriptions/")
                and (match := re.fullmatch(r"/v1/subscriptions/([^/]+)/poll", path))
            ):
                dry_run = body.get("dry_run", False)
                if not isinstance(dry_run, bool):
                    raise ValueError("dry_run must be a boolean.")
                store = SERVICE.subscription_store()
                if path == "/v1/subscriptions/poll-all":
                    self._subscription_json("polls", store.poll_all, dry_run=dry_run)
                else:
                    self._subscription_json("poll", store.poll, unquote(match[1]), dry_run=dry_run)
                return

            if path == "/v1/feeds/preview":
                self._json({"ok": True, **preview_feed(body.get("url"))})
                return

            if path == "/v1/ingest/audio":
                job = SERVICE.start_audio_ingest(body)
                self._json({"ok": True, "job": asdict(job)}, 202)
                return

            if path == "/v1/evaluation/reports":
                from local_preview.evaluation_reports import EvaluationReportStore
                store = EvaluationReportStore(SERVICE.runtime_data_dir / "evaluation_reports")
                self._json({"ok": True, "report": store.import_report(body)})
                return

            if path in {"/v1/evidence/snapshots", "/v1/evidence/context", "/v1/evidence/estimate", "/v1/evidence/answer"}:
                from local_preview.evidence_workspace import EvidenceWorkspace
                if not hasattr(SERVICE, "_evidence_workspace"):
                    SERVICE._evidence_workspace = EvidenceWorkspace(SERVICE)
                workspace = SERVICE._evidence_workspace
                if path.endswith("/snapshots"):
                    result = workspace.create(body)
                elif path.endswith("/context"):
                    result = workspace.context(body)
                elif path.endswith("/estimate"):
                    result = workspace.estimate(body)
                else:
                    result = workspace.answer(body)
                self._json({"ok": True, **result})
                return

            if path == "/v1/eval-generator/jobs":
                job = SERVICE._eval_generator_service().start_job(
                    body.get("video_ids")
                    if isinstance(body.get("video_ids"), list)
                    else []
                )
                self._json({"ok": True, "job": job}, 202)
                return

            if path == "/v1/labels/jobs":
                if body.get("task") == "digest_novelty":
                    self._label_json(
                        "job", SERVICE._label_draft_service().start_digest_job,
                        body.get("digest_id"), status=202,
                    )
                    return
                self._label_json(
                    "job", SERVICE._label_draft_service().start_job,
                    body.get("task"), body.get("source_ids"), body.get("language"),
                    body.get("seed"),
                    **{key: body[key] for key in ("question_mix", "drafter", "model") if key in body},
                    status=202,
                )
                return

            if path == "/v1/labels/judge-audits":
                self._label_json(
                    "draft", SERVICE._label_draft_service().import_judge_audit,
                    body.get("judgments"), status=201,
                )
                return

            if path == "/v1/labels/retrieval-relevance-audits":
                self._label_json(
                    "draft", SERVICE._label_draft_service().import_retrieval_relevance_audit,
                    body.get("rows"), body.get("jsonl"), status=201,
                )
                return

            if path.startswith("/v1/labels/drafts/") and (
                match := re.fullmatch(r"/v1/labels/drafts/([^/]+)/(review|finalize)", path)
            ):
                labels = SERVICE._label_draft_service()
                draft_id = unquote(match[1])
                if match[2] == "review":
                    self._label_json("draft", labels.save_review, draft_id, body.get("decisions"))
                else:
                    self._label_json("dataset", labels.finalize, draft_id)
                return

            if (
                path.startswith("/v1/eval-generator/drafts/")
                and path.endswith("/review")
            ):
                parts = [part for part in path.split("/") if part]
                if len(parts) != 5:
                    raise EvalGeneratorError(
                        "DRAFT_NOT_FOUND", "Draft was not found.", 404
                    )
                draft_id = unquote(parts[3])
                decisions = body.get("decisions")
                if not isinstance(decisions, list):
                    raise EvalGeneratorError(
                        "INVALID_REVIEW", "decisions must be a list."
                    )
                draft = SERVICE._eval_generator_service().save_review(
                    draft_id, decisions
                )
                self._json({"ok": True, "draft": draft})
                return

            if (
                path.startswith("/v1/eval-generator/drafts/")
                and path.endswith("/finalize")
            ):
                parts = [part for part in path.split("/") if part]
                if len(parts) != 5:
                    raise EvalGeneratorError(
                        "DRAFT_NOT_FOUND", "Draft was not found.", 404
                    )
                draft_id = unquote(parts[3])
                result = SERVICE._eval_generator_service().finalize(draft_id)
                self._json({"ok": True, **result})
                return

            if path == "/v1/ingest/videos":
                result = SERVICE.ingest(
                    url=(body.get("url") or "").strip(),
                    mode=(body.get("mode") or "single"),
                    language=(body.get("language") or "ja"),
                    force=bool(body.get("force", False)),
                )
                self._json({"ok": True, **result})
                return

            if path == "/v1/local-video-ocr/jobs":
                result = SERVICE.start_local_video_ocr_job(
                    video_id=str(body.get("video_id") or "").strip(),
                    video_path=str(body.get("video_path") or "").strip(),
                    interval_sec=int(body.get("interval_sec") or 10),
                )
                self._json({"ok": True, **result})
                return

            if path == "/v1/feedback/search-review":
                feedback = SERVICE.save_search_feedback(body)
                self._json({"ok": True, "feedback": feedback})
                return

            if path == "/v1/summaries/collection":
                try:
                    result = SERVICE.summarize_collection(
                        source_ids=body.get("source_ids"),
                        language=body.get("language"),
                        focus=body.get("focus"),
                        provider=body.get("provider"),
                        model=body.get("model"),
                    )
                except CodexRunnerError as exc:
                    self._json(
                        {"ok": False, "error": {"code": exc.code, "message": str(exc)}},
                        exc.status,
                    )
                    return
                except (CollectionSummaryError, KeyAreasGenerationError) as exc:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "COLLECTION_SUMMARY_FAILED",
                                "message": str(exc),
                            },
                        },
                        502,
                    )
                    return
                self._json({"ok": True, **result})
                return

            if path == "/v1/summaries/key-areas":
                try:
                    result = SERVICE.generate_key_areas(
                        source_id=body.get("source_id") or body.get("video_id"),
                        language=body.get("language"),
                        provider=body.get("provider"),
                        model=body.get("model"),
                    )
                except CodexRunnerError as exc:
                    self._json(
                        {"ok": False, "error": {"code": exc.code, "message": str(exc)}},
                        exc.status,
                    )
                    return
                except KeyAreasGenerationError as exc:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "KEY_AREAS_GENERATION_FAILED",
                                "message": str(exc),
                            },
                        },
                        502,
                    )
                    return
                self._json({"ok": True, **result})
                return

            if path == "/v1/summaries/transcript":
                video_id = str(body.get("video_id") or "").strip()
                language = str(body.get("language") or "en").strip().lower()
                provider = (
                    str(body.get("provider") or DEFAULT_ASK_PROVIDER).strip().lower()
                )
                max_points = int(body.get("max_points", SUMMARY_MAX_POINTS))
                if max_points not in SUMMARY_ALLOWED_POINTS:
                    raise ValueError("max_points must be 5")

                try:
                    result = SERVICE.summarize_video_transcript(
                        video_id=video_id,
                        language=language,
                        provider=provider,
                        max_points=max_points,
                        model=str(body.get("model") or "").strip() or None,
                    )
                except CodexRunnerError as exc:
                    self._json(
                        {"ok": False, "error": {"code": exc.code, "message": str(exc)}},
                        exc.status,
                    )
                    return
                self._json({"ok": True, **result})
                return

            if path == "/v1/study/generate":
                result = SERVICE.generate_study_artifact(
                    mode=str(body.get("mode") or "flashcards").strip().lower(),
                    video_id=str(body.get("video_id") or "").strip(),
                    language=str(body.get("language") or "en").strip().lower(),
                    provider=str(body.get("provider") or DEFAULT_ASK_PROVIDER)
                    .strip()
                    .lower(),
                    model=str(body.get("model") or "").strip() or None,
                    card_count=int(body.get("card_count", STUDY_DEFAULT_CARD_COUNT)),
                    difficulty=str(body.get("difficulty") or "balanced").strip(),
                    cards=body.get("cards") if isinstance(body.get("cards"), list) else None,
                    focus=str(body.get("focus") or "").strip(),
                    focus_preset=str(
                        body.get("focus_preset") or STUDY_DEFAULT_FOCUS_PRESET
                    ).strip(),
                    scope=str(body.get("scope") or "whole_video").strip(),
                    model_profile=str(body.get("model_profile") or "balanced").strip(),
                    topic_detail_level=str(
                        body.get("topic_detail_level") or "brief"
                    ).strip(),
                    topic_rank=int(body.get("topic_rank") or 1),
                )
                self._json({"ok": True, **result})
                return

            if path == "/v1/chunking/preview":
                video_id = str(body.get("video_id") or "").strip()
                strategy = str(body.get("strategy") or "").strip().lower()
                if strategy not in SERVICE.CHUNKING_STRATEGIES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": f"strategy must be one of: {', '.join(sorted(SERVICE.CHUNKING_STRATEGIES))}",
                            },
                        },
                        400,
                    )
                    return
                params = body.get("params") or {}
                result = SERVICE.preview_chunking(video_id, strategy, params)
                self._json({"ok": True, **result})
                return

            if path == "/v1/chunking/search":
                video_id = str(body.get("video_id") or "").strip()
                strategy = str(body.get("strategy") or "").strip().lower()
                if strategy not in SERVICE.CHUNKING_STRATEGIES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": f"strategy must be one of: {', '.join(sorted(SERVICE.CHUNKING_STRATEGIES))}",
                            },
                        },
                        400,
                    )
                    return
                query = str(body.get("query") or "").strip()
                if not query:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_QUERY",
                                "message": "query is required",
                            },
                        },
                        400,
                    )
                    return
                params = body.get("params") or {}
                k = max(1, min(int(body.get("k", 5)), 12))
                language = body.get("language")
                result = SERVICE.search_with_chunking(
                    video_id,
                    strategy,
                    params,
                    query,
                    k,
                    normalize_language(language) if language else None,
                )
                self._json({"ok": True, **result})
                return

            if path == "/v1/search-multimodal":
                query = (body.get("query") or "").strip()
                if not query:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_QUERY",
                                "message": "query is required",
                            },
                        },
                        400,
                    )
                    return
                k = max(1, min(int(body.get("k", 5)), 12))
                language = body.get("language")
                retrieval_mode = (
                    str(body.get("retrieval_mode") or "hybrid").strip().lower()
                )
                retrieval_profile = body.get("retrieval_profile")
                source_mode = str(body.get("source_mode") or "both").strip().lower()
                if retrieval_mode not in RETRIEVAL_MODES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "retrieval_mode must be one of: dense, hybrid, lexical",
                            },
                        },
                        400,
                    )
                    return
                result = SERVICE.search_multimodal(
                    query=query,
                    k=k,
                    language=normalize_language(language) if language else None,
                    retrieval_mode=retrieval_mode,
                    retrieval_profile=retrieval_profile,
                    video_id=str(body.get("video_id") or "").strip() or None,
                    source_mode=source_mode,
                )
                self._json({"ok": True, **result})
                return

            if path in {"/v1/ask-multimodal", "/v1/answer-multimodal"}:
                question = (body.get("question") or body.get("query") or "").strip()
                if not question:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_QUESTION",
                                "message": "question is required",
                            },
                        },
                        400,
                    )
                    return
                k = max(1, min(int(body.get("top_k", body.get("k", 5))), 12))
                language = body.get("language")
                retrieval_mode = (
                    str(body.get("retrieval_mode") or "hybrid").strip().lower()
                )
                retrieval_profile = body.get("retrieval_profile")
                source_mode = str(body.get("source_mode") or "both").strip().lower()
                provider = (
                    str(body.get("provider") or DEFAULT_ASK_PROVIDER).strip().lower()
                )
                if retrieval_mode not in RETRIEVAL_MODES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "retrieval_mode must be one of: dense, hybrid, lexical",
                            },
                        },
                        400,
                    )
                    return
                if provider not in ASK_PROVIDERS:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": _provider_error_message(),
                            },
                        },
                        400,
                    )
                    return

                retrieval = SERVICE.search_multimodal(
                    query=question,
                    k=k,
                    language=normalize_language(language) if language else None,
                    retrieval_mode=retrieval_mode,
                    retrieval_profile=retrieval_profile,
                    video_id=str(body.get("video_id") or "").strip() or None,
                    source_mode=source_mode,
                )
                result = SERVICE.ask_with_sources(
                    question,
                    retrieval["results"],
                    provider=provider,
                    retrieval_mode=retrieval["retrieval_mode"],
                    model=str(body.get("model") or "").strip() or None,
                )
                if source_mode != "transcript" and not retrieval["results"]:
                    result["answer"] = (
                        "Insufficient evidence to answer confidently from the retrieved excerpts."
                    )
                    result["warnings"] = [
                        "No matching transcript or OCR evidence was found for the question."
                    ]
                self._json(
                    {
                        "ok": True,
                        "question": question,
                        "k": k,
                        "video_id": str(body.get("video_id") or "").strip() or None,
                        "source_mode": retrieval["source_mode"],
                        "retrieval_mode": retrieval["retrieval_mode"],
                        "retrieval_details": retrieval["details"],
                        "result_count": len(retrieval["results"]),
                        **result,
                    }
                )
                return

            if path == "/v1/search":
                query = (body.get("query") or "").strip()
                if not query:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_QUERY",
                                "message": "query is required",
                            },
                        },
                        400,
                    )
                    return
                k = max(1, min(int(body.get("k", 5)), 12))
                language = body.get("language")
                retrieval_mode = (
                    str(body.get("retrieval_mode") or "hybrid").strip().lower()
                )
                retrieval_profile = body.get("retrieval_profile")
                if retrieval_mode not in RETRIEVAL_MODES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "retrieval_mode must be one of: dense, hybrid, lexical",
                            },
                        },
                        400,
                    )
                    return
                video_ids = _parse_search_video_scope(body.get("video_ids"))
                scope_kwargs = {"video_ids": video_ids} if video_ids is not None else {}
                feedback_tuning = body.get("feedback_tuning")
                if feedback_tuning is not None:
                    if not isinstance(feedback_tuning, bool):
                        raise ValueError("feedback_tuning must be true or false")
                    scope_kwargs["feedback_tuning"] = feedback_tuning
                agentic = _coerce_request_flag(
                    body.get("agentic", body.get("agentic_retrieval")),
                    default=_env_flag(AGENTIC_RETRIEVAL_ENV),
                )
                if agentic:
                    agentic_outcome = SERVICE.retrieve_agentic(
                        query,
                        k=k,
                        language=normalize_language(language) if language else None,
                        retrieval_mode=retrieval_mode,
                        retrieval_profile=retrieval_profile,
                        reranker=body.get("reranker"),
                        **scope_kwargs,
                    )
                    retrieval = agentic_outcome["retrieval"]
                else:
                    retrieval = SERVICE.retrieve(
                        query,
                        k=k,
                        language=normalize_language(language) if language else None,
                        retrieval_mode=retrieval_mode,
                        retrieval_profile=retrieval_profile,
                        reranker=body.get("reranker"),
                        **scope_kwargs,
                    )
                self._json(
                    {
                        "ok": True,
                        "query": query,
                        "k": k,
                        "video_ids": video_ids,
                        "agentic": agentic,
                        "retrieval_mode": retrieval["retrieval_mode"],
                        "retrieval_details": retrieval["details"],
                        "result_count": len(retrieval["results"]),
                        "results": retrieval["results"],
                    }
                )
                return

            if path in {"/v1/ask", "/v1/answer"}:
                ask_started = time.perf_counter()
                question = (body.get("question") or body.get("query") or "").strip()
                if not question:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_QUESTION",
                                "message": "question is required",
                            },
                        },
                        400,
                    )
                    return
                language = body.get("language")
                video_id = str(body.get("video_id") or "").strip() or None
                retrieval_mode = (
                    str(body.get("retrieval_mode") or "hybrid").strip().lower()
                )
                retrieval_profile = body.get("retrieval_profile")
                video_routing = str(
                    body.get("video_routing") or "none"
                ).strip().lower()
                use_video_routing = video_routing == "multi_vector" and not video_id
                default_k = DEFAULT_MULTI_VECTOR_ASK_K if use_video_routing else 5
                k = max(1, min(int(body.get("top_k", body.get("k", default_k))), 12))
                provider = (
                    str(body.get("provider") or DEFAULT_ASK_PROVIDER).strip().lower()
                )
                if retrieval_mode not in RETRIEVAL_MODES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": "retrieval_mode must be one of: dense, hybrid, lexical",
                            },
                        },
                        400,
                    )
                    return
                if video_routing not in VIDEO_ROUTING_MODES:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": (
                                    "video_routing must be one of: "
                                    + ", ".join(sorted(VIDEO_ROUTING_MODES))
                                ),
                            },
                        },
                        400,
                    )
                    return

                if provider not in ASK_PROVIDERS:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": _provider_error_message(),
                            },
                        },
                        400,
                    )
                    return

                model_override = str(body.get("model") or "").strip() or None
                agentic = _coerce_request_flag(
                    body.get("agentic", body.get("agentic_retrieval")),
                    default=_env_flag(AGENTIC_RETRIEVAL_ENV),
                )

                def retrieve():
                    options = {
                        "k": k,
                        "language": normalize_language(language) if language else None,
                        "retrieval_mode": retrieval_mode,
                        "retrieval_profile": retrieval_profile,
                        "reranker": body.get("reranker"),
                    }
                    if use_video_routing:
                        evidence_options = EvidenceSelection.resolve(body)
                        video_top_k = int(body.get("video_top_k", DEFAULT_VIDEO_ROUTING_TOP_K))
                        return SERVICE.retrieve_video_first(
                            question, **options,
                            video_top_k=max(1, min(video_top_k, MAX_VIDEO_ROUTING_TOP_K)),
                            agentic=agentic, provider=provider, model=model_override,
                            evidence_options=evidence_options,
                        )["retrieval"]
                    if agentic:
                        return SERVICE.retrieve_agentic(question, video_id=video_id, **options)["retrieval"]
                    return SERVICE.retrieve(question, video_id=video_id, **options)

                retrieval, result = answer_retrieval(
                    SERVICE, question, retrieve, provider=provider, model=model_override,
                )
                if video_id:
                    SERVICE.save_ask_history(
                        {
                            "video_id": video_id,
                            "question": question,
                            "k": k,
                            "language": language,
                            "retrieval_mode": retrieval["retrieval_mode"],
                            "provider": result["provider"],
                            "model": result["model"],
                            "status": result["status"],
                            "confidence": result["confidence"],
                            "answer": result["answer"],
                            "citations": result["citations"],
                            "warnings": result["warnings"],
                            "retrieved_chunks": result["retrieved_chunks"],
                            "sources": result["sources"],
                            "retrieval_details": retrieval["details"],
                        }
                    )
                response = {
                    "ok": True,
                    "question": question,
                    "k": k,
                    "video_id": video_id,
                    "retrieval_mode": retrieval["retrieval_mode"],
                    "retrieval_details": retrieval["details"],
                    "result_count": len(retrieval["results"]),
                    **result,
                }
                response["timings"]["total_ms"] = (time.perf_counter() - ask_started) * 1000
                self._json(response)
                return

            self._json(
                {
                    "ok": False,
                    "error": {"code": "NOT_FOUND", "message": "Route not found"},
                },
                404,
            )
        except EvalGeneratorError as exc:
            self._json(
                {
                    "ok": False,
                    "error": {"code": exc.code, "message": str(exc)},
                },
                exc.status,
            )
        except ValueError as exc:
            self._json(
                {"ok": False, "error": {"code": "INVALID_INPUT", "message": str(exc)}},
                400,
            )
        except KeyError as exc:
            self._json(
                {
                    "ok": False,
                    "error": {"code": "VIDEO_NOT_FOUND", "message": str(exc)},
                },
                404,
            )
        except Exception:
            traceback.print_exc()
            self._json(
                {
                    "ok": False,
                    "error": {
                        "code": "INTERNAL_ERROR",
                        "message": "An internal error occurred. Check the local server log for details.",
                    },
                },
                500,
            )


def main(argv: List[str]) -> int:
    return run_server("127.0.0.1", int(argv[1]) if len(argv) >= 2 else 8000)


def run_server(host: str, port: int, family: int | None = None) -> int:
    """Start the local UI and API under the library writer lock."""
    global SERVICE
    if family is None:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server_class = ThreadingHTTPServer
    if family == socket.AF_INET6:
        class IPv6Server(ThreadingHTTPServer):
            address_family = socket.AF_INET6

        server_class = IPv6Server

    with library_writer():
        if SERVICE is None:
            SERVICE = LocalRAGService()
        with server_class((host, port), Handler) as server:
            stop_poller = start_poller(
                SERVICE.subscription_store, os.environ.get("YT_RAG_FEED_POLL_MINUTES", "0"),
            )
            address = f"[{host}]" if family == socket.AF_INET6 else host
            print(f"Local preview server running at http://{address}:{server.server_port}")
            print("Press Ctrl+C to stop")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                stop_poller.set()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
