#!/usr/bin/env python3
"""Local-first web preview API for Japanese YouTube RAG v2.

Runs a local HTTP server that serves both:
- Static web UI (`/`)
- JSON API routes (`/v1/*`)

This is intentionally local-only and does not require Cloudflare bindings.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, asdict, replace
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
from local_preview.services._shared import (  # noqa: E402, F401
    ASK_PROVIDERS,
    DEFAULT_ASK_PROVIDER,
    STUDY_DEFAULT_CARD_COUNT,
    STUDY_DEFAULT_FOCUS_PRESET,
    SUMMARY_ALLOWED_POINTS,
    SUMMARY_LANGUAGES,
    SUMMARY_MAX_POINTS,
    _provider_error_message,
    now_iso,
)

_SKIP_GLOBAL_SERVICE = os.environ.get("YT_RAG_SKIP_GLOBAL_SERVICE", "").strip().lower()
load_app_environment(_shared.ROOT_DIR)

from browser_boundary import BrowserBoundary  # noqa: E402
from local_preview.ask_telemetry import AskTelemetry, begin_provider_call, provider_usage  # noqa: E402, F401
from local_preview.audio_ingest import AudioIngestQueue, IngestJob  # noqa: E402
from local_preview.audio_media import VIDEO_TYPES, serve_media  # noqa: E402
from local_preview.collection_summary import CollectionSummaryError  # noqa: E402
from local_preview.feeds import preview_feed  # noqa: E402
from local_preview.key_areas import KeyAreasGenerationError, cached_key_areas  # noqa: E402
from local_preview.digest import DigestNotFound, DigestService  # noqa: E402
from local_preview.evidence_selection import EvidenceSelection  # noqa: E402
from local_preview.novelty import NoveltyError  # noqa: E402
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

from multilingual.rag_engine import RAGEngine  # noqa: E402
from multilingual.reranker import RERANKER_ENV  # noqa: E402, F401
from multilingual.source_model import (  # noqa: E402
    canonical_url,
    is_youtube,
    normalize_source,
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
from local_preview.grounded_answer import build_citation_catalog  # noqa: E402, F401
from local_preview.eval_generator import EvalGeneratorError, EvalGeneratorService  # noqa: E402
from local_preview import cli_llm  # noqa: E402
from local_preview.cli_llm import CLI_MODELS, resolve_cli_model  # noqa: E402
from local_preview.codex_runner import CodexRunnerError  # noqa: E402
from local_preview.label_drafts import LabelDraftError, LabelDraftService  # noqa: E402

# Keep domain definitions and the timestamp helper available to API callers.
from local_preview.services.ask import (  # noqa: E402, F401
    ASK_HISTORY_LIMIT_PER_VIDEO,
    ASK_HISTORY_LIST_LIMIT_MAX,
    ASK_MAX_TOKENS,
    ASK_TEMPERATURE,
    AskServiceMixin,
    DEFAULT_MULTI_VECTOR_ASK_K,
    QUERY_SCORE_KEYS,
    answer_grounding_kwargs,
    answer_retrieval,
)
from local_preview.services.feedback import (  # noqa: E402, F401
    FEEDBACK_RECENCY_HALFLIFE_DAYS,
    FeedbackServiceMixin,
    REVIEW_LABELS,
)
from local_preview.services.search import (  # noqa: E402, F401
    AGENTIC_RETRIEVAL_ENV,
    DEFAULT_MULTILINGUAL_CHUNK_MERGE,
    DEFAULT_MULTILINGUAL_POOL_GAP,
    DEFAULT_VIDEO_ROUTER_SCORE,
    DEFAULT_VIDEO_ROUTING_TOP_K,
    EVIDENCE_CAP_ORDER,
    HYBRID_BASELINE_PROFILE,
    HYBRID_OPTIMIZED_PROFILE,
    HYBRID_OPTIMIZED_WEIGHTS,
    HYBRID_PROFILES,
    HYBRID_PROFILE_ENV,
    LEXICAL_TOKENIZER_BIGRAM_VERSION,
    LEXICAL_TOKENIZER_MORPH_VERSION,
    MAX_SEARCH_VIDEO_SCOPE,
    MAX_VIDEO_ROUTING_TOP_K,
    MULTILINGUAL_CHUNK_MERGES,
    MULTILINGUAL_CHUNK_MERGE_ENV,
    MULTILINGUAL_POOL_GAP_ENV,
    POOL_GAP_FUSIONS,
    RERANKER_MODES,
    RETRIEVAL_MODES,
    SearchServiceMixin,
    VIDEO_ROUTER_SCORES,
    VIDEO_ROUTER_SCORE_ENV,
    VIDEO_ROUTING_MODES,
    _LEXICAL_INDEX_LOCK,
    _RERANKER_INIT_LOCK,
    _ja_lexical_tokenizer,
    _parse_search_video_scope,
    lexical_token_version,
    multilingual_pool_gap,
    normalize_language,
    strongest_evidence,
    tokenize_for_lexical,
)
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


RELEVANCE_AUDIT_TRANSPORT_LIMIT = 64_000_000


def _env_flag(name: str, default: bool = False) -> bool:
    raw = str(os.environ.get(name) or "").strip().lower()
    if not raw:
        return bool(default)
    return raw in {"1", "true", "yes", "on"}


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


class LocalRAGService(
    StudyServiceMixin,
    SummaryServiceMixin,
    SearchServiceMixin,
    FeedbackServiceMixin,
    AskServiceMixin,
):
    CHUNKING_STRATEGIES = {"time", "sentence", "token"}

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

    # The fallback for partially initialized hosts is relative to this file.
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

    @staticmethod
    def _resolve_existing_path(*paths: Optional[Path]) -> Optional[Path]:
        for path in paths:
            if path and path.exists():
                return path
        return None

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

    @staticmethod
    def _default_hybrid_profile() -> str:
        configured = os.getenv(HYBRID_PROFILE_ENV, HYBRID_BASELINE_PROFILE)
        return LocalRAGService._normalize_hybrid_profile(
            configured, fallback=HYBRID_BASELINE_PROFILE
        )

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
