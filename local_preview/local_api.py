#!/usr/bin/env python3
"""Local-first web preview API for Japanese YouTube RAG v2.

Runs a local HTTP server that serves both:
- Static web UI (`/`)
- JSON API routes (`/v1/*`)

This is intentionally local-only and does not require Cloudflare bindings.
"""

from __future__ import annotations

import json
import os
import re
import socket
import sys
import threading
import time
import traceback
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse, unquote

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
    UnusableReplyError,
    _provider_error_message,
    now_iso,
)

_SKIP_GLOBAL_SERVICE = os.environ.get("YT_RAG_SKIP_GLOBAL_SERVICE", "").strip().lower()
load_app_environment(_shared.ROOT_DIR)

from browser_boundary import BrowserBoundary  # noqa: E402
from local_preview.ask_telemetry import AskTelemetry, begin_provider_call, provider_usage  # noqa: E402, F401
from local_preview.audio_ingest import IngestJob  # noqa: E402
from local_preview.audio_media import open_registered_media, serve_media  # noqa: E402
from local_preview.collection_summary import CollectionSummaryError  # noqa: E402
from local_preview.feeds import preview_feed  # noqa: E402
from local_preview.job_store import JobStore, SqliteJobStore  # noqa: E402
from local_preview.key_areas import KeyAreasGenerationError  # noqa: E402
from local_preview.key_areas_jobs import KeyAreasJob  # noqa: E402
from local_preview.digest import DigestNotFound, DigestService  # noqa: E402
from local_preview.evaluation_reports import EvaluationReportStore  # noqa: E402
from local_preview.evidence_selection import EvidenceSelection  # noqa: E402
from local_preview.evidence_workspace import (  # noqa: E402
    EvidenceWorkspace,
    settings as evidence_workspace_settings,
)
from local_preview.llm_models import (  # noqa: E402
    LLM_MODEL_OPTIONS,
    OPENAI_DEFAULT_MODEL,
    REASONING_EFFORT,
    reasoning_headroom,
    supports_temperature,
)
from local_preview.novelty import NoveltyError  # noqa: E402
from local_preview.runtime_paths import RuntimePaths  # noqa: E402
from local_preview.store import Database  # noqa: E402
from local_preview.store.history import StoreUnavailableError  # noqa: E402
from local_preview.store.owners import JobOwner  # noqa: E402
from local_preview.stt.base import capabilities as stt_capabilities  # noqa: E402
from local_preview.subscription_ingest import (  # noqa: E402
    ingest_podcast,
    ingest_youtube,
    podcast_job_outcome,
)
from local_preview.release_summaries import ReleaseSummaryService  # noqa: E402
from local_preview.shows import ShowNotFound, ShowService  # noqa: E402
from local_preview.subscriptions import (  # noqa: E402
    FeedPollError,
    SubscriptionNotFound,
    SubscriptionStore,
    library_writer,
    start_poller,
)

from local_preview.topics import TopicError, TopicNotFound, TopicService  # noqa: E402

from multilingual.rag_engine import RAGEngine  # noqa: E402
from multilingual.video_library import VideoLibrary  # noqa: E402
from multilingual.reranker import RERANKER_ENV  # noqa: E402, F401
from multilingual.source_model import normalize_source  # noqa: E402
from local_preview.grounded_answer import build_citation_catalog  # noqa: E402, F401
from local_preview.eval_generator import (  # noqa: E402
    EvalGeneratorError,
    EvalGeneratorJob,
    EvalGeneratorService,
)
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
from local_preview.services.digest import DigestServiceMixin  # noqa: E402
from local_preview.services.evidence import (  # noqa: E402, F401
    EVIDENCE_INCLUDED_FALSE,
    EVIDENCE_INCLUDED_TRUE,
    EvidenceCurationServiceMixin,
)
from local_preview.services.feedback import (  # noqa: E402, F401
    FEEDBACK_RECENCY_HALFLIFE_DAYS,
    FeedbackServiceMixin,
    REVIEW_LABELS,
)
from local_preview.services.ingest import (  # noqa: E402, F401
    PLAYLIST_VIDEO_RE,
    TITLE_PLACEHOLDER_RE,
    VIDEO_ID_RE,
    IngestServiceMixin,
    expand_playlist_ids,
    extract_video_id,
    fetch_video_title,
)
from local_preview.services.ocr import (  # noqa: E402, F401
    LOCAL_VIDEO_EXTENSIONS,
    LocalVideoOCRJob,
    OcrServiceMixin,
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
    MAX_ASK_K,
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


SAKANA_DEFAULT_MODEL = "fugu"
SAKANA_DEFAULT_BASE_URL = "https://api.sakana.ai/v1"


def _normalize_openai_compatible_base_url(value: Optional[str]) -> str:
    base_url = str(value or SAKANA_DEFAULT_BASE_URL).strip().rstrip("/")
    if not base_url:
        base_url = SAKANA_DEFAULT_BASE_URL
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return base_url


LOCALHOST_CORS_HOSTS = {"127.0.0.1", "localhost", "::1"}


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


class LocalRAGService(
    StudyServiceMixin,
    SummaryServiceMixin,
    SearchServiceMixin,
    FeedbackServiceMixin,
    AskServiceMixin,
    IngestServiceMixin,
    OcrServiceMixin,
    EvidenceCurationServiceMixin,
    DigestServiceMixin,
):
    def __init__(self, *, engine=None, data_dir=None):
        self.lock = threading.Lock()
        self.library_write_lock = threading.RLock()
        self._audio_ingest = None
        self._eval_generator = None
        self._label_drafts = None
        self._digests = None
        self._release_summaries = None
        self._topics = None
        self._shows = None
        self._evidence_workspace = None
        data_dir = _shared.ROOT_DIR / "data" if data_dir is None else data_dir
        # VideoLibrary's default folder is relative to the working directory, so a
        # server started elsewhere would show an empty library.
        self.engine = (
            RAGEngine(library=VideoLibrary(data_dir=str(data_dir)))
            if engine is None else engine
        )
        self.openai_model = (
            str(os.environ.get("OPENAI_MODEL") or OPENAI_DEFAULT_MODEL).strip()
            or OPENAI_DEFAULT_MODEL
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
        self.title_cache: Dict[str, str] = {}
        self.feedback_lock = threading.Lock()
        self.video_router_lock = threading.Lock()
        self.video_router = None
        self.paths = RuntimePaths.for_data_dir(data_dir)
        self.store = Database(self.paths.database_file)
        owner = JobOwner(self.paths.job_owners_dir)
        self.ingest_job_store: JobStore[IngestJob] = SqliteJobStore(
            self.store, kind="ingest", job_type=IngestJob, owner=owner, clock=now_iso
        )
        self.ocr_job_store: JobStore[LocalVideoOCRJob] = SqliteJobStore(
            self.store, kind="ocr", job_type=LocalVideoOCRJob, owner=owner, clock=now_iso
        )
        self.eval_job_store: JobStore[EvalGeneratorJob] = SqliteJobStore(
            self.store, kind="eval_generator", job_type=EvalGeneratorJob, owner=owner, clock=now_iso
        )
        self.key_areas_job_store: JobStore[KeyAreasJob] = SqliteJobStore(
            self.store, kind="key_areas", job_type=KeyAreasJob, owner=owner, clock=now_iso
        )
        self.feedback: Dict[str, dict] = {}
        self.feedback_index: Dict[str, dict] = {}
        self.feedback_tuning_enabled = str(
            os.environ.get("YT_RAG_FEEDBACK_TUNING", "1")
        ).strip().lower() not in {"0", "false", "off", "no"}
        self.ask_history_lock = threading.Lock()
        self._ask_history_deletions: Dict[str, int] = {}
        self.ask_history: Dict[str, List[dict]] = {}
        self.log_lock = threading.Lock()
        self._feedback_import_error = None
        self._ask_history_import_error = None
        self._feedback_loaded = False
        self._ask_history_loaded = False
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

    def subscription_store(self, *, wait_for_audio=False):
        """Bind feed polling to the same library and ingest jobs as the API."""
        return SubscriptionStore(
            self.paths.runtime_dir,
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

    def open_source_media(self, source_id: str) -> tuple[BinaryIO, Path] | None:
        """Open a registered file under the library lock for the caller to stream and close."""
        with self.library_write_lock:
            return open_registered_media(self.engine.library, source_id)

    def evaluation_report_store(self) -> EvaluationReportStore:
        """Use the report directory for this library."""
        return EvaluationReportStore(self.paths.evaluation_reports_dir)

    def evidence_workspace(self) -> EvidenceWorkspace:
        """Share snapshots and estimates across requests to this server."""
        with self.lock:
            if self._evidence_workspace is None:
                self._evidence_workspace = EvidenceWorkspace(self)
            return self._evidence_workspace

    def workspace_settings(self) -> dict:
        """Return provider settings for the evidence workspace."""
        return evidence_workspace_settings(self, LLM_MODEL_OPTIONS)

    def eval_generator(self) -> EvalGeneratorService:
        """Return the lazy local Codex evaluation generator service."""
        with self.lock:
            if self._eval_generator is None:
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

                self._eval_generator = EvalGeneratorService(
                    root_dir=_shared.ROOT_DIR,
                    runtime_dir=self.paths.runtime_dir,
                    video_getter=generator_video,
                    job_store=self.eval_job_store,
                )
            return self._eval_generator

    def label_drafts(self) -> LabelDraftService:
        """Return the single label workflow service for this server."""
        with self.lock:
            if self._label_drafts is None:
                workspace = os.environ.get("YT_RAG_LABEL_WORKSPACE")
                label_workspace = Path(workspace) if workspace else _shared.ROOT_DIR / "data"
                self._label_drafts = LabelDraftService(
                    root_dir=_shared.ROOT_DIR,
                    runtime_dir=label_workspace / "runtime" if workspace else self.paths.runtime_dir,
                    eval_dir=label_workspace / "evaluation",
                    source_getter=lambda source_id: self.engine.library.videos.get(source_id),
                    drafter=cli_llm.CLI_LLM.text_response,
                    clock=now_iso,
                    digest_getter=lambda digest_id: self.digests().get_digest(digest_id),
                )
            return self._label_drafts

    def _library_source(self, video_id: str, source=None) -> dict:
        if not isinstance(source, dict):
            library = getattr(getattr(self, "engine", None), "library", None)
            source = getattr(library, "videos", {}).get(video_id, {}).get("source")
        return normalize_source(video_id, source)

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

    def default_llm_model(self, provider: str) -> str:
        """Resolve the configured model without a request override."""
        return self._resolve_llm_model(provider, None)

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
        on_text: Optional[Callable[[str], None]] = None,
    ) -> dict:
        """Run one completion. ``max_tokens`` budgets visible text, not reasoning.

        ``on_text`` receives raw response text as it arrives. CLI providers do
        not stream, so it is never called for them.
        """
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        resolved_model = self._resolve_llm_model(scoped_provider, model)
        if scoped_provider in CLI_MODELS:
            return cli_llm.CLI_LLM.text_response(
                provider=scoped_provider, system_prompt=system_prompt,
                user_message=user_message, model=resolved_model,
            )
        use_temperature = supports_temperature(scoped_provider, resolved_model)
        headroom = reasoning_headroom(scoped_provider, resolved_model)

        if scoped_provider == "claude":
            request_kwargs = {
                "model": resolved_model,
                "max_tokens": max_tokens + headroom,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_message}],
            }
            if use_temperature:
                request_kwargs["temperature"] = temperature
            if headroom:
                request_kwargs["output_config"] = {"effort": REASONING_EFFORT}
            usage = begin_provider_call()
            if on_text is None:
                response = self.engine.client.messages.create(**request_kwargs)
            else:
                with self.engine.client.messages.stream(**request_kwargs) as stream:
                    for delta in stream.text_stream:
                        on_text(delta)
                    response = stream.get_final_message()
            if usage is not None:
                usage.update(provider_usage(getattr(response, "usage", None), scoped_provider))
            text = "".join(
                block.text
                for block in (response.content or [])
                if getattr(block, "type", "") == "text"
            )
            if getattr(response, "stop_reason", None) == "max_tokens":
                raise UnusableReplyError(
                    f"Claude response was truncated at max_tokens={max_tokens}; "
                    "increase the token budget for this call."
                )
            if getattr(response, "stop_reason", None) == "refusal":
                raise UnusableReplyError("Claude declined this request.")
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
                "max_completion_tokens": max_tokens + headroom,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
            }
            if use_temperature:
                request_kwargs["temperature"] = temperature
            if scoped_provider == "sakana":
                request_kwargs["response_format"] = {"type": "json_object"}
            if headroom:
                request_kwargs["reasoning_effort"] = REASONING_EFFORT
            usage = begin_provider_call()
            text = ""
            finish_reason = ""
            if on_text is None:
                response = client.chat.completions.create(**request_kwargs)
                reported = getattr(response, "usage", None)
            else:
                response = None
                reported = None
                for chunk in client.chat.completions.create(
                    **request_kwargs, stream=True, stream_options={"include_usage": True}
                ):
                    reported = getattr(chunk, "usage", None) or reported
                    for choice in chunk.choices:
                        finish_reason = str(choice.finish_reason or finish_reason)
                        if choice.delta.content:
                            text += choice.delta.content
                            on_text(choice.delta.content)
            if usage is not None:
                usage.update(provider_usage(reported, scoped_provider))
            if response is not None and response.choices:
                text = str(response.choices[0].message.content or "")
                finish_reason = str(response.choices[0].finish_reason or "")
            if finish_reason == "length":
                raise UnusableReplyError(
                    f"{provider_label} response was truncated at max_tokens={max_tokens}; "
                    "increase the token budget for this call."
                )
            if not text.strip():
                raise UnusableReplyError(f"{provider_label} response missing content.")
            model = resolved_model

        if not str(text or "").strip():
            raise UnusableReplyError("LLM response missing content.")

        return {
            "provider": scoped_provider,
            "model": model,
            "text": text,
        }

    def digests(self) -> DigestService:
        """Return the digest workflow and its single feedback writer."""
        with self.lock:
            if self._digests is None:
                self._digests = DigestService(
                    self.paths.runtime_dir,
                    library=self.engine.library,
                    retrieve_fn=self.retrieve,
                    key_areas_fn=self.generate_key_areas,
                    llm=self._llm_text_response,
                    clock=now_iso,
                    ingest_log_paths=self._existing_log_paths,
                )
            return self._digests

    def release_summaries(self) -> ReleaseSummaryService:
        """Return the single queue of new-episode summaries for this server."""
        with self.lock:
            if self._release_summaries is None:
                self._release_summaries = ReleaseSummaryService(
                    self.paths.runtime_dir,
                    library=self.engine.library,
                    subscription_store=self.subscription_store,
                    build_digest=self.build_digest,
                    latest_releases=lambda: self.digests().latest_releases(),
                )
            return self._release_summaries

    def topics(self) -> TopicService:
        """Return the owner's topics and saved questions."""
        with self.lock:
            if self._topics is None:
                self._topics = TopicService(
                    self.paths.runtime_dir,
                    earlier_questions=self._earlier_questions,
                    options=self._model_options,
                    llm=self._llm_text_response,
                    clock=now_iso,
                )
            return self._topics

    def shows(self) -> ShowService:
        """Return the show pages, built from saved digests and approved topics."""
        with self.lock:
            if self._shows is None:
                self._shows = ShowService(
                    self.paths.runtime_dir,
                    library=self.engine.library,
                    digests=self.digests,
                    topics=self.topics,
                    options=self._model_options,
                    llm=self._llm_text_response,
                    clock=now_iso,
                )
            return self._shows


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

    def _stream_answer(self, workspace, body):
        """Send answer text as NDJSON lines, then the validated result."""
        started = False

        def send(event):
            nonlocal started
            if not started:
                self._set_headers(content_type="application/x-ndjson; charset=utf-8")
                started = True
            self.wfile.write((json.dumps(event, ensure_ascii=False) + "\n").encode("utf-8"))
            self.wfile.flush()

        try:
            result = workspace.answer(
                body, on_text=lambda text: send({"type": "delta", "text": text})
            )
            send({"type": "result", "ok": True, **result})
        except ConnectionError:
            self.close_connection = True
        except Exception:
            # Before the first line, the normal JSON error response still applies.
            if not started:
                raise
            traceback.print_exc()
            send({
                "type": "error",
                "error": {
                    "code": "INTERNAL_ERROR",
                    "message": "An internal error occurred. Check the local server log for details.",
                },
            })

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
        except (ShowNotFound, TopicNotFound) as exc:
            self._json({"ok": False, "error": {"code": "NOT_FOUND", "message": str(exc)}}, 404)
        except TopicError as exc:
            self._json({"ok": False, "error": {"code": "TOPIC_GENERATION_FAILED", "message": str(exc)}}, 502)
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
                self._digest_json("digests", SERVICE.digests().list_digests)
                return

            if path.startswith("/v1/digest/") and (match := re.fullmatch(r"/v1/digest/([^/]+)", path)):
                self._digest_json("digest", SERVICE.digests().get_digest, unquote(match[1]))
                return

            if path == "/v1/topics":
                self._digest_json("topics", SERVICE.topics().list)
                return

            if path == "/v1/shows":
                self._digest_json("shows", SERVICE.shows().list)
                return

            if path.startswith("/v1/shows/") and (match := re.fullmatch(r"/v1/shows/([^/]+)", path)):
                self._digest_json("show", SERVICE.shows().get, unquote(match[1]))
                return

            if path == "/v1/release-summaries":
                self._json({"ok": True, "summaries": SERVICE.release_summaries().list()})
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
                media = SERVICE.open_source_media(unquote(match[1]))
                if media is None or not serve_media(self, *media):
                    self._json(
                        {"ok": False, "error": {"code": "NOT_FOUND", "message": "Media not found"}},
                        404,
                    )
                return

            if path == "/v1/evaluation/reports" or path.startswith("/v1/evaluation/reports/"):
                store = SERVICE.evaluation_report_store()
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
                self._json({"ok": True, **SERVICE.workspace_settings()})
                return

            if path.startswith("/v1/catalog/"):
                from local_preview.catalog_client import CatalogClientError, fetch_catalog

                try:
                    self._json(fetch_catalog(path, parsed.query, self.client_address[0]))
                except CatalogClientError as error:
                    self._json({"error": str(error)}, error.status)
                return

            if path == "/v1/eval-generator/capabilities":
                capabilities = SERVICE.eval_generator().capabilities()
                self._json({"ok": True, "capabilities": capabilities})
                return

            if path == "/v1/labels/tasks":
                self._label_json("tasks", SERVICE.label_drafts().list_tasks)
                return

            if path.startswith("/v1/labels/jobs/") and (
                match := re.fullmatch(r"/v1/labels/jobs/([^/]+)", path)
            ):
                self._label_json("job", SERVICE.label_drafts().get_job, unquote(match[1]))
                return

            if path == "/v1/labels/drafts":
                self._label_json("drafts", SERVICE.label_drafts().list_drafts)
                return

            if path.startswith("/v1/labels/drafts/") and (
                match := re.fullmatch(r"/v1/labels/drafts/([^/]+)(/context)?", path)
            ):
                labels = SERVICE.label_drafts()
                draft_id = unquote(match[1])
                if match[2]:
                    item_id = parse_qs(parsed.query).get("item", [""])[0]
                    self._label_json("context", labels.context, draft_id, item_id)
                else:
                    self._label_json("draft", labels.get_draft, draft_id)
                return

            if path == "/v1/labels/datasets":
                self._label_json("datasets", SERVICE.label_drafts().list_datasets)
                return

            if path == "/v1/eval-generator/jobs":
                jobs = SERVICE.eval_generator().list_jobs()
                self._json({"ok": True, "count": len(jobs), "jobs": jobs})
                return

            if path.startswith("/v1/eval-generator/jobs/"):
                job_id = unquote(path.rsplit("/", 1)[-1])
                job = SERVICE.eval_generator().get_job(job_id)
                if not job:
                    raise EvalGeneratorError(
                        "JOB_NOT_FOUND", "Generator job was not found.", 404
                    )
                self._json({"ok": True, "job": job})
                return

            if path == "/v1/eval-generator/drafts":
                drafts = SERVICE.eval_generator().list_drafts()
                self._json({"ok": True, "count": len(drafts), "drafts": drafts})
                return

            if path.startswith("/v1/eval-generator/drafts/"):
                draft_id = unquote(path.rsplit("/", 1)[-1])
                draft = SERVICE.eval_generator().get_draft(draft_id)
                self._json({"ok": True, "draft": draft})
                return

            if path == "/v1/eval-generator/datasets":
                datasets = SERVICE.eval_generator().list_datasets()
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
                filename, payload = SERVICE.eval_generator().export_dataset(
                    dataset_id
                )
                self._download(payload, filename)
                return


            if path.startswith("/v1/eval-generator/datasets/"):
                dataset_id = unquote(path.rsplit("/", 1)[-1])
                result = SERVICE.eval_generator().dataset_response(dataset_id)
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
                    default_model = SERVICE.default_llm_model(provider_id)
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
                SERVICE.append_ingest_log(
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

            if path.startswith("/v1/summaries/key-areas/jobs/") and (
                match := re.fullmatch(r"/v1/summaries/key-areas/jobs/([^/]+)", path)
            ):
                try:
                    job = SERVICE.get_key_areas_job(match[1])
                except KeyError:
                    self._json(
                        {"ok": False, "error": {"code": "JOB_NOT_FOUND", "message": "Job not found"}},
                        404,
                    )
                    return
                self._json({"ok": True, "job": job})
                return

            if path == "/v1/videos":
                videos = SERVICE.list_videos()
                SERVICE.append_ingest_log(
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
        except StoreUnavailableError as exc:
            self._json(
                {"ok": False, "error": {"code": "STORE_IMPORT_PENDING", "message": str(exc)}},
                503,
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
                    "feedback", SERVICE.digests().save_feedback,
                    unquote(match[1]), body, status=201,
                )
                return

            if path == "/v1/topics":
                self._digest_json("topic", SERVICE.topics().save, body)
                return

            if path == "/v1/topics/suggest":
                self._digest_json("topics", SERVICE.topics().suggest, body)
                return

            if path.startswith("/v1/shows/") and (match := re.fullmatch(r"/v1/shows/([^/]+)/match", path)):
                self._digest_json("show", SERVICE.shows().match, unquote(match[1]), body)
                return

            if path.startswith("/v1/shows/") and (match := re.fullmatch(r"/v1/shows/([^/]+)/votes", path)):
                self._digest_json("show", SERVICE.shows().vote, unquote(match[1]), body)
                return

            if path == "/v1/release-summaries":
                self._json({"ok": True, "summary": SERVICE.release_summaries().request(body)}, 202)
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
                store = SERVICE.evaluation_report_store()
                self._json({"ok": True, "report": store.import_report(body)})
                return

            if path in {"/v1/evidence/snapshots", "/v1/evidence/context", "/v1/evidence/estimate", "/v1/evidence/answer"}:
                workspace = SERVICE.evidence_workspace()
                if path.endswith("/snapshots"):
                    result = workspace.create(body)
                    # The Search page makes a snapshot for each question it answers.
                    SERVICE.topics().record_question(result["query"])
                elif path.endswith("/context"):
                    result = workspace.context(body)
                elif path.endswith("/estimate"):
                    result = workspace.estimate(body)
                elif body.get("stream") is True:
                    self._stream_answer(workspace, body)
                    return
                else:
                    result = workspace.answer(body)
                self._json({"ok": True, **result})
                return

            if path == "/v1/eval-generator/jobs":
                job = SERVICE.eval_generator().start_job(
                    body.get("video_ids")
                    if isinstance(body.get("video_ids"), list)
                    else []
                )
                self._json({"ok": True, "job": job}, 202)
                return

            if path == "/v1/labels/jobs":
                if body.get("task") == "digest_novelty":
                    self._label_json(
                        "job", SERVICE.label_drafts().start_digest_job,
                        body.get("digest_id"), status=202,
                    )
                    return
                self._label_json(
                    "job", SERVICE.label_drafts().start_job,
                    body.get("task"), body.get("source_ids"), body.get("language"),
                    body.get("seed"),
                    **{key: body[key] for key in ("question_mix", "drafter", "model") if key in body},
                    status=202,
                )
                return

            if path == "/v1/labels/judge-audits":
                self._label_json(
                    "draft", SERVICE.label_drafts().import_judge_audit,
                    body.get("judgments"), status=201,
                )
                return

            if path == "/v1/labels/retrieval-relevance-audits":
                self._label_json(
                    "draft", SERVICE.label_drafts().import_retrieval_relevance_audit,
                    body.get("rows"), body.get("jsonl"), status=201,
                )
                return

            if path.startswith("/v1/labels/drafts/") and (
                match := re.fullmatch(r"/v1/labels/drafts/([^/]+)/(review|finalize)", path)
            ):
                labels = SERVICE.label_drafts()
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
                draft = SERVICE.eval_generator().save_review(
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
                result = SERVICE.eval_generator().finalize(draft_id)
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

            if path == "/v1/summaries/key-areas/jobs":
                job = SERVICE.start_key_areas_job(
                    source_id=body.get("source_id"),
                    language=body.get("language"),
                    provider=body.get("provider"),
                    model=body.get("model"),
                )
                self._json(
                    {"ok": True, "job": job}, 200 if job["status"] == "completed" else 202
                )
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
                strategies = SERVICE.chunking_strategies()
                if strategy not in strategies:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": f"strategy must be one of: {', '.join(strategies)}",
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
                strategies = SERVICE.chunking_strategies()
                if strategy not in strategies:
                    self._json(
                        {
                            "ok": False,
                            "error": {
                                "code": "INVALID_INPUT",
                                "message": f"strategy must be one of: {', '.join(strategies)}",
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
                k = max(1, min(int(body.get("k", 5)), MAX_ASK_K))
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
                video_routing = str(body.get("video_routing") or "none").strip().lower()
                if video_routing not in VIDEO_ROUTING_MODES:
                    raise ValueError(
                        "video_routing must be one of: " + ", ".join(sorted(VIDEO_ROUTING_MODES))
                    )
                if video_routing == "multi_vector":
                    provider = str(body.get("provider") or DEFAULT_ASK_PROVIDER).strip().lower()
                    if provider not in ASK_PROVIDERS:
                        raise ValueError(_provider_error_message())
                    retrieval = SERVICE.retrieve_video_first(
                        query,
                        k=k,
                        language=normalize_language(language) if language else None,
                        retrieval_mode=retrieval_mode,
                        retrieval_profile=retrieval_profile,
                        reranker=body.get("reranker"),
                        agentic=agentic,
                        provider=provider,
                        model=str(body.get("model") or "").strip() or None,
                        video_ids=video_ids,
                    )["retrieval"]
                elif agentic:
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
                k = max(1, min(int(body.get("top_k", body.get("k", default_k))), MAX_ASK_K))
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

                if video_id:
                    deletion_count = SERVICE.require_ask_history_writable(video_id)
                retrieval, result = answer_retrieval(
                    SERVICE, question, retrieve, provider=provider, model=model_override,
                )
                if video_id:
                    saved = SERVICE.save_ask_history(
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
                        },
                        deletion_count=deletion_count,
                    )
                    if saved is None:
                        result["warnings"].append("history_not_saved: source was deleted")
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
        except StoreUnavailableError as exc:
            self._json(
                {"ok": False, "error": {"code": "STORE_IMPORT_PENDING", "message": str(exc)}},
                503,
            )
        except (ValueError, OverflowError) as exc:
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
                SERVICE.subscription_store, os.environ.get("YT_RAG_FEED_POLL_MINUTES", "60"),
            )
            summaries = SERVICE.release_summaries()
            summaries.start()
            address = f"[{host}]" if family == socket.AF_INET6 else host
            print(f"Local preview server running at http://{address}:{server.server_port}")
            print("Press Ctrl+C to stop")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                stop_poller.set()
                summaries.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
