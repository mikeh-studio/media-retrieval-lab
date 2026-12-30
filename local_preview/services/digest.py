"""Episode key areas and novelty digests."""

from __future__ import annotations

from typing import Callable, Optional

from local_preview import key_areas_jobs
from local_preview.key_areas import cached_key_areas
from local_preview.services._shared import DEFAULT_ASK_PROVIDER, SUMMARY_LANGUAGES
from local_preview.speakers.labels import episode_speakers

EARLIER_QUESTIONS = 100


class DigestServiceMixin:
    """Generate cited key areas and build novelty digests."""

    REQUIRES_HOST = (
        "_llm_text_response",
        "_resolve_llm_model",
        "_resolve_summary_full_transcript",
        "_study_episode_context_pack",
        "digests",
        "engine",
        "key_areas_job_store",
        "list_ask_history",
        "list_search_feedback",
        "paths",
    )
    OPTIONAL_HOST = ()

    def _key_areas_request(self, source_id, language, provider, model) -> dict:
        """Validate the options and collect the arguments for ``cached_key_areas``."""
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
        return {
            "segments": transcript["segments"],
            "cache_dir": self.paths.key_areas_cache_dir,
            "language": language,
            "source_meta": {
                "source_id": source_id,
                "title": episode["video_title"],
                "source": video.get("source"),
            },
            "participants": episode["participants_from_title"],
            "llm": self._llm_text_response,
            "provider": provider,
            "model": model,
            "speakers": episode_speakers(self.engine.library, source_id),
        }

    def generate_key_areas(
        self,
        source_id: str,
        language: str = "en",
        provider: str = DEFAULT_ASK_PROVIDER,
        model: Optional[str] = None,
        on_progress: Optional[Callable[[str, int, int], None]] = None,
    ) -> dict:
        """Generate or load cited episode sections for one stored source."""
        return cached_key_areas(
            **self._key_areas_request(source_id, language, provider, model),
            on_progress=on_progress,
        )

    def start_key_areas_job(
        self,
        source_id: str,
        language: str = "en",
        provider: str = DEFAULT_ASK_PROVIDER,
        model: Optional[str] = None,
    ) -> dict:
        """Queue key-area generation, or return the cached or already active job."""
        return key_areas_jobs.start_job(
            self.key_areas_job_store,
            self._key_areas_request(source_id, language, provider, model),
        )

    def get_key_areas_job(self, job_id: str) -> dict:
        """Return a key-area job, with its result once completed."""
        return key_areas_jobs.get_job(
            self.key_areas_job_store, job_id, cache_dir=self.paths.key_areas_cache_dir
        )

    def build_digest(self, payload):
        """Validate model options and build a local novelty digest."""
        return self.digests().build_digest(
            window=payload.get("window"), source_ids=payload.get("source_ids"),
            **self._model_options(payload),
        )

    def _model_options(self, payload) -> dict:
        """Validate a request's language, provider and model, applying the defaults."""
        language = payload.get("language", "en")
        if not isinstance(language, str) or language not in SUMMARY_LANGUAGES:
            raise ValueError("language must be one of: en, ja")
        provider = payload.get("provider", DEFAULT_ASK_PROVIDER)
        model = payload.get("model")
        if not isinstance(provider, str) or (model is not None and not isinstance(model, str)):
            raise ValueError("provider and model must be strings")
        provider = provider.strip().lower() or DEFAULT_ASK_PROVIDER
        return {
            "language": language, "provider": provider,
            "model": self._resolve_llm_model(provider, model),
        }

    def _earlier_questions(self) -> list[tuple[str, str]]:
        """Return (question, time) from Ask history and search feedback."""
        rows = [
            (row["question"], row.get("created_at") or "")
            for row in self.list_ask_history(limit=EARLIER_QUESTIONS)
        ]
        rows.extend(
            (row["query"], row.get("updated_at") or "")
            for row in self.list_search_feedback(limit=EARLIER_QUESTIONS)
        )
        return rows
