"""Episode key areas and novelty digests."""

from __future__ import annotations

from typing import Optional

from local_preview.key_areas import cached_key_areas
from local_preview.services._shared import DEFAULT_ASK_PROVIDER, SUMMARY_LANGUAGES


class DigestServiceMixin:
    """Generate cited key areas and build novelty digests."""

    REQUIRES_HOST = (
        "_digest_service",
        "_llm_text_response",
        "_resolve_llm_model",
        "_resolve_summary_full_transcript",
        "_study_episode_context_pack",
        "cache_data_dir",
        "engine",
    )
    OPTIONAL_HOST = ()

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
