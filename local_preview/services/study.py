"""Study flashcards, topics, section caching, and quality evaluation."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from local_preview import cli_llm
from local_preview.cli_llm import CLI_MODELS
from local_preview.services import _shared
from local_preview.services._shared import (
    ASK_PROVIDERS,
    DEFAULT_ASK_PROVIDER,
    STUDY_DEFAULT_CARD_COUNT,
    STUDY_DEFAULT_FOCUS_PRESET,
    SUMMARY_LANGUAGES,
    _chmod_private,
    _extract_json_payload,
    _provider_error_message,
    now_iso,
)
from local_preview.services.summaries import SUMMARY_CACHE_KEY_PREFIX, SUMMARY_CACHE_VERSION
from multilingual.source_model import normalize_source, timestamp_url


STUDY_MODES = {"flashcards", "topics", "quality"}
STUDY_TOPIC_DETAIL_LEVELS = {"brief", "explain"}
STUDY_CARD_COUNT_MIN = 4
STUDY_CARD_COUNT_MAX = 20
STUDY_CARD_TYPES = ("recall", "concept", "detail", "application")
STUDY_SECTION_CACHE_VERSION = 4
# Show/segment brands that appear in episode titles but are never speakers.
# Compared case-insensitively so Title-Case variants are excluded too (the
# all-caps form is already dropped by the isupper() heuristic).
STUDY_SHOW_BRAND_STOPWORDS = frozenset({"mind the game"})
STUDY_EXPLAIN_TOPIC_MIN_MAX_TOKENS = 2400
SAKANA_STUDY_MIN_MAX_TOKENS = 4000
STUDY_FOCUS_PRESETS = {
    "main_ideas": {
        "label": "Main ideas",
        "keywords": ["main", "idea", "theme", "point", "summary", "important", "要点", "全体"],
    },
    "characters": {
        "label": "People / characters",
        "keywords": [
            "character",
            "person",
            "people",
            "guest",
            "host",
            "cast",
            "serie",
            "frieren",
            "fern",
            "ゼリエ",
            "フリーレン",
            "フェルン",
        ],
    },
    "vocabulary": {
        "label": "Vocabulary",
        "keywords": ["term", "word", "phrase", "definition", "meaning", "vocabulary", "言葉", "意味"],
    },
    "timeline": {
        "label": "Timeline / sequence",
        "keywords": ["timeline", "sequence", "before", "after", "first", "next", "then", "流れ", "次"],
    },
    "quotes": {
        "label": "Quotes / context",
        "keywords": ["quote", "said", "context", "line", "moment", "発言", "セリフ", "文脈"],
    },
    "exam": {
        "label": "Exam prep",
        "keywords": ["exam", "quiz", "test", "review", "compare", "contrast", "why", "復習", "試験"],
    },
    "language": {
        "label": "Language learning",
        "keywords": ["grammar", "listening", "translation", "language", "nuance", "文法", "翻訳", "ニュアンス"],
    },
    "discussion": {
        "label": "Discussion questions",
        "keywords": ["discuss", "opinion", "debate", "interpret", "why", "how", "議論", "解釈"],
    },
}
STUDY_SCOPES = {"whole_video", "focused_sections"}
STUDY_MODEL_PROFILES = {
    "economy": {
        "label": "Economy",
        "max_evidence_rows": 8,
        "max_tokens": 1600,
        "models": {
            "chatgpt": "gpt-5.4-nano",
            "claude": "claude-haiku-4-5",
            "sakana": "fugu",
        },
    },
    "balanced": {
        "label": "Balanced",
        "max_evidence_rows": 12,
        "max_tokens": 2200,
        "models": {
            "chatgpt": "gpt-5.4-mini",
            "claude": "claude-sonnet-4-6",
            "sakana": "fugu",
        },
    },
    "quality": {
        "label": "Quality",
        "max_evidence_rows": 16,
        "max_tokens": 3000,
        "models": {
            "chatgpt": "gpt-5.5",
            "claude": "claude-opus-4-8",
            "sakana": "fugu-ultra",
        },
    },
}


class StudyServiceMixin:
    """Build and evaluate study materials from transcript evidence."""

    REQUIRES_HOST = (
        "_coerce_summary_segments",
        "_library_source",
        "_llm_text_response",
        "_load_summary_cache_rows",
        "_read_json_file",
        "_resolve_summary_full_transcript",
        "_summary_source_fingerprint",
        "engine",
        "study_section_cache_dir",
    )
    # Read with getattr(self, name, default); the host may leave these unset.
    OPTIONAL_HOST = ("cache_data_dir",)

    @staticmethod
    def _study_clean_text(value: str) -> str:
        return re.sub(r"\s+", " ", str(value or "")).strip()

    @classmethod
    def _study_clip_text(cls, value: str, limit: int = 260) -> str:
        text = cls._study_clean_text(value)
        if len(text) <= limit:
            return text
        clipped = text[: max(1, int(limit))].rsplit(" ", 1)[0].strip()
        return f"{clipped or text[:limit].strip()}..."

    @staticmethod
    def _study_timestamp_label(seconds: float) -> str:
        safe_seconds = max(0, int(float(seconds or 0)))
        hours = safe_seconds // 3600
        minutes = (safe_seconds % 3600) // 60
        remaining = safe_seconds % 60
        if hours:
            return f"{hours}:{minutes:02d}:{remaining:02d}"
        return f"{minutes}:{remaining:02d}"

    def _study_provider_available(self, provider: str) -> bool:
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider in CLI_MODELS:
            return scoped_provider in cli_llm.CLI_LLM.installed()
        if scoped_provider == "chatgpt":
            return _shared.OpenAI is not None and bool(
                str(os.environ.get("OPENAI_API_KEY") or "").strip()
            )
        if scoped_provider == "claude":
            return bool(str(os.environ.get("ANTHROPIC_API_KEY") or "").strip())
        if scoped_provider == "sakana":
            return _shared.OpenAI is not None and bool(
                str(
                    os.environ.get("SAKANA_API_KEY")
                    or os.environ.get("FUGU_API_KEY")
                    or ""
                ).strip()
            )
        return False

    def _resolve_study_context(self, video_id: str) -> dict:
        scoped_video_id = str(video_id or "").strip()
        if not scoped_video_id:
            raise ValueError("video_id is required")
        if scoped_video_id not in self.engine.library.videos:
            raise KeyError(f"video_id not found: {scoped_video_id}")

        video = self.engine.library.videos.get(scoped_video_id, {})
        full_transcript, backfilled = self._resolve_summary_full_transcript(video=video)
        segments = self._coerce_summary_segments(full_transcript.get("segments") or [])
        if not segments:
            raise ValueError("video has no transcript segments")
        source_fingerprint = self._summary_source_fingerprint(
            full_transcript=full_transcript
        )
        return {
            "video_id": scoped_video_id,
            "video": video,
            "full_transcript": full_transcript,
            "segments": segments,
            "source_fingerprint": source_fingerprint,
            "full_transcript_backfilled": bool(backfilled),
        }

    def _study_evidence_rows(
        self,
        *,
        video_id: str,
        video: dict,
        segments: List[dict],
        limit: int,
    ) -> List[dict]:
        rows: List[dict] = []
        raw_chunks = video.get("chunks") or []
        source_rows = raw_chunks if raw_chunks else segments
        source_label = "chunk" if raw_chunks else "segment"
        title = str(video.get("title") or f"Video {video_id}")
        language = str(video.get("language") or "ja")
        source = normalize_source(video_id, video.get("source"))

        for idx, raw in enumerate(source_rows):
            text = self._study_clean_text(
                raw.get("text") or raw.get("raw_text") or raw.get("embed_text") or ""
            )
            if not text:
                continue
            start = float(raw.get("start", raw.get("start_seconds", 0.0)) or 0.0)
            end = float(raw.get("end", raw.get("end_seconds", start)) or start)
            chunk_index = raw.get("chunk_index", idx)
            evidence_id = f"{source_label}_{idx + 1}"
            rows.append(
                {
                    "evidence_id": evidence_id,
                    "video_id": video_id,
                    "video_title": title,
                    "language": language,
                    "source_type": "transcript",
                    "chunk_index": chunk_index if source_label == "chunk" else None,
                    "segment_index": idx if source_label == "segment" else None,
                    "start": start,
                    "end": end,
                    "timestamp": self._study_timestamp_label(start),
                    "url": timestamp_url(source, start),
                    "text": text,
                    "source_label": source_label,
                }
            )

        if not rows:
            raise ValueError("video has no readable transcript evidence")

        safe_limit = max(1, min(int(limit or STUDY_DEFAULT_CARD_COUNT), len(rows)))
        if len(rows) <= safe_limit:
            return rows
        if safe_limit == 1:
            return [rows[0]]

        selected = []
        seen = set()
        max_index = len(rows) - 1
        for idx in range(safe_limit):
            source_index = round((idx * max_index) / (safe_limit - 1))
            if source_index in seen:
                continue
            seen.add(source_index)
            selected.append(rows[source_index])
        return selected

    def _study_section_cache_path(self, video_id: str) -> Path:
        safe_video_id = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(video_id or "").strip())
        base_dir = getattr(self, "study_section_cache_dir", None)
        if base_dir is None:
            cache_dir = getattr(self, "cache_data_dir", _shared.ROOT_DIR / "data" / "cache")
            base_dir = cache_dir / "study_sections"
            self.study_section_cache_dir = base_dir
        return Path(base_dir) / f"{safe_video_id or 'unknown'}.json"

    @staticmethod
    def _normalize_study_scope(scope: str) -> str:
        scoped = str(scope or "whole_video").strip().lower()
        return scoped if scoped in STUDY_SCOPES else "whole_video"

    @staticmethod
    def _normalize_study_model_profile(model_profile: str) -> str:
        scoped = str(model_profile or "balanced").strip().lower()
        return scoped if scoped in STUDY_MODEL_PROFILES else "balanced"

    @staticmethod
    def _normalize_study_topic_detail_level(detail_level: str) -> str:
        scoped = str(detail_level or "brief").strip().lower().replace("-", "_")
        return scoped if scoped in STUDY_TOPIC_DETAIL_LEVELS else "brief"

    def _study_focus_metadata(
        self,
        *,
        focus: str,
        focus_preset: str,
        scope: str,
        model_profile: str,
    ) -> dict:
        scoped_preset = (
            str(focus_preset or STUDY_DEFAULT_FOCUS_PRESET)
            .strip()
            .lower()
            .replace("-", "_")
        )
        if scoped_preset not in STUDY_FOCUS_PRESETS:
            scoped_preset = STUDY_DEFAULT_FOCUS_PRESET
        scoped_scope = self._normalize_study_scope(scope)
        scoped_profile = self._normalize_study_model_profile(model_profile)
        query = self._study_clip_text(focus or "", 180)
        has_focus = bool(query) or scoped_preset != STUDY_DEFAULT_FOCUS_PRESET
        if scoped_scope == "focused_sections" and scoped_preset != STUDY_DEFAULT_FOCUS_PRESET:
            has_focus = True
        preset_config = STUDY_FOCUS_PRESETS[scoped_preset]
        profile_config = STUDY_MODEL_PROFILES[scoped_profile]
        return {
            "query": query,
            "preset": scoped_preset,
            "preset_label": preset_config["label"],
            "scope": scoped_scope,
            "model_profile": scoped_profile,
            "model_profile_label": profile_config["label"],
            "has_focus": has_focus,
        }

    def _study_model_for_profile(
        self,
        *,
        provider: str,
        requested_model: Optional[str],
        model_profile: str,
    ) -> Optional[str]:
        if str(requested_model or "").strip():
            return requested_model
        profile = STUDY_MODEL_PROFILES.get(
            self._normalize_study_model_profile(model_profile),
            STUDY_MODEL_PROFILES["balanced"],
        )
        return profile.get("models", {}).get(str(provider or "").strip().lower())

    @staticmethod
    def _study_search_tokens(value: str) -> List[str]:
        return [
            token.lower()
            for token in re.findall(
                r"[A-Za-z][A-Za-z0-9'_-]{2,}|[ぁ-んァ-ヴー一-龥]{2,12}|[一-龥]",
                str(value or ""),
            )
        ]

    def _study_focus_terms(self, focus_meta: dict) -> List[str]:
        if not focus_meta.get("has_focus"):
            return []
        query_terms = self._study_search_tokens(focus_meta.get("query", ""))
        if query_terms:
            terms = query_terms
        else:
            preset = str(focus_meta.get("preset") or STUDY_DEFAULT_FOCUS_PRESET)
            preset_keywords = STUDY_FOCUS_PRESETS.get(preset, {}).get("keywords", [])
            terms = self._study_search_tokens(" ".join(preset_keywords))
        seen = set()
        deduped = []
        for term in terms:
            if term in seen:
                continue
            seen.add(term)
            deduped.append(term)
        return deduped

    def _study_section_text(self, section: dict) -> str:
        return self._study_clean_text(
            " ".join(
                [
                    str(section.get("title") or ""),
                    str(section.get("tldr") or ""),
                    " ".join(str(point) for point in section.get("key_points") or []),
                    str(section.get("anchor_text") or ""),
                    " ".join(str(keyword) for keyword in section.get("keywords") or []),
                    str(section.get("section_type") or ""),
                ]
            )
        )

    def _study_cached_summary_bundle(
        self,
        *,
        context: dict,
        language: str,
    ) -> Optional[dict]:
        """Return the newest compatible full-transcript summary for Study."""
        cache_rows = self._load_summary_cache_rows(
            video_id=context["video_id"],
            video=context["video"],
        )
        candidates = []
        for cache_key, entry in cache_rows.items():
            if not str(cache_key).startswith(SUMMARY_CACHE_KEY_PREFIX):
                continue
            if not isinstance(entry, dict):
                continue
            if int(entry.get("version") or 0) != SUMMARY_CACHE_VERSION:
                continue
            if str(entry.get("language") or "").strip().lower() != language:
                continue
            if entry.get("source_fingerprint") != context["source_fingerprint"]:
                continue
            result = entry.get("result")
            summary = result.get("summary") if isinstance(result, dict) else None
            if not isinstance(summary, list) or not summary:
                continue
            candidates.append(
                (
                    str(entry.get("generated_at") or ""),
                    str(cache_key),
                    deepcopy(summary),
                )
            )
        if not candidates:
            return None

        generated_at, cache_key, summary = max(
            candidates,
            key=lambda candidate: (candidate[0], candidate[1]),
        )
        serialized = json.dumps(
            {
                "cache_key": cache_key,
                "generated_at": generated_at,
                "summary": summary,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return {
            "cache_key": cache_key,
            "generated_at": generated_at,
            "fingerprint": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            "summary": summary,
        }

    @staticmethod
    def _study_names_in_text(value: str, names: List[str]) -> List[str]:
        normalized = str(value or "").casefold()
        matches = []
        for name in names:
            clean_name = re.sub(r"\s+", " ", str(name or "")).strip()
            if not clean_name:
                continue
            name_tokens = re.findall(r"[A-Za-z][A-Za-z'’-]+", clean_name)
            aliases = [clean_name]
            if len(name_tokens) >= 2 and len(name_tokens[-1]) >= 4:
                aliases.append(name_tokens[-1])
            if any(
                re.search(rf"\b{re.escape(alias.casefold())}\b", normalized)
                for alias in aliases
            ):
                matches.append(clean_name)
        return list(dict.fromkeys(matches))

    def _study_speaker_attribution(
        self,
        *,
        value: str,
        episode_context: dict,
    ) -> dict:
        participants = episode_context.get("participants_from_title") or []
        matched_names = self._study_names_in_text(value, participants)
        # Deliberately conservative: we only attempt named attribution when a
        # single participant appears in the section. When two or more named
        # people are present the actual speaker is ambiguous (e.g. "Curry
        # explains how LeBron changed the game" names both but only Curry is
        # speaking), so we decline rather than guess. The "Multiple speakers"
        # episode-context label below is reached only for the single-name case
        # that lacks an explicit speech cue.
        if len(matched_names) != 1:
            return {
                "speaker": "Unknown speaker",
                "speaker_role": "",
                "speaker_confidence": "unattributed",
            }

        speaker = matched_names[0]
        speaker_aliases = [re.escape(speaker)]
        speaker_tokens = re.findall(r"[A-Za-z][A-Za-z'’-]+", speaker)
        if len(speaker_tokens) >= 2:
            speaker_aliases.append(re.escape(speaker_tokens[-1]))
        english_speech_verbs = (
            r"explains?|describes?|says?|shares?|recalls?|reflects?|discusses?|"
            r"argues?|notes?|breaks?\s+down|defines?|remembers?|tells?"
        )
        explicit_speech_pattern = re.compile(
            rf"(?:{'|'.join(speaker_aliases)})\b[^.!?]{{0,48}}\b"
            rf"(?:{english_speech_verbs})\b",
            flags=re.IGNORECASE,
        )
        explicit_ja_pattern = re.compile(
            rf"(?:{'|'.join(speaker_aliases)}).{{0,24}}"
            r"(?:話す|語る|説明|述べる|振り返る|明かす|答える)"
        )
        if not explicit_speech_pattern.search(value) and not explicit_ja_pattern.search(
            value
        ):
            if len(participants) > 1 and re.search(
                r"\b(?:conversation|discussion|speakers?|they|interview)\b|"
                r"(?:会話|対談|出演者|一同|二人|三人)",
                value,
                flags=re.IGNORECASE,
            ):
                return {
                    "speaker": "Multiple speakers",
                    "speaker_role": ", ".join(participants),
                    "speaker_confidence": "episode_context",
                }
            return {
                "speaker": "Unknown speaker",
                "speaker_role": "",
                "speaker_confidence": "unattributed",
            }

        primary_subject = str(episode_context.get("primary_subject") or "")
        role_claims = episode_context.get("role_claims_from_intro") or []
        role = "interview subject" if speaker == primary_subject else "participant"
        for claim in role_claims:
            if str(claim.get("name") or "") == speaker and claim.get("role"):
                role = str(claim["role"])
                break
        return {
            "speaker": speaker,
            "speaker_role": role,
            "speaker_confidence": "named_in_section",
        }

    def _study_summary_sections(
        self,
        *,
        context: dict,
        language: str,
        summary_bundle: dict,
    ) -> List[dict]:
        video = context["video"]
        source_rows = video.get("chunks") or context["segments"]
        evidence_rows = self._study_evidence_rows(
            video_id=context["video_id"],
            video=video,
            segments=context["segments"],
            limit=max(1, len(source_rows)),
        )
        episode_context = self._study_episode_context_pack(context=context)
        sections = []
        for idx, item in enumerate(summary_bundle["summary"], start=1):
            if not isinstance(item, dict):
                continue
            start = float(item.get("start", 0.0) or 0.0)
            end = float(item.get("end", start) or start)
            # evidence_rows is guaranteed non-empty here: _study_evidence_rows
            # raises ValueError for a transcript with no readable rows.
            evidence = min(
                evidence_rows,
                key=lambda row: abs(float(row.get("start", 0.0) or 0.0) - start),
            )
            title = self._study_clip_text(item.get("title") or f"Theme {idx}", 140)
            tldr = self._study_clip_text(item.get("tldr") or "", 600)
            anchor_text = self._study_clip_text(
                item.get("anchor_text") or evidence.get("text") or "",
                220,
            )
            key_points = [
                self._study_clip_text(point, 180)
                for point in self._study_sentence_candidates(tldr)[:4]
            ]
            section_text = self._study_clean_text(
                " ".join([title, tldr, anchor_text])
            )
            speaker = self._study_speaker_attribution(
                value=section_text,
                episode_context=episode_context,
            )
            sections.append(
                {
                    "section_id": f"section_{idx}",
                    "rank": int(item.get("rank") or idx),
                    "title": title,
                    "tldr": tldr,
                    "key_points": key_points,
                    "anchor_text": anchor_text,
                    "keywords": self._study_keywords(section_text, limit=8),
                    "section_type": "summary_theme",
                    "confidence": "full_transcript_summary",
                    "start": start,
                    "end": end,
                    "timestamp": self._study_timestamp_label(start),
                    "url": item.get("url") or evidence.get("url") or "",
                    **speaker,
                    "evidence": deepcopy(evidence),
                }
            )
        return sections

    def _study_build_sections(self, *, context: dict, language: str) -> List[dict]:
        video = context["video"]
        source_rows = video.get("chunks") or context["segments"]
        evidence_rows = self._study_evidence_rows(
            video_id=context["video_id"],
            video=video,
            segments=context["segments"],
            limit=max(5, len(source_rows)),
        )
        topics = self._local_topics_from_evidence(
            evidence_rows=evidence_rows,
            language=language,
        )
        episode_context = self._study_episode_context_pack(context=context)
        sections: List[dict] = []
        for idx, topic in enumerate(topics, start=1):
            evidence = deepcopy(topic.get("evidence") or {})
            title = self._study_clip_text(topic.get("title") or f"Section {idx}", 140)
            tldr = self._study_clip_text(topic.get("tldr") or "", 300)
            key_points = [
                self._study_clip_text(point, 180)
                for point in topic.get("key_points") or []
                if self._study_clean_text(point)
            ][:4]
            anchor_text = self._study_clip_text(topic.get("anchor_text") or "", 220)
            section_text = self._study_clean_text(
                " ".join([title, tldr, " ".join(key_points), anchor_text])
            )
            speaker_source_text = section_text
            if str(topic.get("confidence") or "").startswith("estimated"):
                video_title = self._study_clip_text(video.get("title") or "Video", 60)
                primary_subject = self._study_clean_text(
                    episode_context.get("primary_subject") or ""
                )
                ignored_names = {
                    "The",
                    "This",
                    "That",
                    "These",
                    "Those",
                    *re.findall(r"\b[A-Z][A-Za-z'’-]+\b", video_title),
                }
                named_subjects = [
                    name
                    for name in re.findall(
                        r"\b[A-Z][A-Za-z'’-]{2,}\b",
                        " ".join([anchor_text, " ".join(key_points)]),
                    )
                    if name not in ignored_names
                ]
                title_subject = (
                    f"{primary_subject} interview"
                    if primary_subject
                    else (named_subjects[0] if named_subjects else video_title)
                )
                takeaway_source = anchor_text or section_text
                if named_subjects:
                    matching_sentences = [
                        sentence
                        for sentence in self._study_sentence_candidates(
                            " ".join([anchor_text, " ".join(key_points)])
                        )
                        if named_subjects[0] in sentence
                    ]
                    if matching_sentences:
                        takeaway_source = matching_sentences[0]
                takeaway = self._study_clip_text(
                    self._study_takeaway_text(takeaway_source, 82),
                    82,
                )
                title = self._study_clip_text(
                    f"{title_subject}: {takeaway}" if takeaway else title_subject,
                    140,
                )
                section_text = self._study_clean_text(
                    " ".join([title, tldr, " ".join(key_points), anchor_text])
                )
            speaker = self._study_speaker_attribution(
                value=speaker_source_text,
                episode_context=episode_context,
            )
            start = float(topic.get("start", evidence.get("start", 0.0)) or 0.0)
            end = float(topic.get("end", evidence.get("end", start)) or start)
            sections.append(
                {
                    "section_id": f"section_{idx}",
                    "rank": idx,
                    "title": title,
                    "tldr": tldr,
                    "key_points": key_points,
                    "anchor_text": anchor_text,
                    "keywords": self._study_keywords(section_text, limit=8),
                    "section_type": topic.get("section_type", "estimated"),
                    "confidence": topic.get("confidence", "estimated"),
                    "start": start,
                    "end": end,
                    "timestamp": self._study_timestamp_label(start),
                    "url": topic.get("url") or evidence.get("url") or "",
                    **speaker,
                    "evidence": evidence,
                }
            )
        return sections

    def _get_study_sections(self, *, context: dict, language: str) -> dict:
        # Normalize once here so the summary-bundle lookup and the section-cache
        # comparison below both key off the same canonical language string.
        language = str(language or "").strip().lower()
        cache_path = self._study_section_cache_path(context["video_id"])
        cached = self._read_json_file(cache_path)
        summary_bundle = self._study_cached_summary_bundle(
            context=context,
            language=language,
        )
        basis = "summary_cache" if summary_bundle else "deterministic"
        basis_fingerprint = summary_bundle["fingerprint"] if summary_bundle else ""
        if (
            cached
            and cached.get("version") == STUDY_SECTION_CACHE_VERSION
            and cached.get("source_fingerprint") == context["source_fingerprint"]
            and cached.get("language") == language
            and cached.get("basis") == basis
            and cached.get("basis_fingerprint", "") == basis_fingerprint
            and isinstance(cached.get("sections"), list)
        ):
            return {
                "sections": deepcopy(cached["sections"]),
                "cache_status": "hit",
                "cache_version": STUDY_SECTION_CACHE_VERSION,
                "basis": basis,
            }

        sections = (
            self._study_summary_sections(
                context=context,
                language=language,
                summary_bundle=summary_bundle,
            )
            if summary_bundle
            else self._study_build_sections(context=context, language=language)
        )
        payload = {
            "version": STUDY_SECTION_CACHE_VERSION,
            "created_at": now_iso(),
            "video_id": context["video_id"],
            "language": language,
            "source_fingerprint": context["source_fingerprint"],
            "basis": basis,
            "basis_fingerprint": basis_fingerprint,
            "sections": sections,
        }
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = cache_path.with_suffix(".tmp")
            temp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            _chmod_private(temp_path)
            temp_path.replace(cache_path)
            _chmod_private(cache_path)
        except OSError:
            pass
        return {
            "sections": deepcopy(sections),
            "cache_status": "miss",
            "cache_version": STUDY_SECTION_CACHE_VERSION,
            "basis": basis,
        }

    def _study_section_score(self, *, section: dict, focus_meta: dict) -> float:
        query_terms = self._study_search_tokens(focus_meta.get("query", ""))
        preset = str(focus_meta.get("preset") or STUDY_DEFAULT_FOCUS_PRESET)
        preset_keywords = STUDY_FOCUS_PRESETS.get(preset, {}).get("keywords", [])
        preset_terms = self._study_search_tokens(" ".join(preset_keywords))
        if not query_terms and not focus_meta.get("has_focus"):
            return max(0.0, 1.0 - (float(section.get("rank", 1)) * 0.01))
        text = self._study_section_text(section).lower()
        section_tokens = set(self._study_search_tokens(text))
        score = 0.0
        for term in query_terms:
            if term in section_tokens:
                score += 5.0
            elif term and term in text:
                score += 2.5
        preset_weight = 0.5 if query_terms else 2.0
        for term in preset_terms:
            if term in section_tokens:
                score += preset_weight
            elif term and term in text:
                score += preset_weight / 2
        section_type = str(section.get("section_type") or "").lower()
        if preset == "characters" and section_type == "character":
            score += 3.0
        if preset == "timeline" and section_type in {"intro", "closing"}:
            score += 0.8
        if preset == "discussion" and section_type in {"character", "performance"}:
            score += 0.8
        return round(score, 3)

    def _study_query_match_count(self, *, section: dict, focus_meta: dict) -> int:
        query_terms = self._study_search_tokens(focus_meta.get("query", ""))
        if not query_terms:
            return 0
        text = self._study_section_text(section).lower()
        section_tokens = set(self._study_search_tokens(text))
        return sum(1 for term in query_terms if term in section_tokens or term in text)

    def _study_select_focus_sections(
        self,
        *,
        sections: List[dict],
        focus_meta: dict,
        limit: int,
    ) -> List[dict]:
        clean_sections = [section for section in sections if section.get("title")]
        if not clean_sections:
            return []
        safe_limit = max(1, min(int(limit or 5), len(clean_sections)))
        scored = []
        for section in clean_sections:
            row = deepcopy(section)
            row["focus_score"] = self._study_section_score(
                section=section,
                focus_meta=focus_meta,
            )
            row["query_match_count"] = self._study_query_match_count(
                section=section,
                focus_meta=focus_meta,
            )
            scored.append(row)
        if focus_meta.get("has_focus"):
            ranked = sorted(
                scored,
                key=lambda row: (-float(row.get("focus_score", 0.0)), int(row.get("rank", 999))),
            )
            query_terms = self._study_search_tokens(focus_meta.get("query", ""))
            if query_terms and focus_meta.get("scope") == "focused_sections":
                query_ranked = [
                    row
                    for row in ranked
                    if int(row.get("query_match_count", 0)) >= 1
                ]
                if query_ranked:
                    return sorted(
                        query_ranked,
                        key=lambda row: (
                            -int(row.get("query_match_count", 0)),
                            -float(row.get("focus_score", 0.0)),
                            int(row.get("rank", 999)),
                        ),
                    )[:safe_limit]
            if float(ranked[0].get("focus_score", 0.0)) > 0:
                return ranked[:safe_limit]
        return sorted(scored, key=lambda row: int(row.get("rank", 999)))[:safe_limit]

    def _study_evidence_rows_from_sections(
        self,
        *,
        sections: List[dict],
        max_rows: int,
        language: str,
        video_id: str,
        video_title: str,
    ) -> List[dict]:
        rows: List[dict] = []
        safe_limit = max(1, int(max_rows or STUDY_DEFAULT_CARD_COUNT))
        section_concepts = []
        for section in sections:
            base_evidence = deepcopy(section.get("evidence") or {})
            concepts = [
                section.get("tldr", ""),
                *(section.get("key_points") or []),
                section.get("anchor_text", ""),
            ]
            cleaned_concepts = [
                self._study_clean_text(point)
                for point in concepts
                if self._study_clean_text(point)
            ]
            if cleaned_concepts:
                section_concepts.append((section, base_evidence, cleaned_concepts))

        max_concepts = max((len(item[2]) for item in section_concepts), default=0)
        for point_idx in range(max_concepts):
            for section, base_evidence, concepts in section_concepts:
                if point_idx >= len(concepts):
                    continue
                clean_point = concepts[point_idx]
                text = self._study_clean_text(f"{section.get('title')}: {clean_point}")
                start = float(
                    section.get("start", base_evidence.get("start", 0.0)) or 0.0
                )
                end = float(
                    section.get("end", base_evidence.get("end", start)) or start
                )
                rows.append(
                    {
                        "evidence_id": f"{section.get('section_id')}_point_{point_idx + 1}",
                        "video_id": video_id,
                        "video_title": video_title,
                        "language": language,
                        "source_type": "study_section",
                        "section_id": section.get("section_id"),
                        "section_rank": section.get("rank"),
                        "section_title": section.get("title"),
                        "speaker": section.get("speaker") or "Unknown speaker",
                        "speaker_role": section.get("speaker_role") or "",
                        "speaker_confidence": section.get("speaker_confidence")
                        or "unattributed",
                        "start": start,
                        "end": end,
                        "timestamp": self._study_timestamp_label(start),
                        "url": section.get("url")
                        or base_evidence.get("url")
                        or timestamp_url(self._library_source(video_id), start),
                        "text": text,
                        "source_label": "study_section",
                        "base_evidence_id": base_evidence.get("evidence_id"),
                    }
                )
                if len(rows) >= safe_limit:
                    return rows
        if rows and len(rows) < safe_limit:
            base_rows = deepcopy(rows)
            review_round = 2
            while len(rows) < safe_limit:
                for base_row in base_rows:
                    row = deepcopy(base_row)
                    # Reuse the same timestamped evidence for spaced review cards while
                    # keeping ids unique for card-level tracking and quality checks.
                    row["evidence_id"] = f"{base_row['evidence_id']}_review_{review_round}"
                    rows.append(row)
                    if len(rows) >= safe_limit:
                        return rows
                review_round += 1
        return rows

    def _study_section_preview(self, section: dict) -> dict:
        return {
            "section_id": section.get("section_id"),
            "rank": section.get("rank"),
            "title": section.get("title"),
            "tldr": section.get("tldr"),
            "key_points": section.get("key_points", [])[:3],
            "start": section.get("start"),
            "end": section.get("end"),
            "timestamp": section.get("timestamp")
            or self._study_timestamp_label(section.get("start", 0.0)),
            "url": section.get("url"),
            "section_type": section.get("section_type"),
            "confidence": section.get("confidence"),
            "speaker": section.get("speaker") or "Unknown speaker",
            "speaker_role": section.get("speaker_role") or "",
            "speaker_confidence": section.get("speaker_confidence")
            or "unattributed",
            "focus_score": section.get("focus_score"),
        }

    def _study_evidence_pack(
        self,
        *,
        section_bundle: dict,
        selected_sections: List[dict],
        evidence_rows: List[dict],
    ) -> dict:
        return {
            "basis": section_bundle.get("basis", "deterministic"),
            "cache_status": section_bundle.get("cache_status", "miss"),
            "cache_version": section_bundle.get("cache_version", STUDY_SECTION_CACHE_VERSION),
            "section_count": len(section_bundle.get("sections") or []),
            "selected_section_count": len(selected_sections),
            "evidence_row_count": len(evidence_rows),
            "selected_sections": [
                self._study_section_preview(section) for section in selected_sections
            ],
        }

    @staticmethod
    def _study_sentence_candidates(value: str) -> List[str]:
        text = re.sub(r"\s+", " ", str(value or "")).strip()
        if not text:
            return []
        parts = re.split(r"[。.!?！？]\s*|\n+", text)
        fillers = {
            "はい",
            "うん",
            "ええ",
            "ああ",
            "そう",
            "そうですね",
            "えっと",
            "あの",
            "わあ",
            "へえ",
            "ほう",
        }
        candidates = []
        for raw in parts:
            item = re.sub(r"\s+", " ", raw).strip(" 、,")
            if not item:
                continue
            compact = re.sub(r"[、,\s]+", "", item)
            if compact in fillers:
                continue
            if len(compact) < 12:
                continue
            candidates.append(item)
        if candidates:
            return candidates
        clipped = text[:260].rsplit(" ", 1)[0].strip()
        return [clipped or text[:260].strip()]

    @classmethod
    def _study_takeaway_text(cls, value: str, limit: int = 180) -> str:
        candidates = cls._study_sentence_candidates(value)
        if not candidates:
            return ""
        selected = candidates[0]
        if len(selected) < 70 and len(candidates) > 1:
            selected = f"{selected}. {candidates[1]}"
        return cls._study_clip_text(selected, limit)

    @staticmethod
    def _study_keywords(value: str, limit: int = 3) -> List[str]:
        text = str(value or "")
        raw_tokens = re.findall(
            r"[A-Za-z][A-Za-z0-9'_-]{2,}|[ァ-ヴー]{2,12}|[一-龥]{2,8}",
            text,
        )
        stopwords = {
            "これ",
            "それ",
            "ここ",
            "ところ",
            "なんか",
            "ちょっと",
            "本当に",
            "本当",
            "皆さん",
            "みたい",
            "いう",
            "こと",
            "もの",
            "よう",
            "はい",
            "うん",
            "そう",
            "あの",
            "です",
            "ます",
            "あります",
            "しました",
            "think",
            "thing",
            "things",
            "video",
            "around",
            "transcript",
            "the",
            "and",
            "for",
            "from",
            "with",
            "that",
            "this",
            "are",
            "was",
            "were",
            "will",
            "should",
            "into",
            "while",
            "when",
            "how",
            "why",
            "what",
            "who",
            "which",
            "section",
            "moment",
            "learners",
            "study",
            "review",
        }
        counts = Counter()
        order: Dict[str, int] = {}
        for token in raw_tokens:
            cleaned = token.strip("-_、。,.!?！？")
            lowered = cleaned.lower()
            if not cleaned or lowered in stopwords:
                continue
            if len(cleaned) > 18:
                continue
            if cleaned not in order:
                order[cleaned] = len(order)
            counts[cleaned] += 1
        ranked = sorted(counts, key=lambda item: (-counts[item], order[item]))
        return ranked[:limit]

    @staticmethod
    def _study_focus_label(keywords: List[str], *, is_ja: bool) -> str:
        if keywords:
            separator = "・" if is_ja else " / "
            return separator.join(keywords[:3])
        return "この場面" if is_ja else "this moment"

    def _study_local_question(
        self,
        *,
        card_type: str,
        focus: str,
        timestamp: str,
        is_ja: bool,
        source_language: str,
        occurrence: int = 0,
    ) -> str:
        english_variant = ["", "additional ", "follow-up ", "another ", "review "]
        japanese_variant = ["", "追加で", "別の", "もう一つ", "復習として"]
        en_extra = english_variant[min(max(0, occurrence), len(english_variant) - 1)]
        ja_extra = japanese_variant[min(max(0, occurrence), len(japanese_variant) - 1)]
        if is_ja:
            templates = {
                "recall": f"{ja_extra}{focus}について何を覚えるべきですか？",
                "concept": f"{ja_extra}{focus}の話から読み取れる考え方は何ですか？",
                "detail": f"{ja_extra}{focus}について具体的に語られたことは何ですか？",
                "application": f"{ja_extra}{focus}について、後で誰かにどう説明できますか？",
            }
            return templates.get(card_type, templates["recall"])
        if source_language != "en":
            templates = {
                "recall": f"What {en_extra}point should you remember about {focus}?",
                "concept": f"What {en_extra}idea about {focus} should a learner connect?",
                "detail": f"What {en_extra}concrete detail is mentioned about {focus}?",
                "application": f"How would you explain the {en_extra}point about {focus} after replaying the source?",
            }
            return templates.get(card_type, templates["recall"])
        templates = {
            "recall": f"What {en_extra}point should you remember about {focus}?",
            "concept": f"What {en_extra}larger idea does this develop about {focus}?",
            "detail": f"What {en_extra}concrete detail is mentioned about {focus}?",
            "application": f"How would you explain the {en_extra}point about {focus} to someone else?",
        }
        return templates.get(card_type, templates["recall"])

    @staticmethod
    def _study_learning_objective(
        *,
        focus: str,
        timestamp: str,
        card_type: str,
        is_ja: bool,
    ) -> str:
        if is_ja:
            labels = {
                "recall": "要点を思い出す",
                "concept": "考え方をつなげる",
                "detail": "具体的な発言を確認する",
                "application": "自分の言葉で説明する",
            }
            return f"{focus}について、{labels.get(card_type, '要点を思い出す')}。"
        labels = {
            "recall": "Recall the main point",
            "concept": "Connect the idea",
            "detail": "Identify the concrete detail",
            "application": "Explain it in your own words",
        }
        return f"{labels.get(card_type, 'Recall the main point')} about {focus}."

    @staticmethod
    def _study_why_it_matters(*, card_type: str, is_ja: bool) -> str:
        if is_ja:
            values = {
                "recall": "長い文字起こしを、あとで思い出せる1つの要点に絞ります。",
                "concept": "会話の細部を、動画全体のテーマと結びつけます。",
                "detail": "聞き流しやすい具体的な発言を確認できます。",
                "application": "内容を見返すだけでなく、自分の言葉で説明する練習になります。",
            }
            return values.get(card_type, values["recall"])
        values = {
            "recall": "It narrows a long transcript window into one thing to remember.",
            "concept": "It connects a transcript detail to the broader idea of the video.",
            "detail": "It catches a concrete moment that is easy to miss while listening.",
            "application": "It pushes the learner to explain the moment, not just reread it.",
        }
        return values.get(card_type, values["recall"])

    def _local_flashcards_from_evidence(
        self,
        *,
        evidence_rows: List[dict],
        card_count: int,
        language: str,
        difficulty: str,
    ) -> List[dict]:
        safe_count = max(
            STUDY_CARD_COUNT_MIN,
            min(int(card_count or STUDY_DEFAULT_CARD_COUNT), STUDY_CARD_COUNT_MAX),
        )
        selected = evidence_rows[:safe_count]
        cards: List[dict] = []
        is_ja = str(language or "").strip().lower() == "ja"
        difficulty_tag = self._study_clean_text(difficulty or "balanced").lower()

        for idx, row in enumerate(selected, start=1):
            cue = self._study_clip_text(row["text"], 180)
            source_language = str(row.get("language") or "").strip().lower()
            card_type = STUDY_CARD_TYPES[(idx - 1) % len(STUDY_CARD_TYPES)]
            keywords = self._study_keywords(row["text"], limit=3)
            focus_keywords = (
                keywords[:2] if not is_ja and source_language != "en" else keywords
            )
            focus = self._study_focus_label(focus_keywords, is_ja=is_ja)
            takeaway_limit = 120 if not is_ja and source_language != "en" else 150
            takeaway = self._study_takeaway_text(row["text"], limit=takeaway_limit)
            timestamp = row["timestamp"]
            question = self._study_local_question(
                card_type=card_type,
                focus=focus,
                timestamp=timestamp,
                is_ja=is_ja,
                source_language=source_language,
                occurrence=(idx - 1) // len(STUDY_CARD_TYPES),
            )
            learning_objective = self._study_learning_objective(
                focus=focus,
                timestamp=timestamp,
                card_type=card_type,
                is_ja=is_ja,
            )
            why_it_matters = self._study_why_it_matters(
                card_type=card_type,
                is_ja=is_ja,
            )
            if is_ja:
                answer = takeaway
                explanation = (
                    "タイムスタンプ付き根拠から、復習しやすい短い要点に圧縮しました。"
                    "ニュアンスは動画の該当箇所で確認できます。"
                )
                tags = ["文字起こし", card_type, difficulty_tag]
                language_note = ""
            else:
                if source_language and source_language != "en":
                    answer = f"Source-language takeaway: {takeaway}"
                    language_note = (
                        "Local fallback preserves source-language wording. "
                        "Use a configured LLM provider for translated answers."
                    )
                else:
                    answer = takeaway
                    language_note = ""
                explanation = (
                    "This card compresses timestamped evidence into a learner-sized "
                    "recall target. Replay the source for tone and nuance."
                )
                tags = ["transcript", card_type, difficulty_tag]

            cards.append(
                {
                    "card_type": card_type,
                    "question": question,
                    "answer": answer,
                    "explanation": explanation,
                    "learning_objective": learning_objective,
                    "why_it_matters": why_it_matters,
                    "language_note": language_note,
                    "source_cue": cue,
                    "speaker": row.get("speaker") or "Unknown speaker",
                    "speaker_role": row.get("speaker_role") or "",
                    "speaker_confidence": row.get("speaker_confidence")
                    or "unattributed",
                    "tags": [tag for tag in tags if tag],
                    "evidence": deepcopy(row),
                    "retrieved_chunk_ids": [row["evidence_id"]],
                    "retrieval_mode": (
                        "study_section_focus"
                        if row.get("source_type") == "study_section"
                        else "transcript_learning_card"
                    ),
                }
            )
        return cards

    def _normalize_study_cards(
        self,
        *,
        raw_cards: Any,
        evidence_rows: List[dict],
        card_count: int,
        language: str,
        difficulty: str,
    ) -> List[dict]:
        if isinstance(raw_cards, dict):
            raw_cards = raw_cards.get("cards") or []
        if not isinstance(raw_cards, list):
            raw_cards = []

        evidence_by_id = {row["evidence_id"]: row for row in evidence_rows}
        fallback_cards = self._local_flashcards_from_evidence(
            evidence_rows=evidence_rows,
            card_count=card_count,
            language=language,
            difficulty=difficulty,
        )
        normalized: List[dict] = []

        for idx, raw in enumerate(raw_cards[:card_count]):
            if not isinstance(raw, dict):
                continue
            fallback = fallback_cards[idx % len(fallback_cards)]
            evidence_id = str(raw.get("evidence_id") or "").strip()
            evidence = evidence_by_id.get(evidence_id) or fallback["evidence"]
            source_cue = self._study_clip_text(
                raw.get("source_cue") or raw.get("source") or evidence["text"], 180
            )
            tags = raw.get("tags")
            if not isinstance(tags, list):
                tags = []
            raw_card_type = self._study_clean_text(raw.get("card_type")).lower()
            if raw_card_type not in STUDY_CARD_TYPES:
                raw_card_type = fallback["card_type"]
            question = self._study_clip_text(
                raw.get("question") or fallback["question"], 220
            )
            answer = self._study_clip_text(raw.get("answer") or fallback["answer"], 320)
            explanation = self._study_clip_text(
                raw.get("explanation") or fallback["explanation"], 260
            )
            learning_objective = self._study_clip_text(
                raw.get("learning_objective") or fallback["learning_objective"], 220
            )
            why_it_matters = self._study_clip_text(
                raw.get("why_it_matters") or fallback["why_it_matters"], 220
            )
            language_note = self._study_clip_text(
                raw.get("language_note") or fallback.get("language_note", ""), 180
            )
            speaker = self._study_clip_text(
                evidence.get("speaker") or fallback.get("speaker") or "Unknown speaker",
                100,
            )
            speaker_role = self._study_clip_text(
                evidence.get("speaker_role") or fallback.get("speaker_role") or "",
                100,
            )
            speaker_confidence = self._study_clean_text(
                evidence.get("speaker_confidence")
                or fallback.get("speaker_confidence")
                or "unattributed"
            )
            normalized.append(
                {
                    "card_type": raw_card_type,
                    "question": question,
                    "answer": answer,
                    "explanation": explanation,
                    "learning_objective": learning_objective,
                    "why_it_matters": why_it_matters,
                    "language_note": language_note,
                    "source_cue": source_cue,
                    "speaker": speaker,
                    "speaker_role": speaker_role,
                    "speaker_confidence": speaker_confidence,
                    "tags": [
                        self._study_clean_text(tag)
                        for tag in tags
                        if self._study_clean_text(tag)
                    ][:6]
                    or fallback["tags"],
                    "evidence": deepcopy(evidence),
                    "retrieved_chunk_ids": [
                        str(raw.get("evidence_id") or evidence["evidence_id"])
                    ],
                    "retrieval_mode": (
                        "study_section_focus"
                        if evidence.get("source_type") == "study_section"
                        else "transcript_learning_card"
                    ),
                }
            )

        if len(normalized) < max(1, min(card_count, len(fallback_cards))):
            normalized = fallback_cards
        return normalized[:card_count]

    def _llm_flashcards_from_evidence(
        self,
        *,
        evidence_rows: List[dict],
        card_count: int,
        language: str,
        difficulty: str,
        provider: str,
        model: Optional[str],
        focus_meta: dict,
        model_profile: str,
        episode_context: dict,
    ) -> dict:
        evidence_payload = [
            {
                "evidence_id": row["evidence_id"],
                "video_title": row.get("video_title"),
                "timestamp": row["timestamp"],
                "section_title": row.get("section_title"),
                "speaker": row.get("speaker") or "Unknown speaker",
                "speaker_role": row.get("speaker_role") or "",
                "speaker_confidence": row.get("speaker_confidence")
                or "unattributed",
                "text": self._study_clip_text(row["text"], 900),
            }
            for row in evidence_rows
        ]
        language_rule = (
            "Write every field in Japanese."
            if str(language or "").strip().lower() == "ja"
            else "Write every field in English."
        )
        if focus_meta.get("has_focus"):
            focus_rule = (
                f"Learner focus: {focus_meta.get('query') or focus_meta.get('preset_label')}. "
                f"Preset: {focus_meta.get('preset_label')}. "
                "Generate cards that match this focus. If one evidence item is only weakly "
                "related, say that briefly in language_note."
            )
        else:
            focus_rule = (
                "Learner focus: whole-video coverage. Cover the selected sections without "
                "over-indexing on a single timestamp."
            )
        system_prompt = (
            "You generate high-quality study flashcards from timestamped transcript evidence. "
            "Every card must be answerable from one listed evidence item, but must not be "
            "a raw transcript dump. Questions should be specific, answers should be concise, "
            "and each card should make the learner's job obvious. "
            "Return strict JSON only."
        )
        user_message = (
            f"{language_rule}\n"
            f"{focus_rule}\n"
            f"Generate exactly {card_count} flashcards at {difficulty or 'balanced'} difficulty.\n"
            "Mix card_type values across recall, concept, detail, and application.\n"
            "Do not ask generic timestamp-only questions like 'What key point should you remember?'.\n"
            "Do not include timestamps, time ranges, or phrases like 'around 3:18' in questions. "
            "Timestamps belong only to the evidence/source fields.\n"
            "Each question must name the idea, person, event, term, or theme being tested.\n"
            "Keep answers to 1-2 short sentences. Paraphrase the evidence instead of pasting it.\n"
            "If the transcript is in a different language from the requested output language, translate "
            "the answer while preserving names and important source terms.\n"
            "Use the supplied speaker fields as attribution evidence. Never infer a speaker from "
            "first-person wording, turn order, or general knowledge. Keep 'Unknown speaker' when "
            "the evidence is unattributed.\n"
            "Each card must include card_type, question, answer, explanation, learning_objective, "
            "why_it_matters, source_cue, speaker, speaker_role, speaker_confidence, tags, and evidence_id.\n"
            "Use this JSON shape: {\"cards\":[{\"question\":\"...\",\"answer\":\"...\","
            "\"card_type\":\"recall\",\"explanation\":\"...\",\"learning_objective\":\"...\","
            "\"why_it_matters\":\"...\",\"source_cue\":\"...\",\"speaker\":\"Unknown speaker\","
            "\"speaker_role\":\"\",\"speaker_confidence\":\"unattributed\",\"tags\":[\"...\"],"
            "\"evidence_id\":\"chunk_1\"}]}.\n\n"
            f"Episode context:\n{json.dumps(episode_context, ensure_ascii=False, indent=2)}\n\n"
            f"Evidence:\n{json.dumps(evidence_payload, ensure_ascii=False, indent=2)}"
        )
        profile = STUDY_MODEL_PROFILES.get(
            self._normalize_study_model_profile(model_profile),
            STUDY_MODEL_PROFILES["balanced"],
        )
        max_tokens = int(profile.get("max_tokens", 2200))
        if provider == "sakana":
            max_tokens = max(max_tokens, SAKANA_STUDY_MIN_MAX_TOKENS)
        llm = self._llm_text_response(
            provider=provider,
            system_prompt=system_prompt,
            user_message=user_message,
            max_tokens=max_tokens,
            temperature=0.25,
            model=model,
        )
        parsed = _extract_json_payload(llm["text"])
        cards = self._normalize_study_cards(
            raw_cards=parsed,
            evidence_rows=evidence_rows,
            card_count=card_count,
            language=language,
            difficulty=difficulty,
        )
        return {"cards": cards, "provider": provider, "model": llm["model"]}

    def generate_study_flashcards(
        self,
        *,
        video_id: str,
        language: str,
        provider: str,
        model: Optional[str],
        card_count: int,
        difficulty: str,
        focus: str = "",
        focus_preset: str = STUDY_DEFAULT_FOCUS_PRESET,
        scope: str = "whole_video",
        model_profile: str = "balanced",
    ) -> dict:
        safe_count = max(
            STUDY_CARD_COUNT_MIN,
            min(int(card_count or STUDY_DEFAULT_CARD_COUNT), STUDY_CARD_COUNT_MAX),
        )
        context = self._resolve_study_context(video_id)
        video = context["video"]
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        scoped_language = str(language or video.get("language") or "en").strip().lower()
        if scoped_language not in SUMMARY_LANGUAGES:
            scoped_language = "en"
        focus_meta = self._study_focus_metadata(
            focus=focus,
            focus_preset=focus_preset,
            scope=scope,
            model_profile=model_profile,
        )
        profile = STUDY_MODEL_PROFILES[focus_meta["model_profile"]]
        section_bundle = self._get_study_sections(
            context=context,
            language=scoped_language,
        )
        episode_context = self._study_episode_context_pack(context=context)
        section_limit = 3 if focus_meta["scope"] == "focused_sections" else 5
        selected_sections = self._study_select_focus_sections(
            sections=section_bundle.get("sections") or [],
            focus_meta=focus_meta,
            limit=section_limit,
        )
        evidence_rows = self._study_evidence_rows_from_sections(
            sections=selected_sections,
            max_rows=max(safe_count, int(profile.get("max_evidence_rows", safe_count))),
            language=scoped_language,
            video_id=context["video_id"],
            video_title=video.get("title", f"Video {context['video_id']}"),
        )
        if not evidence_rows:
            evidence_rows = self._study_evidence_rows(
                video_id=context["video_id"],
                video=video,
                segments=context["segments"],
                limit=safe_count,
            )
        fallback_reason = None
        resolved_request_model = self._study_model_for_profile(
            provider=scoped_provider,
            requested_model=model,
            model_profile=focus_meta["model_profile"],
        )
        if self._study_provider_available(scoped_provider):
            try:
                generated = self._llm_flashcards_from_evidence(
                    evidence_rows=evidence_rows,
                    card_count=safe_count,
                    language=scoped_language,
                    difficulty=difficulty,
                    provider=scoped_provider,
                    model=resolved_request_model,
                    focus_meta=focus_meta,
                    model_profile=focus_meta["model_profile"],
                    episode_context=episode_context,
                )
                cards = generated["cards"]
                resolved_provider = generated["provider"]
                resolved_model = generated["model"]
                generation_mode = "llm"
            except Exception as exc:
                fallback_reason = str(exc)
                cards = self._local_flashcards_from_evidence(
                    evidence_rows=evidence_rows,
                    card_count=safe_count,
                    language=scoped_language,
                    difficulty=difficulty,
                )
                resolved_provider = "local"
                resolved_model = "deterministic-learning-cards"
                generation_mode = "local_fallback"
        else:
            fallback_reason = f"{scoped_provider} provider credentials are not configured"
            cards = self._local_flashcards_from_evidence(
                evidence_rows=evidence_rows,
                card_count=safe_count,
                language=scoped_language,
                difficulty=difficulty,
            )
            resolved_provider = "local"
            resolved_model = "deterministic-learning-cards"
            generation_mode = "local_fallback"

        return {
            "mode": "flashcards",
            "video_id": context["video_id"],
            "video_title": video.get("title", f"Video {context['video_id']}"),
            "language": scoped_language,
            "provider": resolved_provider,
            "model": resolved_model,
            "generation_mode": generation_mode,
            "fallback_reason": fallback_reason,
            "source": {
                "basis": "transcript",
                "source_fingerprint": context["source_fingerprint"],
                "segment_count": len(context["segments"]),
                "chunk_count": len(video.get("chunks", [])),
                "full_transcript_backfilled": context["full_transcript_backfilled"],
            },
            "focus": focus_meta,
            "evidence_pack": self._study_evidence_pack(
                section_bundle=section_bundle,
                selected_sections=selected_sections,
                evidence_rows=evidence_rows,
            ),
            "deck": {
                "title": f"{video.get('title', context['video_id'])} Study Deck",
                "difficulty": difficulty or "balanced",
                "card_count": len(cards),
                "cards": cards,
            },
        }

    def _local_topics_from_evidence(
        self,
        *,
        evidence_rows: List[dict],
        language: str,
    ) -> List[dict]:
        is_ja = str(language or "").strip().lower() == "ja"
        groups = self._study_topic_groups(evidence_rows, topic_count=5)
        topics = []
        for idx, group in enumerate(groups, start=1):
            if not group:
                continue
            first = group[0]
            last = group[-1]
            combined_text = self._study_clean_text(
                " ".join(row.get("text", "") for row in group)
            )
            profile = self._study_topic_profile(
                combined_text,
                rank=idx,
                language=language,
            )
            key_points = [
                self._study_clip_text(point, 120)
                for point in self._study_sentence_candidates(combined_text)[:3]
            ]
            anchor_text = self._study_clip_text(
                self._study_takeaway_text(combined_text, 180) or combined_text,
                180,
            )
            if is_ja:
                tldr = profile["summary"]
            else:
                tldr = profile["summary"]
                if first.get("language") != "en" and profile.get("source") == "keywords":
                    tldr = (
                        f"{tldr} Source-language cue: "
                        f"{self._study_clip_text(anchor_text, 120)}"
                    )
            topics.append(
                {
                    "rank": idx,
                    "title": profile["title"],
                    "tldr": tldr,
                    "key_points": key_points,
                    "anchor_text": anchor_text,
                    "start": first["start"],
                    "end": last["end"],
                    "url": first["url"],
                    "section_type": profile["section_type"],
                    "confidence": profile["confidence"],
                    "evidence": {
                        **deepcopy(first),
                        "end": last["end"],
                        "text": anchor_text,
                        "source_label": "topic_section",
                    },
                }
            )
        return topics

    def _study_topics_from_sections(self, *, sections: List[dict]) -> List[dict]:
        topics: List[dict] = []
        for idx, section in enumerate(sections, start=1):
            evidence = deepcopy(section.get("evidence") or {})
            raw_start = section.get("start", evidence.get("start", 0.0))
            start = float(raw_start if raw_start is not None else 0.0)
            raw_end = section.get("end", evidence.get("end", start))
            end = float(raw_end if raw_end is not None else start)
            topics.append(
                {
                    "rank": idx,
                    "title": section.get("title") or f"Section {idx}",
                    "tldr": section.get("tldr") or "",
                    "key_points": section.get("key_points") or [],
                    "anchor_text": section.get("anchor_text") or "",
                    "start": start,
                    "end": end,
                    "url": section.get("url") or evidence.get("url") or "",
                    "section_type": section.get("section_type", "estimated"),
                    "confidence": section.get("confidence", "estimated"),
                    "focus_score": section.get("focus_score"),
                    "evidence": {
                        **evidence,
                        "source_type": "study_section",
                        "section_id": section.get("section_id"),
                        "section_rank": section.get("rank"),
                        "section_title": section.get("title"),
                        "start": start,
                        "end": end,
                        "timestamp": self._study_timestamp_label(start),
                        "url": section.get("url") or evidence.get("url") or "",
                        "text": section.get("anchor_text") or section.get("tldr") or "",
                        "source_label": "study_section",
                    },
                }
            )
        return topics

    def _study_episode_context_pack(self, *, context: dict) -> dict:
        video = context.get("video") or {}
        title = self._study_clean_text(video.get("title") or "")
        cast_names = []
        cast_match = re.search(r"出演[:：](.+)", title)
        if cast_match:
            cast_names = [
                self._study_clean_text(name)
                for name in re.split(r"[、,／/]", cast_match.group(1))
                if self._study_clean_text(name)
            ][:8]

        primary_subject = ""
        interview_match = re.search(
            r"\b(?:The\s+)?(.+?)\s+Interview\b",
            title,
            flags=re.IGNORECASE,
        )
        if interview_match:
            primary_subject = self._study_clean_text(interview_match.group(1))
            primary_subject = re.sub(
                r"^(?:an?|the)\s+",
                "",
                primary_subject,
                flags=re.IGNORECASE,
            )
            primary_subject = self._study_clip_text(primary_subject, 80)

        participants = list(cast_names)
        if primary_subject:
            participants.insert(0, primary_subject)
        for title_part in re.split(r"[|｜]", title)[1:]:
            for candidate in re.split(
                r"\s+(?:and|with|&)\s+|[,、／/]",
                title_part,
            ):
                candidate = self._study_clean_text(candidate)
                if candidate.isupper():
                    continue
                if candidate.casefold() in STUDY_SHOW_BRAND_STOPWORDS:
                    continue
                if not re.fullmatch(
                    r"[A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3}",
                    candidate,
                ):
                    continue
                participants.append(candidate)
        participants = list(dict.fromkeys(participants))[:12]

        intro_text = self._study_clean_text(
            " ".join(
                str(row.get("text") or row.get("raw_text") or "")
                for row in (context.get("segments") or [])[:30]
            )
        )
        role_claims = []
        for match in re.finditer(
            r"([ぁ-んァ-ヴー一-龥A-Za-z0-9・ー]{2,20})役の"
            r"([ぁ-んァ-ヴー一-龥A-Za-z・ー﨑]{2,16})",
            intro_text,
        ):
            role = self._study_clean_text(match.group(1))
            name = self._study_clean_text(match.group(2))
            if not role or not name:
                continue
            claim = {"name": name, "role": role, "confidence": "intro_text"}
            if claim not in role_claims:
                role_claims.append(claim)
        return {
            "video_title": title,
            "video_url": video.get("url") or "",
            "cast_names_from_title": cast_names,
            "primary_subject": primary_subject,
            "participants_from_title": participants,
            "role_claims_from_intro": role_claims[:8],
            "intro_excerpt": self._study_clip_text(intro_text, 700),
        }

    def _study_topic_source_rows(
        self,
        *,
        context: dict,
        topic: dict,
        limit: int = 5,
    ) -> List[dict]:
        video = context.get("video") or {}
        rows = video.get("chunks") or context.get("segments") or []
        topic_start = float(topic.get("start", 0.0) or 0.0)
        topic_end = float(topic.get("end", topic_start) or topic_start)
        source = normalize_source(context.get("video_id"), video.get("source"))
        matches = []
        for index, row in enumerate(rows):
            start = float(row.get("start", 0.0) or 0.0)
            end = float(row.get("end", start) or start)
            if end < topic_start or start > topic_end:
                continue
            text = self._study_clean_text(
                row.get("raw_text") or row.get("text") or row.get("embed_text") or ""
            )
            if not text:
                continue
            matches.append(
                {
                    "chunk_index": row.get("chunk_index", index),
                    "timestamp": self._study_timestamp_label(start),
                    "start": start,
                    "end": end,
                    "text": self._study_clip_text(text, 900),
                    "url": timestamp_url(source, start) if source["video_id"] else "",
                }
            )
        if len(matches) <= limit:
            return matches
        selected_indexes = sorted(
            {
                0,
                len(matches) - 1,
                *[
                    round(idx * (len(matches) - 1) / max(1, limit - 1))
                    for idx in range(1, limit - 1)
                ],
            }
        )
        return [matches[index] for index in selected_indexes[:limit]]

    def _normalize_explained_study_topic(
        self,
        *,
        raw_topic: dict,
        base_topic: dict,
    ) -> dict:
        raw = raw_topic if isinstance(raw_topic, dict) else {}
        topic = deepcopy(base_topic)
        source_moments = []
        for row in raw.get("source_moments") or []:
            if not isinstance(row, dict):
                continue
            quote = self._study_clip_text(row.get("quote") or "", 360)
            explanation = self._study_clip_text(row.get("explanation") or "", 420)
            if not quote and not explanation:
                continue
            source_moments.append(
                {
                    "timestamp": self._study_clip_text(row.get("timestamp") or "", 24),
                    "speaker": self._study_clip_text(row.get("speaker") or "", 80),
                    "quote": quote,
                    "translation": self._study_clip_text(
                        row.get("translation") or "",
                        360,
                    ),
                    "explanation": explanation,
                }
            )
        who_is_speaking = []
        for row in raw.get("who_is_speaking") or []:
            if not isinstance(row, dict):
                continue
            name = self._study_clip_text(row.get("name") or "", 80)
            role = self._study_clip_text(row.get("role") or "", 120)
            if not name and not role:
                continue
            who_is_speaking.append(
                {
                    "name": name or "Unknown speaker",
                    "role": role,
                    "confidence": self._study_clip_text(
                        row.get("confidence") or "evidence_based",
                        80,
                    ),
                    "evidence": self._study_clip_text(row.get("evidence") or "", 180),
                }
            )
        topic.update(
            {
                "title": self._study_clip_text(
                    raw.get("title") or topic.get("title"),
                    140,
                ),
                "tldr": self._study_clip_text(
                    raw.get("tldr") or topic.get("tldr"),
                    360,
                ),
                "topic_detail_level": "explain",
                "who_is_speaking": who_is_speaking[:5],
                "what_they_talked_about": self._study_clip_text(
                    raw.get("what_they_talked_about") or "",
                    900,
                ),
                "source_moments": source_moments[:4],
                "key_takeaways": [
                    self._study_clip_text(point, 180)
                    for point in raw.get("key_takeaways") or []
                    if self._study_clean_text(point)
                ][:5],
                "learning_context": self._study_clip_text(
                    raw.get("learning_context") or "",
                    600,
                ),
                "review_questions": [
                    self._study_clip_text(point, 180)
                    for point in raw.get("review_questions") or []
                    if self._study_clean_text(point)
                ][:3],
                "people_or_terms": [
                    self._study_clip_text(point, 80)
                    for point in raw.get("people_or_terms") or []
                    if self._study_clean_text(point)
                ][:8],
                "anchor_text": self._study_clip_text(
                    raw.get("anchor_text") or topic.get("anchor_text") or "",
                    300,
                ),
            }
        )
        # Keep evidence["text"] as the transcript-derived excerpt; the LLM's
        # anchor_text lives on the topic itself and must not overwrite the
        # provenance field with unverified model output.
        return topic

    def _llm_explain_topic_from_section(
        self,
        *,
        topics: List[dict],
        selected_sections: List[dict],
        context: dict,
        topic_rank: int,
        language: str,
        provider: str,
        model: Optional[str],
        focus_meta: dict,
        model_profile: str,
    ) -> dict:
        if not topics:
            return {"topics": [], "provider": provider, "model": model}
        safe_rank = max(1, min(int(topic_rank or 1), len(topics)))
        topic = deepcopy(topics[safe_rank - 1])
        section = deepcopy(selected_sections[safe_rank - 1]) if selected_sections else {}
        evidence = deepcopy(section.get("evidence") or topic.get("evidence") or {})
        base_payload = [
            {
                "rank": int(row.get("rank") or idx),
                "title": row.get("title"),
                "tldr": row.get("tldr"),
            }
            for idx, row in enumerate(topics, start=1)
        ]
        topic_payload = {
            "rank": int(topic.get("rank") or safe_rank),
            "title": topic.get("title"),
            "summary": topic.get("tldr"),
            "key_points": topic.get("key_points") or [],
            "anchor_text": topic.get("anchor_text") or "",
            "timestamp": topic.get("timestamp")
            or self._study_timestamp_label(topic.get("start", 0.0)),
            "source_url": topic.get("url") or evidence.get("url") or "",
        }
        source_rows = self._study_topic_source_rows(
            context=context,
            topic=topic,
            limit=5,
        )
        context_pack = self._study_episode_context_pack(context=context)
        language_rule = (
            "Write every field in Japanese."
            if str(language or "").strip().lower() == "ja"
            else "Write every field in English."
        )
        if focus_meta.get("has_focus"):
            focus_rule = (
                f"Learner focus: {focus_meta.get('query') or focus_meta.get('preset_label')}. "
                f"Preset: {focus_meta.get('preset_label')}. Keep the expansion aligned to this focus."
            )
        else:
            focus_rule = "Learner focus: whole-video coverage."
        system_prompt = (
            "You explain one study topic from timestamped transcript evidence. "
            "The learner needs to understand who is speaking, what they talked about, "
            "the exact source moments, and the key takeaways. Use only supplied evidence. "
            "If a speaker cannot be attributed, say Unknown speaker and explain why. "
            "Return strict JSON only."
        )
        user_message = (
            f"{language_rule}\n"
            f"{focus_rule}\n"
            f"Explain topic rank {safe_rank}. The other topics are only navigation context.\n"
            "Prioritize concrete source moments over generic summary prose.\n"
            "For who_is_speaking, use role_claims_from_intro and cast_names_from_title when they support attribution. "
            "Do not guess a named speaker from turn order alone.\n"
            "For each source_moment, include the original quote, an English translation when the quote is not English, "
            "and a short explanation of what that moment means.\n"
            "Use this JSON shape: {\"topic\":{\"rank\":1,\"title\":\"...\",\"tldr\":\"...\","
            "\"who_is_speaking\":[{\"name\":\"...\",\"role\":\"...\",\"confidence\":\"...\",\"evidence\":\"...\"}],"
            "\"what_they_talked_about\":\"...\",\"source_moments\":[{\"timestamp\":\"0:00\","
            "\"speaker\":\"...\",\"quote\":\"...\",\"translation\":\"...\",\"explanation\":\"...\"}],"
            "\"key_takeaways\":[\"...\"],\"learning_context\":\"...\","
            "\"people_or_terms\":[\"...\"],\"review_questions\":[\"...\"],\"anchor_text\":\"...\"}}.\n\n"
            f"Episode context:\n{json.dumps(context_pack, ensure_ascii=False, indent=2)}\n\n"
            f"All topic headings:\n{json.dumps(base_payload, ensure_ascii=False, indent=2)}\n\n"
            f"Selected topic:\n{json.dumps(topic_payload, ensure_ascii=False, indent=2)}\n\n"
            f"Raw source rows for selected topic:\n{json.dumps(source_rows, ensure_ascii=False, indent=2)}"
        )
        profile = STUDY_MODEL_PROFILES.get(
            self._normalize_study_model_profile(model_profile),
            STUDY_MODEL_PROFILES["balanced"],
        )
        max_tokens = max(
            int(profile.get("max_tokens", 2200)),
            STUDY_EXPLAIN_TOPIC_MIN_MAX_TOKENS,
        )
        if provider == "sakana":
            max_tokens = max(max_tokens, SAKANA_STUDY_MIN_MAX_TOKENS)
        llm = self._llm_text_response(
            provider=provider,
            system_prompt=system_prompt,
            user_message=user_message,
            max_tokens=max_tokens,
            temperature=0.2,
            model=model,
        )
        parsed = _extract_json_payload(llm["text"])
        explained_topic = self._normalize_explained_study_topic(
            raw_topic=parsed.get("topic") if isinstance(parsed, dict) else {},
            base_topic=topic,
        )
        return {
            "topics": [explained_topic],
            "provider": provider,
            "model": llm["model"],
        }

    @staticmethod
    def _study_topic_groups(
        evidence_rows: List[dict],
        *,
        topic_count: int,
    ) -> List[List[dict]]:
        rows = [row for row in evidence_rows if row.get("text")]
        if not rows:
            return []
        count = min(max(1, int(topic_count or 5)), len(rows))
        groups: List[List[dict]] = []
        for idx in range(count):
            start = round(idx * len(rows) / count)
            end = round((idx + 1) * len(rows) / count)
            group = rows[start:end] or [rows[min(idx, len(rows) - 1)]]
            groups.append(group)
        return groups

    def _study_topic_profile(self, text: str, *, rank: int, language: str) -> dict:
        is_ja = str(language or "").strip().lower() == "ja"
        normalized = self._study_clean_text(text)
        profiles = [
            {
                "section_type": "intro",
                "markers": ["皆さんこんばんは", "初登場", "お願いします", "トークの魔法", "第2期"],
                "title_en": "Episode intro and guest setup",
                "title_ja": "番組紹介とゲストの登場",
                "summary_en": (
                    "The hosts set up the radio-style episode, introduce the Frieren "
                    "Season 2 context, and welcome the guest."
                ),
                "summary_ja": "番組の趣旨、第2期の話題、出演者とゲストの紹介を整理するセクションです。",
            },
            {
                "section_type": "background",
                "markers": ["出会い", "作品", "印象", "読ませ", "子育て", "人生"],
                "title_en": "Guest background and first impressions",
                "title_ja": "作品との出会いと第一印象",
                "summary_en": (
                    "The conversation moves into how the guest encountered Frieren, "
                    "read the source material, and connected with its themes."
                ),
                "summary_ja": "ゲストが作品に触れたきっかけや、読んだ時の印象を整理するセクションです。",
            },
            {
                "section_type": "character",
                "markers": ["ゼリエ", "フランメ", "強すぎ", "孤独", "圧倒的", "おちゃめ"],
                "title_en": "How Serie is interpreted as a character",
                "title_ja": "ゼリエというキャラクターの解釈",
                "summary_en": (
                    "This section focuses on Serie's overwhelming power, loneliness, "
                    "playfulness, and relationship to other characters."
                ),
                "summary_ja": "ゼリエの強さ、孤独さ、茶目っ気、他キャラクターとの関係を整理するセクションです。",
            },
            {
                "section_type": "performance",
                "markers": ["演じ", "芝居", "ディレクション", "普通", "フェルン", "音響監督", "感情"],
                "title_en": "Acting choices and performance direction",
                "title_ja": "演技の作り方とディレクション",
                "summary_en": (
                    "The cast discusses performance choices, direction from the staff, "
                    "and how characters should sound or feel."
                ),
                "summary_ja": "演技の方向性、音響や監督からの指示、キャラクター表現の作り方を整理するセクションです。",
            },
            {
                "section_type": "closing",
                "markers": ["お気に入りの魔法", "過去に戻", "放送中", "次回", "ありがとうございました"],
                "title_en": "Favorite magic and closing announcements",
                "title_ja": "お気に入りの魔法と締めの告知",
                "summary_en": (
                    "The episode closes with a favorite-magic prompt, broadcast details, "
                    "streaming reminders, and next-episode notes."
                ),
                "summary_ja": "好きな魔法の話題、放送・配信情報、次回への案内をまとめる締めのセクションです。",
            },
        ]
        best_profile = None
        best_score = 0
        for profile in profiles:
            score = sum(1 for marker in profile["markers"] if marker in normalized)
            if score > best_score:
                best_profile = profile
                best_score = score

        if best_profile is not None:
            return {
                "title": best_profile["title_ja" if is_ja else "title_en"],
                "summary": best_profile["summary_ja" if is_ja else "summary_en"],
                "section_type": best_profile["section_type"],
                "confidence": "matched_markers",
            }

        keywords = self._study_keywords(normalized, limit=2)
        focus = self._study_focus_label(keywords, is_ja=is_ja)
        if is_ja:
            return {
                "title": f"セクション{rank}: {focus}",
                "summary": f"{focus}を中心にした会話として推定されたセクションです。",
                "section_type": "estimated",
                "confidence": "estimated_keywords",
            }
        return {
            "title": f"Section {rank}: {focus}",
            "summary": (
                f"Estimated section centered on {focus}. Use the source cue to "
                "verify the nuance."
            ),
            "section_type": "estimated",
            "confidence": "estimated_keywords",
        }

    def generate_study_topics(
        self,
        *,
        video_id: str,
        language: str,
        provider: str,
        model: Optional[str],
        focus: str = "",
        focus_preset: str = STUDY_DEFAULT_FOCUS_PRESET,
        scope: str = "whole_video",
        model_profile: str = "balanced",
        topic_detail_level: str = "brief",
        topic_rank: int = 1,
    ) -> dict:
        context = self._resolve_study_context(video_id)
        video = context["video"]
        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider and scoped_provider not in ASK_PROVIDERS | {"local"}:
            raise ValueError(_provider_error_message({"local"}))
        scoped_language = str(language or video.get("language") or "en").strip().lower()
        if scoped_language not in SUMMARY_LANGUAGES:
            scoped_language = "en"
        focus_meta = self._study_focus_metadata(
            focus=focus,
            focus_preset=focus_preset,
            scope=scope,
            model_profile=model_profile,
        )
        scoped_detail_level = self._normalize_study_topic_detail_level(
            topic_detail_level
        )
        section_bundle = self._get_study_sections(
            context=context,
            language=scoped_language,
        )
        section_limit = 3 if focus_meta["scope"] == "focused_sections" else 5
        selected_sections = self._study_select_focus_sections(
            sections=section_bundle.get("sections") or [],
            focus_meta=focus_meta,
            limit=section_limit,
        )
        topics = self._study_topics_from_sections(sections=selected_sections)
        resolved_provider = "local"
        resolved_model = "deterministic-topic-map"
        generation_mode = "section_cache"
        fallback_reason = None
        resolved_request_model = self._study_model_for_profile(
            provider=scoped_provider,
            requested_model=model,
            model_profile=focus_meta["model_profile"],
        )

        safe_topic_rank = 1
        if topics:
            safe_topic_rank = max(1, min(int(topic_rank or 1), len(topics)))

        if scoped_detail_level == "explain":
            if scoped_provider != "local" and self._study_provider_available(scoped_provider):
                try:
                    generated = self._llm_explain_topic_from_section(
                        topics=topics,
                        selected_sections=selected_sections,
                        context=context,
                        topic_rank=safe_topic_rank,
                        language=scoped_language,
                        provider=scoped_provider,
                        model=resolved_request_model,
                        focus_meta=focus_meta,
                        model_profile=focus_meta["model_profile"],
                    )
                    topics = generated["topics"]
                    resolved_provider = generated["provider"]
                    resolved_model = generated["model"]
                    generation_mode = "llm_topic_explain"
                except Exception as exc:
                    fallback_reason = str(exc)
                    generation_mode = "section_cache_fallback"
                    topics = topics[safe_topic_rank - 1 : safe_topic_rank]
            else:
                fallback_reason = (
                    f"{scoped_provider} provider credentials are not configured"
                    if scoped_provider != "local"
                    else "local provider does not generate topic explanations"
                )
                generation_mode = "section_cache_fallback"
                topics = topics[safe_topic_rank - 1 : safe_topic_rank]

        return {
            "mode": "topics",
            "video_id": context["video_id"],
            "video_title": video.get("title", f"Video {context['video_id']}"),
            "language": scoped_language,
            "provider": resolved_provider,
            "model": resolved_model,
            "generation_mode": generation_mode,
            "fallback_reason": fallback_reason,
            "topic_detail_level": (
                "explain" if generation_mode == "llm_topic_explain" else "brief"
            ),
            "topic_rank": safe_topic_rank,
            "source": {
                "basis": "transcript",
                "source_fingerprint": context["source_fingerprint"],
                "segment_count": len(context["segments"]),
                "chunk_count": len(video.get("chunks", [])),
                "full_transcript_backfilled": context["full_transcript_backfilled"],
            },
            "focus": focus_meta,
            "evidence_pack": self._study_evidence_pack(
                section_bundle=section_bundle,
                selected_sections=selected_sections,
                evidence_rows=[],
            ),
            "topics": topics[:5],
        }

    def evaluate_study_quality(
        self,
        *,
        video_id: str,
        language: str,
        cards: Optional[List[dict]] = None,
        focus: str = "",
        focus_preset: str = STUDY_DEFAULT_FOCUS_PRESET,
        scope: str = "whole_video",
        model_profile: str = "balanced",
    ) -> dict:
        context = self._resolve_study_context(video_id)
        video = context["video"]
        scoped_language = str(language or video.get("language") or "en").strip().lower()
        if scoped_language not in SUMMARY_LANGUAGES:
            scoped_language = "en"
        focus_meta = self._study_focus_metadata(
            focus=focus,
            focus_preset=focus_preset,
            scope=scope,
            model_profile=model_profile,
        )
        profile = STUDY_MODEL_PROFILES[focus_meta["model_profile"]]
        section_bundle = self._get_study_sections(
            context=context,
            language=scoped_language,
        )
        section_limit = 3 if focus_meta["scope"] == "focused_sections" else 5
        selected_sections = self._study_select_focus_sections(
            sections=section_bundle.get("sections") or [],
            focus_meta=focus_meta,
            limit=section_limit,
        )
        evidence_rows = self._study_evidence_rows_from_sections(
            sections=selected_sections,
            max_rows=max(
                STUDY_DEFAULT_CARD_COUNT,
                int(profile.get("max_evidence_rows", STUDY_DEFAULT_CARD_COUNT)),
            ),
            language=scoped_language,
            video_id=context["video_id"],
            video_title=video.get("title", f"Video {context['video_id']}"),
        )
        if not isinstance(cards, list) or not cards:
            if not evidence_rows:
                evidence_rows = self._study_evidence_rows(
                    video_id=context["video_id"],
                    video=video,
                    segments=context["segments"],
                    limit=STUDY_DEFAULT_CARD_COUNT,
                )
            cards = self._local_flashcards_from_evidence(
                evidence_rows=evidence_rows,
                card_count=STUDY_DEFAULT_CARD_COUNT,
                language=scoped_language,
                difficulty="balanced",
            )
        dict_cards = [card for card in cards if isinstance(card, dict)]

        normalized_questions = [
            re.sub(r"\W+", " ", self._study_clean_text(card.get("question", "")).lower()).strip()
            for card in dict_cards
        ]
        duplicate_count = sum(
            count - 1 for count in Counter(normalized_questions).values() if count > 1
        )
        card_count = max(1, len(dict_cards))
        evidence_cards = [
            card
            for card in dict_cards
            if isinstance(card.get("evidence"), dict)
        ]
        source_cue_cards = [
            card
            for card in dict_cards
            if self._study_clean_text(card.get("source_cue"))
        ]
        timestamp_cards = [
            card
            for card in evidence_cards
            if card.get("evidence", {}).get("start") is not None
        ]
        answerable_cards = [
            card
            for card in evidence_cards
            if self._study_clean_text(card.get("answer"))
            and self._study_clean_text(card.get("source_cue"))
        ]
        typed_cards = [
            card
            for card in dict_cards
            if self._study_clean_text(card.get("card_type")).lower()
            in STUDY_CARD_TYPES
        ]
        objective_cards = [
            card
            for card in dict_cards
            if self._study_clean_text(card.get("learning_objective"))
        ]
        value_cards = [
            card
            for card in dict_cards
            if self._study_clean_text(card.get("why_it_matters"))
        ]
        concise_answer_cards = [
            card
            for card in dict_cards
            if len(self._study_clean_text(card.get("answer"))) <= 360
        ]
        generic_question_patterns = (
            "what key point should you remember",
            "what should you remember from around",
            "付近の発言から押さえるべき要点",
        )
        generic_question_cards = [
            card
            for card in dict_cards
            if any(
                pattern in self._study_clean_text(card.get("question")).lower()
                for pattern in generic_question_patterns
            )
        ]
        timestamp_question_cards = [
            card
            for card in dict_cards
            if (
                re.search(
                    r"\b\d{1,2}:\d{2}(?::\d{2})?\b",
                    self._study_clean_text(card.get("question")),
                )
                or "付近" in self._study_clean_text(card.get("question"))
            )
        ]
        focus_terms = self._study_focus_terms(focus_meta)
        focus_aligned_cards = []
        if focus_terms:
            for card in dict_cards:
                searchable = self._study_clean_text(
                    " ".join(
                        [
                            str(card.get("question") or ""),
                            str(card.get("answer") or ""),
                            str(card.get("source_cue") or ""),
                            str(card.get("evidence", {}).get("section_title") or ""),
                        ]
                    )
                ).lower()
                tokens = set(self._study_search_tokens(searchable))
                if any(term in tokens or term in searchable for term in focus_terms):
                    focus_aligned_cards.append(card)

        metrics = {
            "cards_evaluated": len(dict_cards),
            "citation_coverage": round(len(evidence_cards) / card_count, 3),
            "source_cue_coverage": round(len(source_cue_cards) / card_count, 3),
            "timestamp_coverage": round(len(timestamp_cards) / card_count, 3),
            "answerability_rate": round(len(answerable_cards) / card_count, 3),
            "duplicate_question_rate": round(duplicate_count / card_count, 3),
            "specific_question_rate": round(
                (card_count - len(generic_question_cards)) / card_count, 3
            ),
            "timestamp_free_question_rate": round(
                (card_count - len(timestamp_question_cards)) / card_count, 3
            ),
            "concise_answer_rate": round(len(concise_answer_cards) / card_count, 3),
            "card_type_coverage": round(len(typed_cards) / card_count, 3),
            "learning_objective_coverage": round(
                len(objective_cards) / card_count, 3
            ),
            "learner_value_coverage": round(len(value_cards) / card_count, 3),
            "transcript_segment_count": len(context["segments"]),
            "transcript_chunk_count": len(video.get("chunks", [])),
            "transcript_char_count": int(context["full_transcript"].get("char_count", 0)),
        }
        if focus_terms:
            metrics["focus_alignment_rate"] = round(
                len(focus_aligned_cards) / card_count,
                3,
            )
        checks = [
            {
                "name": "Every card has timestamped evidence",
                "status": "pass" if metrics["citation_coverage"] >= 1.0 else "warn",
                "value": metrics["citation_coverage"],
            },
            {
                "name": "Every card has a source cue",
                "status": "pass" if metrics["source_cue_coverage"] >= 1.0 else "warn",
                "value": metrics["source_cue_coverage"],
            },
            {
                "name": "Questions test specific ideas",
                "status": "pass" if metrics["specific_question_rate"] >= 1.0 else "warn",
                "value": metrics["specific_question_rate"],
            },
            {
                "name": "Questions keep timestamps in sources only",
                "status": "pass"
                if metrics["timestamp_free_question_rate"] >= 1.0
                else "warn",
                "value": metrics["timestamp_free_question_rate"],
            },
            {
                "name": "Answers stay review-sized",
                "status": "pass" if metrics["concise_answer_rate"] >= 0.85 else "warn",
                "value": metrics["concise_answer_rate"],
            },
            {
                "name": "Cards state learner value",
                "status": "pass"
                if metrics["learning_objective_coverage"] >= 1.0
                and metrics["learner_value_coverage"] >= 1.0
                else "warn",
                "value": min(
                    metrics["learning_objective_coverage"],
                    metrics["learner_value_coverage"],
                ),
            },
            {
                "name": "Cards include study type",
                "status": "pass" if metrics["card_type_coverage"] >= 1.0 else "warn",
                "value": metrics["card_type_coverage"],
            },
            {
                "name": "Questions are not duplicated",
                "status": "pass" if metrics["duplicate_question_rate"] <= 0.0 else "warn",
                "value": metrics["duplicate_question_rate"],
            },
            {
                "name": "Transcript has enough material",
                "status": "pass"
                if metrics["transcript_segment_count"] >= 8
                and metrics["transcript_char_count"] >= 800
                else "warn",
                "value": metrics["transcript_segment_count"],
            },
        ]
        if focus_terms:
            checks.append(
                {
                    "name": "Cards match requested focus",
                    "status": "pass"
                    if metrics["focus_alignment_rate"] >= 0.6
                    else "warn",
                    "value": metrics["focus_alignment_rate"],
                }
            )
        passed = sum(1 for check in checks if check["status"] == "pass")
        score = round(passed / max(1, len(checks)), 3)
        recommendations = []
        if metrics["duplicate_question_rate"] > 0:
            recommendations.append("Regenerate with more diverse evidence windows.")
        if metrics["specific_question_rate"] < 1:
            recommendations.append("Rewrite generic questions around named ideas or moments.")
        if metrics["timestamp_free_question_rate"] < 1:
            recommendations.append("Move timestamps out of questions and keep them in source links.")
        if metrics["concise_answer_rate"] < 0.85:
            recommendations.append("Shorten answers so each card is quick to review.")
        if metrics["learner_value_coverage"] < 1:
            recommendations.append("Add a learning objective and why-it-matters note to each card.")
        if metrics["citation_coverage"] < 1:
            recommendations.append("Require every card to keep a timestamped evidence object.")
        if metrics["transcript_segment_count"] < 8:
            recommendations.append("Use a longer transcript or attach local audio/video evidence.")
        if focus_terms and metrics["focus_alignment_rate"] < 0.6:
            recommendations.append("Regenerate with a narrower focus or stronger matching sections.")
        if not recommendations:
            recommendations.append("Deck is ready for review; spot-check timestamps before sharing.")

        return {
            "mode": "quality",
            "video_id": context["video_id"],
            "video_title": video.get("title", f"Video {context['video_id']}"),
            "language": scoped_language,
            "provider": "local",
            "model": "deterministic-quality",
            "generation_mode": "local_evaluation",
            "source": {
                "basis": "transcript",
                "source_fingerprint": context["source_fingerprint"],
                "segment_count": len(context["segments"]),
                "chunk_count": len(video.get("chunks", [])),
                "full_transcript_backfilled": context["full_transcript_backfilled"],
            },
            "focus": focus_meta,
            "evidence_pack": self._study_evidence_pack(
                section_bundle=section_bundle,
                selected_sections=selected_sections,
                evidence_rows=evidence_rows,
            ),
            "quality": {
                "score": score,
                "verdict": "pass" if score >= 1.0 else "review",
                "metrics": metrics,
                "checks": checks,
                "recommendations": recommendations,
            },
        }

    def generate_study_artifact(
        self,
        *,
        mode: str,
        video_id: str,
        language: str,
        provider: str,
        model: Optional[str],
        card_count: int,
        difficulty: str,
        cards: Optional[List[dict]] = None,
        focus: str = "",
        focus_preset: str = STUDY_DEFAULT_FOCUS_PRESET,
        scope: str = "whole_video",
        model_profile: str = "balanced",
        topic_detail_level: str = "brief",
        topic_rank: int = 1,
    ) -> dict:
        scoped_mode = str(mode or "flashcards").strip().lower()
        if scoped_mode not in STUDY_MODES:
            raise ValueError("mode must be one of: flashcards, topics, quality")
        if scoped_mode == "flashcards":
            return self.generate_study_flashcards(
                video_id=video_id,
                language=language,
                provider=provider,
                model=model,
                card_count=card_count,
                difficulty=difficulty,
                focus=focus,
                focus_preset=focus_preset,
                scope=scope,
                model_profile=model_profile,
            )
        if scoped_mode == "topics":
            return self.generate_study_topics(
                video_id=video_id,
                language=language,
                provider=provider,
                model=model,
                focus=focus,
                focus_preset=focus_preset,
                scope=scope,
                model_profile=model_profile,
                topic_detail_level=topic_detail_level,
                topic_rank=topic_rank,
            )
        return self.evaluate_study_quality(
            video_id=video_id,
            language=language,
            cards=cards,
            focus=focus,
            focus_preset=focus_preset,
            scope=scope,
            model_profile=model_profile,
        )
