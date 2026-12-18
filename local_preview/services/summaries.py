"""Transcript and collection summaries, timestamp anchors, and summary caching."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional

from local_preview.codex_runner import CodexRunnerError
from local_preview.collection_summary import (
    build_collection_summary,
    collection_embedding_fn,
    collection_source_ids,
)
from local_preview.services import _shared
from local_preview.services._shared import (
    ASK_PROVIDERS,
    DEFAULT_ASK_PROVIDER,
    JP_CHAR_RE,
    SUMMARY_ALLOWED_POINTS,
    SUMMARY_LANGUAGES,
    SUMMARY_MAX_POINTS,
    TOKEN_RE,
    _chmod_private,
    _extract_json_payload,
    _provider_error_message,
    now_iso,
)
from local_preview.summary_timestamps import parse_summary_timestamp
from local_preview.transcript_lines import numbered_lines
from multilingual.source_model import normalize_source, timestamp_url


SUMMARY_MAP_POINTS = 3
SUMMARY_TEMPERATURE = 0.2
SUMMARY_MAX_TOKENS = 1800
SUMMARY_SINGLE_PASS_MAX_CHARS = 16000
SUMMARY_WINDOW_MAX_CHARS = 7000
SUMMARY_COMPACT_TARGET_CHARS = 18000
SUMMARY_RETRY_ATTEMPTS = 3
SUMMARY_MIN_SENTENCES = 4
SUMMARY_MAX_SENTENCES = 5
SUMMARY_RELAXED_MIN_SENTENCES = 3
SUMMARY_RELAXED_MAX_SENTENCES = 6
SUMMARY_ANCHOR_MIN_CHARS = 8
SUMMARY_ANCHOR_TOKEN_MATCH_THRESHOLD = 0.55
SUMMARY_CACHE_VERSION = 2
SUMMARY_PROMPT_VERSION = "3"
SUMMARY_CACHE_KEY_PREFIX = f"prompt-{SUMMARY_PROMPT_VERSION}:"


def _is_non_retryable_llm_error(exc: Exception) -> bool:
    """Retrying the same request cannot fix credentials, permissions or request shape."""
    for provider in (_shared.anthropic, _shared.openai):
        if provider is None:
            continue
        if isinstance(exc, (
            provider.AuthenticationError,
            provider.PermissionDeniedError,
            provider.NotFoundError,
            provider.BadRequestError,
        )):
            return True
    return False


class SummaryGenerationError(RuntimeError):
    """Raised when transcript summarization repeatedly fails to produce valid output."""


class SummaryServiceMixin:
    """Generate and cache summaries for local library sources."""

    REQUIRES_HOST = (
        "_llm_text_response",
        "_resolve_llm_model",
        "engine",
        "generate_key_areas",
        "library_write_lock",
        "paths",
        "retrieve",
    )
    OPTIONAL_HOST = ()

    @staticmethod
    def _format_timestamp_for_prompt(seconds: float) -> str:
        seconds_int = max(0, int(float(seconds or 0.0)))
        minutes = seconds_int // 60
        remaining = seconds_int % 60
        return f"{minutes}:{remaining:02d}"

    @staticmethod
    def _summary_segment_text(segment: dict) -> str:
        return re.sub(
            r"\s+", " ", str(segment.get("text") or segment.get("raw_text") or "")
        ).strip()

    @classmethod
    def _coerce_summary_segments(cls, rows: List[dict]) -> List[dict]:
        segments: List[dict] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = cls._summary_segment_text(row)
            if not text:
                continue
            try:
                start = float(row.get("start", 0.0))
            except Exception:
                start = 0.0
            try:
                end = float(row.get("end", row.get("timestamp_end", start)))
            except Exception:
                end = start
            end = max(start, end)
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "text": text,
                }
            )
        segments.sort(
            key=lambda row: (float(row.get("start", 0.0)), float(row.get("end", 0.0)))
        )
        return segments

    def _summary_transcript_lines(self, segments: List[dict]) -> List[str]:
        lines: List[str] = []
        normalized_segments = self._coerce_summary_segments(segments)
        for idx, segment in enumerate(normalized_segments, start=1):
            start = float(segment.get("start", 0.0))
            end = float(segment.get("end", start))
            lines.append(
                f"[{idx:04d}] {self._format_timestamp_for_prompt(start)}-{self._format_timestamp_for_prompt(end)} {segment['text']}"
            )
        return lines

    def _summary_compact_transcript_lines(
        self,
        segments: List[dict],
        target_chars: int = SUMMARY_COMPACT_TARGET_CHARS,
    ) -> List[str]:
        normalized_segments = self._coerce_summary_segments(segments)
        if not normalized_segments:
            return []

        line_budget = max(
            42, min(180, int(target_chars / max(1, len(normalized_segments))) - 20)
        )
        lines: List[str] = []
        for idx, segment in enumerate(normalized_segments, start=1):
            text = segment["text"]
            if len(text) > line_budget:
                text = f"{text[:max(1, line_budget - 1)].rstrip()}…"
            start = float(segment.get("start", 0.0))
            lines.append(
                f"[{idx:04d}] {self._format_timestamp_for_prompt(start)} {text}"
            )
        return lines

    def _window_chunks_for_summary(
        self, segments: List[dict], max_chars: int
    ) -> List[List[dict]]:
        windows: List[List[dict]] = []
        current: List[dict] = []
        current_chars = 0

        for segment in self._coerce_summary_segments(segments):
            text = segment["text"]
            size = len(text) + 48
            if current and current_chars + size > max_chars:
                windows.append(current)
                current = []
                current_chars = 0
            current.append(segment)
            current_chars += size

        if current:
            windows.append(current)
        return windows

    @staticmethod
    def _summary_sentence_count(text: str, language: str) -> int:
        candidate = re.sub(r"\s+", " ", str(text or "")).strip()
        if not candidate:
            return 0
        if language == "ja":
            parts = re.split(r"[。！？]+", candidate)
        else:
            parts = re.split(r"(?<=[.!?])\s+", candidate)
        return len([part for part in parts if str(part).strip()])

    def _summary_items_have_required_sentence_count(
        self,
        items: List[dict],
        language: str,
        *,
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
    ) -> bool:
        if not items:
            return False
        for row in items:
            sentence_count = self._summary_sentence_count(
                str(row.get("tldr") or ""), language
            )
            if sentence_count < min_sentences or sentence_count > max_sentences:
                return False
        return True

    def _normalize_summary_items(
        self,
        *,
        items: Any,
        segments: List[dict],
        language: str,
        max_points: int = SUMMARY_MAX_POINTS,
    ) -> List[dict]:
        max_points = max(1, int(max_points))
        prepared: List[tuple[int, Optional[int], dict]] = []

        if isinstance(items, dict):
            raw_items = items.get("items")
        else:
            raw_items = items

        if not isinstance(raw_items, list):
            raw_items = []

        normalized_segments = self._coerce_summary_segments(segments)
        min_start = (
            float(normalized_segments[0].get("start", 0.0))
            if normalized_segments
            else 0.0
        )
        max_end = (
            float(normalized_segments[-1].get("end", min_start))
            if normalized_segments
            else min_start
        )
        if max_end < min_start:
            max_end = min_start

        for input_idx, raw in enumerate(raw_items):
            if not isinstance(raw, dict):
                continue
            title = re.sub(r"\s+", " ", str(raw.get("title") or "")).strip()
            tldr = re.sub(
                r"\s+", " ", str(raw.get("tldr") or raw.get("summary") or "")
            ).strip()
            anchor_text = re.sub(
                r"\s+",
                " ",
                str(
                    raw.get("anchor_text")
                    or raw.get("anchor")
                    or raw.get("evidence")
                    or ""
                ),
            ).strip()
            if not tldr:
                continue
            start = parse_summary_timestamp(
                raw.get("start", raw.get("timestamp_start"))
            )
            end = parse_summary_timestamp(raw.get("end", raw.get("timestamp_end")))
            if start is not None:
                start = max(min_start, min(start, max_end))
            if end is not None:
                end = max(min_start if start is None else start, min(end, max_end))

            rank = None
            try:
                parsed_rank = int(raw.get("rank"))
                if parsed_rank > 0:
                    rank = parsed_rank
            except Exception:
                rank = None

            prepared.append(
                (
                    input_idx,
                    rank,
                    {
                        "title": title,
                        "tldr": tldr,
                        "anchor_text": anchor_text,
                        "start": start,
                        "end": end,
                    },
                )
            )

        has_rank = any(row_rank is not None for _, row_rank, _ in prepared)
        if has_rank:
            prepared.sort(
                key=lambda row: (
                    row[1] is None,
                    row[1] if row[1] is not None else 10**6,
                    row[0],
                )
            )

        deduped: List[dict] = []
        seen: set[str] = set()
        for _, _, row in prepared:
            dedupe_key = (
                f"{str(row.get('title') or '').strip().lower()}|"
                f"{str(row.get('tldr') or '').strip().lower()}"
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            deduped.append(row)

        deduped = deduped[:max_points]
        for idx, row in enumerate(deduped, start=1):
            if not row.get("title"):
                if language == "en":
                    row["title"] = "Intro" if idx == 1 else f"Topic {idx - 1}"
                else:
                    row["title"] = "導入" if idx == 1 else f"トピック{idx - 1}"
        return deduped

    @staticmethod
    def _summary_normalize_for_match(text: str) -> str:
        lowered = re.sub(r"\s+", " ", str(text or "")).strip().lower()
        return re.sub(r"[^\w\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff ]+", "", lowered)

    def _summary_anchor_tokens(self, text: str) -> set[str]:
        normalized = self._summary_normalize_for_match(text)
        if not normalized:
            return set()
        return {tok for tok in TOKEN_RE.findall(normalized) if tok}

    def _resolve_theme_anchor_timestamp(
        self,
        *,
        item: dict,
        segments: List[dict],
        used_segment_counts: Optional[Dict[int, int]] = None,
    ) -> dict:
        normalized_segments = self._coerce_summary_segments(segments)
        if not normalized_segments:
            return {"start": 0.0, "end": 0.0, "source": "model_fallback"}

        min_start = float(normalized_segments[0].get("start", 0.0))
        max_end = float(normalized_segments[-1].get("end", min_start))
        used_counts = used_segment_counts or {}

        target_start = parse_summary_timestamp(item.get("start"))
        if target_start is not None:
            target_start = max(min_start, min(target_start, max_end))

        def _candidate_score(idx: int, match_strength: float) -> float:
            segment = normalized_segments[idx]
            segment_start = float(segment.get("start", min_start))
            reuse_penalty = 2.0 * float(used_counts.get(idx, 0))
            if target_start is None:
                proximity = 0.0
            else:
                # 20s distance ~= -1 score. Closer to model-provided timestamp wins.
                proximity = -abs(segment_start - target_start) / 20.0
            # Tiny tie-break toward earlier timeline when all else equal.
            tie_break = -0.0001 * idx
            return (2.5 * match_strength) + proximity - reuse_penalty + tie_break

        anchor_text = re.sub(r"\s+", " ", str(item.get("anchor_text") or "")).strip()
        if len(anchor_text) >= SUMMARY_ANCHOR_MIN_CHARS:
            normalized_anchor = self._summary_normalize_for_match(anchor_text)
            if normalized_anchor:
                exact_candidates: List[int] = []
                for idx, segment in enumerate(normalized_segments):
                    segment_text = self._summary_normalize_for_match(
                        segment.get("text", "")
                    )
                    if normalized_anchor and normalized_anchor in segment_text:
                        exact_candidates.append(idx)
                if exact_candidates:
                    best_idx = max(
                        exact_candidates, key=lambda idx: _candidate_score(idx, 1.0)
                    )
                    segment = normalized_segments[best_idx]
                    return {
                        "start": float(segment.get("start", min_start)),
                        "end": float(segment.get("end", min_start)),
                        "source": "anchor_match",
                        "segment_index": best_idx,
                    }

                anchor_tokens = self._summary_anchor_tokens(anchor_text)
                if anchor_tokens:
                    best_idx = -1
                    best_ranked_score = float("-inf")
                    best_match_strength = 0.0
                    for idx, segment in enumerate(normalized_segments):
                        segment_tokens = self._summary_anchor_tokens(
                            segment.get("text", "")
                        )
                        if not segment_tokens:
                            continue
                        overlap = len(anchor_tokens & segment_tokens)
                        if overlap <= 0:
                            continue
                        match_strength = overlap / float(len(anchor_tokens))
                        ranked_score = _candidate_score(idx, match_strength)
                        if ranked_score > best_ranked_score:
                            best_ranked_score = ranked_score
                            best_match_strength = match_strength
                            best_idx = idx
                    if (
                        best_idx >= 0
                        and best_match_strength >= SUMMARY_ANCHOR_TOKEN_MATCH_THRESHOLD
                    ):
                        segment = normalized_segments[best_idx]
                        return {
                            "start": float(segment.get("start", min_start)),
                            "end": float(segment.get("end", min_start)),
                            "source": "anchor_match",
                            "segment_index": best_idx,
                        }

        start = min_start if target_start is None else target_start
        end = parse_summary_timestamp(item.get("end"))
        end = start if end is None else max(start, min(end, max_end))
        return {
            "start": start,
            "end": end,
            "source": "model_fallback",
        }

    def _summary_system_prompt(self, language: str, max_points: int) -> str:
        if language == "ja":
            language_rule = "出力は必ず日本語にしてください。文字起こし言語に関係なく日本語で要約してください。"
        else:
            language_rule = "Output must be in English. Even if the transcript is Japanese, translate and summarize into English."
        return (
            "You analyze YouTube transcripts and extract top themes across the entire video.\n"
            f"{language_rule}\n"
            "Review the entire transcript before deciding rankings.\n"
            "Rank themes by importance to the whole video, not by timestamp order.\n"
            "Do not copy transcript lines verbatim; paraphrase and summarize.\n"
            "Each tldr must be one paragraph of 4-5 sentences.\n"
            "Make each theme title concrete and descriptive, not generic.\n"
            "When the transcript clearly identifies who is speaking, being discussed, or which character/persona they are playing, include that detail in the title or tldr.\n"
            "Only mention speaker names or character roles when the transcript supports them; never guess.\n"
            "Each item must include an anchor_text phrase from the transcript line "
            "where the main discussion of the theme begins.\n"
            "Choose the line where the speakers start discussing the theme substantively. "
            "Skip earlier passing mentions, teasers, and intro previews.\n"
            "Use distinct anchor_text values across items whenever possible.\n"
            'For "start", copy the starting timestamp string exactly as shown on '
            'the transcript line where anchor_text appears (m:ss, e.g. "46:37").\n'
            "Include a start timestamp only if you are confident; otherwise you may omit it.\n"
            "Return strict JSON only, with no markdown.\n"
            "Use this schema:\n"
            "{\n"
            '  "items": [\n'
            '    {"title": "string", "tldr": "string", "anchor_text": "string", "start": "12:34"}\n'
            "  ]\n"
            "}\n"
            f"Return exactly {max_points} ranked items in descending importance.\n"
            "Use the array order as the final rank order.\n"
        )

    @staticmethod
    def _summary_looks_like_transcript_copy(text: str, segments: List[dict]) -> bool:
        candidate = re.sub(r"\s+", " ", str(text or "")).strip()
        if len(candidate) < 24:
            return False
        lowered = candidate.lower()
        for segment in segments:
            segment_text = re.sub(
                r"\s+",
                " ",
                str(segment.get("text") or segment.get("raw_text") or ""),
            ).strip()
            if not segment_text:
                continue
            segment_lowered = segment_text.lower()
            if lowered in segment_lowered and len(lowered) >= 24:
                return True
        return False

    @staticmethod
    def _summary_items_match_language(items: List[dict], language: str) -> bool:
        if not items:
            return False
        text_rows = [
            f"{str(item.get('title') or '')} {str(item.get('tldr') or '')}".strip()
            for item in items
        ]
        if language == "en":
            has_japanese = any(JP_CHAR_RE.search(row) for row in text_rows if row)
            if has_japanese:
                return False
            return all(re.search(r"[A-Za-z]", row or "") for row in text_rows)
        if language == "ja":
            ja_count = sum(1 for row in text_rows if JP_CHAR_RE.search(row))
            return ja_count >= max(1, int(len(text_rows) * 0.7))
        return True

    def _rewrite_summary_items_for_quality(
        self,
        *,
        provider: str,
        language: str,
        max_points: int,
        segments: List[dict],
        items: List[dict],
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
        model: Optional[str] = None,
    ) -> List[dict]:
        language_rule = (
            "Rewrite in Japanese only."
            if language == "ja"
            else "Rewrite in English only."
        )
        style_rule = (
            "Use titles like 導入, トピック1, トピック2, ... when appropriate."
            if language == "ja"
            else "Use titles like Intro, Topic 1, Topic 2, ... when appropriate."
        )
        payload = json.dumps({"items": items}, ensure_ascii=False, indent=2)
        system_prompt = (
            "You rewrite candidate transcript sections into clean final section summaries.\n"
            f"{language_rule}\n"
            f"{style_rule}\n"
            f"Each tldr must be exactly {min_sentences}-{max_sentences} sentences.\n"
            "Make titles more specific and informative when possible.\n"
            "If the transcript clearly names the speaker, participant, or character role, preserve that detail in the title or tldr.\n"
            "Do not invent names, roles, or casting information that is not explicit in the transcript.\n"
            "Preserve or improve anchor_text so each item can be mapped to a real video timestamp.\n"
            "Avoid reusing the same anchor_text for multiple themes unless absolutely necessary.\n"
            "Do not copy transcript lines verbatim.\n"
            "Return strict JSON only.\n"
        )
        user_message = (
            "Rewrite and clean these section candidates.\n"
            "Keep exactly the requested number of items.\n"
            "Candidates:\n"
            f"{payload}\n"
        )
        llm = self._llm_text_response(
            provider=provider,
            system_prompt=system_prompt,
            user_message=user_message,
            max_tokens=900,
            temperature=SUMMARY_TEMPERATURE,
            model=model,
        )
        parsed = _extract_json_payload(llm["text"])
        rewritten = self._normalize_summary_items(
            items=parsed,
            segments=segments,
            language=language,
            max_points=max_points,
        )
        return rewritten

    def _summary_llm_with_retries(
        self,
        *,
        provider: str,
        system_prompt: str,
        user_message: str,
        segments: List[dict],
        language: str,
        max_points: int,
        stage: str,
        max_tokens: int,
        require_exact_count: bool = True,
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
        model: Optional[str] = None,
    ) -> dict:
        last_error: Optional[Exception] = None
        attempts = max(1, int(SUMMARY_RETRY_ATTEMPTS))

        for attempt in range(1, attempts + 1):
            try:
                llm = self._llm_text_response(
                    provider=provider,
                    system_prompt=system_prompt,
                    user_message=user_message,
                    max_tokens=max_tokens,
                    temperature=SUMMARY_TEMPERATURE,
                    model=model,
                )
                parsed = _extract_json_payload(llm["text"])
                items = self._normalize_summary_items(
                    items=parsed,
                    segments=segments,
                    language=language,
                    max_points=max_points,
                )
                if (
                    not self._summary_items_match_language(items, language)
                    or any(
                        self._summary_looks_like_transcript_copy(
                            row.get("tldr", ""), segments
                        )
                        for row in items
                    )
                    or not self._summary_items_have_required_sentence_count(
                        items,
                        language,
                        min_sentences=min_sentences,
                        max_sentences=max_sentences,
                    )
                ):
                    items = self._rewrite_summary_items_for_quality(
                        provider=provider,
                        language=language,
                        max_points=max_points,
                        segments=segments,
                        items=items,
                        min_sentences=min_sentences,
                        max_sentences=max_sentences,
                        model=model,
                    )
                    if not self._summary_items_match_language(items, language):
                        raise ValueError(
                            "Summary output language mismatch after rewrite."
                        )
                    if any(
                        self._summary_looks_like_transcript_copy(
                            row.get("tldr", ""), segments
                        )
                        for row in items
                    ):
                        raise ValueError(
                            "Summary output still contains transcript-copy text after rewrite."
                        )
                    if not self._summary_items_have_required_sentence_count(
                        items,
                        language,
                        min_sentences=min_sentences,
                        max_sentences=max_sentences,
                    ):
                        raise ValueError(
                            f"Summary output must be {min_sentences}-{max_sentences} sentences per item after rewrite."
                        )
                if require_exact_count:
                    if len(items) != max_points:
                        raise ValueError(
                            f"Expected exactly {max_points} summary items, got {len(items)}."
                        )
                elif not items:
                    raise ValueError("Expected at least one summary item.")

                return {
                    "provider": llm["provider"],
                    "model": llm["model"],
                    "cli_version": llm.get("cli_version"),
                    "items": items,
                    "attempt_count": attempt,
                }
            except CodexRunnerError:
                raise
            except Exception as exc:
                last_error = exc
                if _is_non_retryable_llm_error(exc):
                    raise SummaryGenerationError(
                        f"{stage} failed with a non-retryable provider error: {exc}"
                    ) from exc

        raise SummaryGenerationError(
            f"{stage} failed after {attempts} attempts: {last_error}"
        )

    def _summarize_transcript_single_pass(
        self,
        *,
        transcript_lines: List[str],
        segments: List[dict],
        language: str,
        provider: str,
        max_points: int,
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
        model: Optional[str] = None,
    ) -> dict:
        system_prompt = self._summary_system_prompt(
            language=language, max_points=max_points
        )
        transcript_blob = "\n".join(transcript_lines)
        user_message = (
            "Transcript with timestamps:\n\n"
            f"{transcript_blob}\n\n"
            "Summarize the full transcript into importance-ranked themes in the requested JSON format."
        )
        result = self._summary_llm_with_retries(
            provider=provider,
            system_prompt=system_prompt,
            user_message=user_message,
            segments=segments,
            language=language,
            max_points=max_points,
            stage="single-pass summary generation",
            max_tokens=SUMMARY_MAX_TOKENS,
            require_exact_count=True,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            model=model,
        )
        return {
            "provider": result["provider"],
            "model": result["model"],
            "cli_version": result.get("cli_version"),
            "items": result["items"],
            "strategy": "single_pass",
            "total_windows": 1,
            "processed_windows": 1,
            "retry_count": max(0, int(result.get("attempt_count", 1)) - 1),
        }

    def _summarize_transcript_compact_single_pass(
        self,
        *,
        segments: List[dict],
        language: str,
        provider: str,
        max_points: int,
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
        model: Optional[str] = None,
    ) -> dict:
        compact_lines = self._summary_compact_transcript_lines(segments)
        if not compact_lines:
            raise ValueError("video has no transcript segments")

        system_prompt = self._summary_system_prompt(
            language=language, max_points=max_points
        )
        user_message = (
            "Compressed transcript outline covering the full video timeline:\n\n"
            f"{chr(10).join(compact_lines)}\n\n"
            "Review the entire outline and return importance-ranked themes (Intro, Topic 1, Topic 2...) in the required JSON format."
        )
        result = self._summary_llm_with_retries(
            provider=provider,
            system_prompt=system_prompt,
            user_message=user_message,
            segments=segments,
            language=language,
            max_points=max_points,
            stage="compact single-pass theme generation",
            max_tokens=SUMMARY_MAX_TOKENS,
            require_exact_count=True,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            model=model,
        )
        return {
            "provider": result["provider"],
            "model": result["model"],
            "cli_version": result.get("cli_version"),
            "items": result["items"],
            "strategy": "compact_single_pass",
            "total_windows": 1,
            "processed_windows": 1,
            "retry_count": max(0, int(result.get("attempt_count", 1)) - 1),
        }

    def _summarize_transcript_map_reduce(
        self,
        *,
        segments: List[dict],
        language: str,
        provider: str,
        max_points: int,
        min_sentences: int = SUMMARY_MIN_SENTENCES,
        max_sentences: int = SUMMARY_MAX_SENTENCES,
        model: Optional[str] = None,
    ) -> dict:
        windows = self._window_chunks_for_summary(
            segments, max_chars=SUMMARY_WINDOW_MAX_CHARS
        )
        if len(windows) <= 1:
            lines = self._summary_transcript_lines(segments)
            return self._summarize_transcript_single_pass(
                transcript_lines=lines,
                segments=segments,
                language=language,
                provider=provider,
                max_points=max_points,
                min_sentences=min_sentences,
                max_sentences=max_sentences,
                model=model,
            )

        map_items: List[dict] = []
        resolved_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        resolved_model = self._resolve_llm_model(resolved_provider, model)
        retries = 0
        processed_windows = 0

        for window_idx, window_segments in enumerate(windows, start=1):
            lines = self._summary_transcript_lines(window_segments)
            if not lines:
                continue
            processed_windows += 1
            system_prompt = self._summary_system_prompt(
                language=language, max_points=SUMMARY_MAP_POINTS
            )
            user_message = (
                f"Window {window_idx}/{len(windows)} transcript:\n\n"
                f"{chr(10).join(lines)}\n\n"
                "Return local highlights for this window in strict JSON."
            )
            map_result = self._summary_llm_with_retries(
                provider=provider,
                system_prompt=system_prompt,
                user_message=user_message,
                segments=window_segments,
                language=language,
                max_points=SUMMARY_MAP_POINTS,
                stage=f"map stage window {window_idx}/{len(windows)}",
                max_tokens=900,
                require_exact_count=False,
                min_sentences=min_sentences,
                max_sentences=max_sentences,
                model=model,
            )
            resolved_provider = map_result["provider"]
            resolved_model = map_result["model"]
            retries += max(0, int(map_result.get("attempt_count", 1)) - 1)
            for item in map_result["items"]:
                candidate = dict(item)
                start = candidate.pop("start", None)
                if start is not None:
                    candidate["start"] = self._format_timestamp_for_prompt(start)
                map_items.append(candidate)

        reduce_prompt = self._summary_system_prompt(
            language=language, max_points=max_points
        )
        reduce_payload = json.dumps({"items": map_items}, ensure_ascii=False, indent=2)
        reduce_message = (
            "Merge the candidate highlights below into a final, non-redundant summary.\n"
            "Make sure the final highlights represent the full transcript timeline.\n"
            'Copy the "start" timestamp string from the candidate for the chosen '
            "anchor_text when available.\n"
            "Candidates:\n"
            f"{reduce_payload}\n\n"
            "Return strict JSON using the required schema."
        )
        final_result = self._summary_llm_with_retries(
            provider=provider,
            system_prompt=reduce_prompt,
            user_message=reduce_message,
            segments=segments,
            language=language,
            max_points=max_points,
            stage="reduce stage summary generation",
            max_tokens=SUMMARY_MAX_TOKENS,
            require_exact_count=True,
            min_sentences=min_sentences,
            max_sentences=max_sentences,
            model=model,
        )
        resolved_provider = final_result["provider"]
        resolved_model = final_result["model"]
        retries += max(0, int(final_result.get("attempt_count", 1)) - 1)
        return {
            "provider": resolved_provider,
            "model": resolved_model,
            "cli_version": final_result.get("cli_version"),
            "items": final_result["items"],
            "strategy": "map_reduce",
            "total_windows": len(windows),
            "processed_windows": processed_windows,
            "retry_count": retries,
        }

    def _build_full_transcript_payload(self, rows: List[dict]) -> dict:
        segments = self._coerce_summary_segments(rows)
        full_text = "\n".join(segment["text"] for segment in segments)
        return {
            "version": 1,
            "text": full_text,
            "segments": segments,
            "segment_count": len(segments),
            "char_count": len(full_text),
        }

    def _resolve_summary_full_transcript(
        self, *, video: dict, preserve_line_ids: bool = False
    ) -> tuple[dict, bool]:
        """Resolve canonical evidence, optionally preserving numbered line order."""
        full_transcript = video.get("full_transcript")
        if preserve_line_ids and isinstance(full_transcript, dict):
            segments = full_transcript.get("segments")
            if isinstance(segments, list) and numbered_lines(segments):
                return full_transcript, False
        if not preserve_line_ids and isinstance(full_transcript, dict):
            existing_segments = self._coerce_summary_segments(
                full_transcript.get("segments") or []
            )
            if not existing_segments:
                existing_text = re.sub(
                    r"\s+", " ", str(full_transcript.get("text") or "")
                ).strip()
                if existing_text:
                    existing_segments = [
                        {"start": 0.0, "end": 0.0, "text": existing_text}
                    ]
            if existing_segments:
                payload = self._build_full_transcript_payload(existing_segments)
                video["full_transcript"] = payload
                return payload, False

        raw_chunks = video.get("chunks", [])
        if preserve_line_ids:
            raw_chunks = numbered_lines(
                {
                    "start": row.get("start"),
                    "end": row.get("end", row.get("timestamp_end")),
                    "text": self._summary_segment_text(row),
                }
                for row in raw_chunks if isinstance(row, dict)
            )
        payload = self._build_full_transcript_payload(raw_chunks)
        if not payload["segments"]:
            raise ValueError("video has no transcript segments")

        video["full_transcript"] = payload
        if hasattr(self.engine.library, "save"):
            try:
                with self.library_write_lock:
                    self.engine.library.save()
            except Exception:
                pass
        return payload, True

    @staticmethod
    def _summary_cache_key(
        *, language: str, provider: str, max_points: int, model: str
    ) -> str:
        return (
            f"{SUMMARY_CACHE_KEY_PREFIX}{str(language).strip().lower()}"
            f":{str(provider).strip().lower()}"
            f":{int(max_points)}:{str(model).strip().lower()}"
        )

    def _summary_cache_path(self, video_id: str) -> Path:
        safe_video_id = str(video_id or "").strip()
        return self.paths.summary_cache_dir / f"{safe_video_id}.json"

    def _load_summary_cache_rows(self, *, video_id: str, video: dict) -> dict:
        cache_path = self._summary_cache_path(video_id)
        cache_rows: dict = {}
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    cache_rows = raw
            except Exception:
                cache_rows = {}
        elif isinstance(video.get("summary_cache"), dict):
            cache_rows = deepcopy(video.get("summary_cache") or {})

        video["summary_cache"] = deepcopy(cache_rows)
        return cache_rows

    def _persist_summary_cache_rows(self, *, video_id: str, cache_rows: dict) -> None:
        self.paths.summary_cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = self._summary_cache_path(video_id)
        temp_path = cache_path.with_suffix(".tmp")
        temp_path.write_text(
            json.dumps(cache_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        _chmod_private(temp_path)
        temp_path.replace(cache_path)
        _chmod_private(cache_path)

    def _summary_source_fingerprint(self, *, full_transcript: dict) -> str:
        segments = self._coerce_summary_segments(full_transcript.get("segments") or [])
        normalized_segments = [
            {
                "start": round(float(seg.get("start", 0.0)), 3),
                "end": round(float(seg.get("end", seg.get("start", 0.0))), 3),
                "text": re.sub(r"\s+", " ", str(seg.get("text") or "")).strip(),
            }
            for seg in segments
        ]
        payload = {
            "segments": normalized_segments,
            "text": re.sub(r"\s+", " ", str(full_transcript.get("text") or "")).strip(),
            "segment_count": int(full_transcript.get("segment_count") or 0),
        }
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _get_summary_cache(
        self,
        *,
        video_id: str,
        video: dict,
        cache_key: str,
        source_fingerprint: str,
    ) -> Optional[dict]:
        cache_rows = self._load_summary_cache_rows(video_id=video_id, video=video)

        entry = cache_rows.get(cache_key)
        if not isinstance(entry, dict):
            return None

        if int(entry.get("version") or 0) != SUMMARY_CACHE_VERSION:
            return None
        if str(entry.get("source_fingerprint") or "") != source_fingerprint:
            return None

        result = entry.get("result")
        if not isinstance(result, dict):
            return None

        return {
            "result": deepcopy(result),
            "generated_at": str(entry.get("generated_at") or ""),
        }

    def _put_summary_cache(
        self,
        *,
        video_id: str,
        video: dict,
        cache_key: str,
        source_fingerprint: str,
        language: str,
        provider: str,
        max_points: int,
        model: str,
        response_payload: dict,
    ) -> None:
        cache_rows = self._load_summary_cache_rows(video_id=video_id, video=video)

        cache_rows[cache_key] = {
            "version": SUMMARY_CACHE_VERSION,
            "language": str(language).strip().lower(),
            "provider": str(provider).strip().lower(),
            "max_points": int(max_points),
            "model": str(model or "").strip(),
            "generated_at": now_iso(),
            "source_fingerprint": source_fingerprint,
            "result": deepcopy(response_payload),
        }
        video["summary_cache"] = deepcopy(cache_rows)
        self._persist_summary_cache_rows(video_id=video_id, cache_rows=cache_rows)

    def summarize_collection(self, *, source_ids, language, focus, provider, model):
        """Synthesize themes from indexed sources using cached key areas."""
        source_ids = collection_source_ids(source_ids)
        library = self.engine.library
        for source_id in source_ids:
            if source_id not in library.videos:
                raise KeyError(f"video_id not found: {source_id}")
        language = str(language or "en").strip().lower()
        if language not in SUMMARY_LANGUAGES:
            raise ValueError("language must be one of: en, ja")
        provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        model = self._resolve_llm_model(provider, model)
        return build_collection_summary(
            source_ids,
            language=language,
            focus=focus,
            provider=provider,
            model=model,
            key_areas_fn=self.generate_key_areas,
            retrieve_fn=self.retrieve,
            embed_fn=collection_embedding_fn(library.processor),
            llm=self._llm_text_response,
        )

    def summarize_video_transcript(
        self,
        *,
        video_id: str,
        language: str,
        provider: str = DEFAULT_ASK_PROVIDER,
        max_points: int = SUMMARY_MAX_POINTS,
        model: Optional[str] = None,
    ) -> dict:
        scoped_video_id = str(video_id or "").strip()
        if not scoped_video_id:
            raise ValueError("video_id is required")
        if scoped_video_id not in self.engine.library.videos:
            raise KeyError(f"video_id not found: {scoped_video_id}")

        scoped_provider = str(provider or DEFAULT_ASK_PROVIDER).strip().lower()
        if scoped_provider not in ASK_PROVIDERS:
            raise ValueError(_provider_error_message())
        scoped_model = self._resolve_llm_model(scoped_provider, model)

        scoped_language = str(language or "").strip().lower() or "en"
        if scoped_language not in SUMMARY_LANGUAGES:
            raise ValueError("language must be one of: en, ja")

        safe_max_points = int(max_points or SUMMARY_MAX_POINTS)
        if safe_max_points not in SUMMARY_ALLOWED_POINTS:
            raise ValueError("max_points must be 5")

        video = self.engine.library.videos.get(scoped_video_id, {})
        raw_chunks = video.get("chunks", [])
        chunk_count = len(
            [row for row in raw_chunks if str(row.get("raw_text") or "").strip()]
        )
        (
            full_transcript,
            full_transcript_backfilled,
        ) = self._resolve_summary_full_transcript(
            video=video,
        )
        segments = self._coerce_summary_segments(full_transcript.get("segments") or [])
        if not segments:
            raise ValueError("video has no transcript segments")

        cache_key = self._summary_cache_key(
            language=scoped_language,
            provider=scoped_provider,
            max_points=safe_max_points,
            model=scoped_model,
        )
        source_fingerprint = self._summary_source_fingerprint(
            full_transcript=full_transcript
        )
        cached_summary = self._get_summary_cache(
            video_id=scoped_video_id,
            video=video,
            cache_key=cache_key,
            source_fingerprint=source_fingerprint,
        )
        if cached_summary is not None:
            response = cached_summary["result"]
            response["video_id"] = scoped_video_id
            response["language"] = scoped_language
            response["provider"] = scoped_provider
            response["cached"] = True
            generation_details = dict(response.get("generation_details") or {})
            generation_details["source_basis"] = "full_transcript"
            generation_details["source_chunk_count"] = chunk_count
            generation_details["source_segment_count"] = len(segments)
            generation_details["full_transcript_backfilled"] = bool(
                full_transcript_backfilled
            )
            generation_details["cache_hit"] = True
            generation_details["cache_key"] = cache_key
            generation_details["cache_generated_at"] = (
                cached_summary.get("generated_at") or None
            )
            generation_details.setdefault(
                "primary_strategy", generation_details.get("strategy") or None
            )
            generation_details.setdefault("fallback_applied", False)
            generation_details.setdefault("fallback_reason", None)
            generation_details.setdefault("validation_relaxed", False)
            response["generation_details"] = generation_details
            return response

        transcript_lines = self._summary_transcript_lines(segments)
        transcript_size = len("\n".join(transcript_lines))
        fallback_applied = False
        fallback_reason: Optional[str] = None
        validation_relaxed = False

        if transcript_size <= SUMMARY_SINGLE_PASS_MAX_CHARS:
            primary_strategy = "single_pass"
            try:
                summary_result = self._summarize_transcript_single_pass(
                    transcript_lines=transcript_lines,
                    segments=segments,
                    language=scoped_language,
                    provider=scoped_provider,
                    max_points=safe_max_points,
                    model=scoped_model,
                )
            except SummaryGenerationError as exc:
                fallback_applied = True
                fallback_reason = str(exc)
                validation_relaxed = True
                summary_result = self._summarize_transcript_single_pass(
                    transcript_lines=transcript_lines,
                    segments=segments,
                    language=scoped_language,
                    provider=scoped_provider,
                    max_points=safe_max_points,
                    min_sentences=SUMMARY_RELAXED_MIN_SENTENCES,
                    max_sentences=SUMMARY_RELAXED_MAX_SENTENCES,
                    model=scoped_model,
                )
        else:
            primary_strategy = "compact_single_pass"
            try:
                summary_result = self._summarize_transcript_compact_single_pass(
                    segments=segments,
                    language=scoped_language,
                    provider=scoped_provider,
                    max_points=safe_max_points,
                    model=scoped_model,
                )
            except SummaryGenerationError as exc:
                fallback_applied = True
                fallback_reason = str(exc)
                try:
                    summary_result = self._summarize_transcript_map_reduce(
                        segments=segments,
                        language=scoped_language,
                        provider=scoped_provider,
                        max_points=safe_max_points,
                        model=scoped_model,
                    )
                except SummaryGenerationError as reduce_exc:
                    validation_relaxed = True
                    fallback_reason = (
                        f"{fallback_reason}; " f"reduce stage failed: {reduce_exc}"
                    )
                    summary_result = self._summarize_transcript_map_reduce(
                        segments=segments,
                        language=scoped_language,
                        provider=scoped_provider,
                        max_points=safe_max_points,
                        min_sentences=SUMMARY_RELAXED_MIN_SENTENCES,
                        max_sentences=SUMMARY_RELAXED_MAX_SENTENCES,
                        model=scoped_model,
                    )

        summary_items: List[dict] = []
        source = normalize_source(scoped_video_id, video.get("source"))
        timestamp_success_count = 0
        timestamp_failure_count = 0
        used_segment_counts: Dict[int, int] = {}
        for idx, item in enumerate(summary_result["items"], start=1):
            resolved_timestamp = self._resolve_theme_anchor_timestamp(
                item=item,
                segments=segments,
                used_segment_counts=used_segment_counts,
            )
            resolved_segment_index = resolved_timestamp.get("segment_index")
            if isinstance(resolved_segment_index, int):
                used_segment_counts[resolved_segment_index] = (
                    used_segment_counts.get(resolved_segment_index, 0) + 1
                )
            if resolved_timestamp["source"] == "anchor_match":
                timestamp_success_count += 1
            else:
                timestamp_failure_count += 1

            start = float(resolved_timestamp.get("start", 0.0))
            end = float(resolved_timestamp.get("end", start))
            title_default = (
                ("Intro" if idx == 1 else f"Topic {idx - 1}")
                if scoped_language == "en"
                else ("導入" if idx == 1 else f"トピック{idx - 1}")
            )
            summary_items.append(
                {
                    "rank": idx,
                    "title": str(item.get("title") or title_default),
                    "tldr": str(item.get("tldr") or "").strip(),
                    "anchor_text": str(item.get("anchor_text") or "").strip(),
                    "start": start,
                    "end": end,
                    "timestamp_source": resolved_timestamp["source"],
                    "segment_index": resolved_segment_index,
                    "url": timestamp_url(source, start),
                }
            )

        if timestamp_failure_count == 0:
            timestamp_source = "anchor_match"
        elif timestamp_success_count == 0:
            timestamp_source = "model_fallback"
        else:
            timestamp_source = "mixed"

        response = {
            "video_id": scoped_video_id,
            "language": scoped_language,
            "provider": summary_result["provider"],
            "model": summary_result["model"],
            "cached": False,
            "summary": summary_items,
            "generation_details": {
                "source_basis": "full_transcript",
                "source_chunk_count": chunk_count,
                "source_segment_count": len(segments),
                "full_transcript_backfilled": bool(full_transcript_backfilled),
                "cache_hit": False,
                "cache_key": cache_key,
                "cache_generated_at": None,
                "timestamp_source": timestamp_source,
                "timestamp_resolution_success_count": timestamp_success_count,
                "timestamp_resolution_failure_count": timestamp_failure_count,
                "strategy": summary_result["strategy"],
                "primary_strategy": primary_strategy,
                "fallback_applied": bool(fallback_applied),
                "fallback_reason": fallback_reason,
                "validation_relaxed": bool(validation_relaxed),
                "total_windows": int(summary_result.get("total_windows", 1)),
                "processed_windows": int(summary_result.get("processed_windows", 1)),
                "retry_count": int(summary_result.get("retry_count", 0)),
            },
        }
        if summary_result.get("cli_version"):
            response["cli_version"] = summary_result["cli_version"]
        self._put_summary_cache(
            video_id=scoped_video_id,
            video=video,
            cache_key=cache_key,
            source_fingerprint=source_fingerprint,
            language=scoped_language,
            provider=scoped_provider,
            max_points=safe_max_points,
            model=str(summary_result.get("model") or ""),
            response_payload=response,
        )

        return response
