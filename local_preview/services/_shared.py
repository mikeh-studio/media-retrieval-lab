"""Constants and helpers shared by the local API and its service mixins."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional

from local_preview.cli_llm import CLI_MODELS

try:
    import anthropic
except Exception:  # pragma: no cover
    anthropic = None

try:
    import openai
    from openai import OpenAI
except Exception:  # pragma: no cover
    openai = None
    OpenAI = None

ROOT_DIR = Path(__file__).resolve().parents[2]
TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
JP_CHAR_RE = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]")
ASK_PROVIDERS = {"chatgpt", "claude", "sakana"} | CLI_MODELS.keys()
DEFAULT_ASK_PROVIDER = "chatgpt"

SUMMARY_LANGUAGES = {"en", "ja"}
SUMMARY_MAX_POINTS = 5
SUMMARY_ALLOWED_POINTS = {5}
STUDY_DEFAULT_CARD_COUNT = 8
STUDY_DEFAULT_FOCUS_PRESET = "main_ideas"


def _jaccard_similarity(left: List[str], right: List[str]) -> float:
    left_set = {tok for tok in left if tok}
    right_set = {tok for tok in right if tok}
    if not left_set or not right_set:
        return 0.0
    union = left_set | right_set
    if not union:
        return 0.0
    return len(left_set & right_set) / len(union)


def _provider_error_message(extra: Optional[set] = None) -> str:
    providers = sorted(ASK_PROVIDERS | (extra or set()))
    return f"provider must be one of: {', '.join(providers)}"


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _chmod_private(path: Path) -> None:
    """Best-effort chmod for local files that may contain transcripts or user history."""
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _extract_json_payload(raw_text: str) -> Any:
    text = str(raw_text or "").strip()
    if not text:
        raise ValueError("LLM returned empty content.")

    fenced = re.findall(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    candidates = [entry.strip() for entry in fenced if entry.strip()]
    if text not in candidates:
        candidates.append(text)

    def _parse_candidate(candidate: str) -> Any:
        candidate = candidate.strip()
        if not candidate:
            raise ValueError("Empty JSON candidate.")
        return json.loads(candidate)

    for candidate in candidates:
        try:
            return _parse_candidate(candidate)
        except Exception:
            pass

        start_positions = []
        brace_idx = candidate.find("{")
        bracket_idx = candidate.find("[")
        if brace_idx >= 0:
            start_positions.append(brace_idx)
        if bracket_idx >= 0:
            start_positions.append(bracket_idx)
        if not start_positions:
            continue

        start = min(start_positions)
        for end in range(len(candidate), start + 1, -1):
            chunk = candidate[start:end].strip()
            if not chunk:
                continue
            if chunk[0] not in "{[":
                continue
            if (chunk[0] == "{" and chunk[-1] != "}") or (
                chunk[0] == "[" and chunk[-1] != "]"
            ):
                continue
            try:
                return _parse_candidate(chunk)
            except Exception:
                continue

    raise ValueError("Could not parse JSON payload from LLM output.")


class UnusableReplyError(ValueError):
    """The provider answered, but its reply was cut off, declined or empty."""
