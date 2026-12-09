"""Options and candidate selection for routed Ask evidence."""

import re
from collections import Counter
from dataclasses import dataclass
from itertools import chain, islice, zip_longest
from os import environ
from time import perf_counter
from unicodedata import normalize

from multilingual.reranker import (
    DEFAULT_RERANK_CANDIDATES,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RERANKER_REVISION,
)


EVIDENCE_OPTIONS = (
    "evidence_selection",
    "rerank_candidates",
    "rerank_min_per_source",
    "rerank_max_per_source",
    "rerank_query_mode",
    "reranker_model",
    "reranker_revision",
)
NAME_PUNCTUATION = str.maketrans({
    **dict.fromkeys("‘’‚‛", "'"),
    **dict.fromkeys("“”„‟", '"'),
    **dict.fromkeys("‐‑‒–—―−", "-"),
    "\ufe0e": None,
    "\ufe0f": None,
})
JAPANESE_FRAMING = re.compile(
    r"^(?:については|について|では)|(?:何を話していますか|について|ですか|ますか)$"
)


@dataclass(frozen=True)
class EvidenceSelection:
    evidence_selection: str
    rerank_candidates: int
    rerank_min_per_source: int
    rerank_max_per_source: int | None
    rerank_query_mode: str
    reranker_model: str
    reranker_revision: str | None

    @classmethod
    def resolve(cls, overrides=None):
        """Resolve Ask request or CLI options over environment defaults."""
        overrides = overrides or {}

        def option(key, default=None):
            value = overrides.get(key)
            if value is None:
                value = environ.get(f"YT_RAG_{key.upper()}", "").strip() or default
            return value

        def choice(key, default, choices):
            value = str(option(key, default)).strip().lower()
            if value not in choices:
                raise ValueError(f"{key} must be one of: {', '.join(choices)}")
            return value

        def integer(key, default, lower):
            value = option(key, default)
            if not re.fullmatch(r"[0-9]+", str(value)) or int(value) < lower:
                raise ValueError(f"{key} must be an integer >= {lower}")
            return int(value)

        mode = choice("evidence_selection", "merge", ("merge", "cross_encoder"))
        if mode == "merge":
            return cls(mode, DEFAULT_RERANK_CANDIDATES, 0, None, "raw",
                       DEFAULT_RERANKER_MODEL, DEFAULT_RERANKER_REVISION)
        query_mode = choice("rerank_query_mode", "raw", ("raw", "strip_names"))
        candidates = integer("rerank_candidates", DEFAULT_RERANK_CANDIDATES, 1)
        minimum = integer("rerank_min_per_source", 0, 0)
        maximum = (
            None if str(option("rerank_max_per_source", "none")).lower() == "none"
            else integer("rerank_max_per_source", None, 1)
        )
        if maximum is not None and maximum < minimum:
            raise ValueError("rerank_max_per_source must be >= rerank_min_per_source")
        model = option("reranker_model", DEFAULT_RERANKER_MODEL)
        if not isinstance(model, str) or not model.strip():
            raise ValueError("reranker_model must be a nonempty model ID")
        model = model.strip()
        revision = option(
            "reranker_revision",
            DEFAULT_RERANKER_REVISION if model == DEFAULT_RERANKER_MODEL else None,
        )
        if revision is not None:
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40}", revision):
                raise ValueError("reranker_revision must be a 40-character model commit")
            revision = revision.lower()
        if revision is None:
            raise ValueError("reranker_revision is required for a custom reranker_model")
        return cls(mode, candidates, minimum, maximum, query_mode, model, revision)


def _normalize_name_text(text):
    return normalize("NFKC", text).translate(NAME_PUNCTUATION)


def name_pattern(videos):
    """Match full stored episode titles, show names, and channel names."""
    names = set()
    for video in videos.values():
        source = video.get("source") or {}
        channel = source.get("channel") or {}
        # Ingestion stores the channel display name as `name`; older records used `title`.
        for name in (
            video.get("title"),
            (source.get("show") or {}).get("name"),
            channel.get("name"),
            channel.get("title"),
        ):
            if name and re.search(r"\w", name):
                names.add(_normalize_name_text(name).strip())
    # Latin names need word boundaries. Japanese particles can be adjacent.
    patterns = []
    for name in sorted(names, key=lambda name: (-len(name), name)):
        left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", name, re.I) else ""
        right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", name, re.I) else ""
        patterns.append(left + re.escape(name) + right)
    return re.compile("|".join(patterns), re.I) if patterns else None


def _content_characters(text):
    content = "".join(character for character in text if character.isalnum())
    return len(JAPANESE_FRAMING.sub("", content))


def strip_names(query, pattern):
    """Strip known names only when enough of the query's content remains."""
    if pattern is None:
        return query
    normalized = _normalize_name_text(query)
    cleaned, matches = pattern.subn(" ", normalized)
    if not matches:
        return query
    cleaned = " ".join(cleaned.split())
    remaining = _content_characters(cleaned)
    return cleaned if remaining >= 4 and 10 * remaining >= 3 * _content_characters(normalized) else query


def prioritize_sources(rows, minimum, source_id):
    """Move each source's first few rows ahead of the rest in ranked rounds."""
    counts = Counter()

    def round_number(row):
        source = source_id(row)
        counts[source] += 1
        return min(counts[source], minimum + 1)

    return sorted(rows, key=round_number) if minimum else rows


def _source_balanced_pool(scopes, source_ids, limit, chunk_identity):
    by_source = {source: [] for source in source_ids}
    if not by_source:
        return []

    seen = set()
    for scope in scopes:
        for candidate in sorted(scope, key=lambda item: item[0]["rank"]):
            row = candidate[0]
            key = chunk_identity(row)
            if key not in seen:
                seen.add(key)
                by_source[row["video_id"]].append(candidate)

    quota = max(3, (limit + len(by_source) - 1) // len(by_source))

    def rounds(start, stop):
        per_source = (islice(rows, start, stop) for rows in by_source.values())
        for level in zip_longest(*per_source):
            yield from (candidate for candidate in level if candidate is not None)

    # Overfull rounds are cut in routing order. Sparse sources cede unused slots.
    return list(islice(chain(rounds(0, quota), rounds(quota, None)), limit))


def select_evidence(
    scopes, *, source_ids, options, k, reranker, chunk_identity, pattern,
    untranslated_languages=(),
):
    """Score one bounded pool of language-matched query/chunk pairs."""
    k = max(1, int(k))
    candidates = _source_balanced_pool(scopes, source_ids, options.rerank_candidates, chunk_identity)
    rows = [
        dict(row, scope_rank=row.get("rank"), scope_score=row.get("score"), rank=rank)
        for rank, (row, _, _) in enumerate(candidates, start=1)
    ]
    queries = {}
    for _, query, language in candidates:
        if language not in queries:
            queries[language] = strip_names(query, pattern)
    started = perf_counter()
    outcome = (
        reranker.rerank_queries([queries[language] for _, _, language in candidates], rows)
        if rows else {"applied": False, "error": None, "scored_count": 0}
    )
    latency_ms = round((perf_counter() - started) * 1000, 3) if rows else 0.0
    ranked = outcome["rows"] if outcome["applied"] else []
    ordered = prioritize_sources(ranked, options.rerank_min_per_source, lambda row: row["video_id"])
    counts = Counter()
    selected = []
    for row in ordered:
        source = row["video_id"]
        if options.rerank_max_per_source is None or counts[source] < options.rerank_max_per_source:
            selected.append(row)
            counts[source] += 1
        if len(selected) == k:
            break
    selected.sort(key=lambda row: row["rank"])
    selected = [dict(row, rank=rank) for rank, row in enumerate(selected, start=1)]
    trace = {
        "mode": "cross_encoder",
        "effective_mode": "cross_encoder" if outcome["applied"] else "merge",
        "query_mode": options.rerank_query_mode,
        "model": options.reranker_model,
        "revision": options.reranker_revision,
        "candidate_count": len(rows),
        "pool_counts_by_source": dict.fromkeys(source_ids, 0) | dict(
            Counter(row["video_id"] for row in rows)
        ),
        "untranslated_variant": bool(ranked and any(
            language in untranslated_languages for _, _, language in candidates
        )),
        "scored_count": outcome["scored_count"],
        "latency_ms": latency_ms,
        "error": outcome["error"],
        "candidates": [
            {
                "chunk_id": chunk_identity(row),
                "video_id": row["video_id"],
                "language": candidates[row["pre_rerank_rank"] - 1][2],
                "rerank_score": row["rerank_score"],
            }
            for row in ranked
        ],
    }
    return selected, trace
