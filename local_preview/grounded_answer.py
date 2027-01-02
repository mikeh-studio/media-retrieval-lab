"""Helpers for citation-backed grounded answers in the local preview API."""

from __future__ import annotations

import copy
import re
from typing import Callable, Dict, List, Optional, Tuple

from multilingual.source_model import canonical_url, normalize_source, timestamp_url


ANSWER_STATUSES = {"answered", "insufficient_evidence", "error"}
ANSWER_CONFIDENCE_LEVELS = {"high", "medium", "low"}
INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")
# Working fields of the answer schema. A model sometimes ends its answer text with one.
STRAY_FIELD_RE = re.compile(
    r"(?:(?:^|(?<=[\s.!?。！？\])]))[\"'`]?(?:question_says|excerpts_say|parts_answered)[\"'`]?[:：]?\s*)+$"
)
# Sentence ends: Japanese stops, or English stops before a new sentence.
SENTENCE_END_RE = re.compile(
    r"[。！？](?![」』）！？])|[.!?][\"'”’)]*(?=\s+(?:\[\d+\]|[\"'“‘(]?[A-Z0-9\u3040-\u30ff\u4e00-\u9fff「『]))"
    r"|[.!?][\"'”’)]*(?=\s*$)"
)
ABBREVIATION_RE = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|st|jr|sr|vs|no|etc|e\.g|i\.e)|\b[A-Z])\.$", re.IGNORECASE
)
# Sentences that only say something is missing. No excerpt supports an absence.
MISSING_EVIDENCE_RE = re.compile(
    r"\b(?:excerpts?|evidence|passages?|transcripts?)\b.*(?:\bnot\b|n't\b|\bno\b|\bnever\b)"
    r"|(?:\bnot|n't)\s+(?:stated|mentioned|covered|specified|explained|given|provided|addressed|described|discussed)\b"
    r"|(?:抜粋|引用箇所|書き起こし).*(?:ません|ない)|(?:記載|言及|情報)[はが]?(?:され)?(?:ありません|ていません|ない)",
    re.IGNORECASE,
)
QUOTE_PAIRS = ("「」", "『』", "（）", "“”", "()")
MARKER_GROUP_RE = re.compile(r"\s*\[\d+\](?:\s*\[\d+\])*")
SNIPPET_MAX_CHARS = 240
CONFIDENCE_ORDER = {"low": 0, "medium": 1, "high": 2}


def format_timestamp_label(seconds: float) -> str:
    """Return a compact label for a playback offset."""
    total_seconds = max(0, int(float(seconds or 0.0)))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    remaining = total_seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{remaining:02d}"
    return f"{minutes}:{remaining:02d}"


def format_timestamp_range_label(start_seconds: float, end_seconds: float) -> str:
    """Return a compact range label for transcript evidence."""
    return (
        f"{format_timestamp_label(start_seconds)}"
        f"-{format_timestamp_label(max(float(end_seconds or 0.0), float(start_seconds or 0.0)))}"
    )


def _truncate_snippet(text: str, max_chars: int = SNIPPET_MAX_CHARS) -> str:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) <= max_chars:
        return clean
    return clean[: max_chars - 1].rstrip() + "…"


def _source_payload(row: dict, video_id: str, source_type: str) -> dict | None:
    """Return stable provenance without conflating it with evidence source_type."""
    raw = row.get("source")
    if not isinstance(raw, dict) and source_type == "ocr":
        return None
    return normalize_source(video_id, raw, legacy=True)


def default_insufficient_answer(language: str) -> str:
    if language == "ja":
        return "取得された書き起こし断片だけでは、確かな根拠を持って回答できません。"
    return "Insufficient transcript evidence to answer confidently from the retrieved excerpts."


def default_error_answer(language: str) -> str:
    if language == "ja":
        return "回答生成は現在利用できません。取得された根拠チャンクを確認してください。"
    return "Answer generation is currently unavailable. You can still inspect the retrieved evidence."


# Every evidence warning in both languages, so a decision made for one answer
# language can be shown in another. Each ``_warning_text`` call must use a pair
# listed here (a test checks it).
EVIDENCE_WARNING_PAIRS = (
    ("No transcript chunks matched the question.",
     "質問に合う書き起こしチャンクが見つかりませんでした。"),
    ("The excerpts match only part of the question.",
     "抜粋は質問の一部にしか一致しません。"),
    ("The answer relies mainly on a single excerpt.",
     "根拠は主に1つの抜粋に依存しています。"),
    ("The best retrieved chunk is too weak to support a grounded answer.",
     "最上位の取得チャンクだけでは、根拠として弱すぎます。"),
    ("Retrieved evidence is too thin or weakly matched to answer confidently.",
     "取得された根拠は薄く、質問との一致も弱いため、確信を持って回答できません。"),
    ("Retrieved evidence is split across weakly supported chunks.",
     "取得された根拠が複数の弱いチャンクに分散しています。"),
)
_WARNING_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    text: {"en": english, "ja": japanese}
    for english, japanese in EVIDENCE_WARNING_PAIRS
    for text in (english, japanese)
}


def _warning_text(language: str, english: str, japanese: str) -> str:
    return japanese if language == "ja" else english


def localize_evidence_warnings(warnings: List[str], language: str) -> List[str]:
    """Render evidence-check warnings in ``language``; unknown text is kept."""
    target = "ja" if language == "ja" else "en"
    return [
        _WARNING_TRANSLATIONS.get(warning, {}).get(target, warning) for warning in warnings
    ]


def _clamp(value: float, lower: float = 0.0, upper: float = 1.0) -> float:
    return max(lower, min(upper, float(value)))


def cap_confidence(confidence: str, confidence_cap: str) -> str:
    """Cap model confidence using a deterministic upper bound."""
    scoped_confidence = (
        str(confidence or "low").strip().lower()
        if str(confidence or "low").strip().lower() in ANSWER_CONFIDENCE_LEVELS
        else "low"
    )
    scoped_cap = (
        str(confidence_cap or "low").strip().lower()
        if str(confidence_cap or "low").strip().lower() in ANSWER_CONFIDENCE_LEVELS
        else "low"
    )
    return (
        scoped_confidence
        if CONFIDENCE_ORDER[scoped_confidence] <= CONFIDENCE_ORDER[scoped_cap]
        else scoped_cap
    )


def build_citation_catalog(rows: List[dict]) -> List[dict]:
    """Map retrieved evidence rows into stable citation payloads."""
    citations: List[dict] = []
    for citation_id, row in enumerate(rows or [], start=1):
        video_id = str(row.get("video_id") or "").strip()
        if not video_id:
            continue
        source_type = str(row.get("source_type") or "transcript").strip().lower()
        source = _source_payload(row, video_id, source_type)
        start_seconds = float(row.get("start", 0.0))
        end_seconds = float(row.get("end", start_seconds))
        if source_type == "ocr":
            end_seconds = start_seconds
            video_url = str(row.get("video_url") or "").strip()
            url = str(row.get("url") or "").strip()
            timestamp_range_label = str(
                row.get("timestamp_hhmmss") or format_timestamp_label(start_seconds)
            )
            reason = f"Retrieved OCR frame #{int(row.get('rank') or citation_id)} for the question."
        else:
            video_url = str(row.get("video_url") or canonical_url(source)).strip()
            url = str(row.get("url") or timestamp_url(source, start_seconds)).strip()
            timestamp_range_label = format_timestamp_range_label(
                start_seconds, end_seconds
            )
            reason = f"Retrieved chunk #{int(row.get('rank') or citation_id)} for the question."
        citations.append(
            {
                "citation_id": citation_id,
                "source_type": source_type,
                "video_id": video_id,
                "video_title": str(row.get("video_title") or video_id).strip(),
                "video_url": video_url,
                "source": source,
                "chunk_id": (
                    f"{video_id}:{int(row['chunk_index'])}"
                    if row.get("chunk_index") is not None
                    else f"{video_id}:{source_type}:{int(start_seconds * 1000)}:{int(end_seconds * 1000)}"
                ),
                "chunk_index": row.get("chunk_index"),
                "frame_id": row.get("frame_id"),
                "frame_path": row.get("frame_path") or (row.get("metadata") or {}).get("frame_path"),
                "language": str(row.get("language") or "").strip(),
                "start_seconds": start_seconds,
                "end_seconds": end_seconds,
                "timestamp_label": format_timestamp_label(start_seconds),
                "timestamp_range_label": timestamp_range_label,
                "snippet": _truncate_snippet(row.get("text") or ""),
                "reason": reason,
                "url": url,
                "rank": int(row.get("rank") or citation_id),
                "score": row.get("score"),
                "dense_score": row.get("dense_score"),
                "lexical_score": row.get("lexical_score"),
                "hybrid_score": row.get("hybrid_score"),
                "pre_rerank_rank": row.get("pre_rerank_rank"),
                "pre_rerank_score": row.get("pre_rerank_score"),
                "rerank_score": row.get("rerank_score"),
                "text": str(row.get("text") or "").strip(),
            }
        )
    return citations


def build_retrieved_chunks_payload(rows: List[dict]) -> List[dict]:
    """Return a lightweight debug payload derived from retrieved rows."""
    return [
        {
            "source_type": source_type,
            "video_id": video_id,
            "video_title": str(row.get("video_title") or "").strip(),
            "video_url": str(
                row.get("video_url")
                or ("" if source_type == "ocr" else canonical_url(source))
            ).strip(),
            "source": source,
            "language": str(row.get("language") or "").strip(),
            "chunk_index": row.get("chunk_index"),
            "frame_id": row.get("frame_id"),
            "frame_path": row.get("frame_path") or (row.get("metadata") or {}).get("frame_path"),
            "start_seconds": float(row.get("start", 0.0)),
            "end_seconds": float(row.get("end", row.get("start", 0.0))),
            "timestamp_label": format_timestamp_label(row.get("start", 0.0)),
            "timestamp_range_label": (
                str(row.get("timestamp_hhmmss") or format_timestamp_label(row.get("start", 0.0)))
                if source_type == "ocr"
                else format_timestamp_range_label(
                    row.get("start", 0.0), row.get("end", row.get("start", 0.0))
                )
            ),
            "url": str(
                row.get("url")
                or (
                    ""
                    if source_type == "ocr"
                    else timestamp_url(source, row.get("start", 0.0))
                )
            ).strip(),
            "rank": int(row.get("rank") or 0) or None,
            "score": row.get("score"),
            "pre_rerank_rank": row.get("pre_rerank_rank"),
            "pre_rerank_score": row.get("pre_rerank_score"),
            "rerank_score": row.get("rerank_score"),
            "snippet": _truncate_snippet(row.get("text") or "", max_chars=180),
        }
        for row in rows or []
        for video_id in [str(row.get("video_id") or "").strip()]
        if video_id
        for source_type in [str(row.get("source_type") or "transcript").strip().lower()]
        for source in [_source_payload(row, video_id, source_type)]
    ]


def build_grounded_answer_messages(
    *, question: str, citations: List[dict], answer_language: str
) -> Tuple[str, str]:
    """Return the system and user prompt for grounded answer generation."""
    language_instruction = (
        "Answer in Japanese." if answer_language == "ja" else "Answer in English."
    )
    evidence_lines = []
    for citation in citations:
        source_label = "OCR" if citation.get("source_type") == "ocr" else "Transcript"
        locator_label = "Frame" if citation.get("source_type") == "ocr" else "URL"
        locator_value = citation.get("frame_path") or citation.get("url") or "-"
        source = (
            citation.get("source")
            if isinstance(citation.get("source"), dict)
            else {}
        )
        channel = (
            source.get("channel")
            if isinstance(source.get("channel"), dict)
            else {}
        )
        platform = str(source.get("platform") or "").strip()
        provenance = "YouTube" if platform.lower() == "youtube" else platform.title()
        if channel.get("name"):
            provenance = f"{provenance or 'YouTube'} channel: {channel['name']}"
        evidence_lines.append(
            "\n".join(
                [
                    f"[{citation['citation_id']}] {citation['video_title']} | {citation['timestamp_range_label']}",
                    f"Provenance: {provenance}" if provenance else "Provenance: unavailable",
                    f"{locator_label}: {locator_value}",
                    f"{source_label}: {citation['text']}",
                ]
            )
        )

    system_prompt = (
        "You answer questions only from the provided transcript and OCR evidence.\n"
        f"{language_instruction}\n"
        "Use only the provided evidence excerpts.\n"
        "Do not invent facts, names, dates, or conclusions.\n"
        "Cite every key claim inline with square-bracket markers like [1] or [2].\n"
        "End every sentence that states a fact from the evidence with its own markers, even when consecutive sentences share a source.\n"
        "If the evidence answers some parts of the question, return status='answered': answer those parts with citations, "
        "say plainly in the answer which parts the excerpts do not cover, add a warning naming them, and keep confidence at most medium.\n"
        "Before answering, fill premises with the details the question states as fact rather than asks about: who did what, names and roles, "
        "numbers, dates, order, direction, whether something happened, and words like 'all', 'only' or 'first'. "
        "Use an empty list if it states none. Compare each one with the excerpts, word by word, and choose a verdict:\n"
        "- contradicted: an excerpt gives a different person, number, date, order, direction or outcome, or an exception to 'all' or 'only'. "
        "Put what the excerpt says instead in excerpts_say.\n"
        "- supported: an excerpt agrees, even with a different spelling or looser wording.\n"
        "- not_covered: the excerpts do not settle it. Silence never contradicts a premise.\n"
        "An excerpt about a different season, year, episode, event or segment than the one asked about neither contradicts a premise nor answers the question. "
        "If you cannot tell which one an excerpt is about, say so instead of assuming it is the one asked about.\n"
        "If a premise is contradicted, open the answer by saying plainly which part of the question is wrong and what is true instead, with markers. "
        "Do not soften this to 'the excerpts do not establish it', and do not just give the right fact without saying that the question had it wrong. "
        "Then answer whatever still makes sense to answer, and return status='answered'. "
        "Never call the question wrong over a premise that is supported or not_covered.\n"
        "Return status='insufficient_evidence' only when the excerpts answer no part of the question and correct nothing in it.\n"
        "In parts_answered, list each thing the question asks for that your answer actually gives. "
        "Related background does not count, and neither does saying that something is missing. "
        "Correcting a mistake in the question counts. "
        "If the list is empty, return status='insufficient_evidence' and say what is missing.\n"
        "If the evidence conflicts, say so in the answer, keep confidence low, and add a warning.\n"
        "Return strict JSON only with this schema:\n"
        "{\n"
        '  "premises": [{"question_says": "detail the question takes for granted", "excerpts_say": "what the excerpts say about it", '
        '"verdict": "supported" | "contradicted" | "not_covered"}],\n'
        '  "parts_answered": ["what the question asked for and the answer gives"],\n'
        '  "status": "answered" | "insufficient_evidence",\n'
        '  "confidence": "high" | "medium" | "low",\n'
        '  "answer": "concise answer text with inline citations like [1]",\n'
        '  "citations": [{"citation_id": 1, "reason": "why this excerpt supports the answer"}],\n'
        '  "warnings": ["optional warning"],\n'
        '  "has_conflict": false\n'
        "}\n"
        "Only cite citation_ids that exist in the evidence list."
    )
    user_message = (
        f"Question:\n{question.strip()}\n\n"
        "Evidence excerpts:\n"
        f"{chr(10).join(evidence_lines)}\n\n"
        "Return strict JSON only."
    )
    return system_prompt, user_message


def _normalize_dense_signal(row: dict) -> float:
    dense_score = row.get("dense_score", row.get("score"))
    if dense_score is None:
        return 0.0
    return _clamp((float(dense_score) - 0.55) / 0.30)


def _normalize_lexical_signal(row: dict, top_lexical_score: float) -> float:
    lexical_score = row.get("lexical_score", row.get("score"))
    if lexical_score is None or top_lexical_score <= 0.0:
        return 0.0
    return _clamp(float(lexical_score) / top_lexical_score)


def _assess_rows(
    *,
    question: str,
    rows: List[dict],
    retrieval_mode: str,
    tokenize_fn: Callable[[str, str], List[str]],
    answer_language: str,
    query_language: Optional[str] = None,
) -> Tuple[List[dict], List[set]]:
    """Score each row against ``question``; return the rows and question parts."""
    # Language the query was tokenized in. When the caller translated the
    # question into the evidence language (query_language set), overlap is
    # computed in that language; otherwise it falls back to the answer
    # language. Cross-lingual detection below compares each row against this,
    # not the answer language, so a translated same-language assessment is not
    # misclassified as cross-lingual.
    query_lang = str(query_language or answer_language or "").strip().lower()
    query_tokens = tokenize_fn(question, query_language or answer_language)
    query_token_set = {token for token in query_tokens if token}
    part_token_sets = _question_part_token_sets(
        question, query_language or answer_language, tokenize_fn
    )
    top_lexical_score = max(
        float(row.get("lexical_score", 0.0) or 0.0) for row in rows or [{}]
    )
    scoped_mode = str(retrieval_mode or "hybrid").strip().lower()
    assessed_rows = []

    for row in rows:
        text = str(row.get("text") or "").strip()
        row_language = str(row.get("language") or query_lang).strip().lower()
        row_tokens = tokenize_fn(text, row_language)
        row_token_set = {token for token in row_tokens if token}
        overlap_ratio = (
            len(query_token_set & row_token_set) / max(len(query_token_set), 1)
            if query_token_set
            else 0.0
        )
        rank = int(row.get("rank") or (len(assessed_rows) + 1))
        rank_signal = _clamp(1.0 - ((rank - 1) / 5.0))
        dense_signal = _normalize_dense_signal(row)
        lexical_signal = _normalize_lexical_signal(row, top_lexical_score)
        overlap_signal = _clamp(overlap_ratio / 0.6)

        # Lexical token overlap only makes sense within a single language. When
        # the question language differs from the evidence language (e.g. an
        # English question over Japanese transcripts), the two token sets never
        # intersect, so a raw overlap of 0 would veto otherwise-strong
        # cross-lingual dense matches surfaced by the multilingual embedder.
        # For those rows with an explicit dense signal, drop the lexical-overlap
        # term from the score and use normalized dense similarity as the proxy
        # that the sufficiency thresholds gate on. Without a real dense score,
        # retain the lexical gate so a generic/lexical score cannot masquerade
        # as semantic similarity.
        same_language = row_language == query_lang
        use_cross_lingual_dense_proxy = (
            not same_language
            and scoped_mode in {"dense", "hybrid"}
            and row.get("dense_score") is not None
        )
        weighted_components = [
            (0.15, rank_signal),
        ]
        # A multi-part question spreads its tokens over several sub-questions, so an
        # excerpt that fully answers one part can look weak against the whole.
        part_overlap = max(
            (len(part & row_token_set) / len(part) for part in part_token_sets),
            default=0.0,
        )
        tail_components = []
        if scoped_mode in {"dense", "hybrid"}:
            tail_components.append((0.25, dense_signal))
        if scoped_mode in {"lexical", "hybrid"}:
            tail_components.append((0.15, lexical_signal))

        def strength(overlap_component):
            components = weighted_components + overlap_component + tail_components
            weight_sum = sum(weight for weight, _ in components)
            return (
                sum(weight * signal for weight, signal in components) / weight_sum
                if weight_sum > 0.0
                else 0.0
            )

        if not use_cross_lingual_dense_proxy:
            effective_overlap = overlap_ratio
            evidence_strength = strength([(0.45, overlap_signal)])
            part_effective_overlap = max(overlap_ratio, part_overlap)
            part_evidence_strength = strength(
                [(0.45, _clamp(part_effective_overlap / 0.6))]
            )
        else:
            effective_overlap = part_effective_overlap = dense_signal
            evidence_strength = part_evidence_strength = strength([])
        assessed_rows.append(
            {
                "row": row,
                "rank": rank,
                "overlap_ratio": overlap_ratio,
                "effective_overlap": effective_overlap,
                "dense_signal": dense_signal,
                "lexical_signal": lexical_signal,
                "evidence_strength": evidence_strength,
                "part_effective_overlap": part_effective_overlap,
                "part_evidence_strength": part_evidence_strength,
            }
        )

    return assessed_rows, part_token_sets


def assess_grounded_answer_evidence(
    *,
    question: str,
    rows: List[dict],
    retrieval_mode: str,
    tokenize_fn: Callable[[str, str], List[str]],
    answer_language: str,
    query_language: Optional[str] = None,
) -> dict:
    """Decide whether retrieval evidence is strong enough to justify generation."""
    if not rows:
        return _no_results(answer_language)

    assessed_rows, part_token_sets = _assess_rows(
        question=question,
        rows=rows,
        retrieval_mode=retrieval_mode,
        tokenize_fn=tokenize_fn,
        answer_language=answer_language,
        query_language=query_language,
    )
    return _decide(assessed_rows, len(rows), answer_language, bool(part_token_sets))


def assess_scoped_evidence(
    scopes: List[dict],
    *,
    tokenize_fn: Callable[[str, str], List[str]],
    answer_language: str,
) -> dict:
    """Decide on evidence gathered by several searches, each judged on its own terms.

    Each scope is a dict with ``question``, ``rows``, ``retrieval_mode`` and
    ``query_language``: its rows are scored against its own question, in its own
    retrieval mode and at their own ranks. The scored rows are then pooled, so
    excerpts from different language searches that support the answer count
    together, as they would within one search.
    """
    assessed_rows: List[dict] = []
    row_count = 0
    has_parts = False
    for scope in scopes:
        if not scope.get("rows"):
            continue
        scored, parts = _assess_rows(
            question=scope["question"],
            rows=scope["rows"],
            retrieval_mode=scope.get("retrieval_mode") or "hybrid",
            tokenize_fn=tokenize_fn,
            answer_language=answer_language,
            query_language=scope.get("query_language"),
        )
        assessed_rows.extend(scored)
        row_count += len(scope["rows"])
        has_parts = has_parts or bool(parts)
    if not assessed_rows:
        return _no_results(answer_language)
    return _decide(assessed_rows, row_count, answer_language, has_parts)


def _no_results(answer_language: str) -> dict:
    return {
        "sufficient": False,
        "confidence_cap": "low",
        "warnings": [
            _warning_text(
                answer_language,
                "No transcript chunks matched the question.",
                "質問に合う書き起こしチャンクが見つかりませんでした。",
            )
        ],
        "reason_code": "no_results",
    }


def _decide(assessed_rows: List[dict], row_count: int, answer_language: str, has_parts: bool) -> dict:
    """Turn scored rows into a decision, trying question parts if the whole fails."""
    decision = _evidence_decision(
        assessed_rows, row_count, answer_language, "evidence_strength", "effective_overlap"
    )
    if decision["sufficient"] or not has_parts:
        return decision
    partial = _evidence_decision(
        assessed_rows,
        row_count,
        answer_language,
        "part_evidence_strength",
        "part_effective_overlap",
    )
    if not partial["sufficient"]:
        return decision
    return {
        "sufficient": True,
        "confidence_cap": "medium" if partial["confidence_cap"] == "high" else partial["confidence_cap"],
        "warnings": [
            _warning_text(
                answer_language,
                "The excerpts match only part of the question.",
                "抜粋は質問の一部にしか一致しません。",
            ),
            *partial["warnings"],
        ],
        "reason_code": "partial_question_support",
    }


def _question_part_token_sets(
    question: str, language: Optional[str], tokenize_fn: Callable[[str, str], List[str]]
) -> List[set]:
    """Token sets for the listed parts of a multi-part question.

    Parts are split at commas, semicolons and English "and"/"or"; a single-part
    question returns no parts. One-token parts are too generic to count.
    """
    parts = [
        part
        for part in re.split(r"[,;、，；]|\b(?:and|or)\b", question, flags=re.IGNORECASE)
        if part.strip()
    ]
    if len(parts) < 2:
        return []
    token_sets = []
    for part in parts:
        tokens = {token for token in tokenize_fn(part, language) if token}
        if len(tokens) >= 2:
            token_sets.append(tokens)
    return token_sets


def _evidence_decision(
    assessed_rows: List[dict],
    row_count: int,
    answer_language: str,
    strength_key: str,
    overlap_key: str,
) -> dict:
    assessed_rows = sorted(
        assessed_rows,
        key=lambda item: (item[strength_key], -item["rank"]),
        reverse=True,
    )
    top_row = assessed_rows[0]
    runner_up = assessed_rows[1] if len(assessed_rows) > 1 else None
    supporting_rows = [
        item
        for item in assessed_rows
        if item[strength_key] >= 0.55 and item[overlap_key] >= 0.18
    ]

    if len(supporting_rows) >= 2:
        confidence_cap = (
            "high"
            if top_row[strength_key] >= 0.78
            and supporting_rows[1][strength_key] >= 0.60
            else "medium"
        )
        return {
            "sufficient": True,
            "confidence_cap": confidence_cap,
            "warnings": [],
            "reason_code": "multi_chunk_support",
        }

    strong_single = (
        top_row[strength_key] >= 0.72 and top_row[overlap_key] >= 0.28
    )
    weak_runner_up = runner_up is None or runner_up[strength_key] < 0.48
    if strong_single and weak_runner_up:
        return {
            "sufficient": True,
            "confidence_cap": "medium",
            "warnings": [
                _warning_text(
                    answer_language,
                    "The answer relies mainly on a single excerpt.",
                    "根拠は主に1つの抜粋に依存しています。",
                )
            ],
            "reason_code": "strong_single_chunk",
        }

    if row_count == 1:
        warning = _warning_text(
            answer_language,
            "The best retrieved chunk is too weak to support a grounded answer.",
            "最上位の取得チャンクだけでは、根拠として弱すぎます。",
        )
        return {
            "sufficient": False,
            "confidence_cap": "low",
            "warnings": [warning],
            "reason_code": "single_weak_chunk",
        }

    warning = _warning_text(
        answer_language,
        "Retrieved evidence is too thin or weakly matched to answer confidently.",
        "取得された根拠は薄く、質問との一致も弱いため、確信を持って回答できません。",
    )
    if runner_up and runner_up[strength_key] >= 0.45:
        warning = _warning_text(
            answer_language,
            "Retrieved evidence is split across weakly supported chunks.",
            "取得された根拠が複数の弱いチャンクに分散しています。",
        )
        reason_code = "mixed_signals"
    else:
        reason_code = "thin_support"
    return {
        "sufficient": False,
        "confidence_cap": "low",
        "warnings": [warning],
        "reason_code": reason_code,
    }


def _cite_every_sentence(answer: str) -> str:
    """Copy markers back to the uncited sentences right before a cited one.

    Models often write "A. B. [1]" and mean [1] for both, but a reader cannot
    tell that A has a source. Markers never cross a line break or a sentence
    that only says something is missing.
    """
    return "\n".join(_cite_line(line) for line in answer.split("\n"))


def _inside_quote(text: str) -> bool:
    return text.count('"') % 2 == 1 or any(
        text.count(opening) > text.count(closing) for opening, closing in QUOTE_PAIRS
    )


def split_sentences(line: str) -> List[tuple]:
    """Split one line into ``(end, text)`` pairs.

    ``end`` is where the sentence stops, before its markers; ``text`` includes
    the markers that follow it.
    """
    sentences = []
    start = 0
    for match in SENTENCE_END_RE.finditer(line):
        text = line[start:match.end()]
        if match.start() < start or ABBREVIATION_RE.search(text) or _inside_quote(text):
            continue
        end = match.end()
        trailing = MARKER_GROUP_RE.match(line, end)
        stop = trailing.end() if trailing else end
        sentences.append((end, line[start:stop]))
        start = stop
    if line[start:].strip():
        sentences.append((len(line), line[start:]))
    return sentences


def _cite_line(line: str) -> str:
    sentences = split_sentences(line)
    cited = []
    for end, text in reversed(sentences):
        if markers := INLINE_CITATION_RE.findall(text):
            cited = list(dict.fromkeys(markers))
        elif MISSING_EVIDENCE_RE.search(text):
            cited = []
        elif cited:
            space = "" if line[end - 1] in "。！？" else " "
            line = line[:end] + space + "".join(f"[{marker}]" for marker in cited) + line[end:]
    return line


def normalize_grounded_answer_payload(
    *,
    raw_payload: dict,
    citations: List[dict],
    answer_language: str,
) -> dict:
    """Normalize model output into a stable grounded-answer response payload."""
    citation_index: Dict[int, dict] = {
        int(citation["citation_id"]): citation for citation in citations
    }
    status = str(raw_payload.get("status") or "insufficient_evidence").strip().lower()
    if status not in ANSWER_STATUSES - {"error"}:
        status = "insufficient_evidence"

    confidence = str(raw_payload.get("confidence") or "low").strip().lower()
    if confidence not in ANSWER_CONFIDENCE_LEVELS:
        confidence = "low"

    answer = STRAY_FIELD_RE.sub("", str(raw_payload.get("answer") or "").strip()).strip()
    warnings = [
        str(item).strip()
        for item in (raw_payload.get("warnings") or [])
        if str(item).strip()
    ]
    has_conflict = bool(raw_payload.get("has_conflict"))

    normalized_citations: List[dict] = []
    seen_ids = set()
    for item in raw_payload.get("citations") or []:
        if not isinstance(item, dict):
            continue
        try:
            citation_id = int(item.get("citation_id"))
        except (TypeError, ValueError):
            continue
        if citation_id in seen_ids or citation_id not in citation_index:
            continue
        merged = copy.deepcopy(citation_index[citation_id])
        reason = str(item.get("reason") or "").strip()
        if reason:
            merged["reason"] = reason
        normalized_citations.append(merged)
        seen_ids.add(citation_id)

    if has_conflict:
        conflict_warning = (
            "Retrieved evidence contains conflicting statements."
            if answer_language != "ja"
            else "取得された根拠には食い違う記述があります。"
        )
        if conflict_warning not in warnings:
            warnings.append(conflict_warning)
        confidence = "low"

    # Models often call an answer "answered" when it only offers related facts.
    parts = raw_payload.get("parts_answered")
    if isinstance(parts, list) and not any(str(part or "").strip() for part in parts):
        status = "insufficient_evidence"

    if status == "answered" and not normalized_citations:
        status = "insufficient_evidence"
        warnings.append(
            "Model answer did not include valid supporting citations."
            if answer_language != "ja"
            else "モデルの回答に有効な根拠引用が含まれていませんでした。"
        )

    if status == "answered" and not answer:
        status = "insufficient_evidence"

    if status == "answered":
        inline_ids = {
            int(match.group(1)) for match in INLINE_CITATION_RE.finditer(answer)
        }
        missing_inline = [
            citation["citation_id"]
            for citation in normalized_citations
            if citation["citation_id"] not in inline_ids
        ]
        if missing_inline:
            suffix = " ".join(f"[{citation_id}]" for citation_id in missing_inline)
            answer = f"{answer} {suffix}".strip()
        answer = _cite_every_sentence(answer)
    else:
        if not answer:
            answer = default_insufficient_answer(answer_language)
        confidence = "low"

    return {
        "status": status,
        "confidence": confidence,
        "answer": answer,
        "citations": normalized_citations,
        "warnings": warnings,
    }
