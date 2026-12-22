"""Routed Ask selection and replay with a deterministic cross-encoder."""

import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from threading import Barrier
from types import SimpleNamespace

import pytest

from local_preview import ask_telemetry, evidence_selection, grounded_answer
from local_preview.evidence_selection import EvidenceSelection, name_pattern, select_evidence, strip_names
from local_preview.grounded_answer import assess_grounded_answer_evidence
from multilingual.reranker import (
    CrossEncoderReranker,
    DEFAULT_RERANKER_MODEL,
    DEFAULT_RERANKER_REVISION,
)

os.environ["YT_RAG_SKIP_GLOBAL_SERVICE"] = "1"
from local_preview import local_api  # noqa: E402
from local_preview.services import search  # noqa: E402


QUESTION = "On Quiet Show, North Channel and Episode One discuss motor timing?"
TRANSLATION = "静かな番組のモーターのタイミングは？"


@pytest.fixture
def service(monkeypatch):
    monkeypatch.delenv("YT_RAG_EVIDENCE_SELECTION", raising=False)
    monkeypatch.delenv("YT_RAG_MULTILINGUAL_CHUNK_MERGE", raising=False)
    monkeypatch.delenv("YT_RAG_MULTILINGUAL_POOL_GAP", raising=False)
    elapsed = 0.0

    def timed_pattern(videos):
        nonlocal elapsed
        elapsed += 0.010
        return name_pattern(videos)

    def timed_selection(*args, **kwargs):
        nonlocal elapsed
        result = select_evidence(*args, **kwargs)
        elapsed += 0.040  # Pool construction, scoring and final selection.
        return result

    monkeypatch.setattr(search, "name_pattern", timed_pattern)
    monkeypatch.setattr(search, "select_evidence", timed_selection)
    monkeypatch.setattr(local_api.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(evidence_selection, "perf_counter", count(0.0, 0.025).__next__)
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": bool(kwargs["rows"]), "reason_code": "fixture"},
    )
    svc = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    videos = {
        "en1": {"title": "Episode One", "language": "en",
                "source": {"channel": {"id": None, "name": "North Channel", "url": None}}},
        "en2": {"title": "Episode Two", "language": "en",
                "source": {"show": {"name": "Quiet Show"}}},
        "ja1": {"title": "静かな番組", "language": "ja"},
    }
    for source_id, video in videos.items():
        score = 0.75 if source_id == "en2" else 0.9
        video["chunks"] = [
            {
                "video_id": source_id,
                "language": video["language"],
                "chunk_index": index,
                "text": f"{source_id}:{index} motor timing",
                "start": index * 60,
                "end": index * 60 + 45,
                "score": score - index / 1000,
                "dense_score": score - index / 1000,
            }
            for index in range(100 if source_id == "en1" else 4)
        ]
    svc.engine = SimpleNamespace(library=SimpleNamespace(videos=videos))
    svc.feedback_tuning_enabled = False
    svc._llm_text_response = lambda **kwargs: {"text": json.dumps({"translations": {"ja": TRANSLATION}})}
    svc._route_query_variants = lambda *args, **kwargs: {
        "video_ids": list(videos), "latency_ms": 1.0, "used_fallback": False,
    }

    def dense(query, *, k, language, video_ids):
        # A crowded language pool whose first 100 results all come from one source.
        assert query in (QUESTION, TRANSLATION) if language == "ja" else query == QUESTION
        rows = [row for source_id in video_ids for row in videos[source_id]["chunks"]]
        return [dict(row, rank=rank) for rank, row in enumerate(rows[:k], start=1)]

    svc._dense_search = dense
    svc._lexical_bm25_search = lambda *args, **kwargs: []
    svc._tokenize_for_lexical = lambda text, language=None: text.split()
    svc._rows_near_duplicate = lambda *args: False
    svc.ask_with_sources = lambda question, sources, **kw: {
        "answer": "Example answer", "status": "answered",
        "citations": [], "retrieved_chunks": sources,
    }
    monkeypatch.setattr(local_api, "SERVICE", svc)
    return svc


def _ask(**options):
    body = {
        "question": QUESTION, "language": "en", "retrieval_mode": "dense",
        "video_routing": "multi_vector", "agentic": False, **options,
    }
    responses = []
    handler = SimpleNamespace(
        path="/v1/ask", _read_json_body=lambda: body,
        _json=lambda data, status=200: responses.append((status, data)),
    )
    local_api.Handler.do_POST(handler)
    return responses[0]


@pytest.mark.parametrize("chunk_merge, origin_digest", [
    ("rrf", "f6cf302c0e44fbe2d47d5191c75dd11d8218cd175cda10a5a95ab1ddcbbc818c"),
    ("dense", "b6c3854c8d87ff1d506006239554a420866948bd63987dfc7bcb93bf883a6dcf"),
])
def test_merge_ask_matches_origin_main(service, monkeypatch, chunk_merge, origin_digest):
    # Full synthetic API payload captured from origin/main at 1546c57, whose
    # default pool gap was 0.02, with its default k of 10.
    monkeypatch.setenv("YT_RAG_MULTILINGUAL_CHUNK_MERGE", chunk_merge)
    monkeypatch.setenv("YT_RAG_MULTILINGUAL_POOL_GAP", "0.02")
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda *args: pytest.fail("scorer loaded"))
    _ask(k=10)  # Compare both modes with a warm translation cache.
    status, default = _ask(k=10)
    assert status == 200
    assert _ask(k=10, evidence_selection="merge") == (status, default)
    timings = default.pop("timings")
    assert timings["route_ms"] == 1 and timings["rerank_ms"] is None
    assert default.pop("usage")["usage_source"] == "none"
    assert hashlib.sha256(json.dumps(default, sort_keys=True).encode()).hexdigest() == origin_digest


def test_cross_encoder_api_scores_one_pool_in_the_chunk_language(service, monkeypatch):
    batches = []

    def score(pairs):
        batches.append(pairs)
        return [
            0.99 if excerpt.startswith("en2:0 ")
            else 0.98 if excerpt.startswith("ja1:3 ")
            else 0.97 if excerpt.startswith("en1:18 ")
            else 0.3
            for _, excerpt in pairs
        ]

    scorer = CrossEncoderReranker(score_fn=score)
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(evidence_selection="cross_encoder")
    assert status == 200
    assert len(batches) == 1
    assert len(batches[0]) == 50
    assert all(query == (TRANSLATION if excerpt.startswith("ja") else QUESTION)
               for query, excerpt in batches[0])
    rows = result["retrieved_chunks"]
    assert len(rows) == 20
    assert [(row["video_id"], row["chunk_index"]) for row in rows[:3]] == [
        ("en2", 0), ("ja1", 3), ("en1", 18),
    ]
    assert rows[0]["scope_rank"] == 101
    assert rows[0]["score"] == rows[0]["scope_score"] == 0.75
    assert rows[0]["rerank_score"] == 0.99
    trace = result["retrieval_details"]["evidence_selection"]
    assert trace["mode"] == trace["effective_mode"] == "cross_encoder"
    assert trace["revision"] == DEFAULT_RERANKER_REVISION
    assert trace["candidate_count"] == trace["scored_count"] == len(trace["candidates"]) == 50
    assert trace["pool_counts_by_source"] == {"en1": 42, "en2": 4, "ja1": 4}
    assert trace["untranslated_variant"] is False
    assert trace["selected"][0] == {
        "chunk_id": "en2:0", "video_id": "en2", "rank": 1, "rerank_score": 0.99,
    }
    assert trace["candidates"][1]["language"] == "ja"
    assert trace["latency_ms"] == trace["total_latency_ms"] == 25


def test_routed_ask_charges_full_selection_to_reranking(service, monkeypatch):
    scorer = CrossEncoderReranker(score_fn=lambda pairs: [0.9] * len(pairs))
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(evidence_selection="cross_encoder")
    assert status == 200
    assert result["retrieval_details"]["evidence_selection"]["latency_ms"] == 25
    assert result["timings"]["rerank_ms"] == 40
    assert result["timings"]["retrieve_ms"] == 0


def test_candidate_budget_is_balanced_across_sources_not_languages(service, monkeypatch):
    videos = service.engine.library.videos
    videos.clear()
    for language, counts in (("en", [15, 12] + [10] * 6), ("ja", [30, 30])):
        for number, count in enumerate(counts, start=1):
            source = f"{language}{number}"
            videos[source] = {"language": language, "chunks": [
                {"video_id": source, "language": language, "chunk_index": index,
                 "score": 0.8, "text": f"{source}:{index} motor timing",
                 "start": index * 60, "end": (index + 1) * 60}
                for index in range(count)
            ]}
    service.feedback_tuning_enabled = True
    monkeypatch.setattr(service, "_compute_feedback_adjustment",
                        lambda **kw: pytest.fail("feedback entered the reranking path"))
    reranker = CrossEncoderReranker(score_fn=lambda pairs: [
        0.99 if text.startswith("en3:2 ") else 0.1 for _, text in pairs
    ])
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: reranker)
    status, result = _ask(evidence_selection="cross_encoder")
    assert status == 200
    trace = result["retrieval_details"]["evidence_selection"]
    assert trace["pool_counts_by_source"] == dict.fromkeys(videos, 5)
    assert trace["scored_count"] == 50
    assert trace["selected"][0]["chunk_id"] == "en3:2"
    assert result["retrieved_chunks"][0]["scope_rank"] == 30


@pytest.mark.parametrize(("budget", "expected"), [
    (7, [1, 0, 2, 2, 2]),
    (14, [1, 0, 4, 5, 4]),
])
def test_candidate_quota_trims_and_redistributes_in_source_rounds(budget, expected):
    counts = {"a": 1, "b": 0, "c": 4, "d": 6, "e": 6}
    scope = [
        ({"video_id": source, "chunk_index": index, "rank": index + 1,
          "text": f"{source}:{index}"}, "query", "en")
        for source, count in counts.items() for index in reversed(range(count))
    ]
    options = EvidenceSelection.resolve({
        "evidence_selection": "cross_encoder", "rerank_candidates": budget,
    })
    reranker = CrossEncoderReranker(score_fn=lambda pairs: [0.5] * len(pairs))
    _, trace = select_evidence(
        [scope], source_ids=list(counts), options=options, k=1, reranker=reranker,
        chunk_identity=local_api.LocalRAGService._chunk_identity, pattern=None,
    )
    assert trace["pool_counts_by_source"] == dict(zip(counts, expected))
    assert trace["candidate_count"] == budget
    assert [row["chunk_id"] for row in trace["candidates"][:4]] == ["a:0", "c:0", "d:0", "e:0"]


def test_grounding_gate_preserves_retrieval_score_for_the_same_chunks():
    row = {"text": "motor brakes", "score": 0.6, "rank": 1, "language": "en"}
    options = {
        "question": "motor timing", "answer_language": "en", "retrieval_mode": "dense",
        "tokenize_fn": lambda text, language: text.split(),
    }
    reranker = CrossEncoderReranker(score_fn=lambda pairs: [0.99])
    [reranked] = reranker.rerank_queries(["motor timing"], [row])["rows"]
    before = assess_grounded_answer_evidence(rows=[row], **options)
    after = assess_grounded_answer_evidence(rows=[reranked], **options)
    assert before["sufficient"] is False
    assert reranked["rerank_score"] == 0.99
    assert after == before
    assert assess_grounded_answer_evidence(rows=[{**row, "score": 0.99}], **options)["sufficient"]


def test_ask_rechecks_single_scope_at_its_retrieval_rank(service, monkeypatch):
    question = "motor timing"
    videos = service.engine.library.videos
    videos.pop("en2")
    videos.pop("ja1")
    rows = [
        {**row, "text": "motor brakes" if index == 5 else "unrelated",
         "rank": index + 1, "dense_score": 0.8, "score": 0.8}
        for index, row in enumerate(videos["en1"]["chunks"][:6])
    ]
    videos["en1"]["chunks"] = rows
    monkeypatch.setattr(service, "_dense_search", lambda *args, **kw: rows[:kw["k"]])
    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence",
                        assess_grounded_answer_evidence)
    monkeypatch.setattr(service, "_llm_text_response", lambda **kw: pytest.fail("LLM called"))
    monkeypatch.setattr(service, "_resolve_llm_model", lambda *args: "test-model")
    reranker = CrossEncoderReranker(score_fn=lambda pairs: [
        0.99 if text == "motor brakes" else 0.1 for _, text in pairs
    ])
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: reranker)
    retrieval = service.retrieve_video_first(
        question, k=1, retrieval_mode="dense",
        evidence_options=EvidenceSelection.resolve({"evidence_selection": "cross_encoder"}),
    )["retrieval"]
    [selected] = retrieval["results"]
    assert selected["rank"] == 1 and selected["scope_rank"] == 6
    grounding = local_api.answer_grounding_kwargs(retrieval)
    assert grounding.pop("evidence_assessment")["assessment"]["reason_code"] == "single_weak_chunk"
    # Exercise the real Ask gate when routing's cached assessment is unavailable.
    answer = local_api.LocalRAGService.ask_with_sources(
        service, question, [selected], retrieval_mode="dense", **grounding,
    )
    assert answer["status"] == "insufficient_evidence"


def test_cross_encoder_source_min_and_max(service, monkeypatch):
    scorer = CrossEncoderReranker(
        score_fn=lambda pairs: [0.9 if excerpt.startswith("en1:") else 0.1 for _, excerpt in pairs]
    )
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(
        evidence_selection="cross_encoder", rerank_candidates=12,
        rerank_min_per_source=2, rerank_max_per_source=3, k=7,
    )
    assert status == 200
    source_ids = [row["video_id"] for row in result["retrieved_chunks"]]
    assert len(source_ids) == 7
    assert [source_ids.count(source) for source in ("en1", "en2", "ja1")] == [3, 2, 2]
    assert source_ids[:3] == ["en1"] * 3
    assert result["retrieval_details"]["evidence_selection"]["candidate_count"] == 12

    status, result = _ask(evidence_selection="cross_encoder", rerank_max_per_source=1)
    assert status == 200
    assert result["result_count"] == 3


def test_strip_names_only_changes_reranker_queries(service, monkeypatch):
    def score(pairs):
        assert {query for query, _ in pairs} == {
            "On , and discuss motor timing?", "のモーターのタイミングは?",
        }
        return [0.4] * len(pairs)

    scorer = CrossEncoderReranker(score_fn=score)
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(evidence_selection="cross_encoder", rerank_query_mode="strip_names")
    assert status == 200
    assert result["retrieval_details"]["evidence_selection"]["scored_count"] == 50
    assert result["retrieval_details"]["evidence_selection"]["query_mode"] == "strip_names"
    pattern = name_pattern(service.engine.library.videos)
    assert strip_names("Quiet Show", pattern) == "Quiet Show"
    assert strip_names("QUIET SHOWmanship", pattern) == "QUIET SHOWmanship"


@pytest.mark.parametrize("channel", [
    {"id": None, "name": "North Channel", "url": None},  # ingestion schema
    {"title": "North Channel"},  # legacy records
])
def test_strip_names_reads_the_channel_display_name(channel):
    pattern = name_pattern({"video": {"title": "Episode", "source": {"channel": channel}}})
    assert strip_names("What does North Channel say about motor timing?", pattern) == (
        "What does say about motor timing?"
    )


@pytest.mark.parametrize(("title", "query"), [
    ("第二期血蝕ラジオ／第2回", "第二期血蝕ラジオ／第2回では何を話していますか"),
    ("2026-27シーズン開幕‼︎", "2026-27シーズン開幕‼︎について"),
    ("Show", "Show Ａ１🚀"),
    ("An Extremely Long Title", "An Extremely Long Title cost?"),
    ("Some Show", "  ＡＢＣ　“notes”  "),
])
def test_strip_names_preserves_raw_query_without_enough_residue(title, query):
    assert strip_names(query, name_pattern({"video": {"title": title}})) == query


@pytest.mark.parametrize(("title", "rendered"), [
    ("Editor’s “Notes” – Pilot", 'Editor\'s "Notes" - Pilot'),
    ('Editor\'s "Notes" - Pilot', "Editor’s “Notes” — Pilot"),
    ("2026-27シーズン開幕‼︎", "2026-27シーズン開幕!!"),
])
def test_strip_names_matches_equivalent_punctuation(title, rendered):
    pattern = name_pattern({"video": {"title": title}})
    assert strip_names(f"{rendered} Why change motor timing?", pattern) == "Why change motor timing?"
    assert strip_names("News ＡＢＣＤ", name_pattern({"video": {"title": "News"}})) == "ABCD"


@pytest.mark.parametrize("score_ja", [True, False])
def test_trace_flags_untranslated_variant_only_for_scored_chunks(service, monkeypatch, score_ja):
    monkeypatch.setattr(service, "_llm_text_response", lambda **kw: {"text": '{"translations":{}}'})
    if not score_ja:
        monkeypatch.setattr(
            service, "_route_query_variants", lambda *args, **kwargs: {"video_ids": ["en1"]},
        )

    def score(pairs):
        assert all(query == QUESTION for query, _ in pairs)
        assert any(passage.startswith("ja") for _, passage in pairs) == score_ja
        return [0.9] * len(pairs)

    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: CrossEncoderReranker(score_fn=score))
    status, response = _ask(evidence_selection="cross_encoder")
    assert status == 200
    details = response["retrieval_details"]
    assert details["evidence_selection"]["untranslated_variant"] == score_ja
    assert details["video_routing"]["stages"][0]["evidence_selection"]["untranslated_variant"] == score_ja


def test_reranker_failure_has_visible_merge_fallback(service, monkeypatch):
    scorer = CrossEncoderReranker(score_fn=lambda pairs: [float("nan")] * len(pairs))
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(evidence_selection="cross_encoder")
    assert status == 200
    trace = result["retrieval_details"]["evidence_selection"]
    assert trace["effective_mode"] == "merge"
    assert trace["candidate_count"] == 50
    assert trace["scored_count"] == 0
    assert result["timings"]["rerank_ms"] == 40
    assert "non-finite" in trace["error"]
    assert len(trace["selected"]) == 20


@pytest.mark.parametrize("query_mode", ["raw", "strip_names"])
def test_empty_routed_pools_skip_rerank_timing(service, monkeypatch, query_mode):
    monkeypatch.setattr(service, "_dense_search", lambda *args, **kwargs: [])
    scorer = CrossEncoderReranker(score_fn=lambda pairs: pytest.fail("Empty pool scored"))
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(evidence_selection="cross_encoder", rerank_query_mode=query_mode)
    assert status == 200
    assert result["retrieval_details"]["evidence_selection"]["candidate_count"] == 0
    assert result["timings"]["rerank_ms"] is None


@pytest.mark.parametrize("query_mode, empty_first, rerank_ms", [
    ("raw", False, 80), ("strip_names", False, 90), ("strip_names", True, 50),
])
def test_routing_rechecks_selected_chunks_before_expanding(
    service, monkeypatch, query_mode, empty_first, rerank_ms,
):
    def route(expansion, *, top_k):
        return {"video_ids": ["en1"] if top_k == 1 else ["en1", "en2", "ja1"], "latency_ms": top_k}

    monkeypatch.setattr(service, "_route_query_variants", route)
    if empty_first:
        service.engine.library.videos["en1"]["chunks"] = []
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kw: {"sufficient": any(row["video_id"] == "en2" for row in kw["rows"])},
    )
    scorer = CrossEncoderReranker(
        score_fn=lambda pairs: [0.9 if passage.startswith("en2:") else 0.1 for _, passage in pairs]
    )
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    status, result = _ask(
        evidence_selection="cross_encoder", video_top_k=1, k=1, rerank_query_mode=query_mode,
    )
    assert status == 200
    details = result["retrieval_details"]
    stages = details["video_routing"]["stages"]
    assert [stage["scope"] for stage in stages] == ["routed_top_k", "routed_expanded"]
    assert [stage["sufficient"] for stage in stages] == [False, True]
    assert result["timings"]["route_ms"] == 3
    assert details["evidence_selection"]["total_latency_ms"] == (25 if empty_first else 50)
    assert result["timings"]["rerank_ms"] == pytest.approx(rerank_ms)
    if not empty_first:
        assert result["timings"]["retrieve_ms"] == 0
    assert result["retrieved_chunks"][0]["video_id"] == "en2"


def test_routed_agentic_uses_the_winning_scope_candidate_pool(service, monkeypatch):
    def retrieve_agentic(query, **kwargs):
        return {
            "retrieval": service.retrieve(query, **kwargs),
            "sufficient": True,
        }

    monkeypatch.setattr(service, "retrieve_agentic", retrieve_agentic)
    monkeypatch.setattr(
        service, "_route_query_variants", lambda *args, **kwargs: {"video_ids": ["ja1"]},
    )
    scorer = CrossEncoderReranker(
        score_fn=lambda pairs: [0.9 if passage.startswith("ja1:3 ") else 0.1 for _, passage in pairs]
    )
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    options = EvidenceSelection.resolve({"evidence_selection": "cross_encoder"})
    result = service.retrieve_video_first(
        QUESTION, k=1, agentic=True, retrieval_mode="dense", evidence_options=options,
    )
    rows = result["retrieval"]["results"]
    assert rows[0]["chunk_index"] == 3
    assert result["agentic_outcome"]["rows"] == rows
    assert result["retrieval"]["details"]["evidence_selection"]["scored_count"] == 4


def test_environment_options_and_request_overrides(service, monkeypatch):
    monkeypatch.setenv("YT_RAG_EVIDENCE_SELECTION", "cross_encoder")
    monkeypatch.setenv("YT_RAG_RERANK_CANDIDATES", "9")
    monkeypatch.setenv("YT_RAG_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")
    monkeypatch.setenv("YT_RAG_RERANKER_REVISION", "a" * 40)
    options = EvidenceSelection.resolve({"rerank_candidates": 6})
    assert options.rerank_candidates == 6
    assert options.reranker_model == "BAAI/bge-reranker-v2-m3"
    assert options.reranker_revision == "a" * 40
    score_fn = lambda pairs: [0.4] * len(pairs)
    scorer = CrossEncoderReranker(score_fn=score_fn)
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda config: scorer)
    assert _ask()[1]["retrieval_details"]["evidence_selection"]["candidate_count"] == 9
    assert "evidence_selection" not in _ask(evidence_selection="merge")[1]["retrieval_details"]
    assert _ask(rerank_min_per_source=2, rerank_max_per_source=1)[0] == 400
    assert _ask(rerank_candidates=1.5)[0] == 400
    assert _ask(reranker_revision="main")[0] == 400
    monkeypatch.setenv("YT_RAG_RERANK_MAX_PER_SOURCE", "1")
    assert _ask(rerank_max_per_source="none")[1]["result_count"] == 9


def test_merge_does_not_validate_rerank_options(service, monkeypatch):
    _ask()  # Keep cache-hit telemetry identical across requests.
    baseline = _ask()
    monkeypatch.setenv("YT_RAG_RERANK_CANDIDATES", "invalid")
    monkeypatch.setenv("YT_RAG_RERANKER_REVISION", "invalid")
    assert _ask() == baseline
    malformed = {"rerank_query_mode": "invalid", "rerank_min_per_source": -1}
    assert _ask(evidence_selection="merge", **malformed) == baseline
    assert _ask(evidence_selection="cross_encoder", **malformed)[0] == 400


def test_reranker_load_is_pinned_and_offline(monkeypatch):
    import sentence_transformers

    configured = []

    def load(model, **options):
        configured.append((model, options))
        return SimpleNamespace(predict=lambda pairs: [0.7] * len(pairs))

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", load)
    reranker = CrossEncoderReranker(DEFAULT_RERANKER_MODEL, revision=DEFAULT_RERANKER_REVISION)
    assert reranker.rerank_queries(["query"], [{"text": "passage"}])["applied"]
    assert configured == [(DEFAULT_RERANKER_MODEL, {
        "revision": DEFAULT_RERANKER_REVISION, "local_files_only": True,
    })]


def test_replay_reports_gold_passages_off_source_chunks_and_latency(service, monkeypatch):
    from evals.video_routing.replay import run_replay

    monkeypatch.setattr(service, "_llm_text_response", lambda **kw: pytest.fail("LLM called"))
    monkeypatch.setattr(service, "ask_with_sources", lambda *args, **kw: pytest.fail("answer called"))
    scorer = CrossEncoderReranker(
        score_fn=lambda pairs: [0.9 if passage.startswith("ja1:3 ") else 0.2 for _, passage in pairs]
    )
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    options = EvidenceSelection.resolve({"evidence_selection": "cross_encoder"})
    case = {"question": QUESTION, "language": "en", "gold_spans": [
        {"source_id": "ja1", "start": 185, "end": 195},
    ]}
    result = run_replay(
        service, {"ask": {"qa": case}, "key_points": {"point": case}},
        options, {(QUESTION, "en"): {"ja": TRANSLATION}},
    )
    for group in result.values():
        metrics = group["metrics"]
        assert metrics["labeled_passage_hit_at_10"] == 1
        assert metrics["labeled_passage_recall_at_10"] == 1
        assert metrics["off_source_chunks_at_10"] == 6
        assert metrics["rerank_latency_ms"]["p50"] == metrics["rerank_latency_ms"]["p95"] == 25
        assert metrics["translated_variants"] == 1
    baseline = run_replay(service, {"ask": {"qa": case}}, EvidenceSelection.resolve(), {})
    assert baseline["ask"]["metrics"]["untranslated_variants"] == 1
    assert baseline["ask"]["metrics"]["rerank_latency_ms"]["samples"] == 0


def test_answer_eval_ignores_cached_translations_for_other_languages(service):
    from evals.summary.answer_runner import generate_predictions

    case = {"id": "qa", "question": QUESTION, "language": "en", "selected_source_ids": ["ja1"]}
    [row] = generate_predictions(
        service, {"dataset/qa": case}, EvidenceSelection.resolve(),
        {(QUESTION, "en"): {"fr": "Question en français ?"}}, provider="chatgpt", model=None,
    )
    usage = row["prediction"]["usage"]
    assert usage["translation_calls"] == 0
    assert usage["translation_cache_hits"] == 0


def test_answer_eval_uses_selected_rows_and_production_grounding(service, monkeypatch):
    from evals.summary.answer_runner import generate_predictions

    scorer = CrossEncoderReranker(score_fn=lambda pairs: [0.7] * len(pairs))
    monkeypatch.setattr(service, "_get_evidence_reranker", lambda options: scorer)
    case = {"id": "qa", "question": QUESTION, "language": "en", "selected_source_ids": ["ja1", "en1"]}
    options = EvidenceSelection.resolve({
        "evidence_selection": "cross_encoder", "rerank_max_per_source": 1,
    })
    [row] = generate_predictions(
        service, {"dataset/qa": case}, options,
        {(QUESTION, "en"): {"ja": TRANSLATION}}, provider="chatgpt", model=None,
    )
    assert row["label_id"] == "qa" and row["case_id"] == "dataset/qa"
    assert row["selection"]["rerank_max_per_source"] == 1
    assert row["prediction"]["result_count"] == 3
    assert row["prediction"]["usage"]["translation_cache_hits"] == 1
    assert row["prediction"]["usage"]["translation_calls"] == 0
    assert row["prediction"]["retrieved_chunks"][0]["rerank_score"] == 0.7


def test_replay_routed_recall_counts_sources_added_by_expansion():
    from evals.video_routing.replay import _replay_row

    case = {"gold_spans": [{"source_id": "late", "start": 1, "end": 2}]}
    retrieval = {
        "results": [{"video_id": "late", "start": 1, "end": 2}],
        "details": {"video_routing": {
            "selected_video_ids": ["early"],
            "query_expansion": {"variants": []},
            "stages": [{"scope": "routed", "video_ids": ["early"]},
                       {"scope": "expanded", "video_ids": ["early", "late"]},
                       {"scope": "global", "video_ids": None}],
        }},
    }
    row = _replay_row("qa", case, retrieval)
    assert row["routed_gold_source_recall"] == row["top10_gold_source_recall"] == 1


@pytest.mark.parametrize("translation_reports_usage", [True, False])
def test_ask_counts_translation_once_and_keeps_usage_on_invalid_answer(
    service, monkeypatch, translation_reports_usage,
):
    monkeypatch.delattr(service, "_llm_text_response")
    monkeypatch.delattr(service, "ask_with_sources")
    service.openai_model = "test-model"
    translation = SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps({"translations": {"ja": TRANSLATION}})),
        finish_reason="stop",
    )])
    if translation_reports_usage:
        translation.usage = SimpleNamespace(prompt_tokens=7, completion_tokens=2)
    invalid_answer = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="invalid JSON"), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=12, completion_tokens=3,
                              prompt_tokens_details=SimpleNamespace(cached_tokens=4)),
    )
    replies = iter([translation, invalid_answer, invalid_answer])
    service._openai_client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **kwargs: next(replies)),
    ))
    status, first = _ask(provider="chatgpt")
    assert status == 200 and first["status"] == "error"
    assert first["usage"] == {
        "input_tokens": 19 if translation_reports_usage else None,
        "output_tokens": 5 if translation_reports_usage else None,
        "cached_input_tokens": None,
        "usage_source": "provider" if translation_reports_usage else "unavailable",
        "translation_calls": 1, "translation_cache_hits": 0,
    }
    status, second = _ask(provider="chatgpt")
    assert status == 200 and second["status"] == "error"
    assert second["usage"] == {
        "input_tokens": 12, "output_tokens": 3, "cached_input_tokens": 4, "usage_source": "provider",
        "translation_calls": 0, "translation_cache_hits": 1,
    }

    service._dense_search = lambda *args, **kwargs: []
    status, abstention = _ask(provider="chatgpt")
    assert status == 200 and abstention["status"] == "insufficient_evidence"
    assert abstention["usage"] == {
        "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0, "usage_source": "none",
        "translation_calls": 0, "translation_cache_hits": 1,
    }


def test_concurrent_ask_telemetry_is_request_local():
    barrier = Barrier(2, timeout=5)

    def measure(tokens):
        with ask_telemetry.AskTelemetry() as trace:
            barrier.wait()
            ask_telemetry.record_stage("generate_ms", tokens)
            if tokens:
                with ask_telemetry.track_translation_calls():
                    ask_telemetry.begin_provider_call()["input_tokens"] = tokens
            else:
                ask_telemetry.record_translation_cache_hit()
            barrier.wait()
            return trace.finish({}, trace.started)

    with ThreadPoolExecutor(max_workers=2) as pool:
        translated, cached = pool.map(measure, [7, 0])
    for result, tokens, calls, hits in [(translated, 7, 1, 0), (cached, 0, 0, 1)]:
        assert result["timings"]["generate_ms"] == tokens
        assert result["usage"]["input_tokens"] == tokens
        assert result["usage"]["translation_calls"] == calls
        assert result["usage"]["translation_cache_hits"] == hits


@pytest.fixture
def answering(monkeypatch):
    """A service whose model writes one cited answer in small deltas."""
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": True, "warnings": [], "confidence_cap": "high"},
    )
    svc = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    svc.openai_model = "test-model"
    raw = json.dumps({
        "status": "answered", "confidence": "high", "answer": "朝に\n始める [1]",
        "citations": [{"citation_id": 1}], "warnings": [], "has_conflict": False,
    })

    def respond(*, on_text=None, **kwargs):
        for index in range(0, len(raw) if on_text else 0, 5):
            on_text(raw[index:index + 5])
        return {"text": raw, "model": "test-model"}

    svc._llm_text_response = respond
    return svc


SOURCES = [{"video_id": "v1", "chunk_index": 0, "text": "朝に始める", "start": 0, "end": 5}]


def test_ask_streams_readable_text_and_returns_the_same_answer(answering):
    pieces = []
    streamed = answering.ask_with_sources("いつ始める?", SOURCES, on_text=pieces.append)
    assert "".join(pieces) == "朝に\n始める [1]" and len(pieces) > 1
    assert streamed["status"] == "answered"
    assert streamed == answering.ask_with_sources("いつ始める?", SOURCES)


def test_ask_passes_no_stream_option_without_a_callback(answering):
    respond = answering._llm_text_response
    seen = []
    answering._llm_text_response = lambda **kwargs: seen.append(kwargs) or respond(**kwargs)
    answering.ask_with_sources("When?", SOURCES)
    assert "on_text" not in seen[0]


@pytest.mark.parametrize("wrapped", [False, True])
def test_ask_propagates_a_stream_callback_error(answering, wrapped):
    """A closed connection is not a failed answer, even if the provider client wraps it."""
    respond = answering._llm_text_response

    def wrapping(**kwargs):
        try:
            return respond(**kwargs)
        except BrokenPipeError as exc:
            raise RuntimeError("stream failed") from exc

    if wrapped:
        answering._llm_text_response = wrapping

    def disconnected(text):
        raise BrokenPipeError("client left")

    with pytest.raises(BrokenPipeError, match="client left"):
        answering.ask_with_sources("When?", SOURCES, on_text=disconnected)


def test_ask_still_reports_a_provider_error_while_streaming(answering):
    def fail(*, on_text, **kwargs):
        on_text('{"answer": "Part')
        raise RuntimeError("provider stopped")

    answering._llm_text_response = fail
    pieces = []
    answer = answering.ask_with_sources("When?", SOURCES, on_text=pieces.append)
    assert pieces == ["Part"]
    assert answer["status"] == "error" and answer["warnings"] == ["provider stopped"]
