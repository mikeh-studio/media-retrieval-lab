"""Ask-layer tests for video-first routing and YouTube provenance."""

import importlib
import json
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from multilingual.video_routing import BACKGROUND_QUERIES, MultiVectorVideoRouter


ROOT_DIR = Path(__file__).resolve().parents[1]
LOCAL_PREVIEW_DIR = ROOT_DIR / "local_preview"
if str(LOCAL_PREVIEW_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_PREVIEW_DIR))

os.environ["YT_RAG_SKIP_GLOBAL_SERVICE"] = "1"
local_api = importlib.import_module("local_api")
query_variant_routing = importlib.import_module("query_variant_routing")
grounded_answer = importlib.import_module("local_preview.grounded_answer")


class _FakeHandler:
    def __init__(self, path, body):
        self.path = path
        self._body = body
        self.response_status = None
        self.response_payload = None

    def _read_json_body(self):
        return self._body

    def _json(self, payload, status=200):
        self.response_status = status
        self.response_payload = payload


def _retrieval(video_ids, *, sufficient):
    rows = [
        {
            "video_id": video_id,
            "chunk_index": index,
            "text": f"evidence from {video_id}",
        }
        for index, video_id in enumerate(video_ids or [])
    ]
    return {
        "retrieval": {
            "retrieval_mode": "hybrid",
            "details": {},
            "results": rows,
        },
        "sufficient": sufficient,
    }


def test_video_first_agentic_expands_shortlist_before_global_fallback():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {"videos": {video_id: {} for video_id in ("v1", "v2", "v3", "v4")}},
            )()
        },
    )()
    route_calls = []
    retrieval_scopes = []

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        del video_ids
        route_calls.append((query, top_k, language))
        video_ids = ["v1", "v2"] if top_k == 2 else ["v1", "v2", "v3", "v4"]
        return {
            "video_ids": video_ids,
            "results": [{"video_id": value} for value in video_ids],
            "used_fallback": False,
            "fallback_reason": None,
            "dense_available": True,
            "lexical_available": True,
            "fusion": "rrf",
            "latency_ms": 1.5,
        }

    def retrieve_agentic(question, **kwargs):
        scope = kwargs["video_ids"]
        retrieval_scopes.append(scope)
        return _retrieval(scope, sufficient=len(scope) == 4)

    service.route_videos = route_videos
    service.retrieve_agentic = retrieve_agentic

    outcome = service.retrieve_video_first(
        "starter timing",
        video_top_k=2,
        agentic=True,
    )
    details = outcome["retrieval"]["details"]["video_routing"]
    assert [call[1] for call in route_calls] == [2, 4]
    assert retrieval_scopes == [["v1", "v2"], ["v1", "v2", "v3", "v4"]]
    assert [stage["scope"] for stage in details["stages"]] == [
        "routed_top_k",
        "routed_expanded",
    ]
    assert details["selected_video_ids"] == ["v1", "v2"]
    assert details["used_fallback"] is False


def _multilingual_service():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {
                    "videos": {
                        "en_video": {"language": "en"},
                        "ja_video": {"language": "ja"},
                    }
                },
            )()
        },
    )()
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        "query_language": "en",
        "translation_applied": True,
        "translation_error": None,
        "variants": [
            {
                "language": "en",
                "query": "starter timing",
                "query_language": "en",
                "kind": "original",
                "video_ids": ["en_video"],
            },
            {
                "language": "ja",
                "query": "発酵のタイミング",
                "query_language": "ja",
                "kind": "translation",
                "video_ids": ["ja_video"],
            },
        ],
    }
    service._route_query_variants = lambda *args, **kwargs: {
        "video_ids": ["en_video", "ja_video"],
        "results": [],
        "used_fallback": False,
        "fallback_reason": None,
        "dense_available": True,
        "lexical_available": True,
        "fusion": "rrf",
        "latency_ms": 1.0,
        "route_attempts": [],
    }

    return service


def test_video_first_agentic_preserves_multilingual_tool_traces():
    service = _multilingual_service()

    def retrieve_agentic(query, **kwargs):
        language = kwargs["language"]
        tool = "keyword_search" if language == "ja" else "semantic_search"
        mode = "lexical" if language == "ja" else "dense"
        video_id = kwargs["video_ids"][0]
        return {
            "retrieval": {
                "retrieval_mode": mode,
                "details": {
                    "agentic_retrieval": {
                        "enabled": True,
                        "applied": False,
                        "sufficient": True,
                        "stopped_reason": "sufficient_evidence",
                        "final_query": query,
                        "final_retrieval_mode": mode,
                        "final_tool": tool,
                        "final_k": 5,
                        "policy": "deterministic_tool_policy_v1",
                        "attempts": [
                            {
                                "attempt": 1,
                                "strategy": "initial",
                                "tool": tool,
                                "query": query,
                                "retrieval_mode": mode,
                                "k": 5,
                                "result_count": 1,
                                "sufficient": True,
                                "reason_code": "strong_single_chunk",
                            }
                        ],
                    }
                },
                "results": [
                    {
                        "video_id": video_id,
                        "chunk_index": 0,
                        "language": language,
                        "rank": 1,
                        "text": query,
                    }
                ],
            },
            "sufficient": True,
        }

    service.retrieve_agentic = retrieve_agentic

    outcome = service.retrieve_video_first(
        "starter timing",
        video_top_k=2,
        agentic=True,
    )
    trace = outcome["retrieval"]["details"]["agentic_retrieval"]

    assert trace["final_tool"] == "multilingual_fusion"
    assert [row["language"] for row in trace["language_outcomes"]] == [
        "en",
        "ja",
    ]
    assert [row["language"] for row in trace["attempts"][:-1]] == ["en", "ja"]
    assert trace["attempts"][-1]["tool"] == "multilingual_fusion"
    assert trace["attempts"][-1]["languages"] == ["en", "ja"]


def test_video_first_non_agentic_expands_when_routed_evidence_is_weak(
    monkeypatch,
):
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    all_video_ids = ("v1", "v2", "v3", "v4")
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {"videos": {video_id: {} for video_id in all_video_ids}},
            )()
        },
    )()
    route_calls = []
    retrieval_scopes = []

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        del query, language, video_ids
        route_calls.append(top_k)
        selected = ["v1", "v2"] if top_k == 2 else list(all_video_ids)
        return {
            "video_ids": selected,
            "results": [{"video_id": value} for value in selected],
            "used_fallback": False,
            "fallback_reason": None,
            "dense_available": True,
            "lexical_available": True,
            "fusion": "rrf",
            "latency_ms": 1.0,
        }

    def retrieve(question, **kwargs):
        del question
        scope = kwargs["video_ids"]
        retrieval_scopes.append(scope)
        return _retrieval(scope, sufficient=False)["retrieval"]

    monkeypatch.setattr(
        grounded_answer,
        "assess_grounded_answer_evidence",
        lambda **kwargs: {
            "sufficient": len(kwargs["rows"]) >= 4,
            "reason_code": (
                "multi_chunk_support" if len(kwargs["rows"]) >= 4 else "thin_support"
            ),
        },
    )
    service.route_videos = route_videos
    service.retrieve = retrieve

    outcome = service.retrieve_video_first(
        "starter timing",
        video_top_k=2,
        agentic=False,
    )
    details = outcome["retrieval"]["details"]["video_routing"]

    assert route_calls == [2, 4]
    assert retrieval_scopes == [["v1", "v2"], ["v1", "v2", "v3", "v4"]]
    assert [stage["scope"] for stage in details["stages"]] == [
        "routed_top_k",
        "routed_expanded",
    ]
    assert [stage["sufficient"] for stage in details["stages"]] == [False, True]
    assert details["used_fallback"] is False


def test_video_first_non_agentic_falls_back_globally_after_weak_expansion(
    monkeypatch,
):
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    all_video_ids = ["v1", "v2", "v3", "v4", "v5"]
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {"videos": {video_id: {} for video_id in all_video_ids}},
            )()
        },
    )()
    retrieval_scopes = []

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        del query, language, video_ids
        selected = all_video_ids[:top_k]
        return {
            "video_ids": selected,
            "results": [{"video_id": value} for value in selected],
            "used_fallback": False,
            "fallback_reason": None,
            "dense_available": True,
            "lexical_available": True,
            "fusion": "rrf",
            "latency_ms": 1.0,
        }

    def retrieve(question, **kwargs):
        del question
        scope = kwargs["video_ids"]
        retrieval_scopes.append(scope)
        result_ids = all_video_ids if scope is None else scope
        return _retrieval(result_ids, sufficient=False)["retrieval"]

    monkeypatch.setattr(
        grounded_answer,
        "assess_grounded_answer_evidence",
        lambda **kwargs: {
            "sufficient": len(kwargs["rows"]) >= 5,
            "reason_code": (
                "multi_chunk_support" if len(kwargs["rows"]) >= 5 else "thin_support"
            ),
        },
    )
    service.route_videos = route_videos
    service.retrieve = retrieve

    outcome = service.retrieve_video_first(
        "starter timing",
        video_top_k=2,
        agentic=False,
    )
    details = outcome["retrieval"]["details"]["video_routing"]

    assert retrieval_scopes == [
        ["v1", "v2"],
        ["v1", "v2", "v3", "v4"],
        None,
    ]
    assert [stage["scope"] for stage in details["stages"]] == [
        "routed_top_k",
        "routed_expanded",
        "global_fallback",
    ]
    assert details["used_fallback"] is True
    assert details["fallback_reason"] == "insufficient_routed_evidence"


def test_video_first_uses_global_retrieval_when_router_is_unavailable():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = type(
        "Engine",
        (),
        {"library": type("Library", (), {"videos": {"v1": {}, "v2": {}}})()},
    )()
    service.route_videos = lambda *args, **kwargs: {
        "video_ids": [],
        "results": [],
        "used_fallback": True,
        "fallback_reason": "router_unavailable",
        "dense_available": False,
        "lexical_available": False,
        "fusion": "rrf",
        "latency_ms": 0.5,
    }
    scopes = []

    def retrieve(question, **kwargs):
        scopes.append(kwargs["video_ids"])
        return {
            "retrieval_mode": "hybrid",
            "details": {},
            "results": [],
        }

    service.retrieve = retrieve
    outcome = service.retrieve_video_first("question", agentic=False)
    details = outcome["retrieval"]["details"]["video_routing"]

    assert scopes == [None]
    assert details["used_fallback"] is True
    assert details["fallback_reason"] == "router_unavailable"
    assert details["stages"][0]["scope"] == "global_fallback"


@pytest.mark.parametrize(
    ("question_language", "relevant_language"),
    [("en", "en"), ("en", "ja"), ("ja", "en")],
)
def test_mixed_library_routes_to_relevant_videos(
    monkeypatch, question_language, relevant_language
):
    # This fixture checks the profile router's scores; chunk evidence is tested apart.
    monkeypatch.setenv(local_api.VIDEO_ROUTER_SCORE_ENV, "profile")
    # Two sources per language with tied scores; no near-tie sources are wanted.
    monkeypatch.setenv(query_variant_routing.SCORE_MARGIN_ENV, "0")
    questions = {"en": "How do kites float?", "ja": "凧はなぜ浮きますか"}
    relevant_texts = {
        "en": ["Fabric wings catch a breeze.", "Tension keeps the sail stable."],
        "ja": ["布の翼が風を受ける。", "糸の張力で翼が安定する。"],
    }
    unrelated_texts = {
        "en": ["Clay bowls dry overnight.", "The kiln needs a vent."],
        "ja": ["粘土の器を一晩乾燥させる。", "窯には通気口が必要だ。"],
    }
    lexical_decoys = {"en": "Kites painted on a teapot.", "ja": "凧は茶器の絵柄。"}
    videos = {}
    dense_by_text = {}
    for language in questions:
        is_relevant = language == relevant_language
        texts = relevant_texts[language] if is_relevant else unrelated_texts[language]
        scores = [0.83 if is_relevant else 0.805] * 2 + [0.6]
        for index, (title, cosine) in enumerate(
            zip([*texts, lexical_decoys[language]], scores)
        ):
            videos[f"{language}-{index}"] = {"title": title, "language": language}
            dense_by_text[title] = cosine

    def embed_passages(passages):
        vectors = []
        for passage in passages:
            cosine = next(
                score
                for text, score in dense_by_text.items()
                if text in passage["embed_text"]
            )
            vectors.append([cosine, (1.0 - cosine**2) ** 0.5])
        return np.array(vectors, dtype="float32")

    processor = SimpleNamespace(
        generate_embeddings=embed_passages,
        encode_query=lambda *_args, **_kwargs: np.array([[1.0, 0.0]], dtype="float32"),
        embedding_metadata=lambda: {"backend": "test", "model": "test", "dim": 2},
    )
    router = MultiVectorVideoRouter(processor)
    router.build(videos, persist=False)
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = SimpleNamespace(library=SimpleNamespace(videos=videos))
    service._get_video_router = lambda: router
    question = questions[question_language]

    def translate(**kwargs):
        request = json.loads(kwargs["user_message"])
        assert request["query"] == question
        assert request["source_language"] == question_language
        (other_language,) = request["target_languages"]
        payload = {"translations": {other_language: questions[other_language]}}
        return {"text": json.dumps(payload)}

    service._llm_text_response = translate
    retrieval_calls = []

    def retrieve(query, **kwargs):
        retrieval_calls.append((query, kwargs["language"], kwargs["video_ids"]))
        return _retrieval(kwargs["video_ids"], sufficient=True)["retrieval"]

    service.retrieve = retrieve
    monkeypatch.setattr(
        grounded_answer,
        "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": True, "reason_code": "fixture"},
    )
    output = service.retrieve_video_first(
        question, language=question_language, video_top_k=2
    )
    details = output["retrieval"]["details"]["video_routing"]
    selected = [f"{relevant_language}-0", f"{relevant_language}-1"]

    assert details["selected_video_ids"] == selected
    assert details["fusion"] == "language_pool_percentile"
    assert retrieval_calls == [(questions[relevant_language], relevant_language, selected)]
    pool_scores = []
    for candidate in details["candidates"]:
        (hit,) = candidate["variant_hits"]
        assert hit["relevance_score"] == pytest.approx(0.83)
        assert candidate["score"] == hit["pool_score"]
        assert hit["lexical_score"] is None
        pool_scores.append(hit["pool_score"])
    # Both relevant sources stand equally far above their pool's low percentile,
    # so raw relevance breaks the tie.
    assert pool_scores[0] == pytest.approx(pool_scores[1])
    assert pool_scores[0] > 0
    # The lexical decoy would make the per-language RRF shortlist.
    assert all(
        attempt["video_ids"] == [f"{attempt['language']}-0", f"{attempt['language']}-1"]
        for attempt in details["route_attempts"]
    )


def test_english_frieren_query_routes_to_japanese_video_after_translation():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {
                    "videos": {
                        "frieren1234": {"language": "ja"},
                        "nba12345678": {"language": "en"},
                    }
                },
            )()
        },
    )()
    service._llm_text_response = lambda **kwargs: {
        "provider": "chatgpt",
        "model": "test-model",
        "text": (
            '{"translations":{"ja":'
            '"フリーレンのポッドキャストについて詳しく教えて。何が話されましたか"}}'
        ),
    }

    background_queries = {q for qs in BACKGROUND_QUERIES.values() for q in qs}

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        del top_k
        if language == "ja":
            video_id = "frieren1234"
            lexical_score = 0.7
        else:
            video_id = "nba12345678"
            lexical_score = None
        assert video_id in video_ids
        unrelated = query in background_queries
        return {
            "video_ids": [video_id],
            "results": [
                {
                    "video_id": video_id,
                    "title": video_id,
                    "language": language,
                    "source": {"platform": "youtube"},
                    "dense_score": 0.3 if unrelated else 0.5,
                    "lexical_score": None if unrelated else lexical_score,
                }
            ],
            "used_fallback": False,
            "fallback_reason": None,
            "latency_ms": 1.0,
        }

    retrieval_calls = []

    def retrieve(query, **kwargs):
        retrieval_calls.append((query, kwargs["language"], kwargs["video_ids"]))
        return {
            "retrieval_mode": "hybrid",
            "details": {},
            "results": [
                {
                    "video_id": kwargs["video_ids"][0],
                    "chunk_index": 0,
                    "language": kwargs["language"],
                    "rank": 1,
                    "dense_score": 0.9,
                    "lexical_score": 8.0,
                    "text": query,
                }
            ],
        }

    service.route_videos = route_videos
    service.retrieve = retrieve
    question = "Tell me more about the Frieren podcasts? What was discussed"

    outcome = service.retrieve_video_first(
        question,
        video_top_k=1,
        provider="chatgpt",
    )
    details = outcome["retrieval"]["details"]["video_routing"]
    grounding = outcome["retrieval"]["details"]["answer_grounding"]

    assert details["selected_video_ids"] == ["frieren1234"]
    # Both language pools hold one source, so both are scored on their backgrounds.
    assert details["background_languages"] == ["en", "ja"]
    assert details["query_expansion"]["translation_applied"] is True
    assert details["query_expansion"]["variants"][1]["language"] == "ja"
    # Routing's own decision on these chunks travels with the grounding.
    assert grounding.pop("evidence")["question"] == question
    assert grounding == {
        "question": "フリーレンのポッドキャストについて詳しく教えて。何が話されましたか",
        "query_language": "ja",
        "answer_language": "en",
    }
    assert retrieval_calls == [
        (
            "フリーレンのポッドキャストについて詳しく教えて。何が話されましたか",
            "ja",
            ["frieren1234"],
        )
    ]


def test_untranslated_fallback_keeps_source_query_language_for_grounding():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = type(
        "Engine",
        (),
        {
            "library": type(
                "Library",
                (),
                {"videos": {"frieren1234": {"language": "ja"}}},
            )()
        },
    )()

    def unavailable_translation(**kwargs):
        raise RuntimeError("Incorrect API key provided: sk-secret")

    service._llm_text_response = unavailable_translation
    service._tokenize_for_lexical = lambda text, language: (
        list(text) if language == "ja" else text.lower().split()
    )

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        del query, top_k
        selected_ids = ["frieren1234"] if language == "ja" else []
        assert all(video_id in (video_ids or []) for video_id in selected_ids)
        return {
            "video_ids": selected_ids,
            "results": [
                {
                    "video_id": video_id,
                    "language": language,
                    "dense_score": 0.9,
                }
                for video_id in selected_ids
            ],
            "used_fallback": False,
            "fallback_reason": None,
            "dense_available": True,
            "lexical_available": False,
            "fusion": "rrf",
            "latency_ms": 1.0,
        }

    def retrieve(query, **kwargs):
        assert query == "What does the video say about loneliness?"
        assert kwargs["language"] == "ja"
        assert kwargs["video_ids"] == ["frieren1234"]
        return {
            "retrieval_mode": "dense",
            "details": {},
            "results": [
                {
                    "video_id": "frieren1234",
                    "chunk_index": 1,
                    "language": "ja",
                    "rank": 1,
                    "dense_score": 0.87,
                    "score": 0.87,
                    "text": "主人公の孤独について詳しく説明します。",
                },
                {
                    "video_id": "frieren1234",
                    "chunk_index": 2,
                    "language": "ja",
                    "rank": 2,
                    "dense_score": 0.85,
                    "score": 0.85,
                    "text": "登場人物たちが主人公の孤独をどう受け止めるか比較します。",
                },
            ],
        }

    service.route_videos = route_videos
    service.retrieve = retrieve

    outcome = service.retrieve_video_first(
        "What does the video say about loneliness?",
        video_top_k=1,
        retrieval_mode="dense",
        provider="chatgpt",
    )
    details = outcome["retrieval"]["details"]
    expansion = details["video_routing"]["query_expansion"]
    japanese_variant = expansion["variants"][1]

    # Provider messages can hold configuration, so only the error type is shown.
    assert expansion["error"] == "Query translation failed (RuntimeError)."
    assert expansion["translation_applied"] is False

    assert japanese_variant["kind"] == "untranslated_fallback"
    assert japanese_variant["language"] == "ja"
    assert japanese_variant["query_language"] == "en"
    assert details["video_routing"]["stages"][0]["sufficient"] is True
    assert details["answer_grounding"].pop("evidence")["assessment"]["sufficient"] is True
    assert details["answer_grounding"] == {
        "question": "What does the video say about loneliness?",
        "query_language": "en",
        "answer_language": "en",
    }


@pytest.mark.parametrize(
    "request_overrides, expected_k, expected_route",
    [
        pytest.param({}, 20, "video_first", id="multi-vector-default"),
        pytest.param({"k": 7}, 7, "video_first", id="explicit-k"),
        pytest.param({"k": 10, "top_k": 6}, 6, "video_first", id="top-k-precedence"),
        pytest.param({"k": 21}, 20, "video_first", id="explicit-k-clamped"),
        pytest.param({"video_id": "video123456"}, 5, "plain", id="single-video"),
        pytest.param({"video_routing": "none"}, 5, "plain", id="unrouted-default"),
    ],
)
def test_ask_route_uses_video_first_only_for_all_videos(
    monkeypatch, request_overrides, expected_k, expected_route
):
    calls = []
    elapsed = 0.0
    monkeypatch.setattr(local_api.time, "perf_counter", lambda: elapsed)

    class StubService:
        def retrieve_video_first(self, question, **kwargs):
            calls.append(("video_first", kwargs))
            return {
                "retrieval": {
                    "retrieval_mode": "hybrid",
                    "details": {
                        "video_routing": {
                            "enabled": True,
                            "selected_video_ids": ["v1", "v2"],
                        }
                    },
                    "results": [],
                },
                "agentic_outcome": None,
            }

        def retrieve(self, question, **kwargs):
            calls.append(("plain", kwargs))
            return {"retrieval_mode": "hybrid", "details": {}, "results": []}

        def require_ask_history_writable(self, video_id):
            return 0

        def save_ask_history(self, row, *, deletion_count):
            nonlocal elapsed
            elapsed += 0.125
            return row

        def ask_with_sources(self, question, sources, **kwargs):
            return {
                "status": "insufficient_evidence",
                "answer": "n/a",
                "confidence": "low",
                "citations": [],
                "retrieved_chunks": [],
                "warnings": [],
                "sources": [],
                "provider": "chatgpt",
                "model": "test-model",
            }

    monkeypatch.setattr(local_api, "SERVICE", StubService())
    handler = _FakeHandler(
        "/v1/ask",
        {
            "question": "Which video explains starters?",
            "video_routing": "multi_vector",
            "video_top_k": 4,
            "agentic": expected_route == "video_first",
            "provider": "chatgpt",
            **request_overrides,
        },
    )

    local_api.Handler.do_POST(handler)

    assert handler.response_status == 200
    timings = handler.response_payload["timings"]
    assert timings["total_ms"] == (125 if "video_id" in request_overrides else 0)
    assert timings["retrieve_ms"] == 0
    assert len(calls) == 1
    route, kwargs = calls[0]
    assert route == expected_route
    assert kwargs["k"] == handler.response_payload["k"] == expected_k
    if route == "video_first":
        assert kwargs["video_top_k"] == 4
        assert kwargs["agentic"] is True
        assert kwargs["provider"] == "chatgpt"
        assert handler.response_payload["retrieval_details"]["video_routing"]["enabled"]
    else:
        assert kwargs["video_id"] == request_overrides.get("video_id")


def test_citations_keep_youtube_source_separate_from_source_type():
    source = {
        "platform": "youtube",
        "video_id": "video123456",
        "url": "https://www.youtube.com/watch?v=video123456",
        "channel": {
            "id": "UC-source",
            "name": "Source Channel",
            "url": "https://www.youtube.com/channel/UC-source",
        },
        "metadata_provider": "youtube_data_api",
        "fetched_at": "2026-07-23T00:00:00+00:00",
    }
    rows = [
        {
            "source_type": "transcript",
            "source": source,
            "video_id": "video123456",
            "video_title": "Starter Guide",
            "chunk_index": 2,
            "text": "Feed the starter after peak fermentation.",
            "start": 65.0,
            "end": 80.0,
        }
    ]

    citation = grounded_answer.build_citation_catalog(rows)[0]
    chunk = grounded_answer.build_retrieved_chunks_payload(rows)[0]
    _system, prompt = grounded_answer.build_grounded_answer_messages(
        question="When should I feed it?",
        citations=[citation],
        answer_language="en",
    )

    assert citation["source_type"] == "transcript"
    assert citation["source"]["platform"] == "youtube"
    assert citation["source"]["channel"]["id"] == "UC-source"
    assert chunk["source"]["channel"]["name"] == "Source Channel"
    assert "YouTube channel: Source Channel" in prompt


@pytest.mark.parametrize("agentic", [False, True])
@pytest.mark.parametrize(
    "english_status,english_rows,japanese_rows,expected",
    [
        ("error", False, True, "degraded"),
        ("error", False, False, "error"),
        ("ok", True, True, "ok"),
        ("no_matches", False, False, "no_matches"),
        ("degraded", True, True, "degraded"),
    ],
)
def test_multilingual_merge_preserves_stage_diagnostics(
    monkeypatch, agentic, english_status, english_rows, japanese_rows, expected
):
    service = _multilingual_service()
    monkeypatch.setattr(
        grounded_answer,
        "assess_grounded_answer_evidence",
        lambda **kwargs: {
            "sufficient": bool(kwargs["rows"]),
            "reason_code": "fixture",
        },
    )
    original_details = {}

    def retrieve(query, **kwargs):
        english = kwargs["language"] == "en"
        has_rows = english_rows if english else japanese_rows
        failed = english_status in {"error", "degraded"} and english
        status = english_status if english else ("ok" if has_rows else "no_matches")
        rows = (
            [
                {
                    "video_id": kwargs["video_ids"][0],
                    "chunk_index": 0,
                    "text": query,
                    "language": kwargs["language"],
                }
            ]
            if has_rows
            else []
        )
        details = {
            "status": status,
            "duration_ms": 3.0 if english else 5.0,
            "stages": {
                "dense": {
                    "status": "error"
                    if failed
                    else ("ok" if has_rows else "no_matches"),
                    "duration_ms": 2.0 if english else 4.0,
                    "error_type": "RuntimeError" if failed else None,
                },
                "lexical": {
                    "status": "skipped",
                    "duration_ms": 0.0,
                    "error_type": None,
                },
            },
        }
        original_details[kwargs["language"]] = details
        return {"results": rows, "details": details, "retrieval_mode": "dense"}

    service.retrieve = retrieve

    def retrieve_agentic(query, **kwargs):
        response = retrieve(query, **kwargs)
        return {"retrieval": response, "sufficient": bool(response["results"])}

    service.retrieve_agentic = retrieve_agentic
    result = service.retrieve_video_first(
        "starter timing", video_top_k=2, agentic=agentic
    )
    details = result["retrieval"]["details"]
    assert details["status"] == expected
    assert details["duration_ms"] == 8.0
    assert details["stages"]["dense"]["duration_ms"] == 6.0
    assert details["stages"]["lexical"]["status"] == "skipped"
    per_language = details["multilingual_retrieval"]["language_details"]
    assert [part["language"] for part in per_language] == ["en", "ja"]
    assert per_language[0]["status"] == english_status
    if english_status in {"error", "degraded"}:
        assert details["stages"]["dense"]["status"] == "error"
        assert details["stages"]["dense"]["error_type"] == "RuntimeError"
        original_details["en"]["stages"]["dense"]["error_type"] = "changed"
        assert per_language[0]["stages"]["dense"]["error_type"] == "RuntimeError"


@pytest.mark.parametrize(
    "merge, expected",
    [
        ("rrf", ["ja_video:0", "en_video:0", "ja_video:1", "en_video:1"]),
        ("dense", ["en_video:0", "en_video:1", "ja_video:0", "ja_video:1"]),
        ("", ["ja_video:0", "en_video:0", "ja_video:1", "en_video:1"]),
    ],
)
def test_multilingual_chunk_merge_modes(monkeypatch, merge, expected):
    """Rank merge, the default, interleaves languages; dense merge follows similarity."""
    service = _multilingual_service()
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, merge)
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": bool(kwargs["rows"]), "reason_code": "fixture"},
    )
    dense = {"en": [0.86, 0.85], "ja": [0.80, 0.79]}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
             "language": language, "dense_score": score}
            for index, score in enumerate(dense[language])
        ]
        details = {"status": "ok", "duration_ms": 1.0, "stages": {}}
        return {"results": rows, "details": details, "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    rows = result["retrieval"]["results"]
    order = [f"{row['video_id']}:{row['chunk_index']}" for row in rows]
    if merge == "dense":
        assert order == expected
    else:
        assert sorted(order) == sorted(expected)
    assert result["retrieval"]["details"]["multilingual_retrieval"]["fusion"] == (merge or "rrf")


def _pool_route(en_score, ja_score, fusion="language_pool_percentile"):
    return lambda *args, **kwargs: {
        "video_ids": ["en_video", "ja_video"],
        "results": [
            {"video_id": "en_video", "language": "en", "score": en_score},
            {"video_id": "ja_video", "language": "ja", "score": ja_score},
        ],
        "used_fallback": False,
        "fallback_reason": None,
        "dense_available": True,
        "lexical_available": True,
        "fusion": fusion,
    }


def _pool_gap_service(monkeypatch, passed=("en", "ja"), gap="0.02"):
    """A service with the pool gap opted in (it is off by default)."""
    service = _multilingual_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    if gap is None:
        monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    else:
        monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, gap)
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {
            "sufficient": bool(kwargs["rows"])
            and kwargs["rows"][0]["language"] in passed,
            "reason_code": "fixture",
        },
    )

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
             "language": language, "dense_score": 0.8}
            for index in range(3)
        ]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    return service


def _languages(result):
    return [row["language"] for row in result["retrieval"]["results"]]


def test_rank_merge_ranks_a_trailing_language_pool_last(monkeypatch):
    """A language whose best routed source trails by more than the gap fills leftover slots."""
    service = _pool_gap_service(monkeypatch)
    service._route_query_variants = _pool_route(0.045, 0.013)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert _languages(result) == ["en", "en", "en", "ja"]
    fusion = result["retrieval"]["details"]["multilingual_retrieval"]
    assert fusion["trailing_languages"] == ["ja"]
    assert fusion["pool_strengths"] == [pytest.approx(0.045), pytest.approx(0.013)]
    stage = result["retrieval"]["details"]["video_routing"]["stages"][0]
    assert stage["sufficient"] is True
    assert [part["pool_strength"] for part in stage["language_stages"]] == [
        pytest.approx(0.045), pytest.approx(0.013)]


def test_pool_gap_is_off_by_default(monkeypatch):
    """Without a setting, a trailing language keeps its equal share of the chunks."""
    service = _pool_gap_service(monkeypatch, gap=None)
    service._route_query_variants = _pool_route(0.045, 0.013)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert sorted(_languages(result)) == ["en", "en", "ja", "ja"]
    assert result["retrieval"]["details"]["multilingual_retrieval"]["trailing_languages"] == []
    assert local_api.multilingual_pool_gap({}) is None
    assert local_api.multilingual_pool_gap({local_api.MULTILINGUAL_POOL_GAP_ENV: "0.02"}) == 0.02
    assert local_api.multilingual_pool_gap({local_api.MULTILINGUAL_POOL_GAP_ENV: "OFF"}) is None


def test_rank_merge_keeps_close_language_pools_level(monkeypatch):
    service = _pool_gap_service(monkeypatch)
    service._route_query_variants = _pool_route(0.045, 0.035)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert sorted(_languages(result)) == ["en", "en", "ja", "ja"]
    assert result["retrieval"]["details"]["multilingual_retrieval"]["trailing_languages"] == []


@pytest.mark.parametrize(
    "setting, fusion, expected",
    [
        ("off", "language_pool_percentile", ["en", "en", "ja", "ja"]),
        ("0.05", "language_pool_percentile", ["en", "en", "ja", "ja"]),
        ("", "language_scoped_relevance", ["en", "en", "ja", "ja"]),
        ("", "language_pool_zscore", ["en", "en", "ja", "ja"]),
        ("0.01", "language_pool_median", ["en", "en", "en", "ja"]),
        ("0.01", "language_pool_percentile", ["en", "en", "en", "ja"]),
    ],
)
def test_pool_gap_setting_and_score_source(monkeypatch, setting, fusion, expected):
    """The gap can be turned off or widened, and needs pool-relative routing scores."""
    service = _pool_gap_service(monkeypatch)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, setting)
    service._route_query_variants = _pool_route(0.045, 0.025, fusion=fusion)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert sorted(_languages(result)) == expected


def test_pool_gap_uses_the_pool_score_before_the_translated_penalty(monkeypatch):
    """A translated-query penalty shapes the shortlist, not the chunk merge."""
    service = _pool_gap_service(monkeypatch)
    route = _pool_route(0.0, -0.03)
    routed = route()
    routed["results"][0]["variant_hits"] = [{"language": "en", "pool_score": 0.0}]
    routed["results"][1]["variant_hits"] = [{"language": "ja", "pool_score": 0.0}]
    service._route_query_variants = lambda *args, **kwargs: routed
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert sorted(_languages(result)) == ["en", "en", "ja", "ja"]
    fusion = result["retrieval"]["details"]["multilingual_retrieval"]
    assert fusion["trailing_languages"] == []
    assert fusion["pool_strengths"] == [pytest.approx(0.0), pytest.approx(0.0)]


def test_negative_pool_gap_is_rejected(monkeypatch):
    service = _pool_gap_service(monkeypatch)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, "-0.1")
    with pytest.raises(ValueError, match="pool gap"):
        service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)


def test_trailing_pool_stays_level_when_only_its_evidence_passed(monkeypatch):
    service = _pool_gap_service(monkeypatch, passed=("ja",))
    service._route_query_variants = _pool_route(0.045, 0.013)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert sorted(_languages(result)) == ["en", "en", "ja", "ja"]
    details = result["retrieval"]["details"]
    assert details["multilingual_retrieval"]["trailing_languages"] == []
    assert details["video_routing"]["stages"][0]["sufficient"] is True


def test_dense_merge_ignores_the_pool_gap(monkeypatch):
    service = _pool_gap_service(monkeypatch)
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, "dense")
    service._route_query_variants = _pool_route(0.045, 0.013)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert result["retrieval"]["details"]["multilingual_retrieval"]["trailing_languages"] == []


def test_unknown_multilingual_chunk_merge_is_rejected(monkeypatch):
    service = _multilingual_service()
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, "weighted")
    with pytest.raises(ValueError, match="chunk merge"):
        service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)


def test_dense_chunk_merge_falls_back_to_rank_without_dense_scores(monkeypatch):
    """Lexical-only searches carry no dense score, so each language's top hit survives."""
    service = _multilingual_service()
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, "dense")
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": bool(kwargs["rows"]), "reason_code": "fixture"},
    )
    lexical = {"en": [0.4, 0.3], "ja": [0.9, 0.8]}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
             "language": language, "dense_score": None, "lexical_score": score}
            for index, score in enumerate(lexical[language])
        ]
        details = {"status": "ok", "duration_ms": 1.0, "stages": {}}
        return {"results": rows, "details": details, "retrieval_mode": "lexical"}

    service.retrieve = retrieve
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    order = sorted(f"{row['video_id']}:{row['chunk_index']}" for row in result["retrieval"]["results"])
    assert order == ["en_video:0", "ja_video:0"]
    fusion = result["retrieval"]["details"]["multilingual_retrieval"]
    assert fusion["fusion"] == "rrf"
    assert fusion["requested_fusion"] == "dense"


def test_dense_chunk_merge_respects_feedback_and_reranking(monkeypatch):
    service = _multilingual_service()
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, "dense")
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": bool(kwargs["rows"]), "reason_code": "fixture"},
    )
    reranked = {"value": False}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        dense, adjustment = {"en": (0.86, -0.2), "ja": (0.80, 0.0)}[language]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": 0, "text": query,
                 "language": language, "dense_score": dense,
                 "feedback_adjustment": adjustment}]
        details = {"status": "ok", "duration_ms": 1.0, "stages": {},
                   "reranker": {"applied": reranked["value"]}}
        return {"results": rows, "details": details, "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    # Negative feedback pushes the stronger English chunk below the Japanese one.
    assert [row["video_id"] for row in result["retrieval"]["results"]] == ["ja_video", "en_video"]
    assert result["retrieval"]["details"]["multilingual_retrieval"]["fusion"] == "dense"

    reranked["value"] = True
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    assert result["retrieval"]["details"]["multilingual_retrieval"]["fusion"] == "rrf"


def test_blend_chunk_scores_lifts_a_video_covered_in_one_passage():
    from multilingual.video_routing import blend_chunk_scores, chunk_route_scores

    profiled = {
        "video_ids": ["a", "b", "c"],
        "results": [
            {"video_id": "a", "dense_score": 0.84, "lexical_score": None},
            {"video_id": "b", "dense_score": 0.83, "lexical_score": None},
            {"video_id": "c", "dense_score": 0.80, "lexical_score": 0.2},
        ],
        "used_fallback": False,
    }
    best = {"c": [0.90, 0.86], "a": [0.82, 0.78], "b": [0.81]}
    scores = chunk_route_scores(best)
    assert scores["c"] == pytest.approx(0.7 * 0.90 + 0.3 * 0.86)
    assert scores["b"] == pytest.approx(0.81)

    routed = blend_chunk_scores(profiled, scores, top_k=2)
    # The profile ranked "c" last; its strong passages move it to the top.
    assert routed["video_ids"] == ["c", "a"]
    top = routed["results"][0]
    assert top["rank"] == 1
    assert top["profile_dense_score"] == pytest.approx(0.80)
    assert top["chunk_score"] == pytest.approx(scores["c"])
    assert top["dense_score"] == pytest.approx((0.80 + scores["c"]) / 2)
    assert top["score"] == pytest.approx(top["dense_score"] + 0.25 * 0.2)
    assert routed["fusion"] == "profile_chunk_relevance"


def _hybrid_service(search):
    videos = {
        "a": {"chunks": [{}, {}]},
        "b": {"chunks": [{}]},
        "c": {"chunks": [{}, {}, {}]},
    }
    profile_results = [
        {"video_id": "a", "dense_score": 0.84, "lexical_score": None},
        {"video_id": "b", "dense_score": 0.83, "lexical_score": None},
        {"video_id": "c", "dense_score": 0.80, "lexical_score": None},
    ]
    router_calls = []

    def router_search(query, *, top_k, language, video_ids, rank_by_relevance):
        router_calls.append({"top_k": top_k, "video_ids": video_ids,
                             "rank_by_relevance": rank_by_relevance})
        rows = [row for row in profile_results if video_ids is None or row["video_id"] in video_ids]
        return {"video_ids": [row["video_id"] for row in rows][:top_k],
                "results": rows[:top_k], "used_fallback": False}

    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = SimpleNamespace(
        library=SimpleNamespace(videos=videos, video_chunk_scores=search)
    )
    service._get_video_router = lambda: SimpleNamespace(search=router_search)
    return service, router_calls


def test_hybrid_router_scores_every_scoped_video_with_its_chunks(monkeypatch):
    monkeypatch.delenv(local_api.VIDEO_ROUTER_SCORE_ENV, raising=False)
    search_calls = []

    def search(query, *, language, video_ids):
        search_calls.append({"language": language, "video_ids": video_ids})
        return {"c": [0.95], "a": [0.80]}

    service, router_calls = _hybrid_service(search)
    routed = service.route_videos("q", top_k=1, language="en", video_ids=["a", "c"])

    assert routed["video_ids"] == ["c"]
    # The profile router ranks every scoped video so low-ranked ones can rise.
    assert router_calls == [{"top_k": 2, "video_ids": ["a", "c"], "rank_by_relevance": True}]
    assert search_calls == [{"language": "en", "video_ids": ["a", "c"]}]


def test_blend_keeps_profile_scores_when_chunk_scores_are_empty():
    from multilingual.video_routing import blend_chunk_scores

    profiled = {
        "video_ids": ["a", "b"],
        "results": [
            {"video_id": "a", "dense_score": 0.88, "lexical_score": 0.0},
            {"video_id": "b", "dense_score": 0.78, "lexical_score": 0.3},
        ],
        "used_fallback": False,
    }
    # Halving dense scores while keeping lexical ones would rank b (0.465) above a (0.440).
    routed = blend_chunk_scores(profiled, {}, top_k=2)
    assert routed["video_ids"] == ["a", "b"]
    assert [row["score"] for row in routed["results"]] == pytest.approx([0.88, 0.855])
    assert routed["chunk_scores_available"] is False


def test_blend_keeps_profile_score_for_a_video_without_chunk_score():
    from multilingual.video_routing import blend_chunk_scores

    profiled = {
        "video_ids": ["a", "b"],
        "results": [
            {"video_id": "a", "dense_score": 0.86, "lexical_score": None},
            {"video_id": "b", "dense_score": 0.84, "lexical_score": None},
        ],
        "used_fallback": False,
    }
    routed = blend_chunk_scores(profiled, {"b": 0.80}, top_k=2)
    rows = {row["video_id"]: row for row in routed["results"]}
    assert rows["a"]["dense_score"] == pytest.approx(0.86)
    assert rows["a"]["chunk_score"] is None
    assert rows["b"]["dense_score"] == pytest.approx(0.82)
    assert routed["video_ids"] == ["a", "b"]


def test_hybrid_router_keeps_profile_order_when_the_index_is_empty(monkeypatch):
    monkeypatch.delenv(local_api.VIDEO_ROUTER_SCORE_ENV, raising=False)
    service, _ = _hybrid_service(lambda query, **kwargs: {})
    routed = service.route_videos("q", top_k=3, language="en")
    assert routed["video_ids"] == ["a", "b", "c"]
    assert [row["dense_score"] for row in routed["results"]] == pytest.approx([0.84, 0.83, 0.80])


def test_hybrid_router_keeps_profile_scores_when_chunk_search_fails(monkeypatch):
    monkeypatch.delenv(local_api.VIDEO_ROUTER_SCORE_ENV, raising=False)

    def search(query, **kwargs):
        raise RuntimeError("index missing")

    service, _ = _hybrid_service(search)
    routed = service.route_videos("q", top_k=2, language="en")
    assert routed["video_ids"] == ["a", "b"]
    assert routed["used_fallback"] is False
    assert routed["chunk_scores_available"] is False


def test_profile_router_score_skips_chunk_search(monkeypatch):
    monkeypatch.setenv(local_api.VIDEO_ROUTER_SCORE_ENV, "profile")

    def search(query, **kwargs):
        raise AssertionError("chunk search should not run")

    service, router_calls = _hybrid_service(search)
    routed = service.route_videos("q", top_k=2, language="en")
    assert routed["video_ids"] == ["a", "b"]
    assert router_calls[0]["top_k"] == 2


def test_unknown_video_router_score_is_rejected(monkeypatch):
    monkeypatch.setenv(local_api.VIDEO_ROUTER_SCORE_ENV, "chunks")
    service, _ = _hybrid_service(lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="video router score"):
        service.route_videos("q", top_k=2)


def _tie_retrieve(dense):
    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": 0, "text": query,
             "language": language, "dense_score": dense[language]}
        ]
        details = {"status": "ok", "duration_ms": 1.0, "stages": {}}
        return {"results": rows, "details": details, "retrieval_mode": "hybrid"}

    return retrieve


def _japanese_only_evidence(**kwargs):
    passed = any(row["language"] == "ja" for row in kwargs["rows"])
    return {"sufficient": passed, "reason_code": "fixture"}


def _japanese_only_pooled(scopes, **kwargs):
    return _japanese_only_evidence(rows=[row for scope in scopes for row in scope["rows"]])


def test_rank_merge_tie_keeps_the_chunk_that_passed_the_evidence_check(monkeypatch):
    """At k=1 both top chunks tie under rank fusion; the passing one must survive."""
    service = _multilingual_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", _japanese_only_evidence)
    monkeypatch.setattr(grounded_answer, "assess_scoped_evidence", _japanese_only_pooled)
    service.retrieve = _tie_retrieve({"en": 0.86, "ja": 0.80})

    result = service.retrieve_video_first("starter timing", k=1, video_top_k=2, agentic=False)

    rows = result["retrieval"]["results"]
    assert [(row["video_id"], row["chunk_index"]) for row in rows] == [("ja_video", 0)]
    stage = result["retrieval"]["details"]["video_routing"]["stages"][0]
    assert stage["scope"] == "routed_top_k"
    assert stage["sufficient"] is True
    assert stage["sufficient_before_merge"] is True


def test_merge_that_drops_the_passing_chunk_is_not_sufficient(monkeypatch):
    """Score merge keeps the stronger English chunk, so routing must not stop there."""
    service = _multilingual_service()
    # A source outside the routed pair, so a wider scope exists to fall back to.
    service.engine.library.videos["other_video"] = {"language": "en"}
    monkeypatch.setenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, "dense")
    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", _japanese_only_evidence)
    monkeypatch.setattr(grounded_answer, "assess_scoped_evidence", _japanese_only_pooled)
    service.retrieve = _tie_retrieve({"en": 0.86, "ja": 0.80})

    result = service.retrieve_video_first("starter timing", k=1, video_top_k=2, agentic=False)

    stages = result["retrieval"]["details"]["video_routing"]["stages"]
    assert stages[0]["scope"] == "routed_top_k"
    assert stages[0]["sufficient_before_merge"] is True
    assert stages[0]["sufficient"] is False
    # Insufficient routed evidence moves on to the whole library instead of stopping.
    assert stages[-1]["scope"] == "global_fallback"


def test_one_language_merge_grounds_the_final_check_in_that_language(monkeypatch):
    """Both scopes are searched but only Japanese chunks are kept, so Ask's final
    evidence check uses the Japanese question it was routed with."""
    service = _multilingual_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    checks = []

    def assess(**kwargs):
        checks.append((kwargs["question"], kwargs.get("query_language")))
        return {"sufficient": bool(kwargs["rows"]) and kwargs["question"] == "発酵のタイミング",
                "reason_code": "fixture", "warnings": [], "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [] if language == "en" else [
            {"video_id": "ja_video", "chunk_index": index, "text": query, "language": "ja",
             "lexical_score": 5.0 - index, "start": 0.0, "end": 1.0}
            for index in range(4)
        ]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "lexical"}

    service.retrieve = retrieve
    outcome = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    retrieval = outcome["retrieval"]
    stage = retrieval["details"]["video_routing"]["stages"][0]
    assert [part["language"] for part in stage["language_stages"]] == ["en", "ja"]
    assert {row["language"] for row in retrieval["results"]} == {"ja"}
    grounding = retrieval["details"]["answer_grounding"]
    assert {key: grounding[key] for key in ("question", "query_language", "answer_language")} == {
        "question": "発酵のタイミング", "query_language": "ja", "answer_language": "en"}
    # The surviving scope also keeps its own retrieval mode for Ask's check.
    assert [(scope["language"], scope["retrieval_mode"]) for scope in grounding["scopes"]] == [
        ("ja", "lexical")]

    service._resolve_llm_model = lambda provider, model: "test-model"
    service._llm_text_response = lambda **kwargs: {
        "provider": "chatgpt", "model": "test-model",
        "text": json.dumps({
            "status": "answered", "confidence": "medium", "answer": "Timing [1].",
            "citations": [{"citation_id": 1, "reason": "Covers timing."}],
            "warnings": [], "has_conflict": False,
        }),
    }
    checks.clear()
    result = service.ask_with_sources(
        "starter timing", retrieval["results"], provider="chatgpt",
        retrieval_mode=retrieval["retrieval_mode"],
        **local_api.answer_grounding_kwargs(retrieval),
    )
    # Ask reuses routing's decision on these exact chunks instead of reassessing.
    assert checks == []
    # Without routing's decision, it checks them against the Japanese question.
    kwargs = local_api.answer_grounding_kwargs(retrieval)
    kwargs.pop("evidence_assessment")
    service.ask_with_sources("starter timing", retrieval["results"], provider="chatgpt",
                             retrieval_mode=retrieval["retrieval_mode"], **kwargs)
    assert ("発酵のタイミング", "ja") in checks
    assert result["status"] == "answered"


def test_answer_grounding_kwargs_are_empty_without_grounding():
    assert local_api.answer_grounding_kwargs({"details": {}}) == {}


def test_mixed_merge_checks_each_language_against_its_own_question(monkeypatch):
    """Three Japanese chunks and one trailing English chunk survive; Ask's final
    check passes on the Japanese chunks with the Japanese question, as routing did."""
    service = _multilingual_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, "0.02")
    checks = []

    def assess(**kwargs):
        rows = kwargs["rows"]
        checks.append((kwargs["question"], sorted({row["language"] for row in rows})))
        passed = (bool(rows) and kwargs["question"] == "発酵のタイミング"
                  and all(row["language"] == "ja" for row in rows))
        return {"sufficient": passed, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
             "language": language, "lexical_score": 5.0 - index, "start": 0.0, "end": 1.0}
            for index in range(3)
        ]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "lexical"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.013, 0.045)
    outcome = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    retrieval = outcome["retrieval"]
    assert _languages(outcome) == ["ja", "ja", "ja", "en"]
    assert retrieval["details"]["video_routing"]["stages"][0]["sufficient"] is True
    scopes = retrieval["details"]["answer_grounding"]["scopes"]
    assert [scope["language"] for scope in scopes] == ["en", "ja"]

    service._resolve_llm_model = lambda provider, model: "test-model"
    service._llm_text_response = lambda **kwargs: {
        "provider": "chatgpt", "model": "test-model",
        "text": json.dumps({
            "status": "answered", "confidence": "medium", "answer": "Timing [1].",
            "citations": [{"citation_id": 1, "reason": "Covers timing."}],
            "warnings": [], "has_conflict": False,
        }),
    }
    checks.clear()
    result = service.ask_with_sources(
        "starter timing", retrieval["results"], provider="chatgpt",
        retrieval_mode=retrieval["retrieval_mode"],
        **local_api.answer_grounding_kwargs(retrieval),
    )
    # Ask reuses routing's decision on these exact chunks; without it, each
    # scope is checked against its own question.
    assert checks == []
    kwargs = local_api.answer_grounding_kwargs(retrieval)
    kwargs.pop("evidence_assessment")
    service.ask_with_sources("starter timing", retrieval["results"], provider="chatgpt",
                             retrieval_mode=retrieval["retrieval_mode"], **kwargs)
    assert sorted(checks) == [("starter timing", ["en"]), ("発酵のタイミング", ["ja"])]
    assert result["status"] == "answered"


def _answer_stub(service, confidence="high"):
    service._resolve_llm_model = lambda provider, model: "test-model"
    service._llm_text_response = lambda **kwargs: {
        "provider": "chatgpt", "model": "test-model",
        "text": json.dumps({
            "status": "answered", "confidence": confidence, "answer": "Timing [1].",
            "citations": [{"citation_id": 1, "reason": "Covers timing."}],
            "warnings": [], "has_conflict": False,
        }),
    }


def test_final_check_uses_each_chunks_rank_in_its_own_scope(monkeypatch):
    """Routing accepted two English chunks at scoped ranks 1 and 2; an interleaved
    Japanese chunk pushes the second to merged rank 3. Ask must judge them at the
    ranks routing did, so the two checks agree."""
    service = _multilingual_service()
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        "query_language": "ja", "translation_applied": True, "translation_error": None,
        "variants": [
            {"language": "ja", "query": "発酵のタイミング", "query_language": "ja",
             "kind": "original", "video_ids": ["ja_video"]},
            {"language": "en", "query": "starter timing", "query_language": "en",
             "kind": "translated", "video_ids": ["en_video"]},
        ],
    }
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)

    def assess(**kwargs):
        # Needs two English chunks in the top two ranks.
        top = [row for row in kwargs["rows"]
               if row["language"] == "en" and int(row["rank"]) <= 2]
        passed = kwargs["question"] == "starter timing" and len(top) >= 2
        return {"sufficient": passed, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "high"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        count = 2 if language == "en" else 1
        rows = [
            {"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
             "language": language, "rank": index + 1, "lexical_score": 5.0 - index,
             "start": 0.0, "end": 1.0}
            for index in range(count)
        ]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "lexical"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    outcome = service.retrieve_video_first("発酵のタイミング", k=3, video_top_k=2, agentic=False)
    retrieval = outcome["retrieval"]
    assert [(row["language"], row["rank"]) for row in retrieval["results"]] == [
        ("en", 1), ("ja", 2), ("en", 3)]
    assert retrieval["details"]["video_routing"]["stages"][0]["sufficient"] is True

    _answer_stub(service)
    result = service.ask_with_sources(
        "発酵のタイミング", retrieval["results"], provider="chatgpt",
        retrieval_mode=retrieval["retrieval_mode"],
        **local_api.answer_grounding_kwargs(retrieval),
    )
    assert result["status"] == "answered"


@pytest.mark.parametrize("order", [("en", "ja"), ("ja", "en")])
def test_final_check_keeps_the_strongest_passing_scope(monkeypatch, order):
    """One supporting English chunk and three supporting Japanese chunks both pass;
    the Japanese assessment is stronger, whichever scope is checked first."""
    service = _multilingual_service()
    single = "The answer relies mainly on one excerpt."

    def assess(**kwargs):
        rows = kwargs["rows"]
        if len(rows) >= 3:
            return {"sufficient": True, "warnings": [], "confidence_cap": "high"}
        return {"sufficient": True, "warnings": [single], "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    sources = [
        {"video_id": "en_video", "chunk_index": 0, "text": "starter timing", "language": "en",
         "rank": 1, "scope_rank": 1, "start": 0.0, "end": 1.0},
    ] + [
        {"video_id": "ja_video", "chunk_index": index, "text": "発酵のタイミング",
         "language": "ja", "rank": index + 2, "scope_rank": index + 1,
         "start": 0.0, "end": 1.0}
        for index in range(3)
    ]
    scopes = {
        "en": {"language": "en", "question": "starter timing", "query_language": "en",
               "video_ids": ["en_video"]},
        "ja": {"language": "ja", "question": "発酵のタイミング", "query_language": "ja",
               "video_ids": ["ja_video"]},
    }
    _answer_stub(service)
    result = service.ask_with_sources(
        "starter timing", sources, provider="chatgpt", retrieval_mode="lexical",
        evidence_scopes=[scopes[language] for language in order],
    )
    assert result["status"] == "answered"
    assert result["confidence"] == "high"
    assert single not in result["warnings"]


def _english_question_service():
    service = _multilingual_service()
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        "query_language": "en", "translation_applied": True, "translation_error": None,
        "variants": [
            {"language": "en", "query": "When should the sourdough starter be fed before baking?",
             "query_language": "en", "kind": "original", "video_ids": ["en_video"]},
            {"language": "ja", "query": "サワードウのスターターは焼く前にいつ餌をあげるべきですか？",
             "query_language": "ja", "kind": "translated", "video_ids": ["ja_video"]},
        ],
    }
    return service


def test_final_check_uses_each_scopes_effective_retrieval_mode(monkeypatch):
    """An agentic keyword search scores its rows as lexical under a hybrid request;
    Ask's final check must score them the same way (real evidence assessment)."""
    service = _english_question_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    texts = {"en": ["Sourdough starter timing before baking matters.", "We fed it before baking."],
             "ja": ["今日は天気が良いです。"]}

    def retrieve_agentic(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": index, "language": language,
                 "rank": index + 1, "text": text, "lexical_score": 9.0 - index,
                 "start": 0.0, "end": 1.0}
                for index, text in enumerate(texts[language])]
        return {"retrieval": {"retrieval_mode": "lexical", "details": {}, "results": rows},
                "sufficient": language == "en"}

    service.retrieve_agentic = retrieve_agentic
    service._route_query_variants = _pool_route(0.030, 0.030)
    question = "When should the sourdough starter be fed before baking?"
    outcome = service.retrieve_video_first(question, k=3, video_top_k=2, agentic=True,
                                           retrieval_mode="hybrid")
    retrieval = outcome["retrieval"]
    scopes = retrieval["details"]["answer_grounding"]["scopes"]
    assert {scope["language"]: scope["retrieval_mode"] for scope in scopes} == {
        "en": "lexical", "ja": "lexical"}

    _answer_stub(service)
    result = service.ask_with_sources(question, retrieval["results"], provider="chatgpt",
                                      retrieval_mode="hybrid",
                                      **local_api.answer_grounding_kwargs(retrieval))
    assert result["status"] == "answered"


def test_final_check_counts_corroborating_excerpts_across_languages(monkeypatch):
    """One English and one Japanese excerpt confirm the same fact. Each alone is a
    single excerpt; together they are multi-chunk support (real evidence assessment)."""
    service = _english_question_service()
    sources = [
        {"video_id": "en_video", "chunk_index": 0, "language": "en", "rank": 1, "scope_rank": 1,
         "text": "Feed the sourdough starter four hours before baking.",
         "dense_score": 0.90, "lexical_score": 9.0, "start": 0.0, "end": 1.0},
        {"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 2, "scope_rank": 1,
         "text": "サワードウのスターターは焼く4時間前に餌をあげるべきです。",
         "dense_score": 0.90, "lexical_score": 9.0, "start": 0.0, "end": 1.0},
    ]
    scopes = [
        {"language": "en", "question": "When should the sourdough starter be fed before baking?",
         "query_language": "en", "video_ids": ["en_video"], "retrieval_mode": "hybrid"},
        {"language": "ja", "question": "サワードウのスターターは焼く前にいつ餌をあげるべきですか？",
         "query_language": "ja", "video_ids": ["ja_video"], "retrieval_mode": "hybrid"},
    ]
    _answer_stub(service)
    for order in (scopes, scopes[::-1]):
        result = service.ask_with_sources(
            "When should the sourdough starter be fed before baking?", sources,
            provider="chatgpt", retrieval_mode="hybrid", evidence_scopes=order)
        assert result["status"] == "answered"
        assert result["confidence"] == "high"
        assert "The answer relies mainly on a single excerpt." not in result["warnings"]


def test_single_surviving_language_keeps_its_retrieval_mode(monkeypatch):
    """Japanese finds nothing, so only the English agentic keyword search survives;
    Ask must check its rows as lexical, as routing did (real evidence assessment)."""
    service = _english_question_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    texts = {"en": ["Sourdough starter timing before baking matters.", "We fed it before baking."],
             "ja": []}

    def retrieve_agentic(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": index, "language": language,
                 "rank": index + 1, "text": text, "lexical_score": 9.0 - index,
                 "start": 0.0, "end": 1.0}
                for index, text in enumerate(texts[language])]
        return {"retrieval": {"retrieval_mode": "lexical", "details": {}, "results": rows},
                "sufficient": language == "en"}

    service.retrieve_agentic = retrieve_agentic
    service._route_query_variants = _pool_route(0.030, 0.030)
    question = "When should the sourdough starter be fed before baking?"
    outcome = service.retrieve_video_first(question, k=3, video_top_k=2, agentic=True,
                                           retrieval_mode="hybrid")
    retrieval = outcome["retrieval"]
    assert retrieval["details"]["video_routing"]["stages"][0]["sufficient"] is True
    assert {row["language"] for row in retrieval["results"]} == {"en"}

    _answer_stub(service)
    result = service.ask_with_sources(question, retrieval["results"], provider="chatgpt",
                                      retrieval_mode="hybrid",
                                      **local_api.answer_grounding_kwargs(retrieval))
    assert result["status"] == "answered"


def test_routing_accepts_corroborating_excerpts_before_widening(monkeypatch):
    """Each language's excerpt is too weak alone but they support the answer
    together, so routing stops at the shortlist instead of widening and Ask agrees
    (real evidence assessment)."""
    service = _english_question_service()
    service.engine.library.videos["other_video"] = {"language": "en"}
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    texts = {"en": "Sourdough starter timing before baking matters.",
             "ja": "スターターは焼く前に餌をあげます。"}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": 0, "language": language,
                 "rank": 1, "text": texts[language], "dense_score": 0.6,
                 "lexical_score": 3.0, "start": 0.0, "end": 1.0}]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    question = "When should the sourdough starter be fed before baking?"
    outcome = service.retrieve_video_first(question, k=2, video_top_k=2, agentic=False)
    retrieval = outcome["retrieval"]
    stages = retrieval["details"]["video_routing"]["stages"]
    assert [stage["scope"] for stage in stages] == ["routed_top_k"]
    assert stages[0]["sufficient_before_merge"] is False
    assert stages[0]["sufficient_by_pooling"] is True

    _answer_stub(service)
    result = service.ask_with_sources(question, retrieval["results"], provider="chatgpt",
                                      retrieval_mode=retrieval["retrieval_mode"],
                                      **local_api.answer_grounding_kwargs(retrieval))
    assert result["status"] == "answered"


@pytest.mark.parametrize("setting", ["nan", "inf", "-inf"])
def test_non_finite_pool_gap_is_rejected(monkeypatch, setting):
    service = _pool_gap_service(monkeypatch)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, setting)
    with pytest.raises(ValueError, match="pool gap"):
        service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)


def _routing_and_ask(service, question, k, **kwargs):
    outcome = service.retrieve_video_first(question, k=k, video_top_k=2, **kwargs)
    retrieval = outcome["retrieval"]
    _answer_stub(service)
    result = service.ask_with_sources(question, retrieval["results"], provider="chatgpt",
                                      retrieval_mode=retrieval["retrieval_mode"],
                                      **local_api.answer_grounding_kwargs(retrieval))
    return retrieval, result


def test_ask_agrees_with_routing_on_score_only_rows(monkeypatch):
    """Rows carrying only a fused ``score`` (no dense or lexical component) are
    judged once, so the merge's rewritten score cannot flip Ask's decision."""
    service = _english_question_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    texts = {"en": "Sourdough starter timing before baking matters.",
             "ja": "スターターは焼く前に餌をあげます。"}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": 0, "language": language,
                 "rank": 1, "text": texts[language], "score": 1.1, "start": 0.0, "end": 1.0}]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    retrieval, result = _routing_and_ask(
        service, "When should the sourdough starter be fed before baking?", 2, agentic=False)
    stage = retrieval["details"]["video_routing"]["stages"][-1]
    assert (result["status"] == "answered") == bool(stage["sufficient"])


def test_failed_scoped_check_is_not_retried_unscoped(monkeypatch):
    """When the scopes cover every source and all fail, Ask declines instead of
    retrying in the request's mode, which did not produce the rows."""
    service = _english_question_service()

    def assess(**kwargs):
        return {"sufficient": kwargs["retrieval_mode"] == "lexical", "reason_code": "fixture",
                "warnings": [], "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    sources = [{"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 1,
                "scope_rank": 1, "text": "x", "dense_score": 0.5, "start": 0.0, "end": 1.0}]
    scopes = [{"language": "ja", "question": "q", "query_language": "ja",
               "video_ids": ["ja_video"], "retrieval_mode": "dense"}]
    _answer_stub(service)
    result = service.ask_with_sources("q", sources, provider="chatgpt", retrieval_mode="lexical",
                                      evidence_scopes=scopes)
    assert result["status"] == "insufficient_evidence"


def test_routing_rechecks_a_scope_that_failed_before_the_cut(monkeypatch):
    """English fails with its runner-up but passes once the merge drops it; routing
    must not widen past evidence that Ask would accept."""
    service = _english_question_service()
    service.engine.library.videos["other_video"] = {"language": "en"}
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)

    def assess(**kwargs):
        texts = [row["text"] for row in kwargs["rows"]]
        passed = "strong" in texts and "runner-up" not in texts
        return {"sufficient": passed, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    monkeypatch.setattr(grounded_answer, "assess_scoped_evidence",
                        lambda scopes, **kwargs: {"sufficient": False, "warnings": [],
                                                  "confidence_cap": "low"})
    texts = {"en": ["strong", "runner-up"], "ja": ["borderline"]}

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": index, "language": language,
                 "rank": index + 1, "text": text, "dense_score": 0.7, "start": 0.0, "end": 1.0}
                for index, text in enumerate(texts[language])]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    retrieval, result = _routing_and_ask(service, "starter timing", 2, agentic=False)
    stages = retrieval["details"]["video_routing"]["stages"]
    assert [stage["scope"] for stage in stages] == ["routed_top_k"]
    assert stages[0]["sufficient_before_merge"] is False
    assert stages[0]["sufficient"] is True
    assert result["status"] == "answered"


def test_agentic_grounding_uses_the_language_routing_assessed_in(monkeypatch):
    """A Japanese variant kept in Latin script ("PlayStation") is assessed as
    English by agentic routing. Ask, given only a subset of the kept chunks, must
    reassess in that same language rather than the variant's declared one."""
    service = _multilingual_service()
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        "query_language": "en", "translation_applied": True, "translation_error": None,
        "variants": [
            {"language": "en", "query": "PlayStation history", "query_language": "en",
             "kind": "original", "video_ids": ["en_video"]},
            {"language": "ja", "query": "PlayStation", "query_language": "ja",
             "kind": "translated", "video_ids": ["ja_video"]},
        ],
    }
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    languages = []

    def assess(**kwargs):
        languages.append(kwargs.get("query_language"))
        # Accepts the cross-language hit only when judged as an English query.
        passed = bool(kwargs["rows"]) and kwargs.get("query_language") == "en"
        return {"sufficient": passed, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)

    def retrieve_agentic(query, **kwargs):
        language = kwargs["language"]
        rows = [] if language == "en" else [
            {"video_id": "ja_video", "chunk_index": index, "language": "ja", "rank": index + 1,
             "text": "プレイステーション", "dense_score": 0.9, "start": 0.0, "end": 1.0}
            for index in range(2)]
        return {"retrieval": {"retrieval_mode": "hybrid", "details": {}, "results": rows},
                "sufficient": bool(rows)}

    service.retrieve_agentic = retrieve_agentic
    service._route_query_variants = _pool_route(0.030, 0.030)
    outcome = service.retrieve_video_first("PlayStation history", k=2, video_top_k=2, agentic=True)
    retrieval = outcome["retrieval"]
    assert retrieval["details"]["video_routing"]["stages"][-1]["sufficient"] is True
    grounding = retrieval["details"]["answer_grounding"]
    assert grounding["query_language"] == "en"
    assert [scope["query_language"] for scope in grounding["scopes"]] == ["en"]

    # One of the two kept chunks: routing's decision no longer applies, so Ask
    # reassesses, in the language routing judged the scope in.
    _answer_stub(service)
    languages.clear()
    result = service.ask_with_sources("PlayStation history", retrieval["results"][:1],
                                      provider="chatgpt", retrieval_mode="hybrid",
                                      **local_api.answer_grounding_kwargs(retrieval))
    assert languages and set(languages) == {"en"}
    assert result["status"] == "answered"

def test_reused_decision_requires_the_same_chunk_text(monkeypatch):
    """An agentic context read can widen a chunk's text under the same identity;
    routing's decision is only reused for identical content."""
    service = _english_question_service()
    calls = []

    def assess(**kwargs):
        calls.append(1)
        return {"sufficient": False, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "low"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    row = {"video_id": "en_video", "chunk_index": 0, "language": "en", "rank": 1,
           "text": "Expanded context that supports the answer.", "start": 0.0, "end": 9.0}
    decision = {"question": "q",
                "assessment": {"sufficient": True, "warnings": [], "confidence_cap": "high"},
                "chunk_ids": ["en_video:0"],
                "fingerprint": local_api.LocalRAGService._evidence_fingerprint([row])}
    _answer_stub(service)
    same = service.ask_with_sources("q", [row], provider="chatgpt", evidence_assessment=decision)
    assert same["status"] == "answered" and calls == []
    anchor = {**row, "text": "Original anchor only.", "end": 1.0}
    changed = service.ask_with_sources("q", [anchor], provider="chatgpt",
                                       evidence_assessment=decision)
    assert changed["status"] == "insufficient_evidence" and calls


def test_subset_reassessment_uses_each_chunks_scoped_score(monkeypatch):
    """Rows without a dense score are judged on ``score``; Ask restores the scope's
    own score, not the merge's fused one (real evidence assessment)."""
    service = _english_question_service()
    question = "When should the sourdough starter be fed before baking?"
    row = {"video_id": "en_video", "chunk_index": 0, "language": "en", "rank": 1,
           "scope_rank": 1, "score": 1 / 61, "scope_score": 0.95,
           "text": "Feed the sourdough starter four hours before baking.",
           "start": 0.0, "end": 1.0}
    scope = {"language": "en", "question": question, "query_language": "en",
             "video_ids": ["en_video"], "retrieval_mode": "hybrid"}
    _answer_stub(service)
    result = service.ask_with_sources(question, [row], provider="chatgpt",
                                      retrieval_mode="hybrid", evidence_scopes=[scope])
    fused = service.ask_with_sources(question, [{k: v for k, v in row.items() if k != "scope_score"}],
                                     provider="chatgpt", retrieval_mode="hybrid",
                                     evidence_scopes=[scope])
    assert result["status"] == "answered"
    assert fused["status"] == "insufficient_evidence"


def test_reused_agentic_warnings_are_in_the_answer_language(monkeypatch):
    """Only the translated Japanese agentic scope keeps a strong single excerpt; the
    reused warning must be in English for an English question."""
    service = _english_question_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)

    def retrieve_agentic(query, **kwargs):
        language = kwargs["language"]
        rows = [] if language == "en" else [
            {"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 1,
             "text": "サワードウのスターターは焼く4時間前に餌をあげるべきです。",
             "dense_score": 0.9, "lexical_score": 9.0, "start": 0.0, "end": 1.0}]
        return {"retrieval": {"retrieval_mode": "hybrid", "details": {}, "results": rows},
                "sufficient": bool(rows)}

    service.retrieve_agentic = retrieve_agentic
    service._route_query_variants = _pool_route(0.030, 0.030)
    retrieval, result = _routing_and_ask(
        service, "When should the sourdough starter be fed before baking?", 2, agentic=True)
    assert result["status"] == "answered"
    assert "The answer relies mainly on a single excerpt." in result["warnings"]
    assert not any("抜粋" in warning for warning in result["warnings"])


@pytest.mark.parametrize("strengths, expected", [
    ((0.05, 0.03), []),
    ((0.05, 0.0299), ["ja"]),
])
def test_pool_exactly_at_the_gap_stays_level(monkeypatch, strengths, expected):
    service = _pool_gap_service(monkeypatch)
    service._route_query_variants = _pool_route(*strengths)
    result = service.retrieve_video_first("starter timing", k=4, video_top_k=2, agentic=False)
    assert result["retrieval"]["details"]["multilingual_retrieval"]["trailing_languages"] == expected


def _gate_lift_setup(monkeypatch, service):
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, "0.02")
    monkeypatch.setattr(
        grounded_answer, "assess_grounded_answer_evidence",
        lambda **kwargs: {"sufficient": False, "reason_code": "fixture", "warnings": [],
                          "confidence_cap": "low"})
    # Only an English and a Japanese chunk together pass.
    monkeypatch.setattr(
        grounded_answer, "assess_scoped_evidence",
        lambda scopes, **kwargs: {
            "sufficient": sum(1 for scope in scopes if scope["rows"]) > 1,
            "reason_code": "fixture", "warnings": [], "confidence_cap": "medium"})

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": index, "text": query,
                 "language": language, "rank": index + 1, "dense_score": 0.8,
                 "start": 0.0, "end": 1.0}
                for index in range(2)]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.045, 0.013)


def test_pool_gap_is_lifted_when_the_shortlist_covers_the_library(monkeypatch):
    """With no wider scope left, a gated merge that loses the evidence is redone
    with every language level instead of ending in an abstention."""
    service = _multilingual_service()
    _gate_lift_setup(monkeypatch, service)
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    stages = result["retrieval"]["details"]["video_routing"]["stages"]
    assert [stage["scope"] for stage in stages] == ["routed_top_k"]
    assert stages[0]["pool_gap_lifted"] is True
    assert stages[0]["sufficient"] is True
    assert sorted(_languages(result)) == ["en", "ja"]


def test_pool_gap_stays_when_a_wider_scope_exists(monkeypatch):
    service = _multilingual_service()
    service.engine.library.videos["other_video"] = {"language": "en"}
    _gate_lift_setup(monkeypatch, service)
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    stages = result["retrieval"]["details"]["video_routing"]["stages"]
    assert stages[0]["scope"] == "routed_top_k"
    assert stages[0]["pool_gap_lifted"] is False
    assert stages[0]["sufficient"] is False


def test_reused_warnings_follow_asks_answer_language(monkeypatch):
    """A request's language override makes routing word its warnings in Japanese;
    Ask answers the English question with English warnings (real assessment)."""
    service = _english_question_service()
    expansion = service._expand_query_for_video_languages()
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        **expansion, "query_language": "ja"}
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [] if language == "en" else [
            {"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 1,
             "text": "サワードウのスターターは焼く4時間前に餌をあげるべきです。",
             "dense_score": 0.9, "lexical_score": 9.0, "start": 0.0, "end": 1.0}]
        return {"results": rows, "details": {"status": "ok", "duration_ms": 1.0, "stages": {}},
                "retrieval_mode": "hybrid"}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    retrieval, result = _routing_and_ask(
        service, "When should the sourdough starter be fed before baking?", 2, agentic=False)
    evidence = retrieval["details"]["answer_grounding"]["evidence"]["assessment"]
    assert any("抜粋" in warning for warning in evidence["warnings"])
    assert result["status"] == "answered"
    assert "The answer relies mainly on a single excerpt." in result["warnings"]
    assert not any("抜粋" in warning for warning in result["warnings"])


def test_reused_grounding_requires_the_same_question(monkeypatch):
    """Grounding made for one question must not let another skip the check."""
    service = _english_question_service()
    calls = []

    def assess(**kwargs):
        calls.append(kwargs["question"])
        return {"sufficient": False, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "low"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    row = {"video_id": "en_video", "chunk_index": 0, "language": "en", "rank": 1,
           "text": "Feed the starter four hours before baking.", "start": 0.0, "end": 1.0}
    retrieval = {"details": {"answer_grounding": {
        "question": "When should the starter be fed?", "query_language": "en",
        "scopes": [{"language": "en", "question": "When should the starter be fed?",
                    "query_language": "en", "video_ids": ["en_video"],
                    "retrieval_mode": "hybrid"}],
        "evidence": {"question": "When should the starter be fed?",
                     "assessment": {"sufficient": True, "warnings": [], "confidence_cap": "high"},
                     "chunk_ids": ["en_video:0"],
                     "fingerprint": local_api.LocalRAGService._evidence_fingerprint([row])},
    }}}
    _answer_stub(service)
    kwargs = local_api.answer_grounding_kwargs(retrieval)
    same = service.ask_with_sources("When should the starter be fed?", [row],
                                    provider="chatgpt", **kwargs)
    assert same["status"] == "answered" and calls == []
    other = service.ask_with_sources("Who painted Guernica?", [row], provider="chatgpt", **kwargs)
    assert other["status"] == "insufficient_evidence"
    assert calls == ["Who painted Guernica?"]


def test_lifted_gap_keeps_the_measured_pool_strengths(monkeypatch):
    service = _multilingual_service()
    _gate_lift_setup(monkeypatch, service)
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    fusion = result["retrieval"]["details"]["multilingual_retrieval"]
    assert fusion["pool_strengths"] == [pytest.approx(0.045), pytest.approx(0.013)]
    assert fusion["trailing_languages"] == []


def test_lexical_only_fallback_is_judged_as_lexical(monkeypatch):
    """A hybrid search that only matched BM25 must be judged as lexical everywhere,
    so its BM25 score is not mistaken for dense similarity."""
    service = _english_question_service()
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.delenv(local_api.MULTILINGUAL_POOL_GAP_ENV, raising=False)
    modes = []

    def assess(**kwargs):
        modes.append(kwargs["retrieval_mode"])
        return {"sufficient": False, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "low"}

    def pooled(scopes, **kwargs):
        modes.extend(scope["retrieval_mode"] for scope in scopes)
        return {"sufficient": False, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "low"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    monkeypatch.setattr(grounded_answer, "assess_scoped_evidence", pooled)

    def retrieve(query, **kwargs):
        language = kwargs["language"]
        rows = [{"video_id": kwargs["video_ids"][0], "chunk_index": 0, "language": language,
                 "rank": 1, "text": "starter", "score": 3.0, "lexical_score": 3.0,
                 "start": 0.0, "end": 1.0}]
        return {"results": rows, "retrieval_mode": "hybrid",
                "details": {"status": "ok", "duration_ms": 1.0, "stages": {},
                            "fallback": "lexical_only"}}

    service.retrieve = retrieve
    service._route_query_variants = _pool_route(0.030, 0.030)
    result = service.retrieve_video_first("starter timing", k=2, video_top_k=2, agentic=False)
    stage = result["retrieval"]["details"]["video_routing"]["stages"][0]
    assert {part["retrieval_mode"] for part in stage["language_stages"]} == {"lexical"}
    assert modes and set(modes) == {"lexical"}
    assert local_api.LocalRAGService._effective_retrieval_mode(
        {"retrieval_mode": "hybrid", "details": {"fallback": "dense_only"}}, "hybrid") == "dense"


def test_other_question_is_judged_without_the_old_scores(monkeypatch):
    """A Japanese baking excerpt retrieved at dense 0.9 for a starter question
    must not pass for an unrelated question on that old score (real assessment)."""
    service = _english_question_service()
    row = {"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 1,
           "scope_rank": 1, "dense_score": 0.9, "lexical_score": 9.0, "score": 0.9,
           "text": "サワードウのスターターは焼く4時間前に餌をあげるべきです。",
           "start": 0.0, "end": 1.0}
    retrieval = {"details": {"answer_grounding": {"evidence": {
        "question": "When should the sourdough starter be fed before baking?",
        "assessment": {"sufficient": True, "warnings": [], "confidence_cap": "high"},
        "chunk_ids": ["ja_video:0"],
        "fingerprint": local_api.LocalRAGService._evidence_fingerprint([row])}}}}
    _answer_stub(service)
    result = service.ask_with_sources("Who painted Guernica?", [row], provider="chatgpt",
                                      **local_api.answer_grounding_kwargs(retrieval))
    assert result["status"] == "insufficient_evidence"


def test_rescored_chunk_is_reassessed(monkeypatch):
    service = _english_question_service()
    calls = []

    def assess(**kwargs):
        calls.append(1)
        return {"sufficient": False, "reason_code": "fixture", "warnings": [],
                "confidence_cap": "low"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)
    row = {"video_id": "ja_video", "chunk_index": 0, "language": "ja", "rank": 1,
           "dense_score": 0.9, "text": "x", "start": 0.0, "end": 1.0}
    decision = {"question": "q", "chunk_ids": ["ja_video:0"],
                "assessment": {"sufficient": True, "warnings": [], "confidence_cap": "high"},
                "fingerprint": local_api.LocalRAGService._evidence_fingerprint([row])}
    _answer_stub(service)
    rescored = service.ask_with_sources("q", [{**row, "dense_score": 0.01}], provider="chatgpt",
                                        evidence_assessment=decision)
    assert rescored["status"] == "insufficient_evidence" and calls


def test_every_evidence_warning_has_a_static_translation():
    import re
    from local_preview import grounded_answer

    source = Path(grounded_answer.__file__).read_text(encoding="utf-8")
    pairs = re.findall(
        r'_warning_text\(\s*[^,()]+,\s*"((?:[^"\\]|\\.)*)"\s*,\s*"((?:[^"\\]|\\.)*)"', source)
    assert pairs and set(pairs) <= set(grounded_answer.EVIDENCE_WARNING_PAIRS)
    japanese = grounded_answer.EVIDENCE_WARNING_PAIRS[2][1]
    assert grounded_answer.localize_evidence_warnings([japanese, "other"], "en") == [
        grounded_answer.EVIDENCE_WARNING_PAIRS[2][0], "other"]


def test_single_scope_ask_reuses_routings_effective_mode_decision(monkeypatch):
    """One language only: a hybrid search that fell back to BM25 is judged as
    lexical by routing, and Ask reuses that decision instead of rechecking as
    hybrid."""
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = SimpleNamespace(library=SimpleNamespace(videos={"en_video": {"language": "en"}}))
    service._expand_query_for_video_languages = lambda *args, **kwargs: {
        "query_language": "en", "translation_applied": False, "translation_error": None,
        "variants": [{"language": "en", "query": "starter timing", "query_language": "en",
                      "kind": "original", "video_ids": ["en_video"]}]}
    service._route_query_variants = lambda *args, **kwargs: {
        "video_ids": ["en_video"], "results": [{"video_id": "en_video", "score": 0.1}],
        "used_fallback": False, "fallback_reason": None, "fusion": "language_scoped_rrf",
        "route_attempts": []}
    modes = []

    def assess(**kwargs):
        modes.append(kwargs["retrieval_mode"])
        return {"sufficient": kwargs["retrieval_mode"] == "lexical", "reason_code": "fixture",
                "warnings": [], "confidence_cap": "medium"}

    monkeypatch.setattr(grounded_answer, "assess_grounded_answer_evidence", assess)

    def retrieve(query, **kwargs):
        rows = [{"video_id": "en_video", "chunk_index": 0, "language": "en", "rank": 1,
                 "text": query, "score": 3.0, "lexical_score": 3.0, "start": 0.0, "end": 1.0}]
        return {"results": rows, "retrieval_mode": "hybrid",
                "details": {"status": "ok", "duration_ms": 1.0, "stages": {},
                            "fallback": "lexical_only"}}

    service.retrieve = retrieve
    retrieval, result = _routing_and_ask(service, "starter timing", 1, agentic=False)
    assert retrieval["details"]["video_routing"]["stages"][0]["sufficient"] is True
    assert result["status"] == "answered"
    assert modes == ["lexical"]


def test_fingerprint_tells_a_missing_score_from_a_null_one():
    row = {"video_id": "v", "chunk_index": 0, "text": "x", "score": 0.95}
    fingerprint = local_api.LocalRAGService._evidence_fingerprint
    assert fingerprint([row]) != fingerprint([{**row, "dense_score": None}])


def test_whole_question_support_beats_partial_support_on_a_tie():
    single = {"sufficient": True, "confidence_cap": "medium", "reason_code": "strong_single_chunk",
              "warnings": ["The answer relies mainly on a single excerpt."]}
    partial = {"sufficient": True, "confidence_cap": "medium",
               "reason_code": "partial_question_support",
               "warnings": ["The excerpts match only part of the question."]}
    for candidates in ([("en", single), ("", partial)], [("", partial), ("en", single)]):
        assert local_api.strongest_evidence(candidates) is single


def test_source_backgrounds_are_cached_per_source_until_the_router_goes_stale():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.video_router_lock = threading.Lock()
    videos = {"a": {"chunks": [1, 2]}, "b": {"chunks": [1]}}
    service.engine = SimpleNamespace(library=SimpleNamespace(videos=videos))
    routed_scopes = []

    def route_videos(query, *, top_k, language, video_ids, rank_by_relevance):
        routed_scopes.append(tuple(video_ids))
        return {"results": [{"video_id": v, "dense_score": 0.5, "lexical_score": 0.0}
                            for v in video_ids]}

    service.route_videos = route_videos
    assert service._source_backgrounds("en", ["a"]) == {"a": 0.5}
    first = len(routed_scopes)
    assert service._source_backgrounds("en", ["a", "b"]) == {"a": 0.5, "b": 0.5}
    # Only the new source was scored.
    assert set(routed_scopes[first:]) == {("b",)}
    count = len(routed_scopes)
    videos["a"]["chunks"].append(3)
    service._source_backgrounds("en", ["a", "b"])
    assert set(routed_scopes[count:]) == {("a",)}
    count = len(routed_scopes)
    service._mark_video_router_stale()
    service._source_backgrounds("en", ["a", "b"])
    assert set(routed_scopes[count:]) == {("a", "b")}
    # Backgrounds for an untranslated query in another language are kept apart.
    count = len(routed_scopes)
    service._source_backgrounds("en", ["a", "b"], query_language="ja")
    assert set(routed_scopes[count:]) == {("a", "b")}


def test_source_backgrounds_retry_after_chunk_scoring_fails():
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = SimpleNamespace(library=SimpleNamespace(videos={"a": {"chunks": [1]}}))
    state = {"broken": True}

    def route_videos(query, *, top_k, language, video_ids, rank_by_relevance):
        if state["broken"]:
            return {"chunk_score_error": "index missing",
                    "results": [{"video_id": "a", "dense_score": 0.8, "lexical_score": 0.0}]}
        return {"results": [{"video_id": "a", "dense_score": 0.5, "lexical_score": 0.0}]}

    service.route_videos = route_videos
    assert service._source_backgrounds("en", ["a"]) == {}
    state["broken"] = False
    assert service._source_backgrounds("en", ["a"]) == {"a": 0.5}


def test_source_backgrounds_retry_after_a_messageless_chunk_timeout(monkeypatch):
    """``TimeoutError()`` has an empty message; the failed probe must still not be
    cached, and the first lookup after recovery uses hybrid scores."""
    monkeypatch.delenv(local_api.VIDEO_ROUTER_SCORE_ENV, raising=False)
    state = {"broken": True}

    def search(query, *, language, video_ids):
        if state["broken"]:
            raise TimeoutError()
        return {"a": [0.36]}

    service, _ = _hybrid_service(search)
    routed = service.route_videos("q", top_k=1, language="en", video_ids=["a"])
    assert routed["chunk_score_error"] == "TimeoutError"
    assert service._source_backgrounds("en", ["a"]) == {}
    state["broken"] = False
    # Profile 0.84 and chunk 0.36 average to 0.60, without clearing the cache.
    assert service._source_backgrounds("en", ["a"]) == {"a": pytest.approx(0.60)}


def _scoped_service(monkeypatch, *, sufficient=False, route_fails=False):
    """Seven sources in two languages; searches and routing honor their scope."""
    monkeypatch.delenv(local_api.MULTILINGUAL_CHUNK_MERGE_ENV, raising=False)
    monkeypatch.setenv(local_api.MULTILINGUAL_POOL_GAP_ENV, "0.0")
    for name in ("assess_grounded_answer_evidence", "assess_scoped_evidence"):
        monkeypatch.setattr(
            grounded_answer, name,
            lambda *args, **kwargs: {
                "sufficient": sufficient, "warnings": [], "confidence_cap": "low",
                "reason_code": "fixture",
            },
        )
    languages = {"en1": "en", "en2": "en", "en3": "en", "en4": "en",
                 "ja1": "ja", "ja2": "ja", "ja3": "ja"}
    videos = {
        video_id: {
            "title": video_id, "language": language,
            "chunks": [
                {"raw_text": f"{video_id} part {index}", "start": index * 60, "end": index * 60 + 50}
                for index in range(12)
            ],
        }
        for video_id, language in languages.items()
    }
    service = local_api.LocalRAGService.__new__(local_api.LocalRAGService)
    service.engine = SimpleNamespace(library=SimpleNamespace(videos=videos))
    service.feedback_tuning_enabled = False
    service.routed, service.searched, service.translated = [], [], []

    def route_videos(query, *, top_k, language, video_ids=None, rank_by_relevance=False):
        service.routed.append(video_ids)
        selected = [] if route_fails else list(videos if video_ids is None else video_ids)[:top_k]
        return {
            "video_ids": selected,
            "results": [
                {"video_id": video_id, "language": language, "dense_score": 0.9 - index / 100}
                for index, video_id in enumerate(selected)
            ],
            "used_fallback": not selected,
            "fallback_reason": None if selected else "router_unavailable",
        }

    def dense(query, *, k, language, video_ids=None):
        service.searched.append(video_ids)
        rows = [dict(row, dense_score=0.8, score=0.8)
                for row in service._all_chunks(video_ids=video_ids)]
        return [dict(row, rank=rank) for rank, row in enumerate(rows[:k], start=1)]

    def translate(**kwargs):
        targets = json.loads(kwargs["user_message"])["target_languages"]
        service.translated.append(targets)
        return {"text": json.dumps({"translations": {target: f"{target} query" for target in targets}})}

    service.route_videos = route_videos
    service._dense_search = dense
    service._lexical_bm25_search = lambda *args, **kwargs: []
    service._tokenize_for_lexical = lambda text, language=None: text.split()
    service._llm_text_response = translate
    return service


@pytest.mark.parametrize("agentic", [False, True])
@pytest.mark.parametrize("route_fails", [False, True])
@pytest.mark.parametrize("scope, video_top_k", [
    (["en1", "en2", "en3", "ja1"], 2),  # routed, expanded, then every source in scope
    (["en1", "en2", "en3"], 1),
    (["ja1", "en1"], 5),  # fits in the shortlist
    (["ja2"], 5),
])
def test_routed_search_never_leaves_the_source_scope(
    monkeypatch, scope, video_top_k, route_fails, agentic
):
    """Evidence always fails here, so every fallback the scope allows runs."""
    service = _scoped_service(monkeypatch, route_fails=route_fails)
    retrieval = service.retrieve_video_first(
        "starter timing", k=20, video_top_k=video_top_k, agentic=agentic, video_ids=scope,
    )["retrieval"]

    allowed = set(scope)
    assert retrieval["results"]
    assert {row["video_id"] for row in retrieval["results"]} <= allowed
    assert service.searched and all(ids is not None and set(ids) <= allowed for ids in service.searched)
    assert all(set(ids) <= allowed for ids in service.routed)
    assert bool(service.routed) == (len(scope) > video_top_k)
    details = retrieval["details"]["video_routing"]
    assert set(details["selected_video_ids"]) <= allowed
    assert all(set(stage["video_ids"]) <= allowed for stage in details["stages"])
    # The last stage tried the whole scope before giving up.
    assert set(details["stages"][-1]["video_ids"]) == allowed
    for grounded in retrieval["details"]["answer_grounding"].get("scopes", []):
        assert set(grounded["video_ids"]) <= allowed


def test_routed_search_translates_only_for_languages_in_scope(monkeypatch):
    service = _scoped_service(monkeypatch, sufficient=True)
    retrieval = service.retrieve_video_first(
        "starter timing", k=4, video_top_k=2, video_ids=["en1", "en2", "ja1"],
    )["retrieval"]
    assert service.translated == [["ja"]]
    assert retrieval["details"]["video_routing"]["query_expansion"] == {
        "query_language": "en", "translation_applied": True, "error": None,
        "variants": [
            {"language": "en", "query_language": "en", "kind": "original",
             "query": "starter timing", "video_count": 2},
            {"language": "ja", "query_language": "ja", "kind": "translated",
             "query": "ja query", "video_count": 1},
        ],
    }

    service.retrieve_video_first("starter timing", video_top_k=2, video_ids=["en1", "en2", "en3"])
    assert service.translated == [["ja"]]


def test_routed_search_of_a_small_scope_skips_routing(monkeypatch):
    service = _scoped_service(monkeypatch, sufficient=True)
    retrieval = service.retrieve_video_first(
        "starter timing", k=4, video_ids=["ja1", " en1 ", "ja1"],
    )["retrieval"]
    details = retrieval["details"]["video_routing"]
    assert service.routed == []
    assert details["selected_video_ids"] == ["ja1", "en1"]
    assert [stage["scope"] for stage in details["stages"]] == ["selected_sources"]
    assert details["used_fallback"] is False
    assert {row["video_id"] for row in retrieval["results"]} == {"en1", "ja1"}
    grounding = retrieval["details"]["answer_grounding"]
    assert [(scope["language"], scope["question"], scope["video_ids"])
            for scope in grounding["scopes"]] == [
        ("en", "starter timing", ["en1"]), ("ja", "ja query", ["ja1"]),
    ]


def test_routed_search_with_cross_encoder_stays_in_scope(monkeypatch):
    from local_preview.evidence_selection import EvidenceSelection
    from multilingual.reranker import CrossEncoderReranker

    service = _scoped_service(monkeypatch)
    scorer = CrossEncoderReranker(score_fn=lambda pairs: [0.9] * len(pairs))
    service._get_evidence_reranker = lambda options: scorer
    retrieval = service.retrieve_video_first(
        "starter timing", k=20, video_top_k=2, video_ids=["en1", "en2", "ja1"],
        evidence_options=EvidenceSelection.resolve({"evidence_selection": "cross_encoder"}),
    )["retrieval"]
    assert len(retrieval["results"]) == 20
    assert {row["video_id"] for row in retrieval["results"]} == {"en1", "en2", "ja1"}


@pytest.mark.parametrize("agentic", [False, True])
def test_routed_search_validates_its_scope_like_plain_search(monkeypatch, agentic):
    service = _scoped_service(monkeypatch)
    with pytest.raises(KeyError, match="missing"):
        service.retrieve_video_first("starter", video_ids=["en1", "missing"], agentic=agentic)
    with pytest.raises(TypeError):
        service.retrieve_video_first("starter", video_ids="en1", agentic=agentic)
    empty = service.retrieve_video_first("starter", video_ids=[], agentic=agentic)["retrieval"]
    assert empty["results"] == []
    assert empty["details"]["video_routing"]["query_expansion"]["translation_applied"] is False
    assert service.routed == service.searched == service.translated == []


def test_routed_search_without_a_scope_still_uses_the_whole_library(monkeypatch):
    service = _scoped_service(monkeypatch)
    retrieval = service.retrieve_video_first("starter timing", k=20, video_top_k=1)["retrieval"]
    stages = retrieval["details"]["video_routing"]["stages"]
    assert stages[-1]["scope"] == "global_fallback" and stages[-1]["video_ids"] is None
    assert service.translated == [["ja"]]
