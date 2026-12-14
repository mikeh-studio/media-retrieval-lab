import pytest

from evals.video_routing import replay


def retrieval(shortlist, expanded):
    return {
        "results": [],
        "details": {"video_routing": {
            "selected_video_ids": shortlist,
            "query_expansion": {"variants": []},
            "stages": [
                {"scope": "routed_top_k", "video_ids": shortlist},
                {"scope": "routed_expanded", "video_ids": expanded},
            ],
        }},
    }


def case(*sources, **labels):
    return {
        "gold_spans": [
            {"source_id": source, "start": i, "end": i + 1}
            for i, source in enumerate(sources)
        ],
        **labels,
    }


@pytest.mark.parametrize(("sources", "expected"), [
    (("a", "b", "b", "c"), (0, 1 / 3, 2 / 3, 1 / 3)),
    (("sixth",), (0, 0, 0, 1 / 6)),
    (("expanded",), (0, 0, 0, 0)),
    ((), (None, None, None, None)),
])
def test_shortlist_scores_use_initial_rank_and_unique_gold_sources(sources, expected):
    initial = ["x", "y", "a", "z", "b", "sixth"]
    expanded = ["b", "a", "c", "expanded", "sixth", "x", "y", "z"]
    row = replay._replay_row("qa", case(*sources), retrieval(initial, expanded))
    assert tuple(row[key] for key in (
        "shortlist_recall@1", "shortlist_recall@3", "shortlist_recall@5", "shortlist_mrr",
    )) == expected
    assert row["routed_gold_source_recall"] == (1 if sources else None)
    assert "question_type" not in row and "expected_behavior" not in row


def test_empty_shortlist_with_gold_scores_zero_on_global_fallback():
    result = retrieval([], [])
    result["details"]["video_routing"]["stages"] = [
        {"scope": "global_fallback", "video_ids": None},
    ]
    row = replay._replay_row("qa", case("a"), result)
    for key in ("shortlist_recall@1", "shortlist_recall@3", "shortlist_recall@5", "shortlist_mrr"):
        assert row[key] == 0


def test_replay_reports_overall_and_typed_routing_means(monkeypatch):
    cases = {
        "hit": case("a", question_type="comparison", expected_behavior="answer"),
        "miss": case("b", question_type="comparison"),
        "no-gold": case(question_type="unanswerable", expected_behavior="abstain"),
        "legacy": case("a"),
    }
    monkeypatch.setattr(replay, "retrieve_case", lambda *args, **kw: retrieval(["a"], ["a", "b"]))
    report = replay.run_replay(None, {"ask": cases}, None, {})["ask"]
    metrics = report["metrics"]
    by_type = metrics["by_question_type"]
    assert set(by_type) == {"comparison", "unanswerable"}
    assert by_type["comparison"]["count"] == 2
    assert by_type["unanswerable"]["count"] == 1
    assert metrics["routed_gold_source_recall"] == 1
    assert by_type["comparison"]["routed_gold_source_recall"] == 1
    assert by_type["unanswerable"]["routed_gold_source_recall"] is None
    for key in ("shortlist_recall@1", "shortlist_recall@3", "shortlist_recall@5", "shortlist_mrr"):
        assert metrics[key] == pytest.approx(2 / 3)
        assert by_type["comparison"][key] == 0.5
        assert by_type["unanswerable"][key] is None
    rows = {row["case_id"]: row for row in report["per_case"]}
    assert rows["no-gold"]["expected_behavior"] == "abstain"
    assert rows["hit"]["question_type"] == "comparison"


def test_compare_routing_pairs_by_case_id_and_skips_unscored_rows():
    baseline = [{"case_id": case_id, "shortlist_mrr": value}
                for case_id, value in [("a", 0), ("b", 0.5), ("c", None)]]
    candidate = [{"case_id": case_id, "shortlist_mrr": value}
                 for case_id, value in [("c", None), ("b", 1), ("a", 0)]]
    assert replay.compare_routing(baseline, candidate, "shortlist_mrr", seed=9, samples=100) == {
        "delta": 0.25, "lower": 0, "upper": 0.5, "n": 2,
    }
    with pytest.raises(ValueError, match="IDs must match"):
        replay.compare_routing(baseline, candidate[:-1], "shortlist_mrr")


def test_compare_routing_scores_boolean_hits_and_skips_unscored_rows():
    key = "labeled_passage_hit_at_10"
    baseline = [{"case_id": "a", key: False}, {"case_id": "b", key: None}]
    candidate = [{"case_id": "a", key: True}, {"case_id": "b", key: None}]
    assert replay.compare_routing(baseline, candidate, key, samples=100) == {
        "delta": 1, "lower": 1, "upper": 1, "n": 1,
    }
