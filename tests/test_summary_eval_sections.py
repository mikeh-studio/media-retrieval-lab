"""Verify section metrics and the key areas evaluator entry point offline."""

import json
from types import SimpleNamespace

import pytest

from evals.contracts import ContractError, ROOT
from evals.summary import runner
from evals.summary.dataset import load_gold
from evals.summary.predictions import load_predictions, validate_predictions
from evals.summary.scoring import score
from evals.summary.sections import section_counts, section_metrics
from tests.test_summary_eval import GOLD, MANIFEST, TRANSCRIPTS


def test_section_metrics_against_hand_computed_fixture(tmp_path):
    fixture = json.loads(
        (ROOT / "evals/fixtures/summary_sections_synthetic_v1.json").read_text()
    )
    gold = {
        "key_points": [],
        "sections": fixture["gold"],
        "duration_s": fixture["duration_s"],
        "language": "en",
    }
    prediction = {"items": [], "sections": fixture["predicted"]}
    report = score({"demo": gold}, {("key_areas", "demo"): prediction})
    result = report["systems"]["key_areas"]
    source, aggregate = result["sources"]["demo"], result["aggregate"]
    # Closest pairs at 15s: (40,49). At 30s: (40,49) and (80,55).
    # With k=20, 29 windows differ around the first gold boundary, 20
    # around the second, and 10 around the late predicted boundary.
    # Pk ignores the extra predicted boundary for starts 35..39, where
    # both plans already cross a boundary: 59 - 5 = 54 errors.
    # Span union is [0,34], [49,53] and [55,118].
    expected = {
        "boundary_f1@15s": 2 / 5,
        "boundary_f1@30s": 4 / 5,
        "window_diff": 59 / 100,
        "pk": 54 / 100,
        "section_coverage": 101 / 120,
        "section_count_ratio": 4 / 3,
        "section_count_off_rate": 0,
    }
    for entry in (source, aggregate):
        assert {metric: entry["metrics"][metric] for metric in expected} == expected
        assert entry["counts"]["window_diff_windows"] == 100
    runner._write_run(tmp_path, report, [])
    assert "- `window_diff` 0.5900\n- `pk` 0.5400\n" in (tmp_path / "summary.md").read_text()


def _sections(duration, *boundaries):
    return [
        {"start": start, "end": end}
        for start, end in zip((0, *boundaries), (*boundaries, duration))
    ]


@pytest.mark.parametrize(
    ("predicted", "errors"),
    [
        ((8,), 0),    # Identical: both cross for starts 2..7.
        ((), 6),      # Missing: only gold crosses for starts 2..7.
        ((10,), 4),   # Shift 2 < k: only one crosses for 2..3 and 8..9.
        ((15,), 12),  # Shift 7 > k: 2..7 and 9..14 are disjoint.
    ],
)
def test_pk_counts_for_one_gold_boundary(predicted, errors):
    # Two gold sections in 24 bins give k = 6 and 24 - 6 = 18 windows.
    gold = {"duration_s": 24, "sections": _sections(24, 8)}
    counts = section_counts(gold, {"sections": _sections(24, *predicted)})
    assert (counts["pk_errors"], counts["pk_windows"]) == (errors, 18)
    assert section_metrics(counts)["pk"] == errors / 18


def test_pk_without_windows():
    # One bin has no pair of distinct endpoints.
    gold = {"duration_s": 1, "sections": _sections(1)}
    counts = section_counts(gold, {"sections": _sections(1)})
    assert (counts["pk_errors"], counts["pk_windows"]) == (0, 0)
    assert section_metrics(counts)["pk"] is None


def test_pk_aggregates_window_counts_across_episodes():
    gold, predictions = {}, {}
    for source, duration, boundaries in [("long", 24, (8,)), ("short", 8, ())]:
        gold[source] = {
            "duration_s": duration,
            "sections": _sections(duration, *boundaries),
            "language": "en",
            "key_points": [],
        }
        predictions["key_areas", source] = {"sections": _sections(duration), "items": []}
    aggregate = score(gold, predictions)["systems"]["key_areas"]["aggregate"]
    # The missed boundary contributes 6/18. The unsplit 8-bin episode adds
    # 0/4 (k = 4), giving (6 + 0) / (18 + 4) across both episodes.
    assert aggregate["counts"]["pk_errors"] == 6
    assert aggregate["counts"]["pk_windows"] == 22
    assert aggregate["metrics"]["pk"] == 6 / 22


def test_section_metrics_handle_empty_predictions_and_missing_reference():
    gold = {
        "key_points": [],
        "sections": [{"start": 0}],
        "duration_s": 120,
        "language": "en",
    }
    single = {"items": [], "sections": [{"start": 15, "end": 115}]}
    rows = {
        ("single", "demo"): single,
        ("empty", "demo"): {"items": [], "sections": []},
    }
    systems = score({"demo": gold}, rows)["systems"]
    assert systems["single"]["aggregate"]["metrics"]["boundary_f1@15s"] == 1
    assert systems["single"]["aggregate"]["metrics"]["window_diff"] == 0
    assert systems["empty"]["aggregate"]["metrics"]["section_coverage"] == 0

    no_ref = score({"demo": {**gold, "sections": []}}, {("single", "demo"): single})
    metrics = no_ref["systems"]["single"]["aggregate"]["metrics"]
    assert metrics["section_coverage"] == 100 / 120
    assert "boundary_f1@15s" not in metrics
    assert "pk" not in metrics


def test_section_count_ratio_pools_sources_and_flags_under_and_over_splits():
    def gold(count):
        return {
            "key_points": [],
            "sections": [{"start": 10 * index} for index in range(count)],
            "duration_s": 100,
            "language": "en",
        }

    def plan(count):
        return {
            "items": [],
            "sections": [
                {"start": 10 * index, "end": 10 * index + 10} for index in range(count)
            ],
        }

    golds = {"under": gold(4), "even": gold(4), "edge": gold(3), "over": gold(2)}
    plans = {"under": plan(1), "even": plan(4), "edge": plan(6), "over": plan(5)}
    result = score(golds, {("key_areas", key): plans[key] for key in golds})
    sources = result["systems"]["key_areas"]["sources"]
    aggregate = result["systems"]["key_areas"]["aggregate"]

    # 1 of 4 is under half; 6 of 3 is exactly twice and stays in range.
    assert {key: sources[key]["counts"]["section_count_off"] for key in golds} == {
        "under": 1, "even": 0, "edge": 0, "over": 1,
    }
    assert sources["under"]["metrics"]["section_count_ratio"] == 1 / 4
    assert aggregate["metrics"]["section_count_ratio"] == 16 / 13
    assert aggregate["metrics"]["section_count_off_rate"] == 2 / 4


def test_generate_cli_flattens_citations_and_preserves_sections(tmp_path, monkeypatch):
    gold, _ = load_gold(GOLD, MANIFEST)
    seen = []

    def generate_key_areas(source_id, language, provider, model):
        seen.append(source_id)
        point = {
            "text": "An invented note.",
            "speakers": [],
            "evidence_lines": [2, 3],
            "evidence": [{"start": 20, "end": 30}, {"start": 30, "end": 40}],
            "start": 20,
            "end": 40,
        }
        return {
            "provider": provider,
            "model": model,
            "language": language,
            "source_fingerprint": gold[source_id]["source_fingerprint"],
            "generation_details": {"cache_hit": False},
            "sections": [
                {"title": "Warmup", "start": 0, "end": 40, "key_points": [point]},
                {"title": "Finish", "start": 40, "end": 100, "key_points": [point]},
            ],
        }

    monkeypatch.setattr(
        runner,
        "_service",
        lambda sources: SimpleNamespace(
            generate_key_areas=generate_key_areas,
        ),
    )
    output = tmp_path / "predictions.jsonl"
    runner.main(
        [
            "generate",
            "--system",
            "key_areas",
            "--provider",
            "codex_cli",
            "--model",
            "fixture-model",
            "--gold",
            str(GOLD),
            "--manifest",
            str(MANIFEST),
            "--transcripts",
            str(TRANSCRIPTS),
            "--out",
            str(output),
        ]
    )
    predictions = load_predictions(output, gold)
    row = predictions["key_areas", "synthetic_en"]
    assert set(seen) == set(gold)
    assert [item["id"] for item in row["items"]] == ["item_1", "item_2"]
    assert row["items"][0]["evidence_lines"] == [2, 3]
    assert row["items"][0]["timestamp_source"] == "line_ids"
    assert (
        row["items"][0]["evidence"] == row["sections"][0]["key_points"][0]["evidence"]
    )
    assert [section["title"] for section in row["sections"]] == ["Warmup", "Finish"]
    scored = score(gold, predictions)["systems"]["key_areas"]
    assert scored["aggregate"]["metrics"]["anchor_resolution_rate"] == 1

    row["sections"][0]["end"] = -1
    with pytest.raises(ContractError, match="prediction section.end"):
        validate_predictions(list(predictions.values()), gold)
