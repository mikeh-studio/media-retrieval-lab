import json
import os
from pathlib import Path

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from evals import label_agreement as la
from evals.contracts import ContractError

FIXTURE = Path(__file__).parent / "fixtures" / "retrieval_audit" / "labels.jsonl"

# Rows are model grades, columns are owner grades; N = 40.
MATRIX = [[10, 2, 0], [3, 8, 4], [0, 3, 10]]


def pairs_from(matrix):
    return [(i, j) for i, row in enumerate(matrix) for j, count in enumerate(row)
            for _ in range(count)]


def fixture_rows():
    return [json.loads(line) for line in FIXTURE.read_text().splitlines()]


def test_kappa_matches_hand_computation():
    # Row sums 12, 15, 13; column sums 13, 13, 14; diagonal 10 + 8 + 10 = 28.
    # po = 28/40 = 0.7; pe = (12*13 + 15*13 + 13*14)/1600 = 533/1600 = 0.333125.
    # kappa = (0.7 - 0.333125) / (1 - 0.333125) = 0.366875/0.666875 = 587/1067.
    assert la.cohen_kappa(MATRIX) == pytest.approx(587 / 1067)
    assert la.agreement(pairs_from(MATRIX), bootstrap_samples=10)["exact_agreement"] == 0.7


def test_weighted_kappa_matches_hand_computation():
    # Linear weights |i-j|/2, so one-step misses weigh 0.5 and 0 vs 2 weighs 1.
    # Observed: 0.5*(2+3+4+3)/40 = 6/40 = 0.15 (cells (0,2) and (2,0) are empty).
    # Expected: [0.5*(12*13 + 15*13 + 15*14 + 13*13) + 12*14 + 13*13]/1600
    #         = [0.5*730 + 168 + 169]/1600 = 702/1600 = 0.43875.
    # weighted kappa = 1 - 0.15/0.43875 = 1 - 40/117 = 77/117.
    assert la.weighted_kappa(MATRIX) == pytest.approx(77 / 117)


def test_binary_views_match_hand_computation():
    result = la.agreement(pairs_from(MATRIX), bootstrap_samples=10)
    # Positive (grade >= 1): [[10, 2], [3, 25]]; po = 35/40 = 0.875;
    # rows 12, 28 and columns 13, 27 give pe = (156 + 756)/1600 = 0.57;
    # kappa = 0.305/0.43 = 61/86.
    positive = result["binary_positive"]
    assert positive["matrix"] == [[10, 2], [3, 25]]
    assert positive["agreement"] == 0.875
    assert positive["kappa"] == pytest.approx(61 / 86)
    # Sufficient (grade == 2): [[23, 4], [3, 10]]; po = 33/40 = 0.825;
    # rows 27, 13 and columns 26, 14 give pe = (702 + 182)/1600 = 0.5525;
    # kappa = 0.2725/0.4475 = 109/179.
    sufficient = result["binary_sufficient"]
    assert sufficient["matrix"] == [[23, 4], [3, 10]]
    assert sufficient["kappa"] == pytest.approx(109 / 179)


def test_confusion_matrix_and_per_model_grade_agreement():
    result = la.agreement(pairs_from(MATRIX), bootstrap_samples=10)
    assert result["confusion_matrix"]["counts"] == MATRIX
    assert result["per_model_grade"]["0"] == {"n": 12, "agreement": 10 / 12}
    assert result["per_model_grade"]["1"] == {"n": 15, "agreement": 8 / 15}
    assert result["per_model_grade"]["2"] == {"n": 13, "agreement": 10 / 13}


def test_kappa_undefined_without_variation_and_perfect_when_diverse():
    assert la.cohen_kappa([[5, 0, 0], [0, 0, 0], [0, 0, 0]]) is None
    assert la.cohen_kappa([[3, 0, 0], [0, 2, 0], [0, 0, 1]]) == 1.0
    assert la.weighted_kappa([[3, 0, 0], [0, 2, 0], [0, 0, 1]]) == 1.0


def test_bootstrap_interval_is_seeded_and_brackets_point_estimate():
    first = la.agreement(pairs_from(MATRIX), bootstrap_samples=200, seed=3)
    again = la.agreement(pairs_from(MATRIX), bootstrap_samples=200, seed=3)
    assert first["kappa_ci95"] == again["kappa_ci95"]
    interval = first["kappa_ci95"]
    assert interval["lower"] < first["kappa"] < interval["upper"]


def test_allocation_is_proportional_with_one_per_stratum():
    assert la.allocate({"a": 50, "b": 30, "c": 15, "d": 5}, 20) == {"a": 10, "b": 6, "c": 3, "d": 1}
    # Ideal 9, 0.9, 0.1 floors to 9, 1, 1 (min one each) = 11, so the largest gives one back.
    assert la.allocate({"a": 90, "b": 9, "c": 1}, 10) == {"a": 8, "b": 1, "c": 1}
    # Capped at stratum size, remainder goes to strata with room.
    assert la.allocate({"a": 2, "b": 100}, 10) == {"a": 1, "b": 9}
    assert la.allocate({"a": 2, "b": 3}, 99) == {"a": 2, "b": 3}
    # Fewer draws than strata: one each from the largest strata.
    assert la.allocate({"a": 5, "b": 9, "c": 7}, 2) == {"a": 0, "b": 1, "c": 1}


def test_stratified_sample_is_deterministic_and_order_independent():
    rows = fixture_rows()
    keys = ["language_direction", "model_grade", "flagged"]
    first = la.stratified_sample(rows, 10, keys, seed=42)
    assert first == la.stratified_sample(list(reversed(rows)), 10, keys, seed=42)
    assert first != la.stratified_sample(rows, 10, keys, seed=43)
    assert len(first) == 10 and len({row["item_id"] for row in first}) == 10
    assert all(json.loads(row["stratum"]) == [str(row.get(k)) for k in keys] for row in first)


def test_stratified_sample_covers_every_stratum_when_n_allows():
    rows = fixture_rows()
    strata = {(r["language_direction"], r["model_grade"]) for r in rows}
    sample = la.stratified_sample(rows, len(strata) + 3, ["language_direction", "model_grade"], 7)
    assert {(r["language_direction"], r["model_grade"]) for r in sample} == strata
    assert len(la.stratified_sample(rows, 500, ["model_grade"], 1)) == len(rows)


def test_build_report_joins_by_item_id_and_validates():
    rows = fixture_rows()
    owner = [{"item_id": r["item_id"], "owner_grade": r["model_grade"]} for r in rows]
    report = la.build_report(rows, owner, bootstrap_samples=20)
    assert report["graded"] == 24 and report["exact_agreement"] == 1.0
    assert report["kappa"] == 1.0 and report["weighted_kappa"] == 1.0
    assert la.build_report(rows, {r["item_id"]: 0 for r in rows[:6]}, bootstrap_samples=5)["ungraded"] == 18
    with pytest.raises(ContractError):
        la.build_report(rows, [{"item_id": "nope", "owner_grade": 1}])
    with pytest.raises(ContractError):
        la.build_report(rows, [{"item_id": rows[0]["item_id"], "owner_grade": 3}])


def test_blind_view_hides_model_judgment():
    row = {**fixture_rows()[0], "stratum": "x|0|False"}
    view = la.blind_view(row)
    assert not {"model_grade", "flagged", "stratum"} & view.keys()
    assert view["query"] == row["query"] and view["language_direction"] == row["language_direction"]


def test_cli_sample_then_report(tmp_path, capsys):
    sample = tmp_path / "sample.jsonl"
    labels = tmp_path / "labels.jsonl"  # repo paths must be gitignored, so work outside it
    labels.write_bytes(FIXTURE.read_bytes())
    assert la.main(["sample", "--labels", str(labels), "--n", "12",
                    "--strata", "language_direction,model_grade,flagged",
                    "--seed", "42", "--out", str(sample)]) == 0
    rows = [json.loads(line) for line in sample.read_text().splitlines()]
    assert len(rows) == 12
    owner = tmp_path / "owner.jsonl"
    owner.write_text("".join(
        json.dumps({"item_id": r["item_id"], "owner_grade": min(2, r["model_grade"] + (i % 3 == 0))}) + "\n"
        for i, r in enumerate(rows)))
    out = tmp_path / "report.json"
    assert la.main(["report", "--sample", str(sample), "--owner", str(owner), "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert report["graded"] == 12 and "weighted_kappa" in report


def test_cli_refuses_tracked_or_unignored_repo_outputs(tmp_path, capsys):
    labels = tmp_path / "labels.jsonl"
    labels.write_bytes(FIXTURE.read_bytes())
    from evals.contracts import ROOT
    target = ROOT / "evals" / "not_ignored_sample.jsonl"
    try:
        assert la.main(["sample", "--labels", str(labels), "--n", "5", "--out", str(target)]) == 1
        assert not target.exists()
    finally:
        target.unlink(missing_ok=True)
    assert "gitignored" in capsys.readouterr().err


def test_row_limit_applies_to_sample_not_pool():
    pool = [{"item_id": f"p{i:04d}", "query": "q", "language": "en", "chunk_text": "t",
             "model_grade": i % 3} for i in range(1200)]
    assert len(la.stratified_sample(pool, 100, ["model_grade"], 1)) == 100
    with pytest.raises(ContractError):
        la.stratified_sample(pool, 501, ["model_grade"], 1)


def test_model_grade_required_whatever_the_strata():
    rows = fixture_rows()
    rows[3] = {k: v for k, v in rows[3].items() if k != "model_grade"}
    with pytest.raises(ContractError):
        la.stratified_sample(rows, 5, ["language_direction"], 1)
    rows[3]["model_grade"] = 7
    with pytest.raises(ContractError):
        la.stratified_sample(rows, 5, ["language_direction"], 1)


def test_read_json_rows_shapes(tmp_path):
    one = tmp_path / "one.jsonl"
    one.write_text(json.dumps({"item_id": "a", "owner_grade": 1}) + "\n")
    assert la.read_json_rows(one) == [{"item_id": "a", "owner_grade": 1}]
    mapping = tmp_path / "map.json"
    mapping.write_text(json.dumps({"a": 1, "b": 2}))
    assert la.read_json_rows(mapping) == {"a": 1, "b": 2}
    many = tmp_path / "many.jsonl"
    many.write_text('{"item_id": "a", "owner_grade": 1}\n{"item_id": "b", "owner_grade": 2}\n')
    assert len(la.read_json_rows(many)) == 2


def test_report_rejects_owner_rows_from_a_different_sample():
    rows = fixture_rows()
    good = [{"item_id": r["item_id"], "owner_grade": 1,
             "label_provenance": {"audit_sample_sha256": la.sample_sha256(rows)}} for r in rows[:3]]
    assert la.build_report(rows, good, bootstrap_samples=5)["graded"] == 3
    bad = [{**good[0], "label_provenance": {"audit_sample_sha256": "0" * 64}}]
    with pytest.raises(ContractError, match="different sample"):
        la.build_report(rows, bad)


def test_blind_view_is_an_allowlist():
    row = {**fixture_rows()[0], "model_rationale": "x", "model_confidence": 0.9, "extra": 1}
    assert set(la.blind_view(row)) == {
        "item_id", "query", "language", "chunk_text", "language_direction"}


def test_u2028_inside_strings_does_not_split_records(tmp_path):
    rows = [{**r, "chunk_text": f"line one two three {i}"}
            for i, r in enumerate(fixture_rows()[:6])]
    labels = tmp_path / "labels.jsonl"
    la.write_json_rows(labels, rows)
    assert len(la.read_json_rows(labels)) == 6
    sample = tmp_path / "sample.jsonl"
    assert la.main(["sample", "--labels", str(labels), "--n", "4", "--strata", "model_grade",
                    "--out", str(sample)]) == 0
    text = sample.read_bytes().decode("utf-8")
    assert len(la.parse_jsonl(text)) == 4
    assert la.sample_sha256(text) == la.sample_sha256(la.read_json_rows(sample))
    owner = tmp_path / "owner.jsonl"
    la.write_json_rows(owner, [{"item_id": r["item_id"], "owner_grade": 1} for r in la.parse_jsonl(text)])
    assert la.main(["report", "--sample", str(sample), "--owner", str(owner),
                    "--out", str(tmp_path / "r.json")]) == 0


def test_sample_hash_ignores_key_order_and_spacing():
    rows = fixture_rows()[:3]
    reordered = "\n".join(json.dumps(dict(reversed(list(r.items()))), indent=None) for r in rows)
    assert la.sample_sha256(reordered) == la.sample_sha256(rows)


def test_bootstrap_resamples_within_strata():
    # Stratum A: 25 x (model 0, owner 0). Stratum B: 25 x (model 1, owner 2).
    # Diagonal 25/50 = 0.5; rows 25,25,0 and columns 25,0,25 give pe = 625/2500 = 0.25;
    # kappa = 0.25/0.75 = 1/3. Within-stratum resampling cannot change it, so the
    # interval is exactly 0.33 (a naive item bootstrap would swing widely).
    pairs = [(0, 0)] * 25 + [(1, 2)] * 25
    result = la.agreement(pairs, strata=["A"] * 25 + ["B"] * 25, bootstrap_samples=200)
    interval = result["kappa_ci95"]
    assert round(result["kappa"], 2) == 0.33
    assert interval["lower"] == interval["upper"] == pytest.approx(1 / 3)
    assert "within strata" in interval["method"]
    naive = la.agreement(pairs, bootstrap_samples=200)["kappa_ci95"]
    assert naive["upper"] - naive["lower"] > 0.1


def test_report_uses_sample_strata():
    rows = [{**r, "stratum": "A" if r["model_grade"] == 0 else "B"} for r in fixture_rows()]
    owner = [{"item_id": r["item_id"], "owner_grade": r["model_grade"]} for r in rows]
    assert la.build_report(rows, owner, bootstrap_samples=20)["kappa_ci95"]["lower"] == 1.0


def test_sample_hash_is_independent_of_row_order():
    rows = fixture_rows()[:5]
    assert la.sample_sha256(rows) == la.sample_sha256(list(reversed(rows)))
    assert la.sample_sha256(rows) != la.sample_sha256(rows[:4])


def test_report_rejects_dataset_markers_without_provenance_and_records_verification():
    rows = fixture_rows()[:4]
    stripped = [{"item_id": r["item_id"], "owner_grade": 1, "review_decision": "graded"} for r in rows]
    with pytest.raises(ContractError, match="label_provenance"):
        la.build_report(rows, stripped)
    plain = [{"item_id": r["item_id"], "owner_grade": 1} for r in rows]
    assert la.build_report(rows, plain, bootstrap_samples=5)["provenance_verified"] is False
    assert la.build_report(rows, {r["item_id"]: 1 for r in rows}, bootstrap_samples=5)["provenance_verified"] is False
    proven = [{**p, "label_provenance": {"audit_sample_sha256": la.sample_sha256(rows)}} for p in plain]
    assert la.build_report(rows, proven, bootstrap_samples=5)["provenance_verified"] is True


def test_cli_rejects_oversized_utf8_sample_before_writing(tmp_path, monkeypatch, capsys):
    labels = tmp_path / "labels.jsonl"
    out = tmp_path / "sample.jsonl"
    labels.write_text(json.dumps({**fixture_rows()[0], "chunk_text": "語" * 1000}))
    args = ["sample", "--labels", str(labels), "--n", "1", "--out", str(out)]
    assert la.main(args) == 0
    size = len(out.read_bytes())
    monkeypatch.setattr(la, "MAX_SAMPLE_BYTES", size)
    assert la.main(args) == 0
    out.write_bytes(b"previous")
    monkeypatch.setattr(la, "MAX_SAMPLE_BYTES", size - 1)
    assert la.main(args) == 1
    assert "reduce the sample size or trim the export" in capsys.readouterr().err
    assert out.read_bytes() == b"previous"


def test_stratum_delimiters_keep_distinct_labels_and_seeds(monkeypatch):
    from unittest.mock import Mock

    rows = fixture_rows()[:2]
    rows[0].update(left="a|b", right="c")
    rows[1].update(left="a", right="b|c")
    rng = Mock(wraps=la.random.Random)
    monkeypatch.setattr(la.random, "Random", rng)
    sample = la.stratified_sample(rows, 2, ["left", "right"], seed=42)
    assert len({row["stratum"] for row in sample}) == 2
    assert rng.call_args_list[0] != rng.call_args_list[1]
