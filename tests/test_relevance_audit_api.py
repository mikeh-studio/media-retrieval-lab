import json
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("HF_HUB_OFFLINE", "1")

from evals import label_agreement as la
from local_preview.label_drafts import LabelDraftError
from tests.test_eval_generator_api import _request, local_api
from tests.test_label_agreement import FIXTURE, fixture_rows
from tests.test_label_drafts import workflow as workflow  # noqa: F401

PATH = "/v1/labels/retrieval-relevance-audits"


def request(method, path, body=None):
    status, _, payload = _request(method, path, body)
    return status, json.loads(payload)


@pytest.fixture
def api(monkeypatch, workflow):  # noqa: F811
    service = workflow[0]
    monkeypatch.setattr(
        local_api, "SERVICE", SimpleNamespace(_label_draft_service=lambda: service)
    )
    return service


def import_sample(rows=None):
    rows = rows or fixture_rows()[:4]
    status, payload = request("POST", PATH, {"rows": rows})
    assert status == 201
    return rows, payload["draft"]


def test_task_is_listed_and_bad_samples_are_refused(api):
    tasks = request("GET", "/v1/labels/tasks")[1]["tasks"]
    assert any(task["task"] == "retrieval_relevance_audit" for task in tasks)
    bad = {**fixture_rows()[0], "model_grade": 3}
    assert request("POST", PATH, {"rows": [bad]})[0] == 400
    assert request("POST", PATH, {"rows": fixture_rows()[:1] * 2})[0] == 400


def test_model_grade_is_hidden_until_the_owner_grades_that_item(api):
    rows, draft = import_sample()
    hidden = {"model_grade", "flagged", "stratum"}
    assert all(not hidden & item["judgment"].keys() for item in draft["items"])
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    status, payload = request("GET", path)
    assert all(not hidden & item["judgment"].keys() for item in payload["draft"]["items"])
    assert "model_grade" not in json.dumps(payload)
    assert request("GET", f"{path}/context?item=item_1")[1]["context"]["lines"] == []

    status, payload = request("POST", f"{path}/review", {
        "decisions": [{"id": "item_1", "grade": 1, "note": " borderline "}]})
    assert status == 200
    items = payload["draft"]["items"]
    assert items[0]["judgment"]["model_grade"] == rows[0]["model_grade"]
    assert items[0]["review"] == {"decision": "graded", "grade": 1, "note": "borderline",
                                  "graded_at": "2026-01-01T00:00:00+00:00", "graded_seq": 1}
    assert all("model_grade" not in item["judgment"] for item in items[1:])
    # Reopening keeps item 1 revealed and the others hidden.
    reopened = request("GET", path)[1]["draft"]["items"]
    assert "model_grade" in reopened[0]["judgment"] and "model_grade" not in reopened[1]["judgment"]


@pytest.mark.parametrize("grade", [3, -1, True, "1", None, 1.0])
def test_invalid_grades_are_rejected_without_reveal(api, grade):
    _, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}/review"
    assert request("POST", path, {"decisions": [{"id": "item_1", "grade": grade}]})[0] == 400
    assert request("POST", path, {"decisions": [{"id": "item_1", "decision": "approved"}]})[0] == 400
    stored = request("GET", f"/v1/labels/drafts/{draft['draft_id']}")[1]["draft"]
    assert stored["items"][0]["review"] is None and "model_grade" not in stored["items"][0]["judgment"]


def test_finalize_requires_every_grade_then_writes_provenance(api):
    rows, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    grades = [2, 0, 1, 2]
    assert request("POST", f"{path}/finalize", {})[0] == 409
    decisions = [{"id": f"item_{i}", "grade": g} for i, g in enumerate(grades[:3], 1)]
    assert request("POST", f"{path}/review", {"decisions": decisions})[0] == 200
    assert request("POST", f"{path}/finalize", {})[0] == 409
    status, payload = request("POST", f"{path}/review", {
        "decisions": [{"id": "item_4", "grade": 2, "note": "clear"}]})
    assert status == 200
    status, payload = request("POST", f"{path}/finalize", {})
    manifest = payload["dataset"]
    assert status == 200 and manifest["row_count"] == 4
    assert manifest["owner_grade_counts"] == {"0": 1, "1": 1, "2": 2}
    assert manifest["label_provenance"]["blind_review"] is True
    data_path, manifest_path = api._dataset_paths(draft | {"task": "retrieval_relevance_audit"})
    saved = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    assert [r["owner_grade"] for r in saved] == grades
    assert [r["model_grade"] for r in saved] == [r["model_grade"] for r in rows]
    assert saved[3]["review_note"] == "clear" and saved[0]["review_decision"] == "graded"
    assert saved[0]["label_provenance"]["audit_sample_sha256"] == manifest["label_provenance"]["audit_sample_sha256"]
    assert request("POST", f"{path}/review", {"decisions": [{"id": "item_1", "grade": 0}]})[0] == 409
    # The finalized dataset feeds the agreement report directly.
    report = la.build_report(rows, saved, bootstrap_samples=10)
    assert report["graded"] == 4
    # Importing the same sample again returns the finalized draft, still blind-safe.
    assert request("POST", PATH, {"rows": rows})[1]["draft"]["status"] == "finalized"


def test_regrade_after_reveal_never_replaces_the_blind_grade(api):
    rows, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    request("POST", f"{path}/review", {"decisions": [{"id": "item_1", "grade": 0}]})
    payload = request("POST", f"{path}/review", {"decisions": [{"id": "item_1", "grade": 2}]})[1]
    review = payload["draft"]["items"][0]["review"]
    assert review["grade"] == 0 and review["post_reveal_grade"] == 2 and review["revised"] is True
    assert review["post_reveal_at"] == "2026-01-01T00:00:00+00:00"
    request("POST", f"{path}/review", {"decisions": [
        {"id": f"item_{i}", "grade": 1} for i in range(2, 5)]})
    manifest = request("POST", f"{path}/finalize", {})[1]["dataset"]
    assert manifest["owner_grade_counts"] == {"0": 1, "1": 3, "2": 0}
    data_path, _ = api._dataset_paths(draft | {"task": "retrieval_relevance_audit"})
    saved = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    assert saved[0]["owner_grade"] == 0 and saved[0]["post_reveal_grade"] == 2
    report = la.build_report(rows, saved, bootstrap_samples=5)
    assert report["revised_after_reveal"] == 1
    assert report["confusion_matrix"]["counts"][rows[0]["model_grade"]][0] >= 1


def test_import_hash_matches_report_hash_for_float_values(api, tmp_path):
    rows = [{**r, "confidence": 1.0} for r in fixture_rows()[:3]]
    text = "".join(json.dumps(r) + "\n" for r in rows)  # keeps 1.0 as written
    sample = tmp_path / "sample.jsonl"
    sample.write_text(text)
    status, payload = request("POST", PATH, {"jsonl": text})
    assert status == 201
    draft = payload["draft"]
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    request("POST", f"{path}/review", {"decisions": [
        {"id": f"item_{i}", "grade": 1} for i in range(1, 4)]})
    manifest = request("POST", f"{path}/finalize", {})[1]["dataset"]
    assert manifest["label_provenance"]["audit_sample_sha256"] == la.sample_sha256(text)
    data_path, _ = api._dataset_paths(draft | {"task": "retrieval_relevance_audit"})
    owner = tmp_path / "owner.jsonl"
    owner.write_bytes(data_path.read_bytes())
    out = tmp_path / "report.json"
    assert la.main(["report", "--sample", str(sample), "--owner", str(owner), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["graded"] == 3


def test_same_grade_resubmit_updates_note_without_revision(api):
    _, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}/review"
    request("POST", path, {"decisions": [{"id": "item_1", "grade": 1}]})
    review = request("POST", path, {"decisions": [
        {"id": "item_1", "grade": 1, "note": "added later"}]})[1]["draft"]["items"][0]["review"]
    assert review == {"decision": "graded", "grade": 1, "note": "added later",
                      "graded_at": "2026-01-01T00:00:00+00:00", "graded_seq": 1}


def test_reserved_review_fields_in_imported_rows_do_not_leak(api):
    rows = [{**r, "owner_grade": 2, "revised": True, "post_reveal_grade": 0,
             "post_reveal_at": "x", "review_note": "old", "label_provenance": {"old": 1}}
            for r in fixture_rows()[:2]]
    draft = request("POST", PATH, {"rows": rows})[1]["draft"]
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    request("POST", f"{path}/review", {"decisions": [
        {"id": "item_1", "grade": 0}, {"id": "item_2", "grade": 1}]})
    request("POST", f"{path}/finalize", {})
    data_path, _ = api._dataset_paths(draft | {"task": "retrieval_relevance_audit"})
    saved = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    for row, grade in zip(saved, (0, 1)):
        assert row["owner_grade"] == grade
        assert not {"revised", "post_reveal_grade", "post_reveal_at", "review_note"} & row.keys()
        assert "old" not in row["label_provenance"]


def test_only_allowlisted_fields_are_visible_before_grading(api):
    rows = [{**r, "model_rationale": "because", "model_confidence": 0.9} for r in fixture_rows()[:2]]
    draft = request("POST", PATH, {"rows": rows})[1]["draft"]
    for item in draft["items"]:
        assert set(item["judgment"]) <= {
            "item_id", "query", "language", "chunk_text", "language_direction"}
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    revealed = request("POST", f"{path}/review", {"decisions": [{"id": "item_1", "grade": 1}]})[1]
    assert revealed["draft"]["items"][0]["judgment"]["model_rationale"] == "because"
    assert "model_rationale" not in revealed["draft"]["items"][1]["judgment"]


def test_reformatted_reimport_resumes_the_same_draft(api):
    rows = fixture_rows()[:3]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    draft = request("POST", PATH, {"jsonl": text})[1]["draft"]
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    request("POST", f"{path}/review", {"decisions": [{"id": "item_1", "grade": 2}]})
    again = "\r\n".join(json.dumps(dict(reversed(list(r.items()))), indent=None, separators=(",", ":"))
                         for r in rows)
    resumed = request("POST", PATH, {"jsonl": again})[1]["draft"]
    assert resumed["draft_id"] == draft["draft_id"]
    assert resumed["items"][0]["review"]["grade"] == 2
    assert "model_grade" not in resumed["items"][1]["judgment"]


def test_note_can_be_cleared_on_same_grade_and_regrade(api):
    _, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}/review"

    def review(**body):
        payload = request("POST", path, {"decisions": [{"id": "item_1", **body}]})[1]
        return payload["draft"]["items"][0]["review"]

    assert review(grade=1, note="keep")["note"] == "keep"
    assert "note" not in review(grade=1, note="")
    review(grade=1, note="again")
    assert review(grade=1)["note"] == "again"  # absent note keeps the stored one
    regraded = review(grade=2, note="")
    assert "note" not in regraded and regraded["grade"] == 1 and regraded["post_reveal_grade"] == 2


def test_sample_text_limit_is_on_decoded_bytes_with_larger_transport_cap(api):
    assert local_api.RELEVANCE_AUDIT_TRANSPORT_LIMIT >= 6 * la.MAX_SAMPLE_BYTES
    too_big = " " * (la.MAX_SAMPLE_BYTES + 1)
    # Called on the service: the socketpair test client cannot send a body this large.
    with pytest.raises(LabelDraftError, match="10 MB"):
        api.import_retrieval_relevance_audit(jsonl=too_big)
    ok = "".join(json.dumps(r) + "\n" for r in fixture_rows()[:2])
    assert api.import_retrieval_relevance_audit(jsonl=ok)["task"] == "retrieval_relevance_audit"


def test_import_route_requires_browser_session():
    import socket
    client, server = socket.socketpair()
    with client, server:
        client.sendall((
            f"POST {PATH} HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n"
            "Origin: http://127.0.0.1:8000\r\nContent-Type: application/json\r\n"
            "Content-Length: 2\r\n\r\n{}").encode("ascii"))
        client.shutdown(socket.SHUT_WR)
        local_api.Handler(server, ("127.0.0.1", 50000),
                          SimpleNamespace(server_address=("127.0.0.1", 8000)))
        assert client.recv(4096).startswith(b"HTTP/1.0 403")


def _review(path, **body):
    payload = request("POST", path, {"decisions": [{"id": "item_1", **body}]})[1]
    return payload["draft"]["items"][0]["review"]


@pytest.mark.parametrize("sequence", [
    [0, 2, 2], [0, 2, 0], [0, 0, 2, 2], [1, 2, 0, 0, 1], [2, 1, 1, 2],
])
def test_blind_grade_is_write_once(api, sequence):
    _, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}/review"
    for step, grade in enumerate(sequence):
        review = _review(path, grade=grade, note=f"n{step}")
        assert review["grade"] == sequence[0]
        assert review["note"] == f"n{step}"
    assert review.get("post_reveal_grade", sequence[0]) == sequence[-1]
    assert review.get("revised", False) == any(g != sequence[0] for g in sequence)


def test_reproduction_zero_then_two_then_two_with_note(api):
    _, draft = import_sample()
    path = f"/v1/labels/drafts/{draft['draft_id']}/review"
    _review(path, grade=0)
    _review(path, grade=2)
    review = _review(path, grade=2, note="n")
    assert review["grade"] == 0 and review["post_reveal_grade"] == 2 and review["note"] == "n"


def test_reordered_import_resumes_and_dropped_rows_keep_prior_grades(api):
    rows = fixture_rows()[:4]
    draft = request("POST", PATH, {"rows": rows})[1]["draft"]
    path = f"/v1/labels/drafts/{draft['draft_id']}"
    _review(path + "/review", grade=2)
    again = request("POST", PATH, {"rows": list(reversed(rows))})[1]["draft"]
    assert again["draft_id"] == draft["draft_id"] and again["items"][0]["review"]["grade"] == 2
    # A different sample that contains the graded row carries its grade, revealed.
    other = request("POST", PATH, {"rows": rows[:3] + fixture_rows()[10:12]})[1]["draft"]
    assert other["draft_id"] != draft["draft_id"]
    first = other["items"][0]
    assert first["review"]["grade"] == 2 and first["review"]["carried_from"] == draft["draft_id"]
    assert first["judgment"]["model_grade"] == rows[0]["model_grade"]
    assert other["items"][1]["review"] is None and "model_grade" not in other["items"][1]["judgment"]
    # A later grade on the carried item is a post-reveal change, never a new blind grade.
    review = _review(f"/v1/labels/drafts/{other['draft_id']}/review", grade=0)
    assert review["grade"] == 2 and review["post_reveal_grade"] == 0


def test_graded_item_with_changed_content_is_refused(api):
    rows = fixture_rows()[:3]
    draft = request("POST", PATH, {"rows": rows})[1]["draft"]
    _review(f"/v1/labels/drafts/{draft['draft_id']}/review", grade=1)
    for field, value in (("chunk_text", "changed"), ("query", "changed?")):
        status, payload = request("POST", PATH, {"rows": [{**rows[0], field: value}, rows[1]]})
        assert status == 409 and "different query or passage" in json.dumps(payload)
        assert "item_id" not in payload["error"]["message"]
    other_grade = 0 if rows[0]["model_grade"] else 1
    status, payload = request("POST", PATH, {"rows": [{**rows[0], "model_grade": other_grade}, rows[1]]})
    assert status == 409 and "model_grade" in json.dumps(payload)


def test_rows_path_has_the_same_size_limit(api):
    big = [{**fixture_rows()[0], "chunk_text": "x" * (la.MAX_SAMPLE_BYTES + 1)}]
    with pytest.raises(LabelDraftError, match="10 MB"):
        api.import_retrieval_relevance_audit(rows=big)


def test_two_open_drafts_cannot_blind_grade_the_same_item_twice(api):
    rows = fixture_rows()
    draft_b = request("POST", PATH, {"rows": rows[:4]})[1]["draft"]
    draft_a = request("POST", PATH, {"rows": rows[2:6]})[1]["draft"]
    x = rows[2]["item_id"]
    path_a = f"/v1/labels/drafts/{draft_a['draft_id']}"
    path_b = f"/v1/labels/drafts/{draft_b['draft_id']}"
    # X is item_3 in draft B and item_1 in draft A.
    request("POST", f"{path_a}/review", {"decisions": [{"id": "item_1", "grade": 0}]})
    shown = request("GET", path_b)[1]["draft"]["items"][2]
    assert shown["judgment"]["item_id"] == x
    assert shown["review"]["grade"] == 0 and shown["review"]["carried_from"] == draft_a["draft_id"]
    assert shown["judgment"]["model_grade"] == rows[2]["model_grade"]  # revealed
    review = request("POST", f"{path_b}/review", {"decisions": [{"id": "item_3", "grade": 2}]})[1][
        "draft"]["items"][2]["review"]
    assert review["grade"] == 0 and review["post_reveal_grade"] == 2 and review["revised"] is True
    # Finalized output scores the earliest blind grade.
    request("POST", f"{path_b}/review", {"decisions": [
        {"id": f"item_{i}", "grade": 1} for i in (1, 2, 4)]})
    request("POST", f"{path_b}/finalize", {})
    data_path, _ = api._dataset_paths(draft_b | {"task": "retrieval_relevance_audit"})
    saved = {r["item_id"]: r for r in map(json.loads, data_path.read_bytes().splitlines())}
    assert saved[x]["owner_grade"] == 0 and saved[x]["post_reveal_grade"] == 2


def test_earliest_grade_wins_even_if_graded_in_the_other_order(api):
    rows = fixture_rows()
    draft_b = request("POST", PATH, {"rows": rows[:2]})[1]["draft"]
    draft_a = request("POST", PATH, {"rows": rows[1:3]})[1]["draft"]
    for draft, item_id, grade in ((draft_a, "item_1", 2), (draft_b, "item_2", 0)):
        # Bypass the overlay to simulate two drafts graded before the ledger existed.
        path = api._draft_path(draft["draft_id"])
        stored = json.loads(path.read_bytes())
        index = int(item_id.split("_")[1]) - 1
        stored["items"][index]["review"] = {
            "decision": "graded", "grade": grade, "graded_at": "t", "graded_seq": 1 if grade == 2 else 2}
        path.write_bytes(json.dumps(stored).encode())
    shown = request("GET", f"/v1/labels/drafts/{draft_b['draft_id']}")[1]["draft"]["items"][1]
    assert shown["review"]["grade"] == 2 and shown["review"]["post_reveal_grade"] == 0


def test_graded_content_reimported_under_a_new_item_id_carries_over(api):
    rows = fixture_rows()[:3]
    first = request("POST", PATH, {"rows": rows})[1]["draft"]
    request("POST", f"/v1/labels/drafts/{first['draft_id']}/review",
            {"decisions": [{"id": "item_1", "grade": 1}]})
    renamed = [{**rows[0], "item_id": "renamed-1"}, rows[1]]
    second = request("POST", PATH, {"rows": renamed})[1]["draft"]
    assert second["items"][0]["review"]["grade"] == 1
    assert second["items"][0]["review"]["carried_from"] == first["draft_id"]
    assert second["items"][1]["review"] is None


def test_concurrent_grades_in_overlapping_drafts_keep_one_blind_grade(api):
    import threading
    rows = fixture_rows()
    drafts = [request("POST", PATH, {"rows": rows[:3]})[1]["draft"],
              request("POST", PATH, {"rows": rows[1:4]})[1]["draft"]]
    targets = [("item_2", 0), ("item_1", 2)]  # both are rows[1]
    def grade(draft, item, value):
        api.save_review(draft["draft_id"], [{"id": item, "grade": value}])
    threads = [threading.Thread(target=grade, args=(d, i, g)) for d, (i, g) in zip(drafts, targets)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    views = [api.get_draft(d["draft_id"])["items"] for d in drafts]
    first = views[0][1]["review"]["grade"]
    assert views[1][0]["review"]["grade"] == first


@pytest.mark.parametrize("batch", [False, True])
def test_duplicate_passage_keeps_first_blind_grade(api, batch):
    row = fixture_rows()[0]
    draft = api.import_retrieval_relevance_audit([row, {**row, "item_id": "copy"}])
    draft_id = draft["draft_id"]
    first = {"id": "item_2", "grade": 0}
    second = {"id": "item_1", "grade": 2}
    if batch:
        saved = api.save_review(draft_id, [first, second])
    else:
        revealed = api.save_review(draft_id, [first])
        assert revealed["items"][0]["review"]["grade"] == 0
        saved = api.save_review(draft_id, [second])
    for result in (saved, api.get_draft(draft_id)):
        copy, original = [item["review"] for item in result["items"]]
        assert copy["grade"] == original["grade"] == 0
        assert copy["post_reveal_grade"] == 2
        assert copy["carried_from"] == draft_id
        assert "carried_from" not in original
    assert api.finalize(draft_id)["owner_grade_counts"] == {"0": 2, "1": 0, "2": 0}


@pytest.mark.parametrize("batch", [False, True])
def test_duplicate_passage_keeps_notes_per_item(api, batch):
    row = fixture_rows()[0]
    draft = api.import_retrieval_relevance_audit([
        row, {**row, "item_id": "copy"}, {**row, "item_id": "unannotated"},
    ])
    draft_id = draft["draft_id"]
    first = {"id": "item_1", "grade": 1, "note": "first note"}
    second = {"id": "item_2", "grade": 2, "note": "second note"}
    if batch:
        saved = api.save_review(draft_id, [first, second])
    else:
        revealed = api.save_review(draft_id, [first])
        assert "note" not in revealed["items"][1]["review"]
        saved = api.save_review(draft_id, [second])

    expected = ["first note", "second note", None]
    assert [item["review"].get("note") for item in saved["items"]] == expected
    api.save_review(draft_id, [{"id": "item_2", "grade": 2}])
    api.finalize(draft_id)
    data_path, _ = api._dataset_paths(draft)
    rows = [json.loads(line) for line in data_path.read_bytes().splitlines()]
    assert [r["owner_grade"] for r in rows] == [1, 1, 1]
    assert [r.get("review_note") for r in rows] == expected


def test_preimported_model_grade_conflict_blocks_carryover(api):
    row = fixture_rows()[0]
    first, second = [
        api.import_retrieval_relevance_audit([{**row, "model_grade": grade}])
        for grade in (0, 2)
    ]
    api.save_review(first["draft_id"], [{"id": "item_1", "grade": 1}])
    counts = {draft["draft_id"]: draft["decided_count"] for draft in api.list_drafts()}
    assert counts == {first["draft_id"]: 1, second["draft_id"]: 0}
    for operation in (api.get_draft, api.finalize):
        with pytest.raises(LabelDraftError) as error:
            operation(second["draft_id"])
        assert error.value.code == "AUDIT_ITEM_CHANGED"
        assert error.value.status == 409


def test_listing_builds_one_ledger(api, monkeypatch):
    from unittest.mock import Mock

    rows = fixture_rows()
    first = api.import_retrieval_relevance_audit(rows[:1])
    api.import_retrieval_relevance_audit(rows[:2])
    api.save_review(first["draft_id"], [{"id": "item_1", "grade": 1}])
    ledger = Mock(wraps=api._graded_ledger)
    monkeypatch.setattr(api, "_graded_ledger", ledger)
    assert [row["decided_count"] for row in api.list_drafts()] == [1, 1]
    ledger.assert_called_once_with()
