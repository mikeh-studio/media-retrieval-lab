"""The NDJSON answer stream over the real HTTP handler."""

import json

import pytest

from local_preview import local_api
from tests.test_api_contract import QUERY, VIDEO, _adapter, _session


@pytest.fixture
def post(tmp_path, monkeypatch):
    send = _adapter(tmp_path, monkeypatch, "stdlib")
    session = _session(send)

    def request(path, body):
        status, headers, raw = send("POST", "/v1/evidence/" + path, body, session)
        kind = headers["Content-Type"].split(";")[0]
        rows = [json.loads(line) for line in raw.splitlines()] if "ndjson" in kind else json.loads(raw)
        return status, kind, rows
    return request


@pytest.fixture
def body(post):
    snapshot = post("snapshots", {"query": QUERY, "video_ids": [VIDEO],
                                  "passages": [{"video_id": VIDEO, "chunk_index": 0}]})[2]
    selection = {"snapshot_id": snapshot["snapshot_id"],
                 "passage_ids": [snapshot["passages"][0]["id"]]}
    estimate = post("estimate", selection)[2]
    return {**selection, "estimate_id": estimate["estimate_id"], "cost_acknowledged": True}


def stub_llm(monkeypatch):
    text = json.dumps({"status": "answered", "answer": "Fold it [1].", "confidence": "medium",
                       "citations": [{"citation_id": 1, "reason": "r"}], "warnings": []})

    def reply(on_text=None, **kwargs):
        if on_text:
            for i in range(0, len(text), 9):
                on_text(text[i:i + 9])
        return {"text": text, "provider": kwargs["provider"], "model": kwargs["model"]}

    monkeypatch.setattr(local_api.SERVICE, "_llm_text_response", reply)


def test_stream_sends_answer_text_then_the_same_result(post, body, monkeypatch):
    stub_llm(monkeypatch)
    plain = post("answer", body)
    status, kind, rows = post("answer", {**body, "stream": True})
    assert (status, kind) == (200, "application/x-ndjson")
    assert "".join(row["text"] for row in rows[:-1]) == "Fold it [1]."
    assert {row["type"] for row in rows[:-1]} == {"delta"}
    assert rows[-1] == {"type": "result", **plain[2]}


def test_invalid_stream_request_keeps_the_json_error(post, body):
    status, kind, payload = post("answer", {**body, "estimate_id": "stale", "stream": True})
    assert (status, kind) == (400, "application/json")
    assert payload["error"]["code"] == "INVALID_INPUT"


def test_failure_after_the_first_line_ends_the_stream_with_an_error(post, body, monkeypatch):
    workspace = local_api.SERVICE.evidence_workspace()

    def answer(request, on_text=None):
        on_text("Fold")
        raise RuntimeError("private detail")

    monkeypatch.setattr(workspace, "answer", answer)
    _, _, rows = post("answer", {**body, "stream": True})
    assert [row["type"] for row in rows] == ["delta", "error"]
    assert rows[-1]["error"]["code"] == "INTERNAL_ERROR"
    assert "private" not in json.dumps(rows)
