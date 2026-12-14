"""Offline characterization of the local Handler's /v1 HTTP contract.

Status, existing top-level keys and their JSON types are required. Extra keys
produce a notice but do not fail the test. Apply the same rule inside error
and job envelopes. Values, array lengths and generated IDs are not snapshots.
Regenerate intentionally with scripts/update_api_contract.py.
"""

import ast
import inspect
import json
import re
import socket
import subprocess
import threading
import warnings
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from local_preview import audio_ingest, catalog_client, eval_generator, feeds, label_drafts
from multilingual.video_library import VideoLibrary
from tests.test_catalog_client import page
from tests.test_eval_generator_api import _request, local_api
from tests.test_feeds import RSS

FIXTURES = Path(__file__).parent / "fixtures" / "api_contract"
VIDEO = "pod_0123456789abcdef"
OTHER = "pod_fedcba9876543210"
MISSING = "pod_0000000000000000"
QUERY = "Fold a paper boat"
FEED = "https://radio.example/feed"


def _expand_pattern(pattern):
    """Expand the Handler's segment captures, alternatives and optional suffixes."""
    pattern = pattern.replace("([^/]+)", "<id>").replace("([0-9a-fA-F-]{36})", "<id>")
    group = re.search(r"\(([/a-zA-Z0-9_|-]+)\)(\??)", pattern)
    if not group:
        assert re.fullmatch(r"[/a-zA-Z0-9_<>-]+", pattern), pattern
        yield pattern
        return
    choices = group[1].split("|") + ([""] if group[2] else [])
    for choice in choices:
        yield from _expand_pattern(pattern[:group.start()] + choice + pattern[group.end():])


def _paths(condition):
    """Read path tests, combining startswith/endswith and fullmatch guards."""
    if isinstance(condition, ast.BoolOp) and isinstance(condition.op, ast.Or):
        for part in condition.values:
            yield from _paths(part)
        return
    prefix = suffix = pattern = None
    for node in ast.walk(condition):
        if isinstance(node, ast.Compare) and ast.unparse(node.left) == "path":
            paths = ast.literal_eval(node.comparators[0])
            yield from [paths] if isinstance(paths, str) else paths
        if not isinstance(node, ast.Call):
            continue
        op = ast.unparse(node.func)
        if op == "path.startswith":
            prefix = ast.literal_eval(node.args[0])
        elif op == "path.endswith":
            suffix = ast.literal_eval(node.args[0])
        elif op == "re.fullmatch" and ast.unparse(node.args[1]) == "path":
            pattern = ast.literal_eval(node.args[0])
    if pattern:
        assert not prefix or pattern.startswith(prefix)
        yield from _expand_pattern(pattern)
    elif prefix == "/v1/catalog/":
        # The proxy delegates the item/list distinction to its allowlist.
        yield from _paths(ast.parse(inspect.getsource(catalog_client.canonical_request)))
    elif prefix and prefix != "/v1/":  # GET's unmatched-route fallback
        yield prefix + "<id>" + (suffix or "")


def routes():
    """Enumerate method/path pairs independently of the HTTP examples."""
    handler = ast.parse(inspect.getsource(local_api.Handler)).body[0]
    found = set()
    for method in handler.body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not method.name.startswith("do_"):
            continue
        for node in ast.walk(method):
            if not isinstance(node, ast.If):
                continue
            # Size checks before POST dispatch do not register routes.
            condition = ast.unparse(node.test)
            if "Content-Length" in condition and isinstance(node.body[0], ast.Raise):
                continue
            paths = list(_paths(node.test))
            if not paths and "/v1/" in condition:
                assert condition == "path.startswith('/v1/')", f"Unhandled route: {condition}"
            for path in paths:
                if path == "/v1" or path.startswith("/v1/"):
                    found.add(f"{method.name[3:]} {path}")
    return sorted(found)


def _blocked(*args, **kwargs):
    pytest.fail("Unexpected network, provider or subprocess call")


def _catalog(path, query, client):
    catalog_client.canonical_request(path, query)
    result = page()
    if path == "/v1/catalog/items":
        return result
    item = result["items"][0]
    if path != "/v1/catalog/items/" + item["id"]:
        raise catalog_client.CatalogClientError(404)
    return {"generated_at": result["generated_at"], "scope": result["scope"], "item": item}


def _model_reply(*, provider, model, user_message, **kwargs):
    """Supply synthetic model output while retaining service response assembly."""
    if "BEGIN TRANSCRIPT" in user_message:
        result = {
            "overview": {"tldr": QUERY},
            "sections": [{
                "title": QUERY, "summary": QUERY, "start_line": 1, "end_line": 1,
                "key_points": [{"text": QUERY, "evidence_lines": [1]}],
            }],
        }
    elif '"claims"' in user_message:
        result = {"claims": [
            {"claim_id": row["claim_id"], "relation": "new", "prior": [], "reason": QUERY}
            for row in json.loads(user_message)["claims"]
        ]}
    elif '"candidates"' in user_message:
        evidence = json.loads(user_message)["candidates"][0]["evidence"][0]
        result = {"overview": QUERY, "themes": [{
            "theme_index": 1, "title": QUERY, "summary": QUERY,
            "perspectives": [{
                "source_id": evidence["source_id"], "stance": "adds",
                "statement": QUERY, "citations": [evidence["id"]],
            }],
        }]}
    else:
        result = {"status": "answered", "answer": QUERY, "citations": [{"citation_id": 1, "reason": QUERY}],
                  "confidence": "medium", "warnings": []}
    return {"text": json.dumps(result), "provider": provider, "model": model}


def _install_service(root, patch):
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    patch.setenv("YT_RAG_LABEL_WORKSPACE", str(root))
    patch.setenv("YT_RAG_STT_ENGINE", "faster_whisper")
    patch.setenv("YT_RAG_STT_CPU_THREADS", "1")
    patch.delenv("YT_RAG_RERANKER", raising=False)
    # The synchronous socket-pair harness reads only after Handler returns.
    # Bound writes so growing responses cannot hang the test on small buffers.
    pair = socket.socketpair

    def sockets():
        client, server = pair()
        server.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        server.settimeout(2)
        return client, server

    patch.setattr(socket, "socketpair", sockets)
    patch.setattr(socket.socket, "connect", _blocked)
    patch.setattr(socket, "getaddrinfo", _blocked)
    patch.setattr(subprocess, "Popen", _blocked)
    patch.setattr(local_api.Handler, "log_message", lambda *args: None)
    patch.setattr(local_api, "ROOT_DIR", root)
    patch.setattr(local_api.CLI_LLM, "installed", lambda: [])
    patch.setattr(local_api.CLI_LLM, "text_response", _blocked)
    patch.setattr(catalog_client, "fetch_catalog", _catalog)

    library = VideoLibrary(data_dir=root, metadata_client=Mock(fetch_many=_blocked))
    for day, source_id in enumerate((OTHER, VIDEO), 1):
        library.add_transcribed_source(
            source_id, [{"text": QUERY, "start": 0.0, "end": 8.0}],
            language="en", title=QUERY,
            source={"platform": "podcast_rss", "local_media_path": "media/boat.m4a",
                    "episode": {"published_at": f"2026-01-0{day}T00:00:00Z"}},
        )
    (root / "media").mkdir(exist_ok=True)
    (root / "media/boat.m4a").write_bytes(b"synthetic audio")
    (root / "boat.mp4").write_bytes(b"synthetic video")

    def add_video(video_id, **kwargs):
        if video_id != "AAAAAAAAAAA":
            raise ValueError("Unknown synthetic video")
        return video_id

    library.add_video = add_video
    library.backfill_source_metadata = Mock()
    engine = SimpleNamespace(library=library, model="fixture")
    # Never look up legacy state in the checkout.
    patch.setattr(local_api.LocalRAGService, "_load_feedback", lambda self: None)
    patch.setattr(local_api.LocalRAGService, "_load_ask_history", lambda self: None)
    service = local_api.LocalRAGService(engine=engine, data_dir=root)
    service.legacy_ingest_log_path = root / "legacy.log"
    service._local_ocr_data_dir = lambda: root
    service._study_provider_available = lambda provider: False
    service._llm_text_response = _model_reply
    service._summarize_transcript_single_pass = lambda **kw: {
        "items": [{"title": QUERY, "tldr": QUERY, "anchor_text": QUERY}],
        "provider": kw["provider"], "model": kw["model"], "strategy": "single_pass",
    }

    def fetch(url, **kwargs):
        feeds.split_http_url(url)
        return feeds.FetchResult(RSS, url, 200, {})

    patch.setattr(local_api, "preview_feed", partial(feeds.preview_feed, fetch=fetch))
    store = local_api.SubscriptionStore(service.runtime_data_dir, fetch=fetch)
    service.subscription_store = lambda: store
    generator = service._eval_generator_service()
    generator.codex_runner.capabilities = lambda **kw: {"available": True, "authenticated": True}
    generator._write_json(generator._draft_path("draft_boat"), {
        "draft_id": "draft_boat", "status": "pending_review", "cases": [{
            "id": "case_a", "language": "en", "query": QUERY, "query_type": "keyword",
            "difficulty": "easy", "case_type": "single", "required_facts": [QUERY],
            "gold_evidence": [{"video_id": VIDEO, "chunk_index": 0, "start": 0, "end": 8}],
            "review": {"decision": "pending"},
        }],
    })
    patch.setattr(local_api, "SERVICE", service)
    # Jobs are created and read back in their queued state. Never run workers.
    for module in (audio_ingest, eval_generator, label_drafts, local_api):
        patch.setattr(module, "threading", Mock(wraps=threading, Thread=Mock()))


def _keys(obj):
    types = {str: "string", bool: "boolean", int: "number", float: "number",
             list: "array", dict: "object", type(None): "null"}
    return {key: types[type(value)] for key, value in obj.items()}


def _response(method, path, body, headers):
    if method != "GET" and body is None:
        headers = {**headers, "Content-Type": "application/json"}
    status, response_headers, raw = _request(
        method, path, body, request_headers=headers, authenticated=False
    )
    media_type = response_headers["Content-Type"].split(";")[0]
    shape = {"status": status}
    if media_type == "application/json":
        payload = json.loads(raw)
        shape["keys"] = _keys(payload)
        if method == "POST" and path == "/v1/ingest/videos" and payload.get("jobs"):
            shape["job"] = _keys(payload["jobs"][0])
        for key in ("error", "job"):
            if isinstance(payload.get(key), dict):
                shape[key] = _keys(payload[key])
    else:
        assert raw
        shape["content_type"] = media_type
        payload = None
        if media_type == "application/x-ndjson":
            shape["row"] = _keys(json.loads(raw.splitlines()[0]))
    return shape, payload


def _exercise(*, bodyless):
    """Use IDs issued over HTTP so subsequent requests target real resources."""
    status, headers, raw = _request("GET", "/browser-session")
    assert status == 200
    session = {
        "Origin": "http://127.0.0.1:8000",
        "Cookie": headers["Set-Cookie"].split(";", 1)[0],
        "X-CSRF-Token": json.loads(raw)["csrf_token"],
    }
    shapes = {}
    job_ids = {}

    def probe(method, path, body=None, *, setup=False, resource=None, missing="missing",
              unknown=None, invalid_query=None):
        route = method + " " + path.split("?")[0]
        assert route not in shapes, route
        cases = shapes[route] = {}
        assert ("<id>" in path) == bool(resource), route
        target = path.replace("<id>", resource) if resource else path

        def record(case, url=target, data=body, auth=session):
            shape, payload = _response(method, url, data, auth)
            cases[case] = shape
            if method == "POST" and "job" in shape and not bodyless:
                job = payload["job"] if "job" in payload else payload["jobs"][0]
                job_ids.setdefault(path, {})[case] = job["job_id"]
            if case == "valid":
                assert 200 <= shape["status"] < 300, (route, payload)
            elif case in ("no_cookie", "no_csrf"):
                assert shape["status"] == 403, (route, case, payload)
            else:
                assert shape["status"] < 500, (route, case, payload)
            return payload

        if bodyless:
            # Replay only the setup requests needed by later probes.
            if method == "POST":
                record("missing_body", data=None)
            return record("valid") if setup else None
        if method != "GET":
            for case, omitted in (("no_cookie", "Cookie"), ("no_csrf", "X-CSRF-Token")):
                record(case, auth={k: v for k, v in session.items() if k != omitted})
        if method == "POST":
            record("invalid_body", data=[])
        if invalid_query:
            record("invalid_query", path.split("?")[0] + "?" + invalid_query)
        if resource:
            record("unknown_id", path.replace("<id>", missing))
        unknown_case = "unknown_item" if resource else "unknown_id"
        if isinstance(unknown, str):
            record(unknown_case, target.split("?")[0] + "?" + unknown)
        elif unknown:
            record(unknown_case, data={**body, **unknown})
        return record("valid")

    def get(path, **options):
        return probe("GET", "/v1/" + path, **options)

    def post(path, body, **options):
        return probe("POST", "/v1/" + path, body, **options)

    def seed(path, body, **options):
        return post(path, body, setup=True, **options)

    def get_jobs(path, *sources):
        if bodyless:
            return
        rows = {row["job_id"]: row for row in get(path)["jobs"]}
        shape = shapes["GET /v1/" + path]["valid"]
        for source in sources or (path,):
            for case, job_id in job_ids["/v1/" + source].items():
                assert job_id in rows, (path, source, case)
                shape[f"jobs.{source}.{case}"] = _keys(rows[job_id])

    for path in ("health", "llm-options", "workspace/settings", "stt/capabilities",
                 "videos", "evidence-curation/summary", "eval-generator/capabilities"):
        get(path)
    get("sources/<id>/media", resource=VIDEO)
    get("catalog/items", invalid_query="limit=bad")
    get("catalog/items/<id>", resource=str(UUID(int=1)), missing=str(UUID(int=2)))
    get("evidence-curation/runs", invalid_query="limit=bad")
    get("evidence-curation/manifest", invalid_query="limit=bad", unknown="video_id=missing")
    get("evidence-curation/inferences", invalid_query="limit=bad", unknown="evidence_id=missing")

    post("feeds/preview", {"url": FEED})
    sub = seed("subscriptions", {"url": FEED}, unknown={"id": "missing"})["subscription"]["id"]
    get("subscriptions")
    single = post("subscriptions/<id>/poll", {"dry_run": True}, resource=sub)
    batch = post("subscriptions/poll-all", {"dry_run": True})
    if not bodyless:
        # Both dry runs should discover the fixture release without consuming it.
        poll = single["poll"]
        assert poll["dry_run"] is True and poll["new_count"] > 0
        assert any(
            p["subscription_id"] == sub and p["dry_run"] is True and p["new_count"] > 0
            for p in batch["polls"]
        )
    get("releases", invalid_query="since=bad")
    probe("DELETE", "/v1/subscriptions/<id>", resource=sub)

    post("ingest/videos", {"url": "https://www.youtube.com/watch?v=AAAAAAAAAAA"},
         unknown={"url": "BBBBBBBBBBB"})
    audio = seed("ingest/audio", {"kind": "rss_episode", "feed_url": FEED,
                                  "guid": "fold-1", "language": "en"}, unknown={"guid": "missing"})
    get_jobs("ingest/jobs", "ingest/videos", "ingest/audio")
    get("ingest/jobs/<id>", resource=audio["job"]["job_id"])
    get("logs/ingest-jobs", invalid_query="limit=bad", unknown="job_id=missing")
    ocr = seed("local-video-ocr/jobs", {"video_id": "boat", "video_path": "boat.mp4"},
               unknown={"video_id": "missing"})
    get_jobs("local-video-ocr/jobs")
    get("local-video-ocr/jobs/<id>", resource=ocr["job"]["job_id"])
    get("local-video-ocr/videos/<id>", resource="boat")

    report = seed("evaluation/reports", {"run_id": "boat", "arms": {"direct": {}}})
    get("evaluation/reports")
    get("evaluation/reports/<id>", resource=report["report"]["id"], missing="0" * 64)

    generator = seed("eval-generator/jobs", {"video_ids": [VIDEO]}, unknown={"video_ids": [MISSING]})
    get_jobs("eval-generator/jobs")
    get("eval-generator/jobs/<id>", resource=generator["job"]["job_id"])
    get("eval-generator/drafts")
    draft = {"resource": "draft_boat", "missing": "draft_missing"}
    get("eval-generator/drafts/<id>", **draft)
    review = {"decisions": [{"id": "case_a", "decision": "approved"}]}
    seed("eval-generator/drafts/<id>/review", review, **draft)
    result = seed("eval-generator/drafts/<id>/finalize", {}, **draft)
    dataset = {"resource": result["dataset"]["dataset_id"], "missing": "dataset_missing"}
    get("eval-generator/datasets")
    get("eval-generator/datasets/<id>", **dataset)
    get("eval-generator/datasets/<id>/export", **dataset)

    get("labels/tasks")
    labels = seed("labels/jobs", {"task": "summary_keypoints", "source_ids": [VIDEO],
                                  "language": "en"}, unknown={"source_ids": [MISSING]})
    get("labels/jobs/<id>", resource=labels["job"]["job_id"])
    audit = json.loads((FIXTURES / "judgment.json").read_text())
    imported = seed("labels/judge-audits", {"judgments": [audit]},
                    unknown={"judgments": [{**audit, "source_id": MISSING}]})["draft"]
    label = {"resource": imported["draft_id"], "missing": "draft_" + "0" * 32}
    item = imported["items"][0]["id"]
    get("labels/drafts")
    get("labels/drafts/<id>", **label)
    get(f"labels/drafts/<id>/context?item={item}", unknown="item=missing", **label)
    seed("labels/drafts/<id>/review", {"decisions": [{"id": item, "decision": "approved"}]}, **label)
    post("labels/drafts/<id>/finalize", {}, **label)
    get("labels/datasets")

    unknown_video = {"video_id": MISSING}
    video = {"video_id": VIDEO}
    post("summaries/transcript", video, unknown=unknown_video)
    post("summaries/key-areas", video, unknown=unknown_video)
    post("summaries/collection", {"source_ids": [VIDEO, OTHER]}, unknown={"source_ids": [VIDEO, MISSING]})
    post("study/generate", {**video, "mode": "topics", "provider": "local"}, unknown=unknown_video)
    digest = seed("digest/whats-new", {"source_ids": [VIDEO]}, unknown={"source_ids": [MISSING]})["digest"]
    get("digests")
    ref = {"resource": digest["digest_id"], "missing": "digest_" + "0" * 32}
    get("digest/<id>", **ref)
    claim = digest["releases"][0]["highlights"][0]["claim_id"]
    post("digest/<id>/feedback", {"item_id": claim, "rating": "up"},
         unknown={"item_id": "missing"}, **ref)

    for path in ("chunking/preview", "chunking/search"):
        post(path, {**video, "query": QUERY, "strategy": "time"}, unknown=unknown_video)
    query = {"query": QUERY, "retrieval_mode": "lexical", "agentic": False}
    post("search", {**query, "video_ids": [VIDEO]}, unknown={"video_ids": [MISSING]})
    for path in ("ask", "answer", "search-multimodal", "ask-multimodal", "answer-multimodal"):
        post(path, {**video, **query, "source_mode": "transcript"}, unknown=unknown_video)
    get("history/ask?limit=1", invalid_query="limit=bad", unknown="video_id=missing")
    post("feedback/search-review", {**video, **query, "label": "relevant"}, unknown=unknown_video)
    get("feedback/search-review", invalid_query="limit=bad", unknown="video_id=missing")
    get("feedback/videos")
    probe("DELETE", "/v1/feedback/search-review?video_id=" + VIDEO, unknown="video_id=missing")

    snapshot = seed("evidence/snapshots", {
        "query": QUERY, "video_ids": [VIDEO], "passages": [{**video, "chunk_index": 0}],
    }, unknown={"video_ids": [MISSING]})
    passage = snapshot["passages"][0]["id"]
    selection = {"snapshot_id": snapshot["snapshot_id"], "passage_ids": [passage]}
    unknown_snapshot = {"snapshot_id": "missing"}
    post("evidence/context", {**selection, "passage_id": passage}, unknown=unknown_snapshot)
    estimate = seed("evidence/estimate", selection, unknown=unknown_snapshot)
    post("evidence/answer", {**selection, "estimate_id": estimate["estimate_id"],
                             "cost_acknowledged": True}, unknown=unknown_snapshot)
    probe("DELETE", "/v1/videos/<id>", resource=VIDEO, missing=MISSING)
    return shapes


def _capture(*, bodyless):
    with TemporaryDirectory(dir=FIXTURES) as directory, pytest.MonkeyPatch.context() as patch:
        _install_service(Path(directory), patch)
        return _exercise(bodyless=bodyless)


def capture():
    """Keep POSTs that default to {} out of the valid examples' library."""
    shapes = _capture(bodyless=False)
    for route, cases in _capture(bodyless=True).items():
        if "missing_body" in cases:
            shapes[route]["missing_body"] = cases["missing_body"]
    return shapes


def test_handler_routes():
    assert routes() == json.loads((FIXTURES / "routes.json").read_text())


def test_new_handler_methods(monkeypatch):
    monkeypatch.setattr(inspect, "getsource", lambda handler: """
class Handler:
    def do_PATCH(self):
        if path in ("/v1/items", "/v10/items", "/health"):
            pass
""")
    assert routes() == ["PATCH /v1/items"]


def _compare(route, expected, actual):
    assert actual.keys() == expected.keys(), route
    for case, baseline in expected.items():
        current = actual[case]
        for key, value in baseline.items():
            where = f"{route} {case} {key}"
            if isinstance(value, dict):
                for field, kind in value.items():
                    assert current[key].get(field) == kind, f"{where}.{field}"
                added = current[key].keys() - value.keys()
                if added:
                    warnings.warn(f"{where} gained {sorted(added)}", stacklevel=2)
            else:
                assert current[key] == value, where


@pytest.fixture(scope="module")
def captured():
    return capture()


@pytest.fixture(scope="module")
def expected():
    return json.loads((FIXTURES / "shapes.json").read_text())


def test_every_route_exercised(captured, expected):
    assert sorted(captured) == sorted(expected) == routes()


@pytest.mark.parametrize("route", routes())
def test_response_contract(route, captured, expected):
    _compare(route, expected[route], captured[route])


def test_shape_compatibility():
    baseline = {"valid": {"status": 200, "keys": {"ok": "boolean"}}}
    extended = {"status": 200, "keys": _keys({"ok": True, "count": 1})}
    with pytest.warns(UserWarning, match="gained.*count"):
        _compare("example", baseline, {"valid": extended})
    for changed in (
        {"status": 201, "keys": {"ok": "boolean"}},
        {"status": 200, "keys": {}},
        {"status": 200, "keys": _keys({"ok": 1})},
    ):
        with pytest.raises(AssertionError):
            _compare("example", baseline, {"valid": changed})
