"""Offline HTTP contracts. Only the adapter and inventory checks know the server."""

import ast
import inspect
import json
import os
import re
import socket
import subprocess
import tempfile
import threading
import warnings
from concurrent.futures import Future
from functools import cache, partial
from http.client import HTTPResponse
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from local_preview import catalog_client, environment, feeds
from multilingual.video_library import VideoLibrary
from pipelines.curate_evidence import run_curation_pipeline
from local_preview.shows import show_identity
from tests.api_contract_shapes import changes, preserve_nullable, shape
from tests.test_catalog_client import page
from tests.test_feeds import RSS

# Import without constructing the user's library or loading local credentials.
with pytest.MonkeyPatch.context() as patch:
    patch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    patch.setattr(environment, "load_app_environment", lambda root: None)
    from local_preview import local_api

FIXTURES = Path(__file__).parent / "fixtures" / "api_contract"
VIDEO = "pod_0123456789abcdef"
SHOW = {"name": "Paper Radio"}
OTHER = "pod_fedcba9876543210"
MISSING = "pod_0000000000000000"
QUERY = "Fold a paper boat"
FEED = "https://radio.example/feed"
ORIGIN = "http://127.0.0.1:8000"
INVENTORY = json.loads((FIXTURES / "routes.json").read_text())
# Boundary and fallback behavior is independent of registered /v1 endpoints.
BOUNDARY = {"GET /browser-session": 200, "OPTIONS /v1/ask": 204, "GET /v1/not-a-route": 404}
TRANSPORTS = ["stdlib"]
NO_TRANSPORT = (
    "No API contract transport available. Restore local_api.Handler or define "
    "local_api.create_app(), register 'fastapi' in TRANSPORTS and wrap "
    'TestClient(app, base_url="http://127.0.0.1:8000", client=("127.0.0.1", 50000)) '
    "in _adapter."
)


def available_transports():
    return [name for name in TRANSPORTS
            if name != "stdlib" or getattr(local_api, "Handler", None) is not None]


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


def _handler_routes(source):
    """Enumerate method/path pairs independently of the HTTP examples."""
    handler = ast.parse(source).body[0]
    found = set()
    for method in handler.body:
        if not isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if not method.name.startswith("do_"):
            continue
        for node in ast.walk(method):
            if isinstance(node, ast.Match) and ast.unparse(node.subject) == "path":
                paths = [
                    pattern.value.value
                    for case in node.cases
                    for pattern in ast.walk(case.pattern)
                    if isinstance(pattern, ast.MatchValue)
                    and isinstance(pattern.value, ast.Constant)
                    and isinstance(pattern.value.value, str)
                ]
            elif isinstance(node, ast.If):
                # Size checks before POST dispatch do not register routes.
                condition = ast.unparse(node.test)
                if "Content-Length" in condition and isinstance(node.body[0], ast.Raise):
                    continue
                paths = list(_paths(node.test))
                if not paths and "/v1/" in condition:
                    assert condition == "path.startswith('/v1/')", f"Unhandled route: {condition}"
            else:
                continue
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
    elif '"pairs"' in user_message:
        result = {"pairs": [
            {"pair": row["id"], "subject": QUERY, "relevance": 3, "reason": QUERY}
            for row in json.loads(user_message)["pairs"]
        ]}
    elif '"clips"' in user_message:
        result = {"clips": [
            {"clip": row["id"], "topics": [1]} for row in json.loads(user_message)["clips"]
        ]}
    elif '"questions"' in user_message:
        result = {
            "topics": [{"id": 1, "name": "Paper boats"}],
            "questions": [{"question": row["id"], "topic": 1} for row in json.loads(user_message)["questions"]],
        }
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


def _adapter(root, patch, transport, route=None):
    """All runtime wiring for LocalRAGService and the current HTTP server."""
    root.mkdir(parents=True, exist_ok=True)
    # Local routing, provider and model preferences must not change the contract.
    for name in list(os.environ):
        if name.startswith("YT_RAG_") and name != "YT_RAG_SKIP_GLOBAL_SERVICE":
            patch.delenv(name)
    patch.setenv("HF_HUB_OFFLINE", "1")
    patch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    patch.setenv("YT_RAG_LABEL_WORKSPACE", str(root))
    patch.setenv("YT_RAG_STT_ENGINE", "faster_whisper")
    patch.setenv("YT_RAG_STT_CPU_THREADS", "1")
    # Suppress worker launches in every domain, even with imported Thread aliases.
    start = threading.Thread.start
    patch.setattr(threading.Thread, "start", lambda self: None)
    patch.setattr(socket.socket, "connect", _blocked)
    patch.setattr(socket, "getaddrinfo", _blocked)
    patch.setattr(subprocess, "Popen", _blocked)
    patch.setattr("local_preview.services._shared.ROOT_DIR", root)
    patch.setattr("local_preview.cli_llm.CLI_LLM.installed", lambda: [])
    patch.setattr("local_preview.cli_llm.CLI_LLM.text_response", _blocked)
    patch.setattr(catalog_client, "fetch_catalog", _catalog)

    library = VideoLibrary(data_dir=root, metadata_client=Mock(fetch_many=_blocked))
    for day, source_id in enumerate((OTHER, VIDEO), 1):
        library.add_transcribed_source(
            source_id, [{"text": QUERY, "start": 0.0, "end": 8.0}],
            language="en", title=QUERY,
            source={"platform": "podcast_rss", "local_media_path": "media/boat.m4a",
                    "show": SHOW,
                    "episode": {"published_at": f"2026-01-0{day}T00:00:00Z"}},
        )
    (root / "media").mkdir(exist_ok=True)
    (root / "media/boat.m4a").write_bytes(b"synthetic audio")
    (root / "boat.mp4").write_bytes(b"synthetic video")

    def seed_curation():
        run_curation_pipeline(library=library, data_dir=root, dataset_id="boat",
                              dataset_version="v1", video_id=VIDEO, language="en", limit=1)

    if route in ("GET /v1/evidence-curation/runs", "GET /v1/evidence-curation/manifest",
                 "GET /v1/evidence-curation/inferences"):
        seed_curation()

    def add_video(video_id, **kwargs):
        if video_id != "AAAAAAAAAAA":
            raise ValueError("Unknown synthetic video")
        return video_id

    patch.setattr(library, "add_video", add_video, raising=True)
    patch.setattr(library, "backfill_source_metadata", Mock(), raising=True)
    engine = SimpleNamespace(library=library, model="fixture", search=library.search)
    # Never look up legacy state in the checkout.
    service = local_api.LocalRAGService(engine=engine, data_dir=root)
    patch.setattr(service, "paths", local_api.RuntimePaths.for_data_dir(
        root, legacy_dir=root / "legacy"), raising=True)
    patch.setattr(service, "_study_provider_available", lambda provider: False, raising=True)
    patch.setattr(service, "_llm_text_response", _model_reply, raising=True)
    patch.setattr(service, "_summarize_transcript_single_pass", lambda **kw: {
        "items": [{"title": QUERY, "tldr": QUERY, "anchor_text": QUERY}],
        "provider": kw["provider"], "model": kw["model"], "strategy": "single_pass",
    }, raising=True)

    def fetch(url, **kwargs):
        feeds.split_http_url(url)
        return feeds.FetchResult(RSS, url, 200, {})

    patch.setattr(local_api, "preview_feed", partial(feeds.preview_feed, fetch=fetch))
    store = local_api.SubscriptionStore(service.paths.runtime_dir, fetch=fetch)
    patch.setattr(service, "subscription_store", lambda: store, raising=True)
    generator = service.eval_generator()
    patch.setattr(generator.codex_runner, "capabilities",
                  lambda **kw: {"available": True, "authenticated": True}, raising=True)
    generator._write_json(generator._draft_path("draft_boat"), {
        "draft_id": "draft_boat", "status": "pending_review", "cases": [{
            "id": "case_a", "language": "en", "query": QUERY, "query_type": "keyword",
            "difficulty": "easy", "case_type": "single", "required_facts": [QUERY],
            "gold_evidence": [{"video_id": VIDEO, "chunk_index": 0, "start": 0, "end": 8}],
            "review": {"decision": "pending"},
        }],
    })
    if transport == "stdlib":
        patch.setattr(local_api, "SERVICE", service)
        send = _socket_transport(local_api.Handler, start)
        send.seed_curation = seed_curation
        return send
    raise ValueError(f"Unknown transport: {transport}")


def _socket_transport(handler, start):
    """Drain concurrently so neither request nor response must fit a socket buffer."""
    def send(method, path, body=None, headers=None):
        data = json.dumps(body).encode() if body is not None else b""
        fields = {"Host": "127.0.0.1:8000", "Connection": "close"}
        if method not in ("GET", "OPTIONS"):
            fields.update({"Content-Type": "application/json", "Content-Length": str(len(data))})
        fields.update(headers or {})
        lines = [f"{method} {path} HTTP/1.1", *(f"{k}: {v}" for k, v in fields.items())]
        request = ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + data
        client, server = socket.socketpair()
        result = Future()

        def exchange():
            try:
                client.sendall(request)
                with HTTPResponse(client) as response:
                    response.begin()
                    result.set_result((response.status, response.headers, response.read()))
            except Exception as exc:
                result.set_exception(exc)

        with client, server:
            client.settimeout(10)
            server.settimeout(10)
            thread = threading.Thread(target=exchange, daemon=True)
            start(thread)  # Only the transport may start a real thread.
            try:
                handler(server, ("127.0.0.1", 50000),
                        SimpleNamespace(server_address=("127.0.0.1", 8000)))
            finally:
                server.close()
                thread.join(timeout=11)
            return result.result(timeout=0)

    return send


def test_new_handler_methods():
    assert _handler_routes("""
class Handler:
    def do_PATCH(self):
        if path in ("/v1/items", "/v10/items", "/health"):
            pass
""") == ["PATCH /v1/items"]


def _fastapi_routes(app):
    return sorted({
        f"{method} " + re.sub(r"\{[^{}]+\}", "<id>", route.path)
        for route in app.routes
        if route.path == "/v1" or route.path.startswith("/v1/")
        for method in route.methods or ()
        if method not in ("HEAD", "OPTIONS")
    })


def test_route_inventory_and_transport():
    """Check every available server and report missing migration wiring once."""
    checked = []
    handler = getattr(local_api, "Handler", None)
    if handler is not None:
        assert _handler_routes(inspect.getsource(handler)) == INVENTORY
        checked.append("Handler")
    factory = getattr(local_api, "create_app", None)
    if callable(factory) and find_spec("fastapi") is not None:
        assert _fastapi_routes(factory()) == INVENTORY
        checked.append("FastAPI")
    problems = []
    if not checked:
        problems.append("No route inventory check ran. Provide Handler or FastAPI create_app().routes.")
    if not available_transports():
        problems.append(NO_TRANSPORT)
    if problems:
        pytest.fail("\n".join(problems), pytrace=False)


def test_fastapi_templates():
    app = SimpleNamespace(routes=[
        SimpleNamespace(path="/v1/jobs/{job_id}", methods={"GET", "HEAD"}),
        SimpleNamespace(path="/docs", methods={"GET"}),
    ])
    assert _fastapi_routes(app) == ["GET /v1/jobs/<id>"]


def examples(seed=_blocked):
    """Describe requests lazily. Only the selected route resolves its HTTP prerequisites."""
    routes = {}

    def add(method, path, body=None, **options):
        key = f"{method} /v1/{path}"
        assert key not in routes
        routes[key] = dict(body=body, **options)

    get = partial(add, "GET")
    post = partial(add, "POST")
    for path in ("health", "llm-options", "workspace/settings", "stt/capabilities",
                 "videos", "evidence-curation/summary", "eval-generator/capabilities"):
        get(path)
    get("sources/<id>/media", resource=VIDEO)
    get("catalog/items", invalid_query="limit=bad")
    get("catalog/items/<id>", resource=str(UUID(int=1)), missing=str(UUID(int=2)))
    get("evidence-curation/runs", invalid_query="limit=bad")
    get("evidence-curation/manifest", invalid_query="limit=bad", unknown="video_id=missing")
    get("evidence-curation/inferences", invalid_query="limit=bad", unknown="evidence_id=missing")

    def subscription():
        return seed("subscriptions")["subscription"]["id"]

    post("feeds/preview", {"url": FEED})
    post("subscriptions", {"url": FEED}, unknown={"id": "missing"})
    get("subscriptions", setup=subscription)
    post("subscriptions/<id>/poll", {"dry_run": True}, resource=subscription,
         seeds={"persist": {"dry_run": False}})
    post("subscriptions/poll-all", {"dry_run": True}, setup=subscription)
    get("releases", invalid_query="since=bad", setup=lambda: seed("subscriptions/<id>/poll", "persist"))
    add("DELETE", "subscriptions/<id>", resource=subscription)
    post("release-summaries", {"source_id": VIDEO}, unknown={"source_id": MISSING})
    get("release-summaries", setup=lambda: seed("release-summaries"))

    def jobs(*sources):
        def setup():
            ids = {}
            for source in sources:
                for case in ("valid", "unknown_id"):
                    payload = seed(source, case)
                    job = payload.get("job") or (payload.get("jobs") or [None])[0]
                    if job:
                        ids[f"{source}.{case}"] = job["job_id"]
            return ids
        return setup

    post("ingest/videos", {"url": "https://www.youtube.com/watch?v=AAAAAAAAAAA"},
         unknown={"url": "BBBBBBBBBBB"})
    post("ingest/audio", {"kind": "rss_episode", "feed_url": FEED,
                          "guid": "fold-1", "language": "en"}, unknown={"guid": "missing"})
    get("ingest/jobs", jobs=jobs("ingest/videos", "ingest/audio"))
    get("ingest/jobs/<id>", resource=lambda: seed("ingest/audio")["job"]["job_id"])
    get("logs/ingest-jobs", invalid_query="limit=bad", unknown="job_id=missing",
        setup=lambda: seed("ingest/videos"))
    post("local-video-ocr/jobs", {"video_id": "boat", "video_path": "boat.mp4"},
         unknown={"video_id": "missing"})
    get("local-video-ocr/jobs", jobs=jobs("local-video-ocr/jobs"))
    get("local-video-ocr/jobs/<id>", resource=lambda: seed("local-video-ocr/jobs")["job"]["job_id"])
    get("local-video-ocr/videos/<id>", resource="boat")

    post("evaluation/reports", {"run_id": "boat", "arms": {"direct": {}}})
    get("evaluation/reports", setup=lambda: seed("evaluation/reports"))
    get("evaluation/reports/<id>", resource=lambda: seed("evaluation/reports")["report"]["id"],
        missing="0" * 64)

    post("eval-generator/jobs", {"video_ids": [VIDEO]}, unknown={"video_ids": [MISSING]})
    get("eval-generator/jobs", jobs=jobs("eval-generator/jobs"))
    get("eval-generator/jobs/<id>", resource=lambda: seed("eval-generator/jobs")["job"]["job_id"])
    get("eval-generator/drafts")
    draft = {"resource": "draft_boat", "missing": "draft_missing"}
    get("eval-generator/drafts/<id>", **draft)
    review = {"decisions": [{"id": "case_a", "decision": "approved"}]}
    post("eval-generator/drafts/<id>/review", review, **draft)
    post("eval-generator/drafts/<id>/finalize", {}, **draft,
         setup=lambda: seed("eval-generator/drafts/<id>/review"))

    def dataset_id():
        return seed("eval-generator/drafts/<id>/finalize")["dataset"]["dataset_id"]

    get("eval-generator/datasets", setup=dataset_id)
    get("eval-generator/datasets/<id>", resource=dataset_id, missing="dataset_missing")
    get("eval-generator/datasets/<id>/export", resource=dataset_id, missing="dataset_missing")

    get("labels/tasks")
    post("labels/jobs", {"task": "summary_keypoints", "source_ids": [VIDEO],
                         "language": "en"}, unknown={"source_ids": [MISSING]})
    get("labels/jobs/<id>", resource=lambda: seed("labels/jobs")["job"]["job_id"])

    def judgment(source_id, *, context=False):
        audit = json.loads((FIXTURES / "judgment.json").read_text())
        if context:
            del audit["gold_points"]
            audit.update(kind="faithfulness", decision="supported", window=[
                {"line": 1, "start": 0, "end": 8, "text": QUERY},
            ])
        return {"judgments": [{**audit, "source_id": source_id}]}

    post("labels/judge-audits", lambda: judgment(VIDEO), unknown=lambda: judgment(MISSING),
         seeds={"context": lambda: judgment(VIDEO, context=True)})

    def imported(case="valid"):
        return seed("labels/judge-audits", case)["draft"]

    def item(case="valid"):
        return imported(case)["items"][0]["id"]

    label = {"resource": lambda: imported()["draft_id"], "missing": "draft_" + "0" * 32}
    get("labels/drafts", setup=imported)
    get("labels/drafts/<id>", **label)
    get("labels/drafts/<id>/context", query=lambda: "item=" + item("context"), unknown="item=missing",
        resource=lambda: imported("context")["draft_id"], missing=label["missing"])
    post("labels/drafts/<id>/review",
         lambda: {"decisions": [{"id": item(), "decision": "approved"}]}, **label)
    post("labels/drafts/<id>/finalize", {}, setup=lambda: seed("labels/drafts/<id>/review"), **label)
    get("labels/datasets", setup=lambda: seed("labels/drafts/<id>/finalize"))

    audit_rows = [{"item_id": f"audit-{grade}", "query": QUERY, "language": "en",
                   "chunk_text": QUERY, "model_grade": grade} for grade in (0, 1, 2)]
    post("labels/retrieval-relevance-audits", {"rows": audit_rows})

    unknown_video = {"video_id": MISSING}
    video = {"video_id": VIDEO}
    post("summaries/transcript", video, unknown=unknown_video)
    post("summaries/key-areas", video, unknown=unknown_video)
    areas = {"source_id": VIDEO}
    post("summaries/key-areas/jobs", areas, unknown={"source_id": MISSING},
         setup=lambda: seed("summaries/key-areas"))
    get("summaries/key-areas/jobs/<id>",
        resource=lambda: seed("summaries/key-areas/jobs")["job"]["job_id"])
    post("summaries/collection", {"source_ids": [VIDEO, OTHER]}, unknown={"source_ids": [VIDEO, MISSING]})
    post("study/generate", {**video, "mode": "topics", "provider": "local"}, unknown=unknown_video)
    post("digest/whats-new", {"source_ids": [VIDEO]}, unknown={"source_ids": [MISSING]})

    def digest():
        return seed("digest/whats-new")["digest"]

    get("digests", setup=digest)
    ref = {"resource": lambda: digest()["digest_id"], "missing": "digest_" + "0" * 32}
    get("digest/<id>", **ref)
    post("digest/<id>/feedback",
         lambda: {"item_id": digest()["releases"][0]["highlights"][0]["claim_id"], "rating": "up"},
         unknown={"item_id": "missing"}, **ref)

    def show():
        digest()
        seed("topics")
        return show_identity({"source": {"platform": "podcast_rss", "show": SHOW}})[0]

    post("topics", {"name": "Paper folding"}, unknown={"id": "missing"})
    post("topics/suggest", {},
         setup=lambda: [seed("evidence/snapshots", case) for case in ("valid", "second")])
    get("topics", setup=lambda: seed("topics/suggest"))
    get("shows", setup=digest)
    post("shows/<id>/match", {}, resource=show, missing="missing")
    def shown():
        page = seed("shows/<id>/match")["show"]
        return page["topics"][0]["clips"][0]

    post("shows/<id>/votes",
         lambda: {key: shown()[key] for key in ("digest_id", "claim_id")} | {"rating": "down"},
         resource=show, missing="missing", unknown={"claim_id": "missing"})
    get("shows/<id>", resource=lambda: seed("shows/<id>/match")["show"]["show_id"], missing="missing")

    for path in ("chunking/preview", "chunking/search"):
        post(path, {**video, "query": QUERY, "strategy": "time"}, unknown=unknown_video)
    query = {"query": QUERY, "retrieval_mode": "lexical", "agentic": False}
    hybrid = {**query, "retrieval_mode": "hybrid"}
    post("search", {**query, "video_ids": [VIDEO]}, unknown={"video_ids": [MISSING]},
         variants={"hybrid": {**hybrid, "video_ids": [VIDEO]},
                   "multi_vector": {**hybrid, "video_routing": "multi_vector", "video_ids": [VIDEO]}})
    for path in ("ask", "answer", "search-multimodal", "ask-multimodal", "answer-multimodal"):
        variants = {}
        if path == "ask":
            variants = {"hybrid": {**hybrid, **video},
                        "multi_vector": {**hybrid, "video_routing": "multi_vector"}}
        post(path, {**video, **query, "source_mode": "transcript"},
             unknown=unknown_video, variants=variants)
    get("history/ask", query="limit=1", invalid_query="limit=bad", unknown="video_id=missing",
        setup=lambda: seed("ask"))
    post("feedback/search-review", {**video, **query, "label": "relevant"}, unknown=unknown_video)
    feedback = partial(seed, "feedback/search-review")
    get("feedback/search-review", invalid_query="limit=bad", unknown="video_id=missing", setup=feedback)
    get("feedback/videos", setup=feedback)
    add("DELETE", "feedback/search-review", query="video_id=" + VIDEO,
        unknown="video_id=missing", setup=feedback)

    snapshot_body = {
        "query": QUERY, "video_ids": [VIDEO], "passages": [{**video, "chunk_index": 0}],
        "config": {"retrieval_mode": "hybrid", "k": 5, "language": "en",
                   "retrieval_profile": "baseline_rrf", "reranker": "none"},
    }
    post("evidence/snapshots", snapshot_body, unknown={"video_ids": [MISSING]},
         seeds={"second": {**snapshot_body, "query": f"{QUERY} again"}})

    def context():
        snapshot = seed("evidence/snapshots")
        return {"snapshot_id": snapshot["snapshot_id"], "passage_id": snapshot["passages"][0]["id"]}

    def selection():
        result = seed("evidence/context")
        return {"snapshot_id": result["snapshot_id"], "passage_ids": [result["passages"][0]["id"]]}

    def answer():
        estimate = seed("evidence/estimate")
        return {**selection(), "estimate_id": estimate["estimate_id"], "cost_acknowledged": True}

    for name, build in (("context", context), ("estimate", selection), ("answer", answer)):
        post("evidence/" + name, build, unknown={"snapshot_id": "missing"})
    add("DELETE", "videos/<id>", resource=VIDEO, missing=MISSING)
    return routes


def _session(send):
    status, headers, raw = send("GET", "/browser-session")
    assert status == 200
    return {
        "Origin": ORIGIN,
        "Cookie": headers["Set-Cookie"].split(";", 1)[0],
        "X-CSRF-Token": json.loads(raw)["csrf_token"],
    }


def _response(response):
    status, headers, raw = response
    contract = {"status": status}
    if status == 204:
        assert not raw
        return contract, None
    media_type = headers["Content-Type"].split(";")[0]
    if media_type == "application/json":
        payload = json.loads(raw)
        contract["keys"] = shape(payload)
        return contract, payload
    assert raw
    contract["content_type"] = media_type
    if media_type == "application/x-ndjson":
        contract["rows"] = shape([json.loads(line) for line in raw.splitlines()])
    return contract, None


def _security_cases(method, session):
    yield "bad_host", {**session, "Host": "untrusted.example:8000"}, 403
    if method in ("GET", "OPTIONS"):
        return
    for case, name in (("no_cookie", "Cookie"), ("no_csrf", "X-CSRF-Token"), ("no_origin", "Origin")):
        yield case, {k: v for k, v in session.items() if k != name}, 403
    yield "bad_origin", {**session, "Origin": "https://untrusted.example"}, 403
    yield "cross_site", {**session, "Sec-Fetch-Site": "cross-site"}, 403
    yield "text_plain", {**session, "Content-Type": "text/plain"}, 415


def _resolve(value):
    return value() if callable(value) else value


def capture(send, route, *, bodyless=False):
    """Exercise one route, using only IDs issued by this instance over HTTP."""
    @cache
    def seed(path, case="valid"):
        return run("POST /v1/" + path, case)

    @cache
    def session():
        return _session(send)

    def run(key, only=None):
        method, path = key.split()
        options = requests[key]
        _resolve(options.get("setup"))
        resource = _resolve(options.get("resource"))
        assert ("<id>" in path) == bool(resource), key
        query = _resolve(options.get("query"))
        if query:
            path += "?" + query
        target = path.replace("<id>", resource) if resource else path
        body = _resolve(options["body"])
        auth = session() if method not in ("GET", "OPTIONS") else {}
        cases = {}

        def record(case, url=target, data=body, headers=auth, status=None):
            contract, payload = _response(send(method, url, data, headers))
            actual = contract["status"]
            if status is not None:
                assert actual == status, (key, case, actual, payload)
            elif case == "valid" or case in options.get("variants", {}):
                assert 200 <= actual < 300, (key, case, actual, payload)
            else:
                assert actual < 500, (key, case, actual, payload)
            cases[case] = contract
            return payload

        if only == "valid":
            return record("valid")
        if only == "unknown_id":
            return record("unknown_id", data={**body, **options["unknown"]})
        if only in options.get("seeds", {}):
            return record("valid", data=_resolve(options["seeds"][only]))
        if bodyless:
            record("missing_body", data=None)
            return cases

        for case, headers, code in _security_cases(method, auth):
            record(case, headers=headers, status=code)
        if method == "POST":
            record("invalid_body", data=[])
        if "invalid_query" in options:
            record("invalid_query", path.split("?")[0] + "?" + options["invalid_query"])
        if resource:
            record("unknown_id", path.replace("<id>", options.get("missing", "missing")))
        if "unknown" in options:
            case = "unknown_item" if resource else "unknown_id"
            unknown = _resolve(options["unknown"])
            if isinstance(unknown, str):
                record(case, target.split("?")[0] + "?" + unknown)
            else:
                record(case, data={**body, **unknown})
        for case, data in options.get("variants", {}).items():
            result = record(case, data=data)
            assert result["retrieval_mode"] == data["retrieval_mode"]
            if case == "multi_vector":
                assert result["retrieval_details"]["video_routing"]["stages"]
            if key == "POST /v1/ask":
                assert result["citations"] and result["retrieved_chunks"] and result["sources"]
        if key == "GET /v1/evidence-curation/summary":
            empty = record("empty", status=200)
            assert empty["latest_run"] is None and empty["report"] == {}
            send.seed_curation()
        ids = _resolve(options.get("jobs"))
        result = record("valid", status=BOUNDARY.get(key))
        if ids:
            rows = {row["job_id"]: row for row in result["jobs"]}
            for source, job_id in ids.items():
                cases["valid"]["jobs." + source] = shape(rows[job_id])
        if key == "POST /v1/evidence/answer":
            assert result["citations"] and result["retrieved_chunks"] and result["sources"]
        if key in ("POST /v1/subscriptions/<id>/poll", "POST /v1/subscriptions/poll-all"):
            polls = [result["poll"]] if "poll" in result else result["polls"]
            sub = seed("subscriptions")["subscription"]["id"]
            assert any(p["subscription_id"] == sub and p["dry_run"] is True and p["new_count"] > 0
                       for p in polls)
        return cases

    requests = examples(seed)
    requests.update({key: {"body": None} for key in BOUNDARY})
    return run(route)


@pytest.fixture(params=TRANSPORTS)
def adapter(request, tmp_path, monkeypatch):
    if request.param not in available_transports():
        pytest.skip("Transport unavailable, see test_route_inventory_and_transport")
    return partial(_adapter, tmp_path, monkeypatch, request.param)


@pytest.fixture
def send(adapter, route):
    """send(method, path, body=None, headers=None) -> (status, headers, bytes)."""
    return adapter(route)


@pytest.fixture(scope="module")
def expected():
    return json.loads((FIXTURES / "shapes.json").read_text())


def test_every_route_exercised(expected):
    assert sorted(examples()) == INVENTORY
    assert set(expected) == set(INVENTORY) | BOUNDARY.keys()


def test_seeded_item_contracts(expected):
    for path, field in (
        ("releases", "releases"),
        ("evidence-curation/runs", "runs"),
        ("evidence-curation/manifest", "rows"),
        ("evidence-curation/inferences", "inferences"),
        ("labels/drafts/<id>/context", "context.lines"),
    ):
        value = expected["GET /v1/" + path]["valid"]["keys"]
        for key in field.split("."):
            value = value[key]
        assert value["[]"], path


def _compare(route, baseline, current):
    assert baseline.keys() == current.keys(), route
    errors, added = changes(baseline, current, route)
    assert not errors, "\n".join(errors)
    if added:
        warnings.warn("\n".join(added), stacklevel=2)


@pytest.mark.parametrize("route", [*INVENTORY, *BOUNDARY])
def test_response_contract(route, send, expected):
    baseline = {k: v for k, v in expected[route].items() if k != "missing_body"}
    _compare(route, baseline, capture(send, route))


@pytest.mark.parametrize("route", [r for r in INVENTORY if r.startswith("POST ")])
def test_missing_body(route, send, expected):
    _compare(route, {"missing_body": expected[route]["missing_body"]}, capture(send, route, bodyless=True))


def test_recursive_item_contract():
    rows = [{"source": {"id": "x"}}, {"reason": "y"}]
    baseline = shape({"rows": rows})
    assert baseline == shape({"rows": [rows[1], *rows]})
    extended = {"source": {"id": "z", "title": "extra"}}
    with pytest.warns(UserWarning, match=r"rows\[\].source.title added"):
        _compare("route", baseline, shape({"rows": [extended, rows[1]]}))
    for changed in ([], rows[:1], [{"source": {}}, rows[1]], [*rows, {"source": {"id": 1}}]):
        with pytest.raises(AssertionError, match=r"rows\[\]"):
            _compare("route", baseline, shape({"rows": changed}))


def test_nullable_contract():
    baseline = shape({"estimated_cost": None})
    assert baseline["estimated_cost"] == ["null", "number"]
    for value in (None, 0.25):
        _compare("estimate", baseline, shape({"estimated_cost": value}))
    with pytest.raises(AssertionError, match="estimated_cost"):
        _compare("estimate", baseline, shape({"estimated_cost": False}))


def test_nullable_containers():
    baseline = shape({"window": None, "video_ids_filter": None})
    _compare("example", baseline, shape({"window": {"start": "today"}, "video_ids_filter": [VIDEO]}))
    with pytest.raises(AssertionError, match="window"):
        _compare("example", baseline, shape({"window": [], "video_ids_filter": None}))


def test_worker_start_is_blocked(adapter):
    adapter()
    worker = threading.Thread(target=lambda: None)
    worker.start()
    assert worker.ident is None


def test_large_response():
    payload = b"x" * 2**20

    def handler(sock, address, server):
        sock.recv(4096)
        sock.sendall(b"HTTP/1.0 200 OK\r\n\r\n" + payload)

    send = _socket_transport(handler, threading.Thread.start)
    assert send("GET", "/large")[2] == payload


def test_update_uses_default_temp_directory(tmp_path, monkeypatch):
    from scripts import update_api_contract as updater

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(updater, "available_transports", lambda: ["fixture"])
    build = Mock()
    monkeypatch.setattr(updater, "_adapter", build)
    monkeypatch.setattr(updater, "capture", Mock(return_value={}))
    updater.collect([])
    root = build.call_args.args[0]
    assert root.is_relative_to(tmp_path)
    assert not root.parent.exists()


def test_update_requires_transport(monkeypatch):
    from scripts import update_api_contract as updater

    monkeypatch.setattr(updater, "available_transports", lambda: [])
    with pytest.raises(SystemExit, match="TestClient"):
        updater.collect([])


@pytest.mark.parametrize("change", ["route", "key", "type", "status"])
def test_update_guard(tmp_path, change):
    from scripts.update_api_contract import update

    route = "GET /v1/boat"
    inventory = [route]
    current = {route: {"valid": {"status": 200, "keys": shape({"items": [{"id": 1}]})}}}
    routes_file = tmp_path / "routes.json"
    shapes_file = tmp_path / "shapes.json"
    routes_file.write_text(json.dumps(inventory))
    shapes_file.write_text(json.dumps(current))
    original = [routes_file.read_bytes(), shapes_file.read_bytes()]
    if change == "route":
        inventory, current = [], {}
    elif change == "status":
        current[route]["valid"]["status"] = 201
    else:
        row = {} if change == "key" else {"id": "string"}
        current[route]["valid"]["keys"] = shape({"items": [row]})
    with pytest.raises(SystemExit, match="--allow-breaking"):
        update(tmp_path, inventory, current)
    assert [routes_file.read_bytes(), shapes_file.read_bytes()] == original
    update(tmp_path, inventory, current, allow_breaking=True)
    assert json.loads(routes_file.read_text()) == inventory
    assert json.loads(shapes_file.read_text()) == current


def test_update_reports_additions(tmp_path, capsys):
    from scripts.update_api_contract import update

    route = "GET /v1/boat"
    (tmp_path / "routes.json").write_text(json.dumps([route]))
    baseline = {route: {"valid": {"keys": shape({"items": [{"id": 1}]})}}}
    (tmp_path / "shapes.json").write_text(json.dumps(baseline))
    current = {route: {"valid": {"keys": shape({"items": [{"id": 1, "extra": True}]})}},
               "GET /v1/new": {}}
    update(tmp_path, list(current), current)
    output = capsys.readouterr().out
    assert "route added: GET /v1/new" in output
    assert "items[].extra added" in output


def test_distinct_item_matches(tmp_path):
    from scripts.update_api_contract import update

    base = {"id": 1}
    task = {**base, "input": "text"}
    baseline = shape([base, task])
    current = shape([task])
    assert changes(baseline, current, "tasks")[0]
    # The less specific variant can also match the first candidate.
    extended = shape([task, {**base, "title": "extra"}])
    assert changes(baseline, extended, "tasks") == ([], ["tasks[].title added"])

    (tmp_path / "routes.json").write_text('["tasks"]')
    (tmp_path / "shapes.json").write_text(json.dumps({"tasks": baseline}))
    with pytest.raises(SystemExit, match="--allow-breaking"):
        update(tmp_path, ["tasks"], {"tasks": current})


def test_refresh_keeps_nullable_items_distinct():
    row = {"answer_language": None}
    baseline = shape([row])
    mixed = shape([row, {"answer_language": "en"}])
    refreshed = preserve_nullable(baseline, mixed)
    assert refreshed == baseline


def test_refresh_preserves_distinct_variants_after_restoring_unions():
    baseline = shape([{"id": 1, "window": None}, {"title": "x", "window": None}])
    rows = [{"id": 1, "title": "x", "window": {key: 1}} for key in ("start", "end")]
    current = shape(rows)
    assert not changes(baseline, current, "rows")[0]
    refreshed = preserve_nullable(baseline, current)
    assert refreshed == baseline
    assert changes(refreshed, shape(rows[:1]), "rows")[0] == ["rows[] lost a distinct item shape"]


def test_refresh_does_not_require_populated_nullable_object():
    empty = {"window": None}
    populated = {"window": {"start": 1}}
    baseline = shape([empty])
    refreshed = preserve_nullable(baseline, shape([empty, populated]))
    assert refreshed == baseline
    assert changes(refreshed, shape([populated]), "rows") == ([], [])


def test_refresh_keeps_coverage_of_unmatched_rows():
    baseline = shape([{"window": None}])
    current = shape([{"window": None, "id": 1}, {"window": {"start": 1}, "title": "x"}])
    assert preserve_nullable(baseline, current) == baseline
    assert preserve_nullable(shape([]), current) == current


def test_update_preserves_nullable_contracts(tmp_path):
    from scripts.update_api_contract import update

    def sample(language, window, **extra):
        return shape({"estimate": {"answer_language": language,
                                   "rows": [{"window": window, **extra}, {"id": 1}]}})

    inventory = ["estimate"]
    (tmp_path / "routes.json").write_text(json.dumps(inventory))
    output = tmp_path / "shapes.json"
    output.write_text(json.dumps(sample(None, None)))
    concrete = sample("en", {"start": 1}, added=True)
    nullable = sample(None, None, added=True)
    update(tmp_path, inventory, concrete)
    assert json.loads(output.read_text()) == nullable
    update(tmp_path, inventory, nullable)
    update(tmp_path, inventory, concrete, allow_breaking=True)
    assert json.loads(output.read_text()) == concrete


def test_curation_summary_contracts(expected):
    cases = expected["GET /v1/evidence-curation/summary"]
    populated = cases["valid"]["keys"]
    assert populated["report"]["generated_at"] == "string"
    assert populated["latest_run"]["pipeline_run_id"] == "string"
    empty = cases["empty"]["keys"]
    assert empty["report"] == {}
    assert empty["latest_run"] == ["null", "object"]


def test_handler_match_routes():
    assert _handler_routes("""
class Handler:
    def do_GET(self):
        match path:
            case "/v1/new":
                pass
            case "/v1/items" | "/v10/items" | "/health":
                pass
            case _:
                pass
""") == ["GET /v1/items", "GET /v1/new"]
