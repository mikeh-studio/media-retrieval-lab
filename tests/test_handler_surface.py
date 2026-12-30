"""Keep the HTTP handler on an explicit, public service surface.

Every use of ``SERVICE`` inside ``Handler`` must be ``SERVICE.<method>`` for a method
listed in ``HANDLER_SERVICE_METHODS``, or ``SERVICE`` passed as an argument to a helper
listed in ``SERVICE_ARGUMENT_HELPERS``. Aliasing ``SERVICE``, ``getattr(SERVICE, ...)``,
state attributes, and private names on anything other than ``self`` are rejected.
The allowlist is the surface the FastAPI routers will depend on: grow it on purpose.
"""

import ast
import inspect
import os
from pathlib import Path

import pytest

API_PATH = Path(__file__).resolve().parents[1] / "local_preview" / "local_api.py"

HANDLER_SERVICE_METHODS = frozenset({
    "append_ingest_log", "ask_with_sources", "build_digest", "chunking_strategies",
    "default_llm_model", "delete_search_feedback", "delete_video", "digests",
    "eval_generator", "evaluation_report_store", "evidence_curation_summary",
    "evidence_workspace", "generate_key_areas", "generate_study_artifact", "get_job",
    "get_key_areas_job", "get_ocr_job", "ingest", "label_drafts", "list_ask_history",
    "list_evidence_curation_runs", "list_evidence_inferences", "list_evidence_manifest",
    "list_feedback_videos", "list_ingest_logs", "list_jobs", "list_ocr_jobs",
    "list_search_feedback", "list_videos", "local_video_ocr_summary", "open_source_media",
    "preview_chunking", "release_summaries", "require_ask_history_writable", "retrieve", "retrieve_agentic",
    "retrieve_video_first", "save_ask_history", "save_search_feedback", "search_multimodal",
    "search_with_chunking", "start_audio_ingest", "start_key_areas_job",
    "shows", "start_local_video_ocr_job",
    "subscription_store", "summarize_collection", "summarize_video_transcript",
    "topics",
    "workspace_settings",
})

# Host-side helpers (defined in local_preview.services) that may receive SERVICE.
SERVICE_ARGUMENT_HELPERS = frozenset({"answer_retrieval"})


@pytest.fixture(scope="module")
def local_api():
    # Import the module without building the global service (no model load).
    previous = os.environ.get("YT_RAG_SKIP_GLOBAL_SERVICE")
    os.environ["YT_RAG_SKIP_GLOBAL_SERVICE"] = "1"
    try:
        from local_preview import local_api as module
    finally:
        if previous is None:
            os.environ.pop("YT_RAG_SKIP_GLOBAL_SERVICE", None)
        else:
            os.environ["YT_RAG_SKIP_GLOBAL_SERVICE"] = previous
    return module


def _parents(tree):
    parents = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _chain_root(node):
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node


# Outside Handler, SERVICE may appear only where it is defined and started.
SERVICE_MODULE_OWNERS = frozenset({"run_server"})

# Dunder names that expose state; other dunders (__name__, __class__) are harmless.
_STATE_DUNDERS = frozenset({"__dict__"})


def _is_private(name):
    if name.startswith("__") and name.endswith("__"):
        return name in _STATE_DUNDERS
    return name.startswith("_")  # includes __mangled names


def _owns_private_access(node):
    """Private names are fine on the handler itself: self, cls, super(), type(self)."""
    while isinstance(node, (ast.Attribute, ast.Call, ast.Subscript)):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "type"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Name)
            and node.args[0].id == "self"
        ):
            return True
        node = node.func if isinstance(node, ast.Call) else node.value
    return isinstance(node, ast.Name) and node.id in {"self", "cls", "super"}


def _mentions_service(node):
    return any(isinstance(n, ast.Name) and n.id == "SERVICE" for n in ast.walk(node))


def _module_violations(tree):
    """SERVICE outside Handler: only its module-level definition and run_server."""
    for top in tree.body:
        if isinstance(top, ast.ClassDef) and top.name == "Handler":
            continue
        if isinstance(top, (ast.FunctionDef, ast.AsyncFunctionDef)) and top.name in SERVICE_MODULE_OWNERS:
            continue
        if (
            isinstance(top, (ast.Assign, ast.AnnAssign))
            and any(
                isinstance(target, ast.Name) and target.id == "SERVICE"
                for target in (top.targets if isinstance(top, ast.Assign) else [top.target])
            )
        ):
            continue
        for node in ast.walk(top):
            if isinstance(node, ast.Name) and node.id == "SERVICE":
                yield node.lineno, f"SERVICE outside Handler in {getattr(top, 'name', type(top).__name__)}"


def _handler_report(source, methods=HANDLER_SERVICE_METHODS, helpers=SERVICE_ARGUMENT_HELPERS):
    """Return (violations, service methods used)."""
    tree = ast.parse(source)
    handler = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "Handler"
    )
    parents = _parents(handler)
    violations, used = list(_module_violations(tree)), set()
    for node in ast.walk(handler):
        if isinstance(node, ast.Name) and node.id == "SERVICE":
            parent = parents[node]
            if isinstance(parent, ast.Attribute) and parent.value is node:
                if parent.attr in methods:
                    used.add(parent.attr)
                else:
                    violations.append((node.lineno, ast.unparse(parent)))
            elif (
                isinstance(parent, ast.Call)
                and node in parent.args
                and isinstance(parent.func, ast.Name)
                and parent.func.id in helpers
            ):
                used.add(parent.func.id)
            else:
                # Aliasing, getattr(SERVICE, ...), comparisons, other helpers.
                violations.append((node.lineno, ast.unparse(parent)))
        elif isinstance(node, ast.Attribute) and _is_private(node.attr):
            if not _owns_private_access(node.value):
                # Private names on SERVICE results or on aliases of them.
                violations.append((node.lineno, ast.unparse(node)))
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            # Don't park service objects on the handler, where self.x would hide them.
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if (
                node.value is not None
                and _mentions_service(node.value)
                and any(
                    isinstance(target, (ast.Attribute, ast.Subscript))
                    and _owns_private_access(target)
                    for target in targets
                )
            ):
                violations.append((node.lineno, ast.unparse(node)))
    return sorted(set(violations)), used


def test_handler_uses_only_allowlisted_service_methods():
    violations, _ = _handler_report(API_PATH.read_text(encoding="utf-8"))
    assert not violations, violations


def test_allowlist_has_no_stale_entries():
    _, used = _handler_report(API_PATH.read_text(encoding="utf-8"))
    stale = (HANDLER_SERVICE_METHODS | SERVICE_ARGUMENT_HELPERS) - used
    assert not stale, f"remove unused allowlist entries: {sorted(stale)}"


@pytest.mark.parametrize("name", sorted(HANDLER_SERVICE_METHODS))
def test_allowlisted_names_are_public_service_methods(name, local_api):
    assert not name.startswith("_")
    member = inspect.getattr_static(local_api.LocalRAGService, name)
    # Methods, not state: plain attributes and properties are not allowed.
    assert isinstance(member, (staticmethod, classmethod)) or inspect.isfunction(member), name


def test_argument_helpers_live_on_the_service_side(local_api):
    for name in SERVICE_ARGUMENT_HELPERS:
        helper = getattr(local_api, name)
        assert helper.__module__.startswith("local_preview.services."), helper.__module__


def test_guard_catches_planted_violations():
    source = """\
SERVICE = make_service()
def run_server():
    SERVICE.serve()
def helper():
    return SERVICE.label_drafts()._jobs
class Routes:
    def get(self):
        SERVICE.engine
class Handler:
    def handle(self):
        SERVICE._internal().public()
        SERVICE.eval_generator()._private()
        SERVICE.engine.library
        SERVICE.library_write_lock
        SERVICE.feedback
        svc = SERVICE
        getattr(SERVICE, "_x")
        other_helper(SERVICE)
        labels = SERVICE.label_drafts()
        labels._jobs
        SERVICE.label_drafts().__dict__
        SERVICE.label_drafts().__mangled
        self.labels = SERVICE.label_drafts()
        self.cache["labels"] = SERVICE.label_drafts()
        SERVICE.label_drafts().list_tasks()
        self._json(SERVICE.list_jobs())
        answer_retrieval(SERVICE, "q", None)
        self._digest_json("d", SERVICE.build_digest)
        super()._boundary_reply()
        type(self)._routes
        type(other)._x
        name = SERVICE.list_jobs().__class__.__name__
"""
    violations, used = _handler_report(source)
    assert violations == [
        (5, "SERVICE outside Handler in helper"),
        (8, "SERVICE outside Handler in Routes"),
        (11, "SERVICE._internal"),
        (12, "SERVICE.eval_generator()._private"),
        (13, "SERVICE.engine"),
        (14, "SERVICE.library_write_lock"),
        (15, "SERVICE.feedback"),
        (16, "svc = SERVICE"),
        (17, "getattr(SERVICE, '_x')"),
        (18, "other_helper(SERVICE)"),
        (20, "labels._jobs"),
        (21, "SERVICE.label_drafts().__dict__"),
        (22, "SERVICE.label_drafts().__mangled"),
        (23, "self.labels = SERVICE.label_drafts()"),
        (24, "self.cache['labels'] = SERVICE.label_drafts()"),
        (31, "type(other)._x"),
    ]
    assert used == {
        "eval_generator", "label_drafts", "list_jobs", "answer_retrieval", "build_digest",
    }
