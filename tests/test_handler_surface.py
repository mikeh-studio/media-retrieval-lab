"""Keep the HTTP handler on the service's public interface."""

import ast
from pathlib import Path


def _handler_violations(source):
    handler = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef) and node.name == "Handler"
    )
    for node in ast.walk(handler):
        if not isinstance(node, ast.Attribute):
            continue
        # ast.walk visits every link, including private names midway through a chain.
        root = node.value
        while isinstance(root, (ast.Attribute, ast.Call, ast.Subscript)):
            root = root.func if isinstance(root, ast.Call) else root.value
        if not isinstance(root, ast.Name) or root.id != "SERVICE":
            continue
        if (
            node.attr.startswith("_")
            or node.attr.endswith("_lock")
            or node.attr in {"engine", "paths", "lock"}
        ):
            yield node.lineno, ast.unparse(node)


def test_handler_uses_public_service_methods():
    api = Path(__file__).resolve().parents[1] / "local_preview" / "local_api.py"
    violations = sorted(_handler_violations(api.read_text(encoding="utf-8")))
    assert not violations, violations


def test_handler_guard_catches_private_and_storage_access():
    source = """\
SERVICE._outside_handler()
class Handler:
    def handle(self):
        SERVICE._internal().public()
        SERVICE.eval_generator()._private()
        SERVICE.engine.library
        SERVICE.library_write_lock
        SERVICE.digests().jobs_lock
        SERVICE.paths.runtime_dir
        SERVICE.lock
        SERVICE.label_drafts().list_tasks()
        self._json(SERVICE.list_jobs())
"""
    assert sorted(_handler_violations(source)) == [
        (4, "SERVICE._internal"),
        (5, "SERVICE.eval_generator()._private"),
        (6, "SERVICE.engine"),
        (7, "SERVICE.library_write_lock"),
        (8, "SERVICE.digests().jobs_lock"),
        (9, "SERVICE.paths"),
        (10, "SERVICE.lock"),
    ]
