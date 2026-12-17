"""Check domain imports and method lookup on the assembled service."""

import ast
import inspect
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


ROOT = Path(__file__).resolve().parents[1]


def _local_api_bindings():
    """Only module bindings outside the service re-exports can be patched here."""
    source = ROOT / "local_preview" / "local_api.py"
    names = set()
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, ast.Import):
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").startswith("local_preview.services"):
                continue
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def _local_api_patch_targets(tree):
    for node in ast.walk(tree):
        match node:
            case ast.Call(
                func=ast.Attribute(attr="setattr" | "delattr") | ast.Name(id="setattr" | "delattr")
                | ast.Attribute(
                    attr="object",
                    value=ast.Name(id="patch") | ast.Attribute(attr="patch"),
                ),
                args=[target, ast.Constant(value=str(name)), *_],
            ):
                if ast.unparse(target) in ("local_api", "local_preview.local_api"):
                    yield node.lineno, name
                elif isinstance(target, ast.Attribute) and ast.unparse(target.value) == "local_api":
                    yield node.lineno, target.attr
            case ast.Call(
                func=ast.Attribute(
                    attr="multiple",
                    value=ast.Name(id="patch") | ast.Attribute(attr="patch"),
                ),
            ):
                target = node.args[0] if node.args else next(
                    (kw.value for kw in node.keywords if kw.arg == "target"), None
                )
                if target is None:
                    continue
                module = target.value if isinstance(target, ast.Constant) else ast.unparse(target)
                if module in ("local_api", "local_preview.local_api"):
                    options = {"target", "spec", "create", "spec_set", "autospec", "new_callable"}
                    for keyword in node.keywords:
                        if keyword.arg and keyword.arg not in options:
                            yield keyword.lineno, keyword.arg
                elif isinstance(target, ast.Attribute) and ast.unparse(target.value) == "local_api":
                    yield node.lineno, target.attr
            case ast.Constant(value=str(target)) if target.startswith(
                ("local_preview.local_api.", "local_api.")
            ):
                if target == "local_api.py":  # Source filename used by compile() and Path.
                    continue
                name = target.removeprefix("local_preview.").split(".")[1]
                if name:
                    yield node.lineno, name


def test_local_api_patch_target_forms():
    tree = ast.parse("""
patch.object(local_api, "First", replacement)
mock.patch.object(local_api, "Second")
patch("local_api.Third.method")
monkeypatch.setattr("local_preview.local_api.Fourth", replacement)
patch.object(other_module, "Ignored")
compile(source, "local_api.py", "exec")
""")
    assert sorted(_local_api_patch_targets(tree)) == [
        (2, "First"), (3, "Second"), (4, "Third"), (5, "Fourth"),
    ]


def test_local_api_multiple_and_delattr_targets():
    tree = ast.parse("""
patch.multiple(local_api, First=replacement, Second=DEFAULT, create=True)
mock.patch.multiple("local_preview.local_api", Third=replacement, spec=True)
monkeypatch.delattr(local_api, "Fourth", raising=False)
monkeypatch.delattr("local_preview.local_api.Fifth")
patch.multiple(target="local_api", Sixth=DEFAULT)
patch.multiple(other_module, Ignored=DEFAULT)
monkeypatch.delattr(other_module, "Ignored")
""")
    assert sorted(_local_api_patch_targets(tree)) == [
        (2, "First"), (2, "Second"), (3, "Third"), (4, "Fourth"), (5, "Fifth"), (6, "Sixth"),
    ]


def test_local_api_patch_targets():
    bindings = _local_api_bindings()
    for path in (ROOT / "tests").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for line, name in _local_api_patch_targets(tree):
            assert name in bindings, (
                f"{path.relative_to(ROOT)}:{line}: patch {name} in its owning module"
            )


SEAM_NAMES = {
    "OpenAI", "openai", "anthropic", "ROOT_DIR", "CLI_LLM",
    "assess_grounded_answer_evidence", "assess_scoped_evidence",
}


def _module_bindings(path):
    names = set()
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.name for alias in node.names)
            names.update(alias.asname or alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
    return names


def test_seams_are_read_from_their_owner():
    """A by-value copy would split overrides between callers."""
    consumers = [ROOT / "local_preview" / "local_api.py",
                 *sorted((ROOT / "local_preview" / "services").glob("*.py"))]
    for path in consumers:
        if path.name == "_shared.py":
            continue
        copied = SEAM_NAMES & _module_bindings(path)
        assert not copied, f"{path.relative_to(ROOT)} binds seam(s) {sorted(copied)} by value"


def _self_getattr_names(tree, *, with_default):
    return {
        node.args[1].value for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
        and len(node.args) >= 2 and isinstance(node.args[0], ast.Name)
        and node.args[0].id in {"self", "cls"}
        and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
        and (len(node.args) >= 3) == with_default
    }


def _self_attributes(obj, context=ast.Load):
    tree = ast.parse(dedent(inspect.getsource(obj)))
    names = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, context)
        and isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}
    }
    if context is ast.Load:
        names |= _self_getattr_names(tree, with_default=False)
    return names


def _cls_reads(obj):
    """Names read through ``cls``: an instance attribute set in ``__init__`` cannot satisfy these."""
    tree = ast.parse(dedent(inspect.getsource(obj)))
    names = {
        node.attr for node in ast.walk(tree)
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load)
        and isinstance(node.value, ast.Name) and node.value.id == "cls"
    }
    names |= {
        node.args[1].value for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
        and len(node.args) == 2 and isinstance(node.args[0], ast.Name) and node.args[0].id == "cls"
        and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)
    }
    return names


def _optional_self_attributes(obj):
    tree = ast.parse(dedent(inspect.getsource(obj)))
    return _self_getattr_names(tree, with_default=True)


def test_classmethod_host_reads():
    class ExampleMixin:
        @classmethod
        def resolve(cls):
            return cls.resolve_model(cls.default, getattr(cls, "model"), getattr(cls, "cache", None))

    assert _self_attributes(ExampleMixin) == {"resolve_model", "default", "model"}
    assert _optional_self_attributes(ExampleMixin) == {"cache"}
    # A getattr default makes the class lookup optional, so it is not a required class attribute.
    assert _cls_reads(ExampleMixin) == {"resolve_model", "default", "model"}


def test_static_override_survives_bare_api_import(monkeypatch):
    """Import both module names in order, independent of pytest collection."""
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    probe = """
import sys
from local_preview.local_api import LocalRAGService

LocalRAGService._default_reranker_mode = staticmethod(lambda: "patched")
assert LocalRAGService._normalize_reranker_mode(None) == "patched"
sys.path.insert(0, "local_preview")
import local_api
assert local_api.LocalRAGService is not LocalRAGService
assert LocalRAGService._normalize_reranker_mode(None) == "patched"
"""
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=ROOT)


def test_services_layout(monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    # Other tests may already have loaded the API in the pytest process.
    modules = sorted(path.stem for path in (ROOT / "local_preview" / "services").glob("*.py")
                     if path.stem != "__init__")
    check_imports = "import sys\n" + "".join(
        f"import local_preview.services.{name}\n" for name in modules
    ) + (
        'assert "local_preview.local_api" not in sys.modules\n'
        'assert "local_api" not in sys.modules\n'
    )
    subprocess.run([sys.executable, "-c", check_imports], check=True, cwd=ROOT)

    from local_preview.local_api import LocalRAGService
    from local_preview.services.ask import AskServiceMixin
    from local_preview.services.digest import DigestServiceMixin
    from local_preview.services.evidence import EvidenceCurationServiceMixin
    from local_preview.services.feedback import FeedbackServiceMixin
    from local_preview.services.ingest import IngestServiceMixin
    from local_preview.services.ocr import OcrServiceMixin
    from local_preview.services.search import SearchServiceMixin
    from local_preview.services.study import StudyServiceMixin
    from local_preview.services.summaries import SummaryServiceMixin

    initialized = _self_attributes(LocalRAGService.__init__, ast.Store)
    # Derive the mixins from the assembled class so a new domain cannot skip these checks.
    mixins = [cls for cls in LocalRAGService.__mro__
              if cls.__module__.startswith("local_preview.services.")]
    service_modules = {path.stem for path in (ROOT / "local_preview" / "services").glob("*.py")
                       if not path.stem.startswith("_")}
    assert {cls.__module__.rsplit(".", 1)[1] for cls in mixins} == service_modules
    assert set(mixins) >= {
        StudyServiceMixin, SummaryServiceMixin, SearchServiceMixin, FeedbackServiceMixin,
        IngestServiceMixin, OcrServiceMixin, AskServiceMixin, EvidenceCurationServiceMixin,
        DigestServiceMixin,
    }
    for mixin in mixins:
        assert issubclass(LocalRAGService, mixin)
        assert "__init__" not in vars(mixin)
        assert isinstance(mixin.REQUIRES_HOST, tuple)
        required = _self_attributes(mixin).difference(vars(mixin))
        assert set(mixin.REQUIRES_HOST) == required
        assert isinstance(mixin.OPTIONAL_HOST, tuple)
        assert set(mixin.OPTIONAL_HOST) == _optional_self_attributes(mixin) - required - set(vars(mixin))
        # Attributes a mixin only writes (or augments) must still be declared, so a
        # reader elsewhere can rely on the host providing them.
        written = _self_attributes(mixin, ast.Store) - set(vars(mixin))
        assert written <= set(mixin.REQUIRES_HOST) | set(mixin.OPTIONAL_HOST), (mixin, written)
        for name in mixin.REQUIRES_HOST:
            assert hasattr(LocalRAGService, name) or name in initialized, (mixin, name)
        for name in _cls_reads(mixin) - set(vars(mixin)):
            assert hasattr(LocalRAGService, name), (mixin, name, "read via cls but not a class attribute")
        for name, method in vars(mixin).items():
            if inspect.isroutine(method):
                assert inspect.getattr_static(LocalRAGService, name) is method
