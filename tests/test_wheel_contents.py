"""Exercise the CI check without building or installing a package."""

import subprocess
import tomllib
from zipfile import ZipFile

import pytest

from scripts import check_wheel_contents as checker


SHIPPED = {
    "boundary.py",
    "app/cli.py",
    "app/tools/helper.py",
    "app/web/index.html",
    "app/web/assets/bundle.js",
    "app/schemas/test.json",
    "evals/datasets/summary_synthetic_v1.gold.jsonl",
    "evals/fixtures/summary_synthetic_v1.json",
}

UNTRACKED = {
    "evals/datasets/summary_synthetic_v1.private.jsonl",
    "evals/fixtures/private_synthetic_v1.json",
}


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / "pyproject.toml").write_text("""
[project]
name = "example"
version = "1.0"

[tool.setuptools]
py-modules = ["boundary"]

[tool.setuptools.packages.find]
include = ["app", "app.*", "evals"]
exclude = ["app.tests*"]

[tool.setuptools.package-data]
app = ["web/**/*", "schemas/**/*.json"]
evals = ["datasets/summary_synthetic_v1.*.jsonl", "fixtures/*_synthetic_v1.json"]
""")
    for name in SHIPPED | {"other.py", "app/tests/test.py", "app/schemas/notes.txt"}:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    subprocess.run(["git", "add", "."], cwd=root, check=True)
    (root / "app/web/untracked.js").touch()
    (root / "app/untracked.py").touch()
    for name in UNTRACKED:
        (root / name).touch()
    return root


def write_wheel(path, files):
    with ZipFile(path, "w") as wheel:
        for name in files:
            wheel.writestr(name, "")


ANCHORS = {"boundary.py", "app/web/index.html"}


def test_check_wheel(repo, tmp_path):
    path = tmp_path / "test.whl"
    metadata = {"example-1.0.dist-info/METADATA", "example-1.0.dist-info/licenses/LICENSE"}
    write_wheel(path, SHIPPED | metadata)
    checker.check_wheel(path, repo, anchors=ANCHORS)


def test_requires_tracked_modules_in_subpackages_omitted_from_include(repo, tmp_path):
    # Only the top-level evals package is listed in this checkout's include list.
    required = {"evals/services/__init__.py", "evals/services/helper.py"}
    ignored = {
        "app/tests/__init__.py",
        "evals/scripts/tool.py",  # No __init__.py
        "evals/reports/__init__.py",
        "evals/data/__init__.py",
        "other/__init__.py",
    }
    for name in required | ignored:
        path = repo / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    subprocess.run(["git", "add", "--", *required, *ignored], cwd=repo, check=True)
    (repo / "evals/services/untracked.py").touch()

    wheel = tmp_path / "test.whl"
    write_wheel(wheel, SHIPPED)
    with pytest.raises(ValueError, match="missing") as exc:
        checker.check_wheel(wheel, repo, anchors=ANCHORS)
    for name in required:
        assert name in str(exc.value)

    write_wheel(wheel, SHIPPED | required)
    checker.check_wheel(wheel, repo, anchors=ANCHORS)


def test_eval_package_data_names_tracked_files_explicitly():
    root = checker.Path(__file__).resolve().parents[1]
    config = tomllib.loads((root / "pyproject.toml").read_text())
    data = config["tool"]["setuptools"]["package-data"]["evals"]
    tracked = subprocess.check_output(["git", "ls-files", "evals"], cwd=root, text=True)
    assert {f"evals/{name}" for name in data} <= set(tracked.splitlines())


def test_lists_unexpected_files_even_when_globs_match(repo, tmp_path):
    path = tmp_path / "test.whl"
    extras = UNTRACKED | {"app/web/untracked.js", "app/untracked.py", "app/nested.dist-info/file"}
    write_wheel(path, SHIPPED | extras)
    with pytest.raises(ValueError, match="unexpected") as exc:
        checker.check_wheel(path, repo, anchors=ANCHORS)
    for name in extras:
        assert name in str(exc.value)


def test_anchors_survive_config_that_drops_ui(repo, tmp_path):
    pyproject = repo / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('"web/**/*", ', ""))
    path = tmp_path / "test.whl"
    write_wheel(path, SHIPPED - {"app/web/index.html", "app/web/assets/bundle.js"})
    with pytest.raises(ValueError) as exc:
        checker.check_wheel(path, repo, anchors=ANCHORS)
    assert "app/web/index.html" in str(exc.value)


def test_default_anchors_are_tracked():
    root = checker.Path(__file__).resolve().parents[1]
    tracked = set(subprocess.check_output(["git", "ls-files"], cwd=root, text=True).split())
    assert checker.RUNTIME_ANCHORS <= tracked


def test_lists_every_missing_file(repo, tmp_path):
    path = tmp_path / "test.whl"
    write_wheel(path, {"app/cli.py"})
    with pytest.raises(ValueError) as exc:
        checker.check_wheel(path, repo, anchors=ANCHORS)
    for name in SHIPPED - {"app/cli.py"}:
        assert name in str(exc.value)


@pytest.mark.parametrize("forbidden", [
    "data/private.json", "reports/run.json", "app/reports/run.json",
])
def test_rejects_private_files(repo, tmp_path, forbidden):
    path = tmp_path / "test.whl"
    write_wheel(path, SHIPPED | {forbidden})
    with pytest.raises(ValueError) as exc:
        checker.check_wheel(path, repo, anchors=ANCHORS)
    assert forbidden in str(exc.value)
