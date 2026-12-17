"""Check built wheels against the checkout's tracked packages and package data."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys
from zipfile import ZipFile

from setuptools.config.pyprojecttoml import read_configuration


# Files the installed app cannot run without. They are required even if the
# packaging config stops shipping them, so a config regression cannot shrink
# the expected set and pass with a broken wheel.
RUNTIME_ANCHORS = frozenset({
    "browser_boundary.py",
    "local_preview/cli.py",
    "local_preview/local_api.py",
    "local_preview/web/index.html",
    "local_preview/web/lab-nav.js",
    "local_preview/schemas/label_multi_source_qa.schema.json",
    "evals/real_runner.py",
    "evals/experiments.py",
    "evals/summary/runner.py",
    "evals/stt/runner.py",
    "evals/digest/runner.py",
})


def expected_files(repo):
    """Expand setuptools discovery, then match source paths against the Git index."""
    config = read_configuration(repo / "pyproject.toml")["tool"]["setuptools"]
    data = config.get("package-data", {})
    modules = config.get("py-modules") or []
    patterns = [name.replace(".", "/") + ".py" for name in modules]
    for package in config.get("packages") or []:
        directory = package.replace(".", "/")
        # Match only direct Python modules. Discovery handles subpackages and exclusions.
        for pattern in ("*.py", *data.get("", []), *data.get(package, [])):
            patterns.append(f"{directory}/{pattern}")
    if not patterns:
        raise ValueError("no modules or packages configured")

    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--", *(f":(glob){pattern}" for pattern in patterns)],
        cwd=repo,
    )
    if not tracked:
        raise ValueError("no tracked package files found")
    return set(tracked.decode().rstrip("\0").split("\0"))


def check_wheel(path, repo, anchors=RUNTIME_ANCHORS):
    """Require runtime files and allow only tracked package contents plus metadata."""
    expected = expected_files(repo)
    with ZipFile(path) as wheel:
        names = {entry.filename for entry in wheel.infolist() if not entry.is_dir()}
    missing = (expected | set(anchors)) - names
    unexpected = {
        name for name in names - expected
        if not ("/" in name and name.split("/", 1)[0].endswith(".dist-info"))
    }
    forbidden = {
        name for name in names if {"data", "reports"}.intersection(PurePosixPath(name).parts)
    }
    if missing or forbidden or unexpected:
        raise ValueError(
            f"{path}: missing {sorted(missing)}, forbidden {sorted(forbidden)}, "
            f"unexpected {sorted(unexpected)}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="Source checkout")
    parser.add_argument("wheels", nargs="+", type=Path)
    args = parser.parse_args()
    for wheel in args.wheels:
        try:
            check_wheel(wheel, args.repo)
        except ValueError as exc:
            sys.exit(str(exc))
        print(f"{wheel}: wheel contents OK")
