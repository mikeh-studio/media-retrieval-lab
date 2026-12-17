"""Check the built wheel against the checkout's CLI and public schemas."""

import argparse
from pathlib import Path, PurePosixPath
import sys
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from local_preview.cli import RUNNERS  # noqa: E402


def check_wheel(path):
    """Reject missing runtime files and private data or reports at any depth."""
    schemas = {
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "local_preview/schemas").rglob("*.json")
    }
    if not schemas:
        raise ValueError("no schemas found in checkout")
    required = {
        "local_preview/cli.py",
        "local_preview/web/index.html",
        *schemas,
        *(f"evals/{runner.replace('.', '/')}.py" for runner in RUNNERS),
    }
    with ZipFile(path) as wheel:
        names = set(wheel.namelist())
    missing = required - names
    forbidden = {
        name for name in names if {"data", "reports"}.intersection(PurePosixPath(name).parts)
    }
    if missing or forbidden:
        raise ValueError(f"{path}: missing {sorted(missing)}, forbidden {sorted(forbidden)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=Path)
    for wheel in parser.parse_args().wheels:
        try:
            check_wheel(wheel)
        except ValueError as exc:
            sys.exit(str(exc))
        print(f"{wheel}: wheel contents OK")
