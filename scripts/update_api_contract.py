"""Regenerate offline HTTP fixtures, requiring opt-in for breaking changes."""

import argparse
import json
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    os.environ["HF_HUB_OFFLINE"] = "1"

from tests.api_contract_shapes import changes, preserve_nullable  # noqa: E402
from tests.test_api_contract import (  # noqa: E402
    BOUNDARY, FIXTURES, NO_TRANSPORT, _adapter, available_transports, capture, examples,
)


def collect(inventory):
    transports = available_transports()
    if not transports:
        raise SystemExit(NO_TRANSPORT)
    shapes = {}
    with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
        for i, route in enumerate([*inventory, *BOUNDARY]):
            cases = shapes[route] = {}
            for bodyless in ([False, True] if route.startswith("POST ") else [False]):
                with pytest.MonkeyPatch.context() as patch:
                    send = _adapter(Path(tmp) / f"{i}-{bodyless}", patch, transports[0], route)
                    cases.update(capture(send, route, bodyless=bodyless))
    return shapes


def update(directory, inventory, shapes, *, allow_breaking=False):
    routes_file = directory / "routes.json"
    shapes_file = directory / "shapes.json"
    old_routes = set(json.loads(routes_file.read_text()))
    baseline = json.loads(shapes_file.read_text())
    errors, added = changes(baseline, shapes, "responses")
    for route in sorted(old_routes - set(inventory)):
        errors.append(f"route removed: {route}")
    for route in sorted(set(inventory) - old_routes):
        print(f"route added: {route}")
    for message in added:
        print(message)
    if errors:
        for message in errors:
            print(message, file=sys.stderr)
        if not allow_breaking:
            raise SystemExit("Breaking API changes. Review before using --allow-breaking.")
    if not allow_breaking:
        shapes = preserve_nullable(baseline, shapes)
    for path, data in ((routes_file, inventory), (shapes_file, shapes)):
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-breaking", action="store_true")
    args = parser.parse_args()
    inventory = sorted(examples())
    update(FIXTURES, inventory, collect(inventory), allow_breaking=args.allow_breaking)


if __name__ == "__main__":
    main()
