"""Regenerate the offline local API contract fixtures from the current Handler."""

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ["HF_HUB_OFFLINE"] = "1"

from tests.test_api_contract import FIXTURES, capture, routes  # noqa: E402


def main():
    inventory = routes()
    shapes = capture()
    if set(inventory) != set(shapes):
        raise SystemExit(f"Route/example mismatch: {sorted(set(inventory) ^ set(shapes))}")
    for name, data in (("routes", inventory), ("shapes", shapes)):
        (FIXTURES / f"{name}.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
