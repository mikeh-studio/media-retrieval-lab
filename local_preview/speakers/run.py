"""Separate the voices in one WAV file in its own process.

The app starts this instead of loading the model itself. The memory is returned
when it ends, and the offline setting does not reach the app's other models. It
also lets the speaker packages live in a separate Python environment.
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

from .base import get_engine


def main(argv=None, engine_factory=get_engine):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        result = engine_factory().diarize(Path(args.audio))
    except (RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
    Path(args.out).write_text(json.dumps(asdict(result)), encoding="utf-8")


if __name__ == "__main__":
    main()
