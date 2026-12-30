"""Separate the voices in one audio file in its own process.

The app starts this instead of loading the model itself. The memory is returned
when it ends, and the offline setting does not reach the app's other models. It
also lets the speaker packages live in a separate Python environment.
"""

import argparse
import json
import os
import shutil
import sys
import threading
from dataclasses import asdict
from pathlib import Path

from .base import get_engine
from .wav import SAMPLE_RATE, decode_wav


def stop_with_parent(folder, stdin=0):
    """End this process and remove its files when the app that started it is gone.

    The app holds the other end of standard input open and never writes to it, so a
    read returns only when the app has stopped, however it stopped.
    """
    def watch():
        os.read(stdin, 1)
        shutil.rmtree(folder, ignore_errors=True)
        os._exit(1)

    threading.Thread(target=watch, name="stop-with-parent", daemon=True).start()


def main(argv=None, engine_factory=get_engine):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--audio", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--decode", action="store_true", help="only convert the audio to WAV")
    args = parser.parse_args(argv)
    try:
        if args.decode:
            decode_wav(args.audio, args.out, SAMPLE_RATE)
            return
        result = engine_factory().diarize(Path(args.audio))
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(str(exc))
    Path(args.out).write_text(json.dumps(asdict(result)), encoding="utf-8")


if __name__ == "__main__":
    # `labels.separate` makes a new folder for each run.
    if os.environ.get("YT_RAG_SPEAKER_RUN_FOLDER"):
        stop_with_parent(os.environ["YT_RAG_SPEAKER_RUN_FOLDER"])
    main()
