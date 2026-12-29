"""Speaker separation contract and lazy engine selection.

Engines say "the same voice spoke here and here". They never say who it is:
speakers are numbered per episode, in the order they first talk.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

# "mps" is the GPU on Apple silicon, several times faster than the CPU.
DEVICES = ("cpu", "mps", "cuda")


@dataclass(frozen=True)
class SpeakerSpan:
    start: float
    end: float
    speaker: int


@dataclass
class DiarizationResult:
    spans: list[SpeakerSpan]
    duration: float
    engine: str
    model: str


class DiarizationEngine(Protocol):
    def diarize(self, path: Path, num_speakers: int | None = None) -> DiarizationResult:
        """Separate the voices in a 16 kHz mono 16-bit WAV file."""


def number_speakers(rows):
    """Turn (start, end, engine label) rows into spans numbered 1, 2, ... by first turn."""
    numbers = {}
    spans = []
    for start, end, label in sorted(rows, key=lambda row: (row[0], row[1])):
        if end > start:
            speaker = numbers.setdefault(label, len(numbers) + 1)
            spans.append(SpeakerSpan(float(start), float(end), speaker))
    return spans


def _cpu_threads():
    raw = os.environ.get("YT_RAG_SPEAKER_CPU_THREADS", "4")
    if not (raw.isascii() and raw.isdigit() and int(raw) > 0):
        raise ValueError("YT_RAG_SPEAKER_CPU_THREADS must be a positive number.")
    return int(raw)


def get_engine(name=None):
    """Construct the selected adapter without importing optional packages."""
    name = os.environ.get("YT_RAG_SPEAKER_ENGINE", "pyannote") if name is None else name
    if name != "pyannote":
        raise ValueError("Speaker engine must be pyannote.")
    device = os.environ.get("YT_RAG_SPEAKER_DEVICE", "cpu")
    if device not in DEVICES:
        raise ValueError("YT_RAG_SPEAKER_DEVICE must be cpu, mps or cuda.")
    from .pyannote_engine import PyannoteEngine

    return PyannoteEngine(
        pipeline_folder=os.environ.get("YT_RAG_SPEAKER_PYANNOTE_FOLDER", ""),
        cpu_threads=_cpu_threads(),
        device=device,
    )
