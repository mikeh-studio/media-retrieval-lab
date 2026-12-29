"""Optional speaker labels for key areas, saved with each episode.

Off unless ``YT_RAG_SPEAKER_LABELS=1``. Only episodes with saved audio and word
timings can be labelled, so YouTube captions stay as they are.
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
from dataclasses import asdict
from functools import partial
from hashlib import sha256
from pathlib import Path

from local_preview.audio_media import registered_media_path
from local_preview.local_files import json_bytes, write_atomic
from local_preview.transcript_lines import fingerprint_lines

from .base import DiarizationResult, SpeakerSpan
from .voices import NAMING_VERSION, NamingError, name_voices, render, voice_lines
from .wav import SAMPLE_RATE, decode_wav

logger = logging.getLogger(__name__)
LABELS_VERSION = 1
_ROOT = Path(__file__).resolve().parents[2]
# One model at a time: a run can need several gigabytes of memory.
_RUN_LOCK = threading.Lock()


class SpeakerLabelsError(RuntimeError):
    """The voices in an episode could not be separated."""


def enabled():
    """Return whether speaker labels are switched on."""
    return os.environ.get("YT_RAG_SPEAKER_LABELS", "0") == "1"


def separate(audio):
    """Run the speaker engine on one audio file in a separate process."""
    with tempfile.TemporaryDirectory(prefix="speakers-") as directory:
        wav, out = Path(directory) / "audio.wav", Path(directory) / "speakers.json"
        try:
            decode_wav(audio, wav, SAMPLE_RATE)
            done = subprocess.run(
                [
                    os.environ.get("YT_RAG_SPEAKER_PYTHON") or sys.executable,
                    "-m", "local_preview.speakers.run", "--audio", str(wav), "--out", str(out),
                ],
                cwd=_ROOT, capture_output=True, text=True, stdin=subprocess.DEVNULL,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise SpeakerLabelsError(f"Speaker labels failed: {exc}") from exc
        if done.returncode:
            logger.error("Speaker separation failed:\n%s", done.stderr)
            reason = (done.stderr.strip().splitlines() or ["The process stopped."])[-1]
            raise SpeakerLabelsError(f"Speaker labels failed: {reason[:300]}")
        data = json.loads(out.read_text(encoding="utf-8"))
    return DiarizationResult(**{**data, "spans": [SpeakerSpan(**row) for row in data["spans"]]})


class EpisodeSpeakers:
    """Label one episode's transcript lines, reusing saved voices and names."""

    def __init__(self, *, audio, audio_sha256, words_path, run=separate):
        self.audio = audio
        self.audio_sha256 = audio_sha256
        self.words_path = words_path
        self.saved_path = words_path.with_name("speakers.json")
        self.run = run

    @property
    def key(self):
        """Identify labelled results in the key-areas cache."""
        return f"speakers:{LABELS_VERSION}:{NAMING_VERSION}:{self.audio_sha256}"

    def _load(self):
        try:
            saved = json.loads(self.saved_path.read_bytes())
        except (FileNotFoundError, ValueError):
            return None
        same = (saved.get("version"), saved.get("audio_sha256")) == (LABELS_VERSION, self.audio_sha256)
        return saved if same else None

    def _voices(self):
        with _RUN_LOCK:
            saved = self._load()
            if saved is None:
                result = self.run(self.audio)
                saved = {
                    "version": LABELS_VERSION, "audio_sha256": self.audio_sha256,
                    **asdict(result), "names": {},
                }
                write_atomic(self.saved_path, json_bytes(saved))
        return saved

    def line_labels(self, segments, *, title, show, llm, provider, model):
        """Return each transcript line with its speakers."""
        words = json.loads(self.words_path.read_bytes())["segments"]
        saved = self._voices()
        spans = [SpeakerSpan(**row) for row in saved["spans"]]
        try:
            lines, rows = voice_lines(segments, words, spans)
        except ValueError as exc:
            raise SpeakerLabelsError(
                "Speaker labels failed: the word timings do not match the transcript. "
                "Import the episode again, or switch speaker labels off."
            ) from exc
        identity = [NAMING_VERSION, provider, model, title, show, fingerprint_lines(lines)]
        name_key = sha256(json_bytes(identity)).hexdigest()
        names = saved["names"].get(name_key)
        if names is None:
            ask = partial(llm, provider=provider, model=model, max_tokens=4000, temperature=0)
            try:
                found, _ = name_voices(lines, rows, title, show, ask)
            except NamingError:
                logger.warning("Could not name the voices in %s", self.audio.stem, exc_info=True)
                return render(rows, {})
            names = {str(voice): name for voice, name in found.items()}
            with _RUN_LOCK:
                saved = self._load() or saved
                saved["names"][name_key] = names
                write_atomic(self.saved_path, json_bytes(saved))
        return render(rows, {int(voice): name for voice, name in names.items()})


def episode_speakers(library, source_id):
    """Return the labeller for an episode, or None when off or not possible."""
    if not enabled():
        return None
    audio = registered_media_path(library, source_id)
    if audio is None:
        return None
    digest = (library.videos[source_id]["source"].get("stt") or {}).get("audio_sha256")
    words = Path(library._video_record_path(source_id)).with_name("stt_words.json")
    if not digest or not words.is_file():
        return None
    return EpisodeSpeakers(audio=audio, audio_sha256=digest, words_path=words)
