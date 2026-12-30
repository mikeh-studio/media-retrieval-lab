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
from functools import lru_cache, partial
from hashlib import file_digest, sha256
from pathlib import Path

from local_preview.audio_media import registered_media_path
from local_preview.local_files import json_bytes, write_atomic

from .base import DiarizationResult, SpeakerSpan
from .voices import NAMING_VERSION, NamingError, line_labels, name_voices, voice_lines
from .wav import SAMPLE_RATE

logger = logging.getLogger(__name__)
LABELS_VERSION = 1
_ROOT = Path(__file__).resolve().parents[2]
# One model at a time: a run can need several gigabytes of memory.
_RUN_LOCK = threading.Lock()
_LOCKS_GUARD = threading.Lock()
_EPISODE_LOCKS = {}
_DECODE_SECONDS = 600


class SpeakerLabelsError(RuntimeError):
    """The voices in an episode could not be separated."""


def enabled():
    """Return whether speaker labels are switched on."""
    return os.environ.get("YT_RAG_SPEAKER_LABELS", "0") == "1"


@lru_cache(maxsize=8)
def _hash_files(files):
    """Hash (path, size, modified time) rows, reading each version of a file once."""
    digest = sha256()
    for path, _, _ in files:
        with path.open("rb") as file:
            digest.update(file_digest(file, "sha256").digest())
    return digest.hexdigest()


def engine_id():
    """Identify the engine and model files that would separate voices now."""
    folder = _ROOT / os.environ.get("YT_RAG_SPEAKER_PYANNOTE_FOLDER", "")
    files = []
    if (folder / "config.yaml").is_file():
        # Downloads keep their own notes in hidden folders.
        files = sorted(
            path for path in folder.rglob("*")
            if path.is_file()
            and not any(part.startswith(".") for part in path.relative_to(folder).parts)
        )
    stats = [(path, path.stat()) for path in files]
    model = _hash_files(tuple((path, stat.st_size, stat.st_mtime_ns) for path, stat in stats))
    names = [path.relative_to(folder).as_posix() for path in files]
    return [os.environ.get("YT_RAG_SPEAKER_ENGINE", "pyannote"), names, model]


def _time_limit(wav):
    """Return the seconds one run may take. A CPU needs about as long as the audio."""
    raw = os.environ.get("YT_RAG_SPEAKER_TIMEOUT_MINUTES", "")
    if raw:
        if not (raw.isascii() and raw.isdigit() and int(raw) > 0):
            raise ValueError("YT_RAG_SPEAKER_TIMEOUT_MINUTES must be a positive number.")
        return int(raw) * 60
    return 600 + 3 * wav.stat().st_size / (2 * SAMPLE_RATE)


def _run_worker(python, args, folder, limit):
    """Run `local_preview.speakers.run`, which ends and removes its folder with the app."""
    # The process watches this pipe, and the app closes it however it stops.
    theirs, ours = os.pipe()
    try:
        done = subprocess.run(
            [python, "-m", "local_preview.speakers.run", *map(str, args)],
            cwd=_ROOT, capture_output=True, text=True, stdin=theirs, timeout=limit,
            env={**os.environ, "YT_RAG_SPEAKER_RUN_FOLDER": str(folder)},
        )
    except subprocess.TimeoutExpired as exc:
        raise SpeakerLabelsError(
            f"Speaker labels failed: separating the voices took over {limit / 60:.0f} minutes."
        ) from exc
    finally:
        os.close(theirs)
        os.close(ours)
    if done.returncode:
        logger.error("Speaker separation failed:\n%s", done.stderr)
        reason = (done.stderr.strip().splitlines() or ["The process stopped."])[-1]
        raise SpeakerLabelsError(f"Speaker labels failed: {reason[:300]}")


def _decode(audio, wav):
    """Convert the audio in the app's own Python, which has the decoder."""
    args = ["--decode", "--audio", audio, "--out", wav]
    _run_worker(sys.executable, args, wav.parent, _DECODE_SECONDS)


def separate(audio):
    """Run the speaker engine on one audio file in a separate process."""
    with tempfile.TemporaryDirectory(prefix="yt-rag-speakers-") as directory:
        folder = Path(directory)
        wav, out = folder / "audio.wav", folder / "speakers.json"
        try:
            _decode(audio, wav)
            python = os.environ.get("YT_RAG_SPEAKER_PYTHON") or sys.executable
            _run_worker(python, ["--audio", wav, "--out", out], folder, _time_limit(wav))
            data = json.loads(out.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SpeakerLabelsError(f"Speaker labels failed: {exc}") from exc
    return DiarizationResult(**{**data, "spans": [SpeakerSpan(**row) for row in data["spans"]]})


def _usable_names(names, spans):
    """Return saved names, or None when there are none or the entry is damaged."""
    voices = {str(span.speaker) for span in spans}
    if isinstance(names, dict) and names.keys() <= voices and all(
        isinstance(name, str) and name.strip() for name in names.values()
    ):
        return names
    return None


def _episode_lock(path):
    """Return the lock for one episode, so that its voices are named once at a time."""
    with _LOCKS_GUARD:
        return _EPISODE_LOCKS.setdefault(path, threading.Lock())


class EpisodeSpeakers:
    """Label one episode's transcript lines, reusing saved voices and names."""

    def __init__(self, *, audio, audio_sha256, words_path, run=separate):
        self.audio = audio
        self.words_path = words_path
        self.saved_path = words_path.with_name("speakers.json")
        self.run = run
        # Read once, so the cache key describes the timings that are used.
        self.words = words_path.read_bytes()
        self.voices_id = {
            "version": LABELS_VERSION, "audio_sha256": audio_sha256, "engine_id": engine_id(),
        }

    @property
    def key(self):
        """Identify labelled results in the key-areas cache."""
        parts = [NAMING_VERSION, self.voices_id, sha256(self.words).hexdigest()]
        return f"speakers:{sha256(json_bytes(parts)).hexdigest()}"

    def _load(self):
        try:
            saved = json.loads(self.saved_path.read_bytes())
        except (FileNotFoundError, ValueError):
            return None
        same = all(saved.get(name) == value for name, value in self.voices_id.items())
        return saved if same else None

    def _check_audio(self):
        try:
            with self.audio.open("rb") as file:
                same = file_digest(file, "sha256").hexdigest() == self.voices_id["audio_sha256"]
        except FileNotFoundError:
            same = False
        if not same:
            raise SpeakerLabelsError(
                "Speaker labels failed: the saved audio has changed. Try again."
            )

    def _voices(self):
        with _RUN_LOCK:
            saved = self._load()
            if saved is None:
                # The episode can be imported again before or while the voices are separated.
                self._check_audio()
                result = self.run(self.audio)
                self._check_audio()
                saved = {**self.voices_id, **asdict(result), "names": {}}
                write_atomic(self.saved_path, json_bytes(saved))
        return saved

    def line_labels(self, segments, *, title, show, llm, provider, model):
        """Return a LineLabel for each transcript line."""
        saved = self._voices()
        spans = [SpeakerSpan(**row) for row in saved["spans"]]
        try:
            words = json.loads(self.words)
            if words["version"] != 1:
                raise ValueError("Unknown word timing version.")
            lines, rows = voice_lines(segments, words["segments"], spans)
        except (KeyError, TypeError, ValueError) as exc:
            raise SpeakerLabelsError(
                "Speaker labels failed: the word timings do not match the transcript. "
                "Import the episode again, or switch speaker labels off."
            ) from exc
        name_key = sha256(
            json_bytes([NAMING_VERSION, provider, model, title, show, rows])
        ).hexdigest()
        with _episode_lock(self.saved_path):
            names = _usable_names((self._load() or saved)["names"].get(name_key), spans)
            if names is None:
                ask = partial(llm, provider=provider, model=model, max_tokens=4000, temperature=0)
                try:
                    found, _ = name_voices(lines, rows, title, show, ask)
                except NamingError as exc:
                    raise SpeakerLabelsError(f"Speaker labels failed: {exc} Try again.") from exc
                names = {str(voice): name for voice, name in found.items()}
                with _RUN_LOCK:
                    # Leave the file alone if it now belongs to other audio.
                    if saved := self._load():
                        saved["names"][name_key] = names
                        write_atomic(self.saved_path, json_bytes(saved))
        return line_labels(rows, {int(voice): name for voice, name in names.items()})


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
