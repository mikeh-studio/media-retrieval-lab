"""Offline tests for the speaker-label option. All dialogue is made up."""

import json
import sys
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from local_preview import key_areas
from local_preview.speakers import labels, run
from local_preview.speakers.base import DiarizationResult, SpeakerSpan
from local_preview.speakers.fake_engine import FakeEngine
from local_preview.speakers.wav import SAMPLE_RATE, decode_wav, read_wav

SOURCE_ID = "file_0123456789abcdef"
TEXTS = ["Today we have Ada Moss.", "Thanks for having me.", "How is the harbor?", "Busy."]
SEGMENTS = [
    {"start": index * 10, "end": index * 10 + 10, "text": text} for index, text in enumerate(TEXTS)
]
RESULT = DiarizationResult(
    [SpeakerSpan(index * 10, index * 10 + 10, index % 2 + 1) for index in range(4)],
    40, "fake", "fixture",
)
NAMES = {"voices": [{
    "voice": 2, "name": "Ada Moss", "strength": "strong",
    "evidence": [{"kind": "introduction", "line": 1, "quote": "Today we have Ada Moss"}],
}]}
DRAFT = {"overview": {"tldr": "Voice 1 talks to Ada Moss."}, "sections": [{
    "title": "The harbor", "summary": "Voice 1 asks. Ada answers.", "start_line": 1, "end_line": 4,
    "key_points": [{
        "text": "Voice 1 asks and Ada Moss says it is busy.", "evidence_lines": [4],
        "speakers": ["Ada Moss", "Voice 1"],
    }],
}]}


@pytest.fixture
def library(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_SPEAKER_LABELS", "1")
    media = tmp_path / "media" / f"{SOURCE_ID}.mp3"
    record = tmp_path / "videos" / SOURCE_ID / "record.json"
    media.parent.mkdir()
    record.parent.mkdir(parents=True)
    media.write_bytes(b"audio")
    words = {"version": 1, "segments": [{**row, "words": []} for row in SEGMENTS]}
    record.with_name("stt_words.json").write_text(json.dumps(words))
    source = {
        "platform": "local_audio", "local_media_path": f"media/{media.name}",
        "stt": {"audio_sha256": "a" * 64},
    }
    return SimpleNamespace(
        data_dir=tmp_path, videos={SOURCE_ID: {"source": source}},
        _video_record_path=lambda source_id: str(record),
    )


class LLM:
    """Answer the naming prompt with names and every other prompt with a draft."""

    def __init__(self, names=NAMES):
        self.names = names
        self.naming = self.drafts = 0
        self.message = ""

    def __call__(self, *, system_prompt, user_message, **_):
        if "split by voice" in system_prompt:
            self.naming += 1
            return {"text": json.dumps(self.names)}
        self.drafts += 1
        self.message = user_message
        return {"text": json.dumps(DRAFT)}


def _speakers(library, engine_run=lambda audio: RESULT):
    speakers = labels.episode_speakers(library, SOURCE_ID)
    speakers.run = engine_run
    return speakers


def _generate(tmp_path, llm, speakers, **options):
    return key_areas.cached_key_areas(SEGMENTS, **{
        "cache_dir": tmp_path / "cache", "language": "en", "provider": "codex_cli",
        "model": "fixture", "participants": [], "llm": llm, "speakers": speakers,
        "source_meta": {"source_id": SOURCE_ID, "title": "Harbor"}, **options,
    })


def test_labels_are_off_unless_switched_on_and_need_audio_and_word_times(library, monkeypatch):
    speakers = labels.episode_speakers(library, SOURCE_ID)
    assert speakers.audio.name == f"{SOURCE_ID}.mp3"
    monkeypatch.delenv("YT_RAG_SPEAKER_LABELS")
    assert labels.episode_speakers(library, SOURCE_ID) is None
    monkeypatch.setenv("YT_RAG_SPEAKER_LABELS", "1")
    speakers.words_path.unlink()
    assert labels.episode_speakers(library, SOURCE_ID) is None
    library.videos[SOURCE_ID]["source"] = {"platform": "youtube"}
    assert labels.episode_speakers(library, SOURCE_ID) is None


def test_labelled_summary_names_people_and_hides_voice_numbers(library, tmp_path):
    llm = LLM()
    result = _generate(tmp_path, llm, _speakers(library))
    assert "0:10 Ada Moss: Thanks for having me." in llm.message
    assert "0:20 Voice 1: How is the harbor?" in llm.message
    section = result["sections"][0]
    assert result["overview"]["tldr"] == "A speaker talks to Ada Moss."
    assert section["summary"] == "A speaker asks. Ada answers."
    assert section["key_points"][0]["text"] == "A speaker asks and Ada Moss says it is busy."
    # The cited line does not say the name. Its label does.
    assert section["key_points"][0]["speakers"] == ["Ada Moss"]


def test_switching_labels_on_does_not_reuse_an_unlabelled_summary(library, tmp_path):
    llm = LLM()
    _generate(tmp_path, llm, None)
    _generate(tmp_path, llm, _speakers(library))
    assert llm.drafts == 2
    assert _generate(tmp_path, llm, None)["cached"] and _generate(
        tmp_path, llm, _speakers(library)
    )["cached"]


def test_voices_and_names_are_saved_and_reused(library, tmp_path):
    runs, llm = [], LLM()

    def engine_run(audio):
        runs.append(audio)
        return RESULT

    _generate(tmp_path, llm, _speakers(library, engine_run))
    _generate(tmp_path, llm, _speakers(library, engine_run), language="ja")
    assert (len(runs), llm.naming) == (1, 2)
    # New audio under the same source starts again.
    library.videos[SOURCE_ID]["source"]["stt"]["audio_sha256"] = "b" * 64
    _generate(tmp_path, llm, _speakers(library, engine_run))
    assert (len(runs), llm.naming) == (2, 4)


def test_unusable_names_leave_voices_unnamed_and_are_asked_again(library, tmp_path):
    llm = LLM(names="nonsense")
    _generate(tmp_path, llm, _speakers(library))
    assert llm.naming == 3 and "Voice 2: Thanks" in llm.message
    saved = json.loads(labels.episode_speakers(library, SOURCE_ID).saved_path.read_text())
    assert saved["names"] == {}


def test_word_timings_from_another_transcript_are_reported(library, tmp_path):
    speakers = _speakers(library)
    speakers.words_path.write_text(json.dumps({"segments": []}))
    llm = LLM()
    with pytest.raises(key_areas.KeyAreasGenerationError, match="Import the episode again"):
        _generate(tmp_path, llm, speakers)
    assert llm.naming == llm.drafts == 0


def test_a_failed_run_is_reported_and_not_cached(library, tmp_path):
    def broken(audio):
        raise labels.SpeakerLabelsError("Speaker labels failed: no model")

    llm = LLM()
    with pytest.raises(key_areas.KeyAreasGenerationError, match="no model"):
        _generate(tmp_path, llm, _speakers(library, broken))
    assert llm.drafts == 0
    assert _generate(tmp_path, llm, _speakers(library))["cached"] is False


def test_the_engine_runs_in_its_own_process(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, "decode_wav", lambda source, out, rate: out.write_bytes(b""))
    monkeypatch.delenv("YT_RAG_SPEAKER_PYTHON", raising=False)
    monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", str(tmp_path / "missing"))
    with pytest.raises(labels.SpeakerLabelsError, match="downloaded pyannote pipeline"):
        labels.separate(tmp_path / "episode.mp3")

    stand_in = tmp_path / "python"
    stand_in.write_text(
        f"#!{sys.executable}\nimport json, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "json.dump({'spans': [{'start': 0, 'end': 2, 'speaker': 1}], 'duration': 2,"
        " 'engine': 'x', 'model': 'y'}, open(out, 'w'))\n"
    )
    stand_in.chmod(0o755)
    monkeypatch.setenv("YT_RAG_SPEAKER_PYTHON", str(stand_in))
    assert labels.separate(tmp_path / "episode.mp3").spans == [SpeakerSpan(0, 2, 1)]


def test_the_process_writes_what_the_engine_returns(tmp_path):
    out = tmp_path / "out.json"
    run.main(["--audio", "x.wav", "--out", str(out)], engine_factory=lambda: FakeEngine(RESULT))
    assert json.loads(out.read_text())["spans"][1] == {"start": 10, "end": 20, "speaker": 2}


def test_episode_audio_becomes_mono_16_khz(tmp_path):
    pytest.importorskip("av")
    source, out = tmp_path / "stereo.wav", tmp_path / "mono.wav"
    tone = (np.sin(np.arange(44100) / 20) * 8000).astype("<i2")
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(44100)
        audio.writeframes(np.column_stack([tone, tone]).tobytes())
    decode_wav(source, out, SAMPLE_RATE)
    samples = read_wav(out, SAMPLE_RATE)
    assert abs(len(samples) - SAMPLE_RATE) < 50
    assert 0.2 < np.abs(samples).max() < 0.3
