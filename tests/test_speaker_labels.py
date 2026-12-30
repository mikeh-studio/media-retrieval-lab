"""Offline tests for the speaker-label option. All dialogue is made up."""

import json
import subprocess
import sys
import threading
import time
import wave
from hashlib import sha256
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
        "stt": {"audio_sha256": sha256(b"audio").hexdigest()},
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
    library.videos[SOURCE_ID]["source"]["stt"]["audio_sha256"] = sha256(b"new").hexdigest()
    with pytest.raises(key_areas.KeyAreasGenerationError, match="audio has changed"):
        _generate(tmp_path, llm, _speakers(library, engine_run))
    _speakers(library).audio.write_bytes(b"new")
    _generate(tmp_path, llm, _speakers(library, engine_run))
    assert (len(runs), llm.naming) == (2, 4)


def test_failed_naming_is_reported_and_the_next_request_recovers(library, tmp_path):
    llm = LLM(names="nonsense")
    with pytest.raises(key_areas.KeyAreasGenerationError, match="naming step"):
        _generate(tmp_path, llm, _speakers(library))
    assert (llm.naming, llm.drafts) == (3, 0)
    llm.names = NAMES
    assert not _generate(tmp_path, llm, _speakers(library))["cached"]
    assert (llm.naming, llm.drafts) == (5, 1) and "Ada Moss: Thanks" in llm.message


def test_valid_replies_without_names_are_a_result(library, tmp_path):
    llm = LLM(names={"voices": []})
    _generate(tmp_path, llm, _speakers(library))
    assert "Voice 2: Thanks" in llm.message
    assert _generate(tmp_path, llm, _speakers(library))["cached"] and llm.naming == 2


def test_everything_that_decides_the_names_is_in_the_cache_key(library, tmp_path, monkeypatch):
    runs, llm = [], LLM()

    def generate(**options):
        def engine_run(audio):
            runs.append(audio)
            return RESULT
        return _generate(tmp_path, llm, _speakers(library, engine_run), **options)["cached"]

    assert not generate() and generate()
    # A new title asks for names again, but keeps the voices.
    retitled = {"source_meta": {"source_id": SOURCE_ID, "title": "Harbor, part two"}}
    assert not generate(**retitled) and generate(**retitled)
    assert (len(runs), llm.naming) == (1, 4)
    # So do timings that move a word to the other voice.
    path = labels.episode_speakers(library, SOURCE_ID).words_path
    timed = json.loads(path.read_text())
    timed["segments"][3]["words"] = [{"start": 29.6, "end": 29.9, "word": " Busy."}]
    path.write_text(json.dumps(timed))
    assert not generate() and "0:30 Voice 1: Busy." in llm.message
    assert (len(runs), llm.naming) == (1, 6)
    # Another model separates the voices again.
    (tmp_path / "config.yaml").write_text("pipeline: {}")
    monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", str(tmp_path))
    assert not generate() and len(runs) == 2


def test_two_requests_at_once_get_the_same_names(library, tmp_path):
    replies = [NAMES, NAMES, {"voices": []}, {"voices": []}]
    shown = []

    def llm(*, system_prompt, user_message, **_):
        time.sleep(0.05)
        return {"text": json.dumps(replies.pop(0))}

    def label():
        shown.append(_speakers(library).line_labels(
            SEGMENTS, title="Harbor", show=None, llm=llm, provider="p", model="m",
        ))

    threads = [threading.Thread(target=label) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert shown[0] == shown[1] and shown[0][1].names == ("Ada Moss",) and len(replies) == 2


def test_the_same_settings_with_other_model_files_are_another_model(tmp_path, monkeypatch):
    ids = []
    for name, weights in (("a", b"one"), ("b", b"two"), ("c", b"one")):
        folder = tmp_path / name / "community-1"
        (folder / ".cache").mkdir(parents=True)
        (folder / "config.yaml").write_text("pipeline: {}")
        (folder / "model.bin").write_bytes(weights)
        (folder / ".cache" / "note").write_text(name)
        monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", str(folder))
        ids.append(labels.engine_id())
    assert ids[0] == ids[2] != ids[1]


def test_audio_replaced_during_a_run_is_not_saved_under_the_old_episode(library):
    def engine_run(audio):
        audio.write_bytes(b"new")
        return RESULT

    speakers = _speakers(library, engine_run)
    with pytest.raises(labels.SpeakerLabelsError, match="audio has changed"):
        speakers._voices()
    assert not speakers.saved_path.exists()


@pytest.mark.parametrize("damaged", [{"True": "Ada Moss"}, {"9": "Ada Moss"}, {"2": ""}, ["Ada"]])
def test_damaged_saved_names_are_asked_again(library, tmp_path, damaged):
    llm = LLM()
    _generate(tmp_path, llm, _speakers(library))
    path = _speakers(library).saved_path
    saved = json.loads(path.read_text())
    path.write_text(json.dumps({**saved, "names": {key: damaged for key in saved["names"]}}))
    _generate(tmp_path, llm, _speakers(library), language="ja")
    assert llm.naming == 4 and "Ada Moss: Thanks" in llm.message


def test_names_are_not_saved_over_a_newer_import(library):
    speakers = _speakers(library)
    newer = json.dumps({"audio_sha256": "newer"})

    def llm(**_):
        speakers.saved_path.write_text(newer)
        return {"text": json.dumps(NAMES)}

    speakers.line_labels(SEGMENTS, title="Harbor", show=None, llm=llm, provider="p", model="m")
    assert speakers.saved_path.read_text() == newer


def test_people_who_are_only_mentioned_get_no_credit():
    label = labels.line_labels([[(1, "I called Ada.")], [(2, "Hello.")]], {2: "Ada Moss"})
    assert key_areas._labelled_speakers(["Ada", "voice 1"], [1], label) == []
    assert key_areas._labelled_speakers(["Ada"], [1, 2], label) == ["Ada Moss"]


def test_part_of_a_name_that_fits_two_people_credits_neither():
    label = labels.line_labels([[(1, "Sure.")], [(2, "No.")]], {1: "Ada Moss", 2: "Ada Jones"})
    assert key_areas._labelled_speakers(["Ada"], [1, 2], label) == []
    assert key_areas._labelled_speakers(["ada jones", "Jones"], [1, 2], label) == ["Ada Jones"]


def _credit(line, speaker, text="It is busy."):
    """Return a draft with one good point and one that credits this speaker for this line."""
    section = DRAFT["sections"][0]
    points = [{"text": "She is glad to be here.", "evidence_lines": [2], "speakers": ["Ada Moss"]},
              {"text": text, "evidence_lines": [line], "speakers": [speaker]}]
    return {**DRAFT, "sections": [{**section, "key_points": points}]}


class DraftLLM(LLM):
    """Answer with these drafts in turn, repeating the last."""

    def __init__(self, *drafts):
        super().__init__()
        self.replies, self.messages, self.prompts = list(drafts), [], []

    def __call__(self, *, system_prompt, user_message, **options):
        if "split by voice" in system_prompt:
            return super().__call__(system_prompt=system_prompt, user_message=user_message)
        self.messages.append(user_message)
        self.prompts.append(system_prompt)
        return {"text": json.dumps(self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])}


def _points(result):
    return [(row["text"], row["speakers"]) for row in result["sections"][0]["key_points"]]


GOOD = ("She is glad to be here.", ["Ada Moss"])


def test_a_point_that_credits_another_voice_is_asked_for_again(library, tmp_path):
    llm = DraftLLM(_credit(3, "Ada", "Ada asks about it."), _credit(3, "", "A host asks about it."))
    result = _generate(tmp_path, llm, _speakers(library))
    assert _points(result) == [GOOD, ("A host asks about it.", [])]
    assert len(llm.messages) == 2 and '"wrong_speaker": "Ada Moss"' in llm.messages[1]
    assert "Ada asks about it." in llm.messages[1] and result["generation_details"]["retries"] == 1


def test_a_point_that_still_credits_another_voice_is_left_out(library, tmp_path):
    llm = DraftLLM(_credit(3, "Ada Moss", "Ada asks about it."))
    assert _points(_generate(tmp_path, llm, _speakers(library))) == [GOOD]
    assert len(llm.messages) == 2


@pytest.mark.parametrize("line, speaker", [(4, "Ada"), (1, "Ada Moss"), (3, "Bea Finch"), (99, "Ada Moss")])
def test_right_mentioned_and_unknown_people_are_not_asked_for_again(library, tmp_path, line, speaker):
    llm = DraftLLM(_credit(line, speaker))
    _generate(tmp_path, llm, _speakers(library))
    assert len(llm.messages) == 1


def test_long_episodes_check_credits_in_each_window(library, tmp_path, monkeypatch):
    monkeypatch.setattr(key_areas, "SINGLE_PASS_MAX_CHARS", 10)
    llm = DraftLLM(_credit(3, "Ada Moss", "Ada asks about it."))
    assert _points(_generate(tmp_path, llm, _speakers(library))) == [GOOD]
    # One window, its second try and the merge.
    assert len(llm.messages) == 3


def test_the_model_is_told_which_voices_have_names_only_with_labels(library, tmp_path):
    llm = DraftLLM(_credit(4, "Ada Moss"))
    _generate(tmp_path, llm, _speakers(library))
    _generate(tmp_path, llm, None)
    assert '"named_voices": ["Ada Moss"]' in llm.messages[0] and "named_voices" not in llm.messages[1]
    assert "Voice N" in llm.prompts[0] and "Most transcripts do not say" not in llm.prompts[0]
    assert "Voice N" not in llm.prompts[1] and "Most transcripts do not say" in llm.prompts[1]


def test_labels_off_leaves_a_transcripts_own_voice_labels_alone():
    lines = [{"text": "Voice 1: Yes."}]
    assert key_areas._speakers(["Voice 1"], [1], lines, [{"speaker_label": None}]) == ["Voice 1"]


def test_word_timings_from_another_transcript_are_reported(library, tmp_path):
    _speakers(library).words_path.write_text(json.dumps({"version": 1, "segments": []}))
    speakers, llm = _speakers(library), LLM()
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
    monkeypatch.setattr(labels, "_decode", lambda audio, wav: wav.write_bytes(b""))
    monkeypatch.delenv("YT_RAG_SPEAKER_PYTHON", raising=False)
    monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", str(tmp_path / "missing"))
    with pytest.raises(labels.SpeakerLabelsError, match="downloaded pyannote pipeline"):
        labels.separate(tmp_path / "episode.mp3")

    _stand_in(tmp_path, monkeypatch, (
        "import json, sys\n"
        "out = sys.argv[sys.argv.index('--out') + 1]\n"
        "json.dump({'spans': [{'start': 0, 'end': 2, 'speaker': 1}], 'duration': 2,"
        " 'engine': 'x', 'model': 'y'}, open(out, 'w'))\n"
    ))
    assert labels.separate(tmp_path / "episode.mp3").spans == [SpeakerSpan(0, 2, 1)]


def _stand_in(tmp_path, monkeypatch, body):
    script = tmp_path / "stand-in"
    script.write_text(f"#!{sys.executable}\n{body}")
    script.chmod(0o755)
    monkeypatch.setenv("YT_RAG_SPEAKER_PYTHON", str(script))


def test_a_run_that_takes_too_long_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(labels, "_decode", lambda audio, wav: wav.write_bytes(b""))
    monkeypatch.setattr(labels, "_time_limit", lambda wav: 0.5)
    monkeypatch.setattr(labels.tempfile, "tempdir", str(tmp_path))
    _stand_in(tmp_path, monkeypatch, "import time\ntime.sleep(60)\n")
    started = time.monotonic()
    with pytest.raises(labels.SpeakerLabelsError, match="took over"):
        labels.separate(tmp_path / "episode.mp3")
    assert time.monotonic() - started < 20
    assert not list(tmp_path.glob("yt-rag-speakers-*"))


def test_the_time_limit_follows_the_audio_unless_set(tmp_path, monkeypatch):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"\0" * SAMPLE_RATE * 2 * 60)
    monkeypatch.delenv("YT_RAG_SPEAKER_TIMEOUT_MINUTES", raising=False)
    assert labels._time_limit(wav) == 600 + 180
    monkeypatch.setenv("YT_RAG_SPEAKER_TIMEOUT_MINUTES", "5")
    assert labels._time_limit(wav) == 300
    for value in ("0", "-1", "soon"):
        monkeypatch.setenv("YT_RAG_SPEAKER_TIMEOUT_MINUTES", value)
        with pytest.raises(ValueError, match="TIMEOUT_MINUTES"):
            labels._time_limit(wav)


@pytest.mark.skipif(sys.platform == "win32", reason="Sends SIGKILL")
def test_the_process_and_its_audio_go_when_the_app_is_killed(tmp_path):
    folder = tmp_path / "run"
    folder.mkdir()
    (folder / "audio.wav").write_bytes(b"audio")
    worker = (
        "import os, time; from local_preview.speakers.run import stop_with_parent;"
        f"stop_with_parent({str(folder)!r}); print(os.getpid(), flush=True); time.sleep(60)"
    )
    app = subprocess.Popen([sys.executable, "-c", (
        "import os, subprocess, sys, time\ntheirs, ours = os.pipe()\n"
        f"subprocess.Popen([sys.executable, '-c', {worker!r}], stdin=theirs)\ntime.sleep(60)"
    )], stdout=subprocess.PIPE, text=True, cwd=labels._ROOT)
    try:
        assert int(app.stdout.readline()) and folder.exists()
    finally:
        app.kill()
    # The worker holds this pipe too, so it closes only once both have gone.
    assert app.stdout.read() == ""
    app.wait()
    assert not folder.exists()


def test_audio_is_converted_in_a_process_too(tmp_path):
    pytest.importorskip("av")
    source, out = tmp_path / "a.wav", tmp_path / "b.wav"
    with wave.open(str(source), "wb") as audio:
        audio.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * 8000)
    labels._decode(source, out)
    assert abs(len(read_wav(out, SAMPLE_RATE)) - SAMPLE_RATE) < 50
    with pytest.raises(labels.SpeakerLabelsError):
        labels._decode(tmp_path / "missing.mp3", out)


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


def test_episode_audio_cannot_point_to_another_file(tmp_path):
    pytest.importorskip("av")
    with wave.open(str(tmp_path / "other.wav"), "wb") as audio:
        audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        audio.writeframes(b"\0\0" * SAMPLE_RATE)
    playlist = tmp_path / "episode.mp3"
    playlist.write_text("ffconcat version 1.0\nfile 'other.wav'\n")
    with pytest.raises((OSError, ValueError)):
        decode_wav(playlist, tmp_path / "out.wav", SAMPLE_RATE)
