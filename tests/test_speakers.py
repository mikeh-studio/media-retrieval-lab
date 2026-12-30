"""Offline tests for speaker separation adapters and transcript alignment."""

import os
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from local_preview.speakers import fetch_pyannote
from local_preview.speakers.align import SpeakerTimeline, label_segments
from local_preview.speakers.base import DiarizationResult, SpeakerSpan, get_engine, number_speakers
from local_preview.speakers.fake_engine import FakeEngine


def _words(*rows):
    return {"words": [{"start": start, "end": end, "word": word} for start, end, word in rows]}


def test_speakers_are_numbered_by_first_turn():
    spans = number_speakers([(5, 6, "x"), (0, 2, "b"), (2, 2, "empty"), (3, 4, "b")])
    assert spans == [SpeakerSpan(0, 2, 1), SpeakerSpan(3, 4, 1), SpeakerSpan(5, 6, 2)]


def test_fake_engine_returns_its_result():
    result = DiarizationResult([SpeakerSpan(0, 1, 1)], 1, "fake", "fake")
    engine = FakeEngine(result)
    assert engine.diarize("a.wav", 2) is result
    assert engine.calls == [("a.wav", 2)]


def test_segment_splits_at_a_speaker_change():
    segments = [{"start": 0, "end": 4, "text": "How are you? Fine, thanks.", "id": 7}]
    words = [_words((0, 1, " How"), (1, 1.5, " are"), (1.5, 2, " you?"), (2.2, 3, " Fine,"), (3, 4, " thanks."))]
    rows = label_segments(segments, [SpeakerSpan(0, 2.1, 1), SpeakerSpan(2.1, 4, 2)], words)
    assert rows == [
        {"start": 0, "end": 2.2, "text": "How are you?", "speaker": 1, "id": 7},
        {"start": 2.2, "end": 4, "text": "Fine, thanks.", "speaker": 2, "id": 7},
    ]


def test_japanese_pieces_keep_every_character():
    segments = [{"start": 0, "end": 2, "text": "そうなんだ はい"}]
    words = [_words((0, 0.5, "そう"), (0.5, 1, "なんだ"), (1, 2, " はい"))]
    rows = label_segments(segments, [SpeakerSpan(0, 1, 1), SpeakerSpan(1, 2, 2)], words)
    assert [(row["text"], row["speaker"]) for row in rows] == [("そうなんだ", 1), ("はい", 2)]


def test_words_without_spaces_or_punctuation_still_cut_the_original_text():
    segments = [{"start": 0, "end": 4, "text": "How are you? Fine, thanks."}]
    words = [_words((0, 1, "How"), (1, 1.5, "are"), (1.5, 2, "you"), (2, 3, "Fine"), (3, 4, "thanks"))]
    spans = [SpeakerSpan(0, 2, 1), SpeakerSpan(2, 4, 2)]
    assert [row["text"] for row in label_segments(segments, spans, words)] == ["How are you?", "Fine, thanks."]
    # Other words are never swapped in. The line stays whole, with no speaker.
    for text in ("Something else", "How are you? Not fine, thanks.", "How are you? Fine, thanks. Bye."):
        segments[0]["text"] = text
        assert label_segments(segments, spans, words) == [{**segments[0], "speaker": None}]


def test_an_opening_mark_stays_with_its_word():
    segments = [{"start": 0, "end": 4, "text": "It cost $100. Really?"}]
    spans = [SpeakerSpan(0, 2, 1), SpeakerSpan(2, 4, 2)]
    words = [_words((0, 1, "It"), (1, 2, "cost"), (2, 3, "100"), (3, 4, "Really"))]
    assert [row["text"] for row in label_segments(segments, spans, words)] == ["It cost", "$100. Really?"]


def test_word_times_outside_the_segment_keep_pieces_in_order():
    segments = [{"start": 10, "end": 12, "text": "a b c"}]
    words = [_words((9, 9.6, "a"), (9.7, 10, " b"), (12.5, 13, " c"))]
    spans = [SpeakerSpan(9, 9.65, 1), SpeakerSpan(9.65, 12, 2), SpeakerSpan(12.4, 14, 1)]
    rows = label_segments(segments, spans, words)
    assert [(row["start"], row["end"]) for row in rows] == [(10, 10), (10, 12), (12, 12)]


def test_same_speaker_keeps_the_original_segment():
    segments = [{"start": 0, "end": 2, "text": "One  two"}]
    rows = label_segments(segments, [SpeakerSpan(0, 2, 1)], [_words((0, 1, "One"), (1, 2, " two"))])
    assert rows == [{"start": 0, "end": 2, "text": "One  two", "speaker": 1}]


def test_crosstalk_is_marked_unsure_and_brief_overlap_is_not():
    timeline = SpeakerTimeline([SpeakerSpan(0, 10, 1), SpeakerSpan(4, 6, 2)])
    assert timeline.label(4, 5) is None
    assert timeline.label(3.2, 4.2) == 1
    assert timeline.overlaps(3, 5) == {1: 2, 2: 1}
    assert timeline.covered(3, 5) == 2
    assert timeline.covered(9, 12) == 1


def test_words_beside_a_span_use_it_and_distant_words_stay_unsure():
    timeline = SpeakerTimeline([SpeakerSpan(1, 2, 1), SpeakerSpan(3, 4, 2)])
    assert timeline.label(2.1, 2.4) == 1
    assert timeline.label(2.7, 2.7) == 2
    assert timeline.label(8, 9) is None
    assert SpeakerTimeline([]).label(0, 1) is None


def test_long_early_span_is_found_behind_later_short_ones():
    spans = [SpeakerSpan(0, 100, 1), *(SpeakerSpan(t, t + 0.1, 2) for t in range(1, 50))]
    assert SpeakerTimeline(spans).label(80, 81) == 1


def test_segments_without_word_timings_get_one_label():
    segments = [{"start": 0, "end": 4, "text": "a"}, {"start": 4, "end": 8, "text": "b"}]
    rows = label_segments(segments, [SpeakerSpan(0, 3.5, 1), SpeakerSpan(3.5, 6, 1), SpeakerSpan(6, 8, 2)])
    assert [row["speaker"] for row in rows] == [1, None]


def test_mismatched_word_timings_are_rejected():
    with pytest.raises(ValueError, match="do not match"):
        label_segments([{"start": 0, "end": 1, "text": "a"}], [], [])


def _wav(path, rate=16000):
    with wave.open(str(path), "wb") as audio:
        audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        audio.writeframes(b"\x00\x40" * rate)
    return path


@pytest.fixture
def pyannote(monkeypatch, tmp_path):
    """Point the adapter at a stub pipeline folder and stub torch and pyannote modules."""
    folder = tmp_path / "community-1"
    folder.mkdir()
    (folder / "config.yaml").write_text("pipeline: {}")
    monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", str(folder))
    # Set through monkeypatch so the adapter's own changes are undone afterwards.
    monkeypatch.setenv("PYANNOTE_METRICS_ENABLED", "true")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    turns = [(SimpleNamespace(start=0.0, end=0.5), "_", "SPEAKER_01"),
             (SimpleNamespace(start=0.5, end=1.0), "_", "SPEAKER_00")]
    pipeline = Mock()
    pipeline.return_value.exclusive_speaker_diarization.itertracks.return_value = turns
    module = Mock()
    module.Pipeline.from_pretrained.return_value = pipeline
    monkeypatch.setitem(sys.modules, "torch", Mock(from_numpy=lambda samples: samples))
    monkeypatch.setitem(sys.modules, "pyannote", Mock(audio=module))
    monkeypatch.setitem(sys.modules, "pyannote.audio", module)
    return pipeline


def test_pyannote_adapter_maps_spans_and_stays_offline(pyannote, tmp_path):
    result = get_engine("pyannote").diarize(_wav(tmp_path / "a.wav"), 2)
    assert result.spans == [SpeakerSpan(0, 0.5, 1), SpeakerSpan(0.5, 1, 2)]
    assert (result.duration, result.engine, result.model) == (1.0, "pyannote", "community-1")
    assert pyannote.call_args.args[0]["waveform"].shape == (1, 16000)
    assert pyannote.call_args.kwargs == {"num_speakers": 2}
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "0"
    assert os.environ["HF_HUB_OFFLINE"] == "1"


def test_short_audio_is_retried_without_the_failing_cpu_backend(pyannote, monkeypatch, tmp_path):
    output, error = pyannote.return_value, RuntimeError("could not create a primitive")
    sys.modules["torch"].backends.mkldnn.flags.return_value = MagicMock()
    pyannote.side_effect = [error, output]
    assert len(get_engine().diarize(_wav(tmp_path / "a.wav")).spans) == 2
    sys.modules["torch"].backends.mkldnn.flags.assert_called_once_with(enabled=False)
    pyannote.side_effect = [RuntimeError("out of memory"), output]
    with pytest.raises(RuntimeError, match="out of memory"):
        get_engine().diarize(tmp_path / "a.wav")
    monkeypatch.setenv("YT_RAG_SPEAKER_DEVICE", "mps")
    pyannote.side_effect = [error, output]
    with pytest.raises(RuntimeError, match="primitive"):
        get_engine().diarize(tmp_path / "a.wav")


def test_pyannote_adapter_reports_setup_problems(pyannote, monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pyannote.audio", None)
    with pytest.raises(RuntimeError, match="Install pyannote"):
        get_engine("pyannote").diarize(_wav(tmp_path / "a.wav"))
    for folder in ("", str(tmp_path)):
        monkeypatch.setenv("YT_RAG_SPEAKER_PYANNOTE_FOLDER", folder)
        with pytest.raises(ValueError, match="downloaded pyannote pipeline"):
            get_engine("pyannote").diarize(tmp_path / "a.wav")


def test_pyannote_runs_on_the_chosen_device(pyannote, monkeypatch, tmp_path):
    torch = sys.modules["torch"]
    get_engine().diarize(_wav(tmp_path / "a.wav"))
    torch.device.assert_called_with("cpu")
    monkeypatch.setenv("YT_RAG_SPEAKER_DEVICE", "mps")
    get_engine().diarize(tmp_path / "a.wav")
    torch.device.assert_called_with("mps")
    pyannote.to.assert_called_with(torch.device.return_value)


def test_invalid_settings_are_rejected(monkeypatch):
    with pytest.raises(ValueError, match="Speaker engine"):
        get_engine("unknown")
    for name, values in (("CPU_THREADS", ("", "0", "-1", "nan")), ("DEVICE", ("", "gpu"))):
        with monkeypatch.context() as patch:
            for value in values:
                patch.setenv(f"YT_RAG_SPEAKER_{name}", value)
                with pytest.raises(ValueError, match=name):
                    get_engine()


def _hub(monkeypatch, download):
    gated, http = type("GatedRepoError", (Exception,), {}), type("HfHubHTTPError", (Exception,), {})
    errors = SimpleNamespace(GatedRepoError=gated, HfHubHTTPError=http)
    monkeypatch.setenv("HF_HUB_DISABLE_TELEMETRY", "0")
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=download, errors=errors))
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return errors


def test_download_helper_never_prints_the_token(monkeypatch, tmp_path, capsys):
    download = Mock()
    _hub(monkeypatch, download)
    fetch_pyannote.main(["--out", str(tmp_path)], ask=lambda prompt: " made-up-token ")
    folder = tmp_path / "speaker-diarization-community-1"
    download.assert_called_once_with(fetch_pyannote.REPO, local_dir=folder, token="made-up-token")
    assert os.environ["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert "made-up-token" not in capsys.readouterr().out


def test_download_helper_explains_refusals(monkeypatch, tmp_path):
    download = Mock()
    errors = _hub(monkeypatch, download)
    with pytest.raises(SystemExit, match="No token"):
        fetch_pyannote.main(["--out", str(tmp_path)], ask=lambda prompt: "")
    download.assert_not_called()
    for error, message in ((errors.GatedRepoError, "Accept the conditions"), (errors.HfHubHTTPError, "refused")):
        download.side_effect = error()
        with pytest.raises(SystemExit, match=message):
            fetch_pyannote.main(["--out", str(tmp_path)], ask=lambda prompt: "made-up-token")
