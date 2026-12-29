"""Offline tests for voice labels and evidence-checked names. All dialogue is made up."""

import json

import pytest

from local_preview.speakers.base import SpeakerSpan
from local_preview.speakers.voices import accept, name_voices, render, voice_lines

TEXTS = [
    "Welcome back. Today we have Ada Moss.",
    "Thanks for having me.",
    "Ada, how was the harbor project?",
    "I built the first crane myself.",
    "Great. Same here.",
]
SPANS = [
    SpeakerSpan(0, 10, 1), SpeakerSpan(10, 20, 2), SpeakerSpan(20, 30, 1),
    SpeakerSpan(30, 40, 2), SpeakerSpan(40, 44, 1), SpeakerSpan(44, 50, 2),
]


@pytest.fixture
def episode():
    segments = [
        {"start": index * 10, "end": index * 10 + 10, "text": text}
        for index, text in enumerate(TEXTS)
    ]
    words = [{"words": []} for _ in TEXTS[:-1]]
    words.append({"words": [
        {"start": 40, "end": 43, "word": " Great."},
        {"start": 45, "end": 47, "word": " Same"},
        {"start": 47, "end": 49, "word": " here."},
    ]})
    return voice_lines(segments, words, SPANS)


def _voice(voice, name, kind="introduction", line=1, quote="Today we have Ada Moss", strength="strong"):
    return {
        "voice": voice, "name": name, "strength": strength,
        "evidence": [{"kind": kind, "line": line, "quote": quote}],
    }


def _accept(episode, *voices):
    return accept({"voices": list(voices)}, *episode, "A harbor story", "Quay Talk")


def test_lines_keep_their_text_and_show_each_voice(episode):
    lines, rows = episode
    assert [line["text"] for line in lines] == TEXTS
    assert rows[4] == [(1, "Great."), (2, "Same here.")]
    shown = render([*rows, [(None, "Mm.")]], {2: "Ada Moss"})
    assert shown[1] == "Ada Moss: Thanks for having me."
    assert shown[4] == "Voice 1: Great. / Ada Moss: Same here."
    assert shown[5] == "?: Mm."


def test_mismatched_word_timings_are_rejected():
    with pytest.raises(ValueError, match="do not match"):
        voice_lines([{"start": 0, "end": 1, "text": "Hello."}], [], [])


def test_quoted_evidence_gives_a_name_with_its_time(episode):
    names, checked = _accept(episode, _voice(2, "Ada Moss", "fact", 4, "i built the first crane"))
    assert names == {2: "Ada Moss"}
    assert checked[2]["evidence"][0]["start"] == 30


@pytest.mark.parametrize("item, problem", [
    (_voice(2, "Ada Moss", quote="Today we have Ada Stone"), "quote not found at line 1"),
    (_voice(2, "Ada Moss", line=99), "bad line or quote"),
    (_voice(1, "Ada Moss", "fact", 4, "I built the first crane"), "line 4 is not this voice"),
    (_voice(2, "Bea Finch"), "name not in title or transcript"),
    (_voice(2, "Ada Moss", strength="weak"), "weak"),
])
def test_unproven_names_are_refused(episode, item, problem):
    names, checked = _accept(episode, item)
    assert names == {}
    assert problem in checked[item["voice"]]["problems"]


def test_two_voices_cannot_share_a_name(episode):
    names, checked = _accept(episode, _voice(1, "Ada"), _voice(2, "Ada Moss"))
    assert names == {}
    assert checked[1]["problems"] == ["same name as voice 2"]


def test_unknown_and_unnamed_voices_are_ignored(episode):
    assert _accept(episode, _voice(9, "Ada Moss"), _voice(1, None)) == ({}, {})


def test_naming_shows_the_labelled_transcript_and_retries_bad_json(episode):
    replies = ["not json", json.dumps({"voices": [_voice(2, "Ada Moss")]})]
    messages = []

    def llm(*, system_prompt, user_message):
        messages.append(user_message)
        return {"text": replies.pop(0)}

    names, _, retries, _ = name_voices(*episode, "A harbor story", "Quay Talk", llm)
    assert (names, retries) == ({2: "Ada Moss"}, 1)
    assert "[0002] Voice 2: Thanks for having me." in messages[0]
    with pytest.raises(RuntimeError, match="invalid JSON"):
        name_voices(*episode, "A harbor story", "Quay Talk", lambda **_: {"text": "no"})
