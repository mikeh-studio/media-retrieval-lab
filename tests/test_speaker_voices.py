"""Offline tests for voice labels and evidence-checked names. All dialogue is made up."""

import json

import pytest

from local_preview.speakers.base import SpeakerSpan
from local_preview.speakers.voices import (
    NamingError, accept, hide_voice_numbers, name_voices, render, voice_lines,
)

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


@pytest.mark.parametrize("kind, line, quote, start", [
    ("introduction", 1, "today we have ada moss", 0),
    ("addressed", 3, "Ada, how was the harbor project?", 20),
])
def test_a_name_needs_a_quote_this_voice_answers(episode, kind, line, quote, start):
    names, checked = _accept(episode, _voice(2, "Ada Moss", kind, line, quote))
    assert names == {2: "Ada Moss"}
    assert checked[2]["evidence"][0]["start"] == start


def test_facts_need_two_lines_from_the_voice_itself(episode):
    item = _voice(2, "Ada Moss", "fact", 4, "I built the first crane")
    assert _accept(episode, item)[1][2]["problems"] == ["one fact is not enough"]
    item["evidence"].append({"kind": "fact", "line": 2, "quote": "Thanks for having me"})
    assert _accept(episode, item)[0] == {2: "Ada Moss"}


def test_a_list_of_guests_does_not_show_which_voice_is_whose():
    texts = ["With us are Ada Moss and Bea Finch.", "Hello.", "Hi.", "Bea, you first.", "Sure."]
    rows = [[(voice, text)] for voice, text in zip([1, 2, 3, 1, 3], texts)]
    lines = [{"line": n, "start": n, "end": n + 1, "text": t} for n, t in enumerate(texts, 1)]
    ada = _voice(2, "Ada Moss", quote="With us are Ada Moss")
    bea = _voice(3, "Bea Finch", quote="and Bea Finch")
    names, checked = accept({"voices": [ada, bea]}, lines, rows, "", None)
    assert names == {}
    assert checked[2]["problems"][0] == "line 1 names several people"
    bea["evidence"].append({"kind": "addressed", "line": 4, "quote": "Bea, you first"})
    assert accept({"voices": [ada, bea]}, lines, rows, "", None)[0] == {3: "Bea Finch"}


def test_a_voice_can_say_its_own_name():
    texts = ["I'm Ada Moss, and this is Quay Talk.", "Hello."]
    rows = [[(1, texts[0])], [(2, texts[1])]]
    lines = [{"line": n, "start": n, "end": n + 1, "text": t} for n, t in enumerate(texts, 1)]
    right = _voice(1, "Ada Moss", "self", 1, "I'm Ada Moss")
    wrong = _voice(2, "Ada Moss", "self", 1, "I'm Ada Moss")
    assert accept({"voices": [right]}, lines, rows, "", None)[0] == {1: "Ada Moss"}
    assert accept({"voices": [wrong]}, lines, rows, "", None)[0] == {}


def test_voice_numbers_never_reach_the_finished_text():
    assert hide_voice_numbers("Voice 2 disagrees. Later Voice 10 agrees.", "en") == (
        "A speaker disagrees. Later a speaker agrees."
    )
    assert hide_voice_numbers("Voice 2が話す。", "ja") == "話者が話す。"
    assert hide_voice_numbers("She won The Voice 2024.", "en") == "She won The Voice 2024."


@pytest.mark.parametrize("item, problem", [
    (_voice(2, "Ada Moss", quote="Today we have Ada Stone"), "quote not found in one voice at line 1"),
    (_voice(2, "Ada Moss", line=99), "bad line or quote"),
    (_voice(1, "Ada Moss", "fact", 4, "I built the first crane"), "line 4 is not this voice"),
    (_voice(1, "Ada Moss"), "line 1 is not said by another voice"),
    (_voice(2, "Ada Moss", "addressed", 5, "Great"), "line 5 does not say the name"),
    (_voice(2, "Ada Moss", "rumour"), "unknown kind of evidence"),
    (_voice(2, "Bea Finch"), "name not in title or transcript"),
    (_voice(2, "Ada Moss", strength="weak"), "weak"),
])
def test_unproven_names_are_refused(episode, item, problem):
    names, checked = _accept(episode, item)
    assert names == {}
    assert problem in checked[item["voice"]]["problems"]


def test_two_voices_cannot_share_a_name(episode):
    first = _voice(1, "Ada", "fact", 1, "Welcome back")
    first["evidence"].append({"kind": "fact", "line": 3, "quote": "how was the harbor project"})
    names, checked = _accept(episode, first, _voice(2, "Ada Moss"))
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
    with pytest.raises(NamingError, match="invalid JSON"):
        name_voices(*episode, "A harbor story", "Quay Talk", lambda **_: {"text": "no"})
