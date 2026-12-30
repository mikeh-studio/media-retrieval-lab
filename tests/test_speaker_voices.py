"""Offline tests for voice labels and evidence-checked names. All dialogue is made up."""

import json

import pytest

from local_preview.speakers.base import SpeakerSpan
from local_preview.speakers.voices import (
    NamingError, agree, check_reply, hide_voice_numbers, line_labels, name_voices, render, voice_lines,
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
    words = [{**segment, "words": []} for segment in segments[:-1]]
    words.append({**segments[-1], "words": [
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


def _check(episode, *voices, title="A harbor story"):
    return check_reply({"voices": list(voices)}, *episode, title, "Quay Talk")


def test_lines_keep_their_text_and_show_each_voice(episode):
    lines, rows = episode
    assert [line["text"] for line in lines] == TEXTS
    assert rows[4] == [(1, "Great."), (2, "Same here.")]
    shown = render([*rows, [(None, "Mm.")]], {2: "Ada Moss"})
    assert shown[1] == "Ada Moss: Thanks for having me."
    assert shown[4] == "Voice 1: Great. / Ada Moss: Same here."
    assert shown[5] == "?: Mm."
    assert [label.names for label in line_labels(rows, {2: "Ada Moss"})] == [
        (), ("Ada Moss",), (), ("Ada Moss",), ("Ada Moss",),
    ]


def _timed(*words):
    timed = [{"start": n, "end": n + 1, "word": w} for n, w in enumerate(words)]
    return [{"start": 0, "end": 4, "words": timed}]


@pytest.mark.parametrize("text, words, runs", [
    # A voice change inside one word waits for the next word.
    ("Are y'all here?", (" Are", " y", "'all", " here?"), [(1, "Are y'all"), (2, "here?")]),
    ("はいそう", ("は", "い", "そ", "う"), [(1, "はい"), (2, "そう")]),
])
def test_a_voice_change_never_alters_the_words(text, words, runs):
    segment = {"start": 0, "end": 4, "text": text}
    spans = [SpeakerSpan(0, 2, 1), SpeakerSpan(2, 4, 2)]
    assert voice_lines([segment], _timed(*words), spans)[1] == [runs]


def test_one_line_with_other_words_stays_unclear():
    segments = [{"start": n * 4, "end": n * 4 + 4, "text": "One two three four"} for n in range(3)]
    words = [{**segment, "words": []} for segment in segments]
    for index, text in ((0, "One two three four"), (1, "One two three more")):
        words[index]["words"] = [
            {"start": index * 4 + n, "end": index * 4 + n + 1, "word": f" {word}"}
            for n, word in enumerate(text.split())
        ]
    spans = [SpeakerSpan(0, 2, 1), SpeakerSpan(2, 6, 2), SpeakerSpan(6, 12, 1)]
    assert voice_lines(segments, words, spans)[1] == [
        [(1, "One two"), (2, "three four")], [(None, "One two three four")],
        [(1, "One two three four")],
    ]


@pytest.mark.parametrize("timings", [
    [],
    [{"start": 0, "end": 2, "words": []}],
    [{"start": 0, "end": 1, "words": [{"start": 0, "end": 1, "word": " Goodbye."}]}],
])
def test_word_timings_from_another_transcript_are_rejected(timings):
    segment = {"start": 0, "end": 1, "text": "Hello."}
    with pytest.raises(ValueError, match="do not match"):
        voice_lines([segment], timings, [SpeakerSpan(0, 1, 1)])


def _rows(*runs):
    rows = [[run] for run in runs]
    lines = [{"line": n, "start": n, "end": n, "text": run[1]} for n, run in enumerate(runs, 1)]
    return lines, rows


def _problems(episode, item, title=""):
    row = check_reply({"voices": [item]}, *episode, title, None)[item["voice"]]
    return row["problems"]


def test_an_introduction_names_the_next_other_person_to_talk():
    episode = _rows(
        (1, "Welcome Ada Moss."), (1, "It is a cold day."), (None, "Mm."),
        (2, "Thanks for having me."), (1, "Now another subject."), (3, "See you tomorrow."),
    )
    for kind in ("introduction", "addressed"):
        item = _voice(2, "Ada Moss", kind, 1, "Welcome Ada Moss")
        assert _problems(episode, item) == []
        assert "this voice does not answer line 1" in _problems(episode, {**item, "voice": 3})
    unclear = _rows((None, "Welcome Ada Moss."), (2, "Thanks for having me."))
    item = _voice(2, "Ada Moss", quote="Welcome Ada Moss")
    assert "this voice does not answer line 1" in _problems(unclear, item)


@pytest.mark.parametrize("quote, name, someone_else", [
    ("Welcome Ada Moss", "Ada Jones", True),
    ("Please welcome Bea Moss", "Ada Moss", True),
    ("Please welcome Coach Moss", "Ada Moss", False),
    ("Welcome Ada Mosse", "Ada Moss", False),   # The transcript spells it differently.
    ("Here is Ada and Ada I missed you", "Ada Moss", False),
    ("Ada Moss's boat is here", "Ada Moss", False),
])
def test_a_shared_name_word_does_not_name_someone_else(quote, name, someone_else):
    episode = _rows((1, quote), (2, "Thanks for having me."))
    problems = _problems(episode, _voice(2, name, quote=quote), title=name)
    assert problems[:1] == (["line 1 names someone else"] if someone_else else [])


@pytest.mark.parametrize("voice", [True, 1.0, "1"])
def test_only_whole_numbers_are_voice_numbers(episode, voice):
    with pytest.raises(ValueError, match="malformed"):
        _check(episode, _voice(voice, "Ada Moss", "fact", 1, "Welcome back"))


@pytest.mark.parametrize("reply", [
    {"voices": {}}, {"voices": [{"voice": 1}]}, {"voices": [{"voice": 1, "name": 5}]},
    {"voices": [{"voice": 1, "name": "Ada", "evidence": "line 1"}]},
])
def test_a_reply_with_the_wrong_structure_is_not_an_answer(episode, reply):
    with pytest.raises((KeyError, ValueError)):
        check_reply(reply, *episode, "", None)


def test_the_transcript_decides_whose_name_a_quote_gives():
    episode = _rows((1, "Welcome Ada Moss."), (2, "Thanks for having me."))
    for quote in ("Welcome Ada Moss", "welcome ada moss", "Welcome Ada"):
        problems = _problems(episode, _voice(2, "Ada Jones", quote=quote), title="Ada Jones")
        assert "line 1 names someone else" in problems


def test_a_voice_that_gives_another_name_is_not_this_person():
    episode = _rows((1, "Where is Ada Moss?"), (2, "I'm Bea Finch. I build cranes."))
    item = _voice(2, "Ada Moss", "fact", 2, "I build cranes")
    assert "this voice gives another name" in _problems(episode, item)
    assert _problems(episode, {**item, "name": "Bea Finch"}) == []


def test_a_late_answer_does_not_fit_an_introduction():
    lines, rows = _rows((1, "Welcome Ada Moss."), (2, "Thanks for having me."))
    item = _voice(2, "Ada Moss", quote="Welcome Ada Moss")
    lines[1]["start"] = 100
    assert _problems((lines, rows), item) == []
    lines[1]["start"] = 400
    assert "this voice does not answer line 1" in _problems((lines, rows), item)


def test_words_placed_in_the_next_segment_do_not_reject_the_episode():
    segments = [{"start": 0, "end": 1, "text": "Hello."}, {"start": 1, "end": 2, "text": "Thank you."}]
    words = [
        {"start": 0, "end": 1, "words": [
            {"start": 0, "end": 0.5, "word": "Hello"}, {"start": 0.99, "end": 1.2, "word": "Thank"},
        ]},
        {"start": 1, "end": 2, "words": [{"start": 1.2, "end": 1.5, "word": "you"}]},
    ]
    assert voice_lines(segments, words, [SpeakerSpan(0, 2, 1)])[1] == [
        [(1, "Hello.")], [(1, "Thank you.")],
    ]


def test_a_line_whose_words_are_timed_elsewhere_stays_unclear():
    segments = [{"start": n * 10, "end": n * 10 + 10, "text": "Yes."} for n in range(3)]
    words = [
        {**segment, "words": [{"start": at, "end": at + 1, "word": " Yes."}]}
        for segment, at in zip(segments, (0, 1, 20))
    ]
    spans = [SpeakerSpan(0, 10, 1), SpeakerSpan(10, 30, 2)]
    assert voice_lines(segments, words, spans)[1] == [[(1, "Yes.")], [(None, "Yes.")], [(2, "Yes.")]]
    words[2]["words"][0].update(start=2, end=3)
    with pytest.raises(ValueError, match="do not match"):
        voice_lines(segments, words, spans)


@pytest.mark.parametrize("kind, line, quote, start", [
    ("introduction", 1, "today we have ada moss", 0),
    ("addressed", 3, "Voice 1: Ada, how was the harbor project?", 20),
    ("fact", 4, "i built the first crane", 30),
])
def test_quoted_evidence_supports_a_name(episode, kind, line, quote, start):
    row = _check(episode, _voice(2, "Ada Moss", kind, line, quote))[2]
    assert row["usable"] and row["evidence"][0]["start"] == start


def test_a_quote_across_a_voice_change_belongs_to_whoever_says_most(episode):
    quote = "Voice 1: Great. / Voice 2: Same here."
    assert _check(episode, _voice(2, "Ada Moss", "fact", 5, quote))[2]["usable"]
    assert not _check(episode, _voice(1, "Ada Moss", "fact", 5, quote))[1]["usable"]


@pytest.mark.parametrize("proposed, title, kept", [
    ("Adah Moss", "Meet Adah", "Adah Moss"),   # First name from the title, surname as spoken.
    ("Ada Mosslington", "", "Ada"),
    ("Bea Finch", "", ""),
])
def test_only_name_words_from_the_episode_are_kept(episode, proposed, title, kept):
    item = _voice(2, proposed, "fact", 4, "I built the first crane")
    row = _check(episode, item, title=title)[2]
    assert (row["name"], row["usable"]) == (kept, bool(kept))


def test_names_with_a_hyphen_or_number_are_kept():
    rows = [[(1, "Next is B-52 with Anna-Lee Moss.")], [(2, "Hi.")]]
    lines = [{"line": n, "start": n, "end": n, "text": r[0][1]} for n, r in enumerate(rows, 1)]
    for name in ("B-52", "Anna-Lee Moss"):
        item = _voice(2, name, quote="Next is B-52 with Anna-Lee Moss")
        row = check_reply({"voices": [item]}, lines, rows, "", None)[2]
        assert (row["name"], row["usable"]) == (name, True)
    item = _voice(2, "B-5", quote="Next is B-52")
    assert not check_reply({"voices": [item]}, lines, rows, "", None)[2]["name"]


def test_japanese_names_are_found_without_spaces():
    rows = [[(1, "今日はミナさんと話します。")], [(2, "こんにちは、港で働いています。")]]
    lines = [{"line": n, "start": n, "end": n, "text": r[0][1]} for n, r in enumerate(rows, 1)]
    right = _voice(2, "ミナさん", "introduction", 1, "ミナさんと話します")
    row = check_reply({"voices": [right]}, lines, rows, "", None)[2]
    assert (row["name"], row["usable"]) == ("ミナ", True)
    fact = _voice(2, "ミナ", "fact", 2, "港で働いて")
    assert check_reply({"voices": [fact]}, lines, rows, "", None)[2]["usable"]
    wrong = _voice(2, "ハル", "introduction", 1, "ミナさんと話します")
    assert not check_reply({"voices": [wrong]}, lines, rows, "", None)[2]["usable"]


def _names(**voices):
    return {
        int(voice[1:]): {"name": name, "usable": usable}
        for voice, (name, usable) in voices.items()
    }


def test_both_replies_must_give_a_voice_the_same_person():
    first = _names(v1=("Bea", True), v2=("Ada Moss", True), v3=("Cy Reed", True), v4=("Di", True))
    second = _names(v1=("Bea Finch", True), v2=("Cy Reed", True), v3=("Cy Reed", False))
    assert agree(first, second) == {1: "Bea Finch"}


def test_two_voices_cannot_share_a_name():
    reply = _names(v1=("Ada", True), v2=("Ada Moss", True), v3=("Bea", True))
    assert agree(reply, reply) == {3: "Bea"}


@pytest.mark.parametrize("first, second, name", [
    ("AJ Moss", "Ajay Moss", "Ajay Moss"), ("Ajay Moss", "A.J. Moss", "Ajay Moss"),
    ("Ann Lee", "Anna Lee", None), ("Jay Reed", "Jaylin Reed", None), ("Jalen Reed", "Jaylin Reed", None),
    ("J. Finch", "Jo Finch", None), ("ANN LEE", "Anna Lee", None), ("AJ Moss", "Ajay Reed", None),
])
def test_only_initials_count_as_a_short_first_name(first, second, name):
    names = agree(_names(v1=(first, True)), _names(v1=(second, True)))
    assert names == ({1: name} if name else {})


def test_people_with_alike_names_keep_their_own_voices():
    reply = _names(v1=("Ann Lee", True), v2=("Anna Lee", True))
    assert agree(reply, reply) == {1: "Ann Lee", 2: "Anna Lee"}
    reply = _names(v1=("AJ Moss", True), v2=("Ajay Moss", True))
    assert agree(reply, reply) == {}


def test_a_third_reply_settles_a_voice_unless_another_contradicts_it():
    ada, other = _names(v1=("Ada Moss", True)), _names(v2=("Ada Moss", True))
    unsure = _names(v1=("Bea Cole", False))
    assert agree(ada, unsure) == {}
    assert agree(ada, unsure, ada) == agree(unsure, ada, ada) == {1: "Ada Moss"}
    # The same person on another voice, or another person on this voice.
    assert agree(ada, other, ada) == {}
    assert agree(ada, _names(v1=("Bea Cole", True)), ada) == {}


def test_voice_numbers_never_reach_the_finished_text():
    assert hide_voice_numbers("Voice 2 disagrees. Later Voice 10 agrees.", "en") == (
        "A speaker disagrees. Later a speaker agrees."
    )
    assert hide_voice_numbers("Then voice 1 agrees.", "en") == "Then a speaker agrees."
    assert hide_voice_numbers("Voice 2が話す。", "ja") == "話者が話す。"
    assert hide_voice_numbers("She won The Voice 2024.", "en") == "She won The Voice 2024."


@pytest.mark.parametrize("item, problem", [
    (_voice(2, "Ada Moss", quote="Today we have Ada Stone"), "quote not found at line 1"),
    (_voice(2, "Ada Moss", line=99), "bad line or quote"),
    (_voice(1, "Ada Moss", "fact", 4, "I built the first crane"), "line 4 is not this voice"),
    (_voice(1, "Ada Moss"), "line 1 is said by this voice"),
    (_voice(2, "Ada Moss", "addressed", 5, "Great"), "line 5 does not say the name"),
    (_voice(2, "Ada Moss", "rumour"), "unknown kind of evidence"),
    (_voice(2, "Bea Finch"), "name not in title or transcript"),
    (_voice(2, "Ada Moss", strength="weak"), "weak"),
])
def test_unsupported_names_are_refused(episode, item, problem):
    row = _check(episode, item)[item["voice"]]
    assert not row["usable"] and problem in row["problems"]


def test_unknown_and_unnamed_voices_are_ignored(episode):
    assert _check(episode, _voice(9, "Ada Moss"), _voice(1, None)) == {}


def test_naming_asks_twice_in_different_words_and_retries_bad_json(episode):
    good = json.dumps({"voices": [_voice(2, "Ada Moss")]})
    padded = good.replace('"line": 1', '"line": 0001')
    replies, messages = ["not json", good, padded], []

    def llm(*, system_prompt, user_message):
        messages.append(user_message)
        return {"text": replies.pop(0)}

    names, _ = name_voices(*episode, "A harbor story", "Quay Talk", llm)
    assert names == {2: "Ada Moss"} and replies == []
    assert "[0002] Voice 2: Thanks for having me." in messages[0]
    assert messages[0] == messages[1] != messages[2]
    with pytest.raises(NamingError, match="invalid JSON"):
        name_voices(*episode, "A harbor story", "Quay Talk", lambda **_: {"text": "no"})


@pytest.mark.parametrize("second, third, asked, names", [
    ([_voice(2, "Ada Moss")], None, 2, {2: "Ada Moss"}),
    ([_voice(2, None)], [_voice(2, "Ada Moss")], 3, {2: "Ada Moss"}),
    ([_voice(2, "Ada Moss", strength="weak")], [_voice(2, None)], 3, {}),
    ([_voice(2, None)], None, 5, {}),
])
def test_a_third_reply_is_asked_for_only_when_it_can_help(episode, second, third, asked, names):
    replies = [[_voice(2, "Ada Moss")], second, third]
    messages = []

    def llm(*, system_prompt, user_message):
        messages.append(user_message)
        voices = replies[len(dict.fromkeys(messages)) - 1]
        return {"text": "not json" if voices is None else json.dumps({"voices": voices})}

    found, _ = name_voices(*episode, "A harbor story", "Quay Talk", llm)
    assert found == names and len(messages) == asked
    assert len(set(messages)) == min(asked, 3)


@pytest.mark.parametrize("failure", ["not json", RuntimeError("rate limit"), ValueError("empty reply")])
def test_agreed_names_survive_a_failed_third_question(episode, failure):
    both = _voice(2, "Ada Moss")
    # Only the first reply names voice 1, so a third is asked for.
    replies = [[both, _voice(1, "Quay Talk", "fact", 1, "Welcome back")], [both]]
    messages = []

    def llm(*, system_prompt, user_message):
        messages.append(user_message)
        number = len(dict.fromkeys(messages))
        if number < 3:
            return {"text": json.dumps({"voices": replies[number - 1]})}
        if isinstance(failure, Exception):
            raise failure
        return {"text": failure}

    found, checked = name_voices(*episode, "A harbor story", "Quay Talk", llm)
    assert found == {2: "Ada Moss"} and len(checked) == 2 and len(set(messages)) == 3
