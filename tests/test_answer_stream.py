"""Readable answer text from JSON deltas split at arbitrary points."""

import json

import pytest

from local_preview.answer_stream import AnswerTextStream

ANSWER = 'Say "hi" \\ / \n\t朝 \U0001f35e é [1]'


def _stream(raw, size=1):
    stream = AnswerTextStream()
    return "".join(stream.feed(raw[i:i + size]) for i in range(0, len(raw), size))


@pytest.mark.parametrize("ensure_ascii", [False, True])
@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
@pytest.mark.parametrize("wrap", ["{}", "```json\n{}\n```", "\n  {}\n", "Here it is: {}"])
def test_streams_the_decoded_answer(ensure_ascii, size, wrap):
    payload = {
        "status": "answered",
        "note": 'the "answer": "decoy" key',
        "answers": "decoy",
        "citations": [{"citation_id": 1, "answer": "decoy"}, "answer", ["answer"]],
        "meta": {"answer": "decoy", "deep": {"answer": "decoy"}},
        "has_conflict": False,
        "answer": ANSWER,
        "warnings": ["decoy"],
    }
    for indent in (None, 2):
        raw = wrap.replace("{}", json.dumps(payload, ensure_ascii=ensure_ascii, indent=indent))
        assert _stream(raw, size) == ANSWER


def test_text_arrives_before_the_string_ends():
    stream = AnswerTextStream()
    assert stream.feed('{"answer" : "Star') == "Star"
    assert stream.feed("t \\u00") == "t "
    assert stream.feed('e9 now') == "é now"
    assert stream.feed('", "answer": "again"}') == ""


def test_escaped_key_and_surrogate_pair_split_across_deltas():
    stream = AnswerTextStream()
    assert stream.feed('{"\\u0061nswer": "\\ud83c') == ""
    assert stream.feed("\\udf") == ""
    assert stream.feed('5e!"}') == "\U0001f35e!"


@pytest.mark.parametrize("escaped", ["\\ud83c", "\\udf5e", "\\ud83c\\ud83c"])
def test_unpaired_surrogates_stay_encodable(escaped):
    text = _stream('{"answer": "a' + escaped + 'b\\n"}')
    assert text.startswith("a\ufffd") and text.endswith("b\n")
    text.encode("utf-8")


@pytest.mark.parametrize("raw", [
    "", "plain text", '{"status": "insufficient_evidence"}', '{"answer": null, "x": "y"}',
    '{"answer": {"text": "nested"}}', '{"answer": ["listed"]}', '[{"answer": "in a list"}]',
    '{"answer": "\\uzzzz more"}', '{"a": 1]} "answer": "x"',
])
def test_nothing_is_streamed_without_a_top_level_answer_string(raw):
    assert _stream(raw) == ""
