import pytest

from local_preview.grounded_answer import normalize_grounded_answer_payload

CITATIONS = [{"citation_id": 1, "reason": "Retrieved chunk #1"}]


def normalized(answer):
    return normalize_grounded_answer_payload(
        raw_payload={
            "status": "answered", "confidence": "medium", "answer": answer,
            "parts_answered": ["the answer"], "citations": [{"citation_id": 1}],
        },
        citations=CITATIONS,
        answer_language="en",
    )


@pytest.mark.parametrize("tail", [
    " excerpts_say", "excerpts_say", "\nexcerpts_say:", ' "parts_answered"', " question_says excerpts_say",
])
def test_working_field_names_are_removed_from_the_end_of_an_answer(tail):
    assert normalized("女の子は意識を取り戻しました。[1]" + tail)["answer"] == "女の子は意識を取り戻しました。[1]"


@pytest.mark.parametrize("answer", [
    "The excerpts say the class is on the third floor. [1]",
    "The field excerpts_say holds the correction. [1]",
    "The column is named my_excerpts_say [1]",
])
def test_other_answer_text_is_unchanged(answer):
    assert normalized(answer)["answer"] == answer


def test_an_answer_that_is_only_a_field_name_is_not_shown_as_answered():
    result = normalized("excerpts_say")

    assert result["status"] == "insufficient_evidence"
    assert "excerpts_say" not in result["answer"]


@pytest.mark.parametrize("answer, expected", [
    ("He had cat hair on his coat. He wanted it gone. [1]",
     "He had cat hair on his coat. [1] He wanted it gone. [1]"),
    ("質問の前提は誤りです。1位はゲナウです。[1]", "質問の前提は誤りです。[1]1位はゲナウです。[1]"),
    ("First. Second. Third [1].", "First. [1] Second. [1] Third [1]."),
])
def test_a_shared_marker_is_copied_to_the_sentences_before_it(answer, expected):
    assert normalized(answer)["answer"] == expected


@pytest.mark.parametrize("answer", [
    "Dr. Smith met J. R. Jones at 3.5 St. Mark's Place. [1]",
    "It rained [1]. The excerpts do not say why.",
    "The price is not stated. They did buy the domain [1].",
    "The excerpts don't name the director. Kondo made the film. [1]",
    "怪我の程度は抜粋に記載がありません。彼は開幕戦で活躍しました。[1]",
    "彼は「行くぞ。やるぞ！」と言いました。[1]",
    'He said "Go. Run now." and left. [1]',
    "- An item with no source.\n- An item with one. [1]",
])
def test_markers_are_not_added_inside_a_sentence_after_the_last_one_or_across_lines(answer):
    assert normalized(answer)["answer"] == answer


def test_an_unanswered_question_gets_no_extra_markers():
    result = normalize_grounded_answer_payload(
        raw_payload={"status": "insufficient_evidence", "answer": "It is not covered. Only the cast is named. [1]"},
        citations=CITATIONS, answer_language="en",
    )

    assert result["answer"] == "It is not covered. Only the cast is named. [1]"
