"""Topics and show pages with synthetic questions, digests and model replies."""

import json
import threading
from types import SimpleNamespace

import pytest

from local_preview.digest import DigestService
from local_preview.services._shared import UnusableReplyError
from local_preview.shows import ShowNotFound, ShowService
from local_preview.transcript_lines import fingerprint_lines, numbered_lines
from local_preview.topics import MAX_SAVED_QUESTIONS, MAX_TOPICS, TopicError, TopicNotFound, TopicService


def _options(payload):
    return {"language": "en", "provider": "chatgpt", "model": "default", **payload}


@pytest.fixture
def world(tmp_path):
    """Topics and shows over one library, with a scripted model."""
    state = SimpleNamespace(tick=0, earlier=[], replies=[], requests=[], prompts=[])
    library = SimpleNamespace(videos={})

    def clock():
        state.tick += 1
        return f"2026-03-01T00:{state.tick // 60:02}:{state.tick % 60:02}+00:00"

    def llm(**request):
        state.requests.append(json.loads(request["user_message"]))
        state.prompts.append(request["system_prompt"])
        reply = state.replies.pop(0)
        reply = reply(state.requests[-1]) if callable(reply) else reply
        return {"text": reply if isinstance(reply, str) else json.dumps(reply)}

    digests = DigestService(
        tmp_path, library=library, retrieve_fn=None, key_areas_fn=None, llm=llm,
        clock=clock, ingest_log_paths=list,
    )
    digests.directory.mkdir(parents=True, exist_ok=True)

    def episode(source_id, *clips, show="Paper Radio", day=1, number=None, fingerprint=None):
        """Add an episode and, when it has clips, a digest of (text, importance) pairs."""
        published = f"2026-02-{day:02}T00:00:00+00:00"
        library.videos[source_id] = {
            "title": f"Episode {source_id}", "language": "en",
            "source": {"platform": "podcast_rss", "show": {"name": show},
                       "episode": {"published_at": published}},
        }
        if clips:
            state.tick += 1
            digest_id = f"digest_{number or state.tick:032x}"
            (digests.directory / f"{digest_id}.json").write_text(json.dumps({
                "digest_id": digest_id, "created_at": clock(),
                "releases": [{
                    "source_id": source_id, "title": f"Episode {source_id}", "published_at": published,
                    "source_fingerprint": fingerprint,
                    "highlights": [
                        {"claim_id": f"claim_{n}", "text": text, "start": n * 10.0, "end": n * 10.0 + 5,
                         "evidence_lines": [n + 1], "importance": importance, "relation": "new"}
                        for n, (text, importance) in enumerate(clips)
                    ],
                }],
            }))

    def topics():
        return TopicService(tmp_path, earlier_questions=lambda: state.earlier, options=_options, llm=llm, clock=clock)

    def shows():
        return ShowService(tmp_path, library=library, digests=lambda: digests, topics=topics, options=_options, llm=llm, clock=clock)

    state.library, state.digests, state.episode = library, digests, episode
    state.topics, state.shows, state.root = topics, shows, tmp_path
    return state


def _found(*clips):
    """Propose a list of topic numbers for each clip."""
    return {"clips": [{"clip": n, "topics": topics} for n, topics in enumerate(clips, 1)]}


def _checked(*ratings):
    """Rate each proposed pair."""
    return {"pairs": [
        {"pair": n, "subject": "folds", "relevance": rating, "reason": "It explains the fold." if rating else ""}
        for n, rating in enumerate(ratings, 1)
    ]}


ONE_CLIP = [_found([1]), _checked(3)]
# An episode with no topic for any clip is asked about twice.
NO_CLIPS = [_found([]), _found([])]


def _names(world, status):
    return [row["name"] for row in world.topics().list()["items"] if row["status"] == status]


def test_questions_are_saved_once_newest_first_with_earlier_ones(world):
    world.earlier = [("Old question?", "2025-01-01T00:00:00+00:00"), ("how do boats fold", "")]
    topics = world.topics()
    for text in ("How do boats fold?", "Which glue is best?", "  how do BOATS fold  ", "?!", ""):
        topics.record_question(text)
    assert topics.questions() == ["how do BOATS fold", "Which glue is best?", "Old question?"]
    for number in range(MAX_SAVED_QUESTIONS + 5):
        topics.record_question(f"question {number}")
    assert len(json.loads(topics.questions_path.read_text())["questions"]) == MAX_SAVED_QUESTIONS


def test_a_question_that_cannot_be_saved_does_not_raise(world):
    topics = world.topics()
    topics.questions_path.write_text("not json")
    topics.record_question("How do boats fold?")
    topics.record_question(None)
    assert topics.questions() == ["How do boats fold?"]
    assert [path.read_text() for path in world.root.glob("questions.json.damaged-*")] == ["not json"]
    topics.questions_path.unlink()
    topics.questions_path.mkdir()
    topics.record_question("Which glue is best?")


def _sorted(names, *topics):
    """Give each question, newest first, the number of one of the named topics, or 0."""
    return {
        "topics": [{"id": n, "name": name} for n, name in enumerate(names, 1)],
        "questions": [{"question": n, "topic": topic} for n, topic in enumerate(topics, 1)],
    }


def _ask(topics, *questions):
    for text in reversed(questions):
        topics.record_question(text)


def test_suggestions_come_from_shared_questions_and_never_return_once_dismissed(world):
    topics = world.topics()
    with pytest.raises(ValueError, match="no saved questions"):
        topics.suggest({})
    _ask(topics, "Glue one?", "Fold one?", "Glue two?", "Fold two?", "Fold three?", "Weather?", "Long one?", "Long two?")
    names = ["Glue", "Boat folding", "Weather", "x" * 61, "Unused"]
    world.replies = [_sorted(names, 1, 2, 1, 2, 2, 3, 4, 4)]
    items = topics.suggest({})["items"]
    assert [(row["name"], row["status"], row["questions"]) for row in items] == [
        ("Boat folding", "suggested", ["Fold one?", "Fold two?", "Fold three?"]),
        ("Glue", "suggested", ["Glue one?", "Glue two?"]),
    ]
    assert topics.approved() == []

    topics.save({"id": items[0]["id"], "status": "approved"})
    topics.save({"id": items[1]["id"], "status": "dismissed"})
    world.replies = [_sorted(["GLUE", "Boat  Folding", "Paper"], 1, 2, 1, 2, 0, 3, 3, 0)]
    topics.suggest({})
    assert world.requests[-1]["known_topics"] == ["Boat folding"]
    assert _names(world, "approved") == ["Boat folding"]
    assert _names(world, "suggested") == ["Paper"]


@pytest.mark.parametrize("bad", ["not json", _sorted(["Boats"], 1), _sorted(["Boats"], 1, 1, 1), {"topics": [{"name": 4}]},
    _sorted(["Boats"], 2, 2), _sorted(["Boats"], True, 1), _sorted(["Boats"], 1, 1) | {"topics": [{"id": 1, "name": "A"}, {"id": 1, "name": "B"}]}, "[" * 100_000,
    {"topics": [{"id": 0, "name": "None"}], "questions": [{"question": 1, "topic": 0}, {"question": 2, "topic": 0}]},
])
def test_bad_replies_are_retried_once_and_keep_the_open_suggestions(world, bad):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?")
    world.replies = [bad, _sorted(["Boats"], 1, 1)]
    topics.suggest({})
    world.replies = [bad, bad]
    with pytest.raises(TopicError):
        topics.suggest({})
    assert _names(world, "suggested") == ["Boats"]


def test_topics_can_be_typed_renamed_and_removed(world):
    topics = world.topics()
    boats = topics.save({"name": "  Boats "})
    assert (boats["name"], boats["status"]) == ("Boats", "approved")
    with pytest.raises(ValueError, match="already have"):
        topics.save({"id": topics.save({"name": "Glue"})["id"], "name": "boats"})
    assert topics.save({"id": boats["id"], "name": "Paper boats"})["status"] == "approved"
    topics.save({"id": boats["id"], "status": "dismissed"})
    assert _names(world, "approved") == ["Glue"]
    assert topics.save({"name": "paper boats"})["id"] == boats["id"]
    for payload in ({}, {"name": " "}, {"name": "!!"}, {"name": 3}, {"name": "x" * 61},
                    {"id": boats["id"], "status": "suggested"}):
        with pytest.raises(ValueError):
            topics.save(payload)
    with pytest.raises(TopicNotFound):
        topics.save({"id": "missing", "status": "approved"})
    for number in range(MAX_TOPICS - 2):
        topics.save({"name": f"Topic {number}"})
    with pytest.raises(ValueError, match="up to"):
        topics.save({"name": "One more"})


def test_a_topic_approved_while_suggesting_is_kept(world):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?", "Glue one?", "Glue two?")
    world.replies = [_sorted(["Boats"], 1, 1, 0, 0)]
    boats = topics.suggest({})["items"][0]

    def approve_meanwhile(_request):
        topics.save({"id": boats["id"], "status": "approved"})
        return _sorted(["boats", "Glue"], 1, 1, 2, 2)

    world.replies = [approve_meanwhile]
    topics.suggest({})
    assert _names(world, "approved") == ["Boats"]
    assert _names(world, "suggested") == ["Glue"]


def test_shows_group_episodes_by_name_and_use_the_newest_digest(world):
    world.episode("a", ("Old point", 3))
    world.episode("a", ("New point", 3))
    world.episode("b", day=2)
    world.episode("c", ("Other", 1), show="Glue Hour")
    world.library.videos["loose"] = {"title": "No show", "source": {"platform": "local_file"}}
    listed = world.shows().list()
    assert [(row["name"], row["episode_count"], row["summarized_count"]) for row in listed] == [
        ("Paper Radio", 2, 1), ("Glue Hour", 1, 1),
    ]
    page = world.shows().get(listed[0]["show_id"])
    assert [clip["text"] for clip in page["other_clips"]] == ["New point"]
    assert [(row["source_id"], row["summarized"]) for row in page["episodes"]] == [("b", False), ("a", True)]
    del world.library.videos["a"]
    assert world.shows().get(listed[0]["show_id"])["other_clips"] == []
    with pytest.raises(ShowNotFound):
        world.shows().get("missing")


def _show_id(world):
    return world.shows().list()[0]["show_id"]


def test_clips_rank_under_their_best_topic_and_are_matched_once(world):
    world.episode("a", ("Fold the bow", 2), ("Glue the hull", 2), ("Weather", 3), ("Aside", 1), day=1)
    world.episode("b", ("Fold twice", 2), ("Fold slowly", 3), day=2)
    world.topics().save({"name": "Folding"})
    world.topics().save({"name": "Glue"})
    show_id = _show_id(world)
    assert world.shows().get(show_id)["unchecked_count"] == 2
    world.replies = [
        _found([1, 1], [1, 2], [2], []), _checked(3, 2, 3, 0),
        _found([1], [1]), _checked(3, 3),
    ]
    page = world.shows().match(show_id, {})
    assert [(t["name"], [c["text"] for c in t["clips"]]) for t in page["topics"]] == [
        ("Folding", ["Fold slowly", "Fold twice", "Fold the bow"]), ("Glue", ["Glue the hull"]),
    ]
    assert page["topics"][0]["clips"][1]["reason"] == "It explains the fold."
    assert [clip["text"] for clip in page["other_clips"]] == ["Weather"]
    assert page["unchecked_count"] == 0

    # Nothing is sent again until an episode, a digest or a topic changes.
    assert world.shows().match(show_id, {}) == page
    assert len(world.requests) == 4


def test_only_changed_topics_and_new_episodes_are_checked_again(world):
    world.episode("a", ("Fold the bow", 2))
    folding = world.topics().save({"name": "Folding"})
    world.topics().save({"name": "Glue"})
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {})
    world.topics().save({"id": folding["id"], "name": "Bow folds"})
    page = world.shows().get(show_id)
    assert page["unchecked_count"] == 1 and page["topics"][0]["clips"] == []

    world.episode("b", ("Fold twice", 2))
    world.replies = [_found([1]), _checked(0), _found([1]), _checked(0)]
    world.shows().match(show_id, {})
    sent = [([t["name"] for t in r["topics"]], [c["text"] for c in r["clips"]]) for r in world.requests[2::2]]
    assert sent == [(["Bow folds"], ["Fold the bow"]), (["Bow folds", "Glue"], ["Fold twice"])]


def test_results_saved_under_older_rules_are_checked_again(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {})
    path = world.shows().path
    saved = json.loads(path.read_text())
    for topics in saved["matches"].values():
        for row in topics.values():
            del row["rules"]
    path.write_text(json.dumps(saved))
    page = world.shows().get(show_id)
    assert page["unchecked_count"] == 1 and page["topics"][0]["clips"] == []

    world.replies = [_found([1]), _checked(2)]
    page = world.shows().match(show_id, {})
    assert page["unchecked_count"] == 0
    assert [clip["relevance"] for clip in page["topics"][0]["clips"]] == [2]
    world.shows().match(show_id, {})
    assert len(world.requests) == 4


def test_an_episode_with_no_topics_is_asked_about_once_more(world):
    world.episode("a", ("Fold the bow", 2), ("Glue the hull", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [_found([], []), _found([1], []), _checked(3)]
    page = world.shows().match(show_id, {})
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold the bow"]
    assert world.requests[0] == world.requests[1]

    # A second empty reply is saved as no matches, and is not asked for a third time.
    world.replies = [_found([], []), _found([], []), _found([1], [1])]
    page = world.shows().match(show_id, {"recheck": True})
    assert page["topics"][0]["clips"] == [] and page["unchecked_count"] == 0
    assert len(world.requests) == 5
    world.shows().match(show_id, {})
    assert len(world.requests) == 5


def _cite(world, *citations, known=True):
    """Set the lines that episode a's highlights cite, and mark its transcript as known or not."""
    lines = numbered_lines(world.library.videos["a"]["full_transcript"]["segments"])
    digest = next(world.digests.directory.glob("digest_*.json"))
    saved = json.loads(digest.read_text())
    release = saved["releases"][0]
    release["source_fingerprint"] = fingerprint_lines(lines) if known else None
    for row, cited in zip(release["highlights"], citations):
        row["evidence_lines"] = cited
    digest.write_text(json.dumps(saved))


def _context(world, cited, text="line", known=True):
    """Return the context sent for one clip that cites these lines of a 40-line transcript."""
    world.episode("a", ("Fold the bow", 2))
    world.library.videos["a"]["full_transcript"] = {"segments": [
        {"start": n, "end": n + 1, "text": f"{text}{n + 1}"} for n in range(40)
    ]}
    _cite(world, cited, known=known)
    world.topics().save({"name": "Folding"})
    world.replies = [*ONE_CLIP]
    assert world.shows().match(_show_id(world), {})["unchecked_count"] == 0
    return world.requests[0]["clips"][0].get("context")


@pytest.mark.parametrize("cited", [[41], [0], ["20"], [None], [True], 7, {"20": 1}])
def test_a_citation_that_is_not_a_line_gets_no_context(world, cited):
    assert _context(world, cited) is None


def test_a_valid_citation_keeps_its_context_beside_a_damaged_one(world):
    assert _context(world, [1, "20", 41]) == " ".join(f"line{n}" for n in range(1, 14))


def test_a_summary_of_an_unknown_transcript_gets_no_context(world):
    assert _context(world, [20], known=False) is None


def test_long_transcript_lines_send_only_the_cited_ones(world):
    assert _context(world, [20], text="x" * 1000) == "x" * 1000 + "20"


def test_one_very_long_line_is_cut(world):
    assert _context(world, [20], text="x" * 9000) == "x" * 8000


def test_an_empty_result_stands_if_the_second_try_is_unusable(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    world.replies = [_found([]), "not json", "not json"]
    page = world.shows().match(_show_id(world), {})
    assert page["unchecked_count"] == 0 and page["topics"][0]["clips"] == []


def test_the_prompts_carry_the_rules_that_were_measured(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    world.replies = [*ONE_CLIP]
    world.shows().match(_show_id(world), {})
    find, check = (" ".join(prompt.split()) for prompt in world.prompts)
    assert "include a topic whenever it may fit" in find and '"context"' in find
    assert "what near misses share with it without belonging" in check
    assert "someone who follows only this topic would want to play it" in check


def test_only_the_first_request_gets_the_transcript_around_each_clip(world):
    world.episode("a", ("Fold the bow", 2), ("Glue the hull", 2))
    world.library.videos["a"]["full_transcript"] = {"segments": [
        {"start": n, "end": n + 1, "text": f"line{n + 1}"} for n in range(40)
    ]}
    _cite(world, [20, 21], [41])
    for name in ("Folding", "Glue"):
        world.topics().save({"name": name})
    world.replies = [_found([1, 2], [2]), _checked(3, 0, 2)]
    world.shows().match(_show_id(world), {})
    find, check = world.requests
    around = " ".join(f"line{n}" for n in range(8, 34))
    # The second clip cites a line that is not in the transcript, so it has no context.
    assert find["clips"] == [
        {"id": 1, "text": "Fold the bow", "context": around}, {"id": 2, "text": "Glue the hull"},
    ]
    assert set(check) == {"topics", "pairs"}
    assert [(pair["topic"], pair["clip"]) for pair in check["pairs"]] == [
        (1, "Fold the bow"), (2, "Fold the bow"), (2, "Glue the hull"),
    ]


def test_an_unusable_episode_does_not_stop_the_others(world):
    for number in range(3):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = ["not json", {"clips": None}, *ONE_CLIP, *ONE_CLIP]
    with pytest.raises(TopicError, match="1 of 3 episodes: Episode e0"):
        world.shows().match(show_id, {})
    page = world.shows().get(show_id)
    assert page["unchecked_count"] == 1
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Point 2", "Point 1"]
    world.replies = [*NO_CLIPS]
    assert world.shows().match(show_id, {})["unchecked_count"] == 0
    assert len(world.requests) == 8


def test_a_provider_error_stops_and_keeps_finished_episodes(world):
    for number in range(3):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)

    def fail(_request):
        raise ConnectionError("offline")

    world.replies = [*ONE_CLIP, fail]
    with pytest.raises(ConnectionError):
        world.shows().match(show_id, {})
    assert world.shows().get(show_id)["unchecked_count"] == 2


def test_a_topic_removed_while_matching_is_not_sent_again(world):
    for number in range(2):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    glue = world.topics().save({"name": "Glue"})

    def remove(_request):
        world.topics().save({"id": glue["id"], "status": "dismissed"})
        return _found([])

    world.replies = [remove, *NO_CLIPS, *NO_CLIPS]
    world.shows().match(_show_id(world), {})
    assert [[row["name"] for row in request["topics"]] for request in world.requests] == [
        ["Folding", "Glue"], *[["Folding"]] * 4,
    ]


def test_clips_leave_the_page_when_the_episode_is_indexed_again(world):
    segments = [{"text": "Fold the bow.", "start": 0.0, "end": 5.0}]
    world.episode("a", ("Fold the bow", 3), fingerprint=fingerprint_lines(numbered_lines(segments)))
    record = world.library.videos["a"]
    record["full_transcript"] = {"segments": segments}
    show_id = _show_id(world)
    assert len(world.shows().get(show_id)["other_clips"]) == 1
    record["full_transcript"] = {"segments": [{**segments[0], "text": "Now about glue."}]}
    page = world.shows().get(show_id)
    assert page["other_clips"] == [] and page["episodes"][0]["summarized"] is False
    record["full_transcript"] = {"segments": [dict(segments[0])]}
    assert len(world.shows().get(show_id)["other_clips"]) == 1


def test_damaged_files_are_skipped_or_set_aside(world):
    world.episode("a", ("Fold the bow", 3))
    (world.digests.directory / f"digest_{'e' * 32}.json").write_text('{"digest_id"')
    (world.digests.directory / f"digest_{'f' * 32}.json").write_text(json.dumps({
        "created_at": "2027", "releases": [{"source_id": "a", "title": "A", "published_at": None,
                                            "highlights": [{"claim_id": "c", "text": "t", "start": 1}]}],
    }))
    topics = world.topics()
    topics.save({"name": "Folding"})
    topics.questions_path.write_text("[")
    (world.root / "show_matches.json").write_text('{"matches": []}')
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP]
    assert len(world.shows().match(show_id, {})["topics"][0]["clips"]) == 1
    assert topics.list()["question_count"] == 0
    topics.record_question("How do boats fold?")
    assert topics.questions() == ["How do boats fold?"]
    assert [path.read_text() for path in world.root.glob("questions.json.damaged-*")] == ["["]

    # Topics are the owner's own choices, so a damaged file is reported and left alone.
    topics.path.write_text("[")
    with pytest.raises(TopicError, match="topics.json"):
        topics.save({"name": "Glue"})
    assert topics.path.read_text() == "["


def test_many_pairs_are_checked_in_several_requests(world):
    world.episode("a", *((f"Point {n}", 2) for n in range(12)))
    for number in range(4):
        world.topics().save({"name": f"Topic {number}"})
    world.replies = [_found(*[[1, 2, 3, 4]] * 12), _checked(*[3, 0, 0, 0] * 10), _checked(*[0] * 7, 2)]
    page = world.shows().match(_show_id(world), {})
    assert [len(topic["clips"]) for topic in page["topics"]] == [10, 0, 0, 1]
    assert [len(request.get("pairs", [])) for request in world.requests] == [0, 40, 8]


def test_another_show_can_be_matched_meanwhile(world):
    world.episode("a", ("Fold the bow", 2))
    world.episode("b", ("Glue the hull", 2), show="Glue Hour")
    world.topics().save({"name": "Folding"})
    shows = world.shows()
    first, second = [row["show_id"] for row in shows.list()]

    def match_other(_request):
        world.replies = [*ONE_CLIP]
        assert shows.match(second, {})["unchecked_count"] == 0
        world.replies = [_checked(3)]
        return _found([1])

    world.replies = [match_other]
    assert shows.match(first, {})["unchecked_count"] == 0
    assert shows.get(second)["unchecked_count"] == 0


def test_names_that_differ_by_a_sign_stay_apart(world):
    topics = world.topics()
    topics.save({"name": "C++"})
    topics.save({"name": "C#"})
    assert _names(world, "approved") == ["C++", "C#"]
    with pytest.raises(ValueError, match="already have"):
        topics.save({"name": "c++"})
    _ask(topics, "Is C++ fast?", "Is C# fast?")
    assert len(topics.questions()) == 2


def test_open_suggestions_survive_an_empty_or_outdated_reply(world):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?")
    world.replies = [_sorted(["Boats"], 1, 1)]
    topics.suggest({})
    world.replies = [_sorted([], 0, 0)]
    topics.suggest({})
    assert _names(world, "suggested") == ["Boats"]

    def newer_request(_request):
        world.replies = [_sorted(["Folds"], 1, 1)]
        topics.suggest({})
        return _sorted(["Old"], 1, 1)

    world.replies = [newer_request]
    topics.suggest({})
    assert _names(world, "suggested") == ["Folds"]


def test_question_copies_go_once_a_topic_is_chosen(world):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?")
    world.replies = [_sorted(["Boats"], 1, 1)]
    boats = topics.suggest({})["items"][0]
    assert topics.save({"id": boats["id"], "status": "approved"})["questions"] == []
    assert "Fold one" not in topics.path.read_text()


def test_removed_topics_and_replaced_digests_leave_the_page(world):
    world.episode("a", ("Fold the bow", 2))
    topic = world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {})
    world.episode("a", ("Fold it again", 2))
    page = world.shows().get(show_id)
    assert page["unchecked_count"] == 1 and page["topics"][0]["clips"] == []
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {})
    assert len(json.loads((world.root / "show_matches.json").read_text())["matches"]) == 1
    world.topics().save({"id": topic["id"], "status": "dismissed"})
    page = world.shows().get(show_id)
    assert page["topics"] == [] and page["unchecked_count"] == 0


def test_simultaneous_requests_ask_the_model_once(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    show_id, shows = _show_id(world), world.shows()
    started, release = threading.Event(), threading.Event()

    def slow(_request):
        started.set()
        assert release.wait(5)
        return _found([1])

    world.replies = [slow, _checked(3)]
    threads = [threading.Thread(target=shows.match, args=(show_id, {})) for _ in range(2)]
    threads[0].start()
    assert started.wait(5)
    threads[1].start()
    # The page stays readable while clips are being matched.
    assert shows.get(show_id)["unchecked_count"] == 1
    release.set()
    for thread in threads:
        thread.join(5)
    assert len(world.requests) == 2
    assert shows.get(show_id)["unchecked_count"] == 0


@pytest.mark.parametrize("bad", [
    _found([1]), _found([1], [], []), {"clips": []}, {"clips": [{"clip": 1}] * 2},
    _found("1", []), _found(["1"], []), _found([9], []), _found([True], []),
    {"clips": [{"clip": True, "topics": []}, {"clip": 2, "topics": []}]},
])
def test_every_clip_must_be_compared(world, bad):
    world.episode("a", ("Fold the bow", 2), ("Fold twice", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [bad, bad]
    with pytest.raises(TopicError):
        world.shows().match(show_id, {})
    assert world.shows().get(show_id)["unchecked_count"] == 1
    world.replies = [bad, _found([], [1]), _checked(2)]
    page = world.shows().match(show_id, {})
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold twice"]


@pytest.mark.parametrize("bad", [
    _checked(3), _checked(3, 1), {"pairs": [{"pair": n, "relevance": 3, "reason": " "} for n in (1, 2)]},
    {"pairs": [{"pair": n, "relevance": 0} for n in (1.0, 2)]},
])
def test_every_proposed_pair_must_be_checked(world, bad):
    world.episode("a", ("Fold the bow", 2), ("Fold twice", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [_found([1], [1]), bad, bad]
    with pytest.raises(TopicError):
        world.shows().match(show_id, {})
    assert world.shows().get(show_id)["unchecked_count"] == 1
    world.replies = [_found([1], [1]), bad, _checked(0, 3)]
    page = world.shows().match(show_id, {})
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold twice"]


def test_checking_again_replaces_results_and_a_failure_keeps_them(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [*NO_CLIPS]
    assert world.shows().match(show_id, {})["topics"][0]["clips"] == []
    world.replies = [*ONE_CLIP]
    found = world.shows().match(show_id, {"recheck": True})
    assert len(found["topics"][0]["clips"]) == 1
    world.replies = ["not json", "not json"]
    with pytest.raises(TopicError):
        world.shows().match(show_id, {"recheck": True})
    assert world.shows().get(show_id) == found
    with pytest.raises(ValueError, match="recheck"):
        world.shows().match(show_id, {"recheck": "yes"})


def test_a_topic_removed_between_requests_restarts_the_episode(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    glue = world.topics().save({"name": "Glue"})

    def remove(_request):
        world.topics().save({"id": glue["id"], "status": "dismissed"})
        return _found([1, 2])

    world.replies = [remove, *ONE_CLIP]
    page = world.shows().match(_show_id(world), {})
    assert len(page["topics"][0]["clips"]) == 1
    assert [[row["name"] for row in request["topics"]] for request in world.requests[1:]] == [["Folding"]] * 2


def test_a_cut_off_reply_does_not_stop_the_others(world):
    for number in range(2):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)

    def cut_off(_request):
        raise UnusableReplyError("The response was truncated.")

    world.replies = [cut_off, *ONE_CLIP]
    with pytest.raises(TopicError, match="1 of 2 episodes: Episode e0. The response was truncated."):
        world.shows().match(show_id, {})
    assert world.shows().get(show_id)["unchecked_count"] == 1


def test_a_failing_model_is_stopped_early(world):
    for number in range(6):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    world.replies = ["not json"] * 12
    with pytest.raises(TopicError, match="Stopped after several"):
        world.shows().match(_show_id(world), {})
    assert len(world.requests) == 6


def test_saving_one_show_keeps_the_matches_of_another(world):
    segments = [{"text": "Fold.", "start": 0.0, "end": 5.0}]
    world.episode("a", ("Fold the bow", 2), fingerprint=fingerprint_lines(numbered_lines(segments)))
    world.episode("b", ("Glue the hull", 2), show="Glue Hour")
    world.topics().save({"name": "Folding"})
    first, second = [row["show_id"] for row in world.shows().list()]
    ids = {world.shows().get(show_id)["name"]: show_id for show_id in (first, second)}
    world.library.videos["a"]["full_transcript"] = {"segments": segments}
    world.replies = [*ONE_CLIP]
    world.shows().match(ids["Paper Radio"], {})
    world.library.videos["a"]["full_transcript"] = {"segments": [{**segments[0], "text": "Other."}]}
    world.replies = [*ONE_CLIP]
    world.shows().match(ids["Glue Hour"], {})
    world.library.videos["a"]["full_transcript"] = {"segments": segments}
    page = world.shows().get(ids["Paper Radio"])
    assert page["unchecked_count"] == 0 and len(page["topics"][0]["clips"]) == 1


def test_only_damaged_rows_are_skipped(world):
    world.episode("a", ("Fold the bow", 2))
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {})
    path = world.root / "show_matches.json"
    saved = json.loads(path.read_text())
    saved["matches"]["digest_x:b"] = None
    next(iter(saved["matches"].values()))["topic_x"] = {"name": "X", "clips": [{"claim_id": "c"}]}
    path.write_text(json.dumps(saved))
    assert len(world.shows().get(show_id)["topics"][0]["clips"]) == 1

    topics = world.topics()
    topics.questions_path.write_text(json.dumps({"questions": [None, {"text": 3}, {"text": "Fold?", "asked_at": "2026"}]}))
    assert topics.questions() == ["Fold?"]

    bad = world.digests.directory / f"digest_{'f' * 32}.json"
    good = json.loads(next(world.digests.directory.glob("digest_*.json")).read_text())
    good["created_at"] = "2027-01-01T00:00:00+00:00"
    newer = json.loads(json.dumps(good["releases"][0]))
    newer["highlights"][0]["text"] = "Fold it twice"
    newer["highlights"][0]["importance"] = 3
    bad.write_text(json.dumps({**good, "releases": [{**newer, "published_at": None}, newer]}))
    assert world.shows().get(show_id)["other_clips"][0]["text"] == "Fold it twice"
    bad.write_text(json.dumps({**good, "created_at": None}))
    world.digests._releases.clear()
    assert len(world.shows().get(show_id)["topics"][0]["clips"]) == 1
    bad.write_text("[" * 100_000)
    assert len(world.shows().get(show_id)["topics"][0]["clips"]) == 1
    bad.write_text(json.dumps({**good, "releases": [newer]}))
    assert world.shows().get(show_id)["other_clips"][0]["text"] == "Fold it twice"


def test_questions_deleted_meanwhile_do_not_return(world):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?")

    def delete(_request):
        topics.questions_path.unlink()
        return _sorted(["Boats"], 1, 1)

    world.replies = [delete]
    assert topics.suggest({}) == {"items": [], "question_count": 0}


def test_an_older_suggestion_survives_a_newer_failure(world):
    topics = world.topics()
    _ask(topics, "Fold one?", "Fold two?")

    def newer_fails(_request):
        world.replies = ["not json", "not json"]
        with pytest.raises(TopicError):
            topics.suggest({})
        return _sorted(["Boats"], 1, 1)

    world.replies = [newer_fails]
    topics.suggest({})
    assert _names(world, "suggested") == ["Boats"]


def test_an_old_digest_without_a_fingerprint_does_not_return(world):
    segments = [{"text": "Fold.", "start": 0.0, "end": 5.0}]
    world.episode("a", ("Oldest", 3))
    world.episode("a", ("Old", 3), fingerprint="0" * 64)
    world.library.videos["a"]["full_transcript"] = {"segments": segments}
    assert world.shows().get(_show_id(world))["other_clips"] == []


def _vote(world, clip, rating, topic_id=None):
    return world.shows().vote(_show_id(world), {
        "digest_id": clip["digest_id"], "claim_id": clip["claim_id"], "topic_id": topic_id, "rating": rating,
    })


def test_votes_keep_or_hide_a_clip_and_can_be_undone(world):
    world.episode("a", ("Fold the bow", 2), ("Fold twice", 2), ("Weather", 3))
    topic = world.topics().save({"name": "Folding"})["id"]
    world.replies = [_found([1], [1], []), _checked(3, 2)]
    page = world.shows().match(_show_id(world), {})
    bow, twice = page["topics"][0]["clips"]

    page = _vote(world, twice, "up", topic)
    assert [(clip["text"], clip["rating"]) for clip in page["topics"][0]["clips"]] == [("Fold twice", "up"), ("Fold the bow", None)]
    page = _vote(world, bow, "down", topic)
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold twice"]
    assert [(clip["text"], clip["vote_topic_id"]) for clip in page["hidden_clips"]] == [("Fold the bow", topic)]

    # A liked clip stays even if the model changes its mind.
    world.replies = [_found([1], [], [])] + [_checked(3)]
    page = world.shows().match(_show_id(world), {"recheck": True})
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold twice"]
    page = _vote(world, bow, None, topic)
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Fold twice", "Fold the bow"]
    assert page["hidden_clips"] == []

    page = _vote(world, page["other_clips"][0], "down")
    assert page["other_clips"] == [] and page["hidden_clips"][0]["vote_topic_id"] is None


def _placed(page):
    """Return where a page's only clip is: its topic, "other" or None, its rating, and the topics it is hidden from."""
    places = [(topic["name"], clip) for topic in page["topics"] for clip in topic["clips"]]
    places += [("other", clip) for clip in page["other_clips"]]
    assert len(places) < 2
    hidden = [clip["vote_topic_id"] for clip in page["hidden_clips"]]
    return (places[0][0], places[0][1]["rating"], hidden) if places else (None, None, hidden)


@pytest.fixture
def glued(world):
    """One clip that fits two topics, best the first."""
    world.episode("a", ("Glue the fold", 3))
    world.first = world.topics().save({"name": "Folding"})["id"]
    world.second = world.topics().save({"name": "Glue"})["id"]
    world.replies = [_found([1, 2]), _checked(3, 2)]
    world.clip = world.shows().match(_show_id(world), {})["topics"][0]["clips"][0]
    return world


def _whats_new_vote(world, clip, rating):
    world.digests.save_feedback(clip["digest_id"], {"item_id": clip["claim_id"], "rating": rating})


def test_every_dislike_of_a_clip_can_be_undone(glued):
    first, second, clip = glued.first, glued.second, glued.clip
    assert _placed(_vote(glued, clip, "down", first)) == ("Glue", None, [first])
    assert _placed(_vote(glued, clip, "down", second)) == (None, None, [first, second])
    assert _placed(_vote(glued, clip, None, second)) == ("Glue", None, [first])
    assert _placed(_vote(glued, clip, None, first)) == ("Folding", None, [])


def test_the_newest_of_two_opposite_votes_counts(glued):
    first, clip = glued.first, glued.clip
    assert _placed(_vote(glued, clip, "up", first)) == ("Folding", "up", [])
    assert _placed(_vote(glued, clip, "down")) == (None, None, [None])
    assert _placed(_vote(glued, clip, "up", first)) == ("Folding", "up", [])
    _whats_new_vote(glued, clip, "down")
    page = glued.shows().get(_show_id(glued))
    assert _placed(page) == (None, None, [None])
    # Undoing it here outlasts the older vote in What's new, but not a later one.
    assert _placed(_vote(glued, clip, None)) == ("Folding", "up", [])
    _vote(glued, clip, None, first)
    _whats_new_vote(glued, clip, "up")
    page = glued.shows().get(_show_id(glued))
    assert _placed(page) == ("Folding", "up", [])
    assert page["topics"][0]["clips"][0]["vote_topic_id"] is None
    # Hiding it from a topic is newer than liking it in general.
    assert _placed(_vote(glued, clip, "down", first)) == ("Glue", None, [first])
    assert _placed(_vote(glued, clip, "down", glued.second)) == (None, None, [first, glued.second])


def test_a_dislike_holds_while_its_topic_waits_to_be_checked_again(glued):
    _vote(glued, glued.clip, "down", glued.first)
    _vote(glued, glued.clip, "down", glued.second)
    path = glued.shows().path
    path.write_text(path.read_text().replace('"rules"', '"older_rules"'))
    page = glued.shows().get(_show_id(glued))
    assert page["unchecked_count"] == 1
    assert _placed(page) == (None, None, [glued.first, glued.second])
    glued.replies = ["not json", "not json"]
    with pytest.raises(TopicError):
        glued.shows().match(_show_id(glued), {})
    assert _placed(glued.shows().get(_show_id(glued))) == (None, None, [glued.first, glued.second])


def test_a_dislike_stops_counting_when_the_clip_no_longer_fits(glued):
    _vote(glued, glued.clip, "down", glued.first)
    glued.replies = [*NO_CLIPS]
    page = glued.shows().match(_show_id(glued), {"recheck": True})
    assert _placed(page) == ("other", None, [])


def test_votes_do_not_carry_over_to_a_renamed_topic(glued):
    first, clip = glued.first, glued.clip
    _vote(glued, clip, "down", first)
    glued.topics().save({"id": first, "name": "Cooking"})
    glued.replies = [_found([1]), _checked(3)]
    show_id = _show_id(glued)
    assert _placed(glued.shows().match(show_id, {})) == ("Cooking", None, [])
    assert _placed(_vote(glued, clip, "down", first)) == ("Glue", None, [first])


def test_votes_saved_at_the_same_time_are_all_kept(world):
    world.episode("a", ("Fold the bow", 3), ("Weather", 3))
    show_id, service = _show_id(world), world.shows()
    bow, weather = service.get(show_id)["other_clips"]
    clock, others = service.clock, []

    def slow_clock():
        if not others:
            others.append(threading.Thread(target=service.vote, args=(show_id, {
                "digest_id": weather["digest_id"], "claim_id": weather["claim_id"], "rating": "down",
            })))
            others[0].start()
            others[0].join(0.5)
        return clock()

    service.clock = slow_clock
    service.vote(show_id, {"digest_id": bow["digest_id"], "claim_id": bow["claim_id"], "rating": "down"})
    others[0].join()
    assert len(service.get(show_id)["hidden_clips"]) == 2


def test_votes_from_whats_new_count_until_the_clip_is_rated_here(world):
    world.episode("a", ("Fold the bow", 1), ("Weather", 3))
    show_id = _show_id(world)
    weather = world.shows().get(show_id)["other_clips"][0]
    world.digests.save_feedback(weather["digest_id"], {"item_id": "claim_1", "rating": "up"})
    world.digests.save_feedback(weather["digest_id"], {"item_id": "claim_1", "rating": "down"})
    world.digests.save_feedback(weather["digest_id"], {"item_id": "claim_0", "rating": "up"})
    with world.digests.feedback_path.open("a") as file:
        file.write("not json\n" + "[" * 100_000 + "\n")
        file.write(json.dumps({"digest_id": weather["digest_id"], "item_id": "claim_1", "rating": "best", "created_at": "2027"}) + "\n")
    page = world.shows().get(show_id)
    assert [clip["text"] for clip in page["other_clips"]] == ["Fold the bow"]
    assert [clip["text"] for clip in page["hidden_clips"]] == ["Weather"]
    assert [clip["text"] for clip in _vote(world, weather, None)["other_clips"]] == ["Fold the bow", "Weather"]


def test_votes_are_not_sent_to_the_model(world):
    world.episode("a", ("Fold the bow", 2))
    topic = world.topics().save({"name": "Folding"})["id"]
    world.replies = [*ONE_CLIP]
    show_id = _show_id(world)
    clip = world.shows().match(show_id, {})["topics"][0]["clips"][0]
    before, prompts = list(world.requests), list(world.prompts)
    _vote(world, clip, "down", topic)
    assert world.requests == before
    world.replies = [*ONE_CLIP]
    world.shows().match(show_id, {"recheck": True})
    assert world.requests[len(before):] == before
    assert world.prompts[len(prompts):] == prompts


def test_invalid_votes_are_refused_and_damaged_ones_skipped(world):
    world.episode("a", ("Weather", 3))
    topic = world.topics().save({"name": "Folding"})["id"]
    show_id = _show_id(world)
    clip = world.shows().get(show_id)["other_clips"][0]
    good = {"digest_id": clip["digest_id"], "claim_id": clip["claim_id"], "rating": "up"}
    for change in ({"rating": "best"}, {"claim_id": "x"}, {"digest_id": None}, {"topic_id": "x"}, {"topic_id": ["x"]}, {"topic_id": []}, {"topic_id": False}, {"topic_id": ""}):
        with pytest.raises(ValueError):
            world.shows().vote(show_id, {**good, **change})
    with pytest.raises(ValueError):
        world.shows().vote(show_id, {key: good[key] for key in ("digest_id", "claim_id")})
    with pytest.raises(ShowNotFound):
        world.shows().vote("missing", good)
    path = world.root / "clip_votes.json"
    assert not path.exists()
    key = f"{clip['digest_id']}:{clip['claim_id']}"
    damaged = {topic: {"rating": "best", "voted_at": "2026"}, "gone": {"voted_at": "2026"}, "": {"rating": "down"}}
    path.write_text(json.dumps({"votes": {key: damaged, "x": []}}))
    assert len(world.shows().get(show_id)["other_clips"]) == 1
    # Voting leaves damaged rows in the file, since they cannot be rebuilt.
    world.shows().vote(show_id, good)
    saved = json.loads(path.read_text())["votes"]
    assert saved["x"] == [] and saved[key][topic] == damaged[topic] and saved[key][""]["rating"] == "up"
    path.write_text("[")
    assert world.shows().vote(show_id, good)["other_clips"][0]["rating"] == "up"
    assert len(list(world.root.glob("clip_votes.json.damaged-*"))) == 1
