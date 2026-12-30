"""Topics and show pages with synthetic questions, digests and model replies."""

import json
import threading
from types import SimpleNamespace

import pytest

from local_preview.digest import DigestService
from local_preview.shows import ShowNotFound, ShowService
from local_preview.topics import MAX_SAVED_QUESTIONS, MAX_TOPICS, TopicError, TopicNotFound, TopicService


def _options(payload):
    return {"language": "en", "provider": "chatgpt", "model": "default", **payload}


@pytest.fixture
def world(tmp_path):
    """Topics and shows over one library, with a scripted model."""
    state = SimpleNamespace(tick=0, earlier=[], replies=[], requests=[])
    library = SimpleNamespace(videos={})

    def clock():
        state.tick += 1
        return f"2026-03-01T00:{state.tick // 60:02}:{state.tick % 60:02}+00:00"

    def llm(**request):
        state.requests.append(json.loads(request["user_message"]))
        reply = state.replies.pop(0)
        reply = reply(state.requests[-1]) if callable(reply) else reply
        return {"text": reply if isinstance(reply, str) else json.dumps(reply)}

    digests = DigestService(
        tmp_path, library=library, retrieve_fn=None, key_areas_fn=None, llm=llm,
        clock=clock, ingest_log_paths=list,
    )
    digests.directory.mkdir(parents=True, exist_ok=True)

    def episode(source_id, *clips, show="Paper Radio", day=1, number=None):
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
        return ShowService(tmp_path, library=library, digests=lambda: digests, topics=topics, options=_options, llm=llm)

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
    assert topics.questions_path.read_text() == "not json"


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
    world.replies = [_sorted(["GLUE", "Boat  Folding", "Paper"], 1, 2, 1, 2, 9, 3, 3, 0)]
    topics.suggest({})
    assert world.requests[-1]["known_topics"] == ["Boat folding", "Glue"]
    assert _names(world, "approved") == ["Boat folding"]
    assert _names(world, "suggested") == ["Paper"]


@pytest.mark.parametrize("bad", ["not json", _sorted(["Boats"], 1), _sorted(["Boats"], 1, 1, 1), {"topics": [{"name": 4}]}])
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
        _found([1, 9, 1], [1, 2], [2], [True]), _checked(3, 2, 3, 0),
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
    world.replies = [_found([]), _found([])]
    world.shows().match(show_id, {})
    sent = [([t["name"] for t in r["topics"]], [c["text"] for c in r["clips"]]) for r in world.requests[2:]]
    assert sent == [(["Bow folds"], ["Fold the bow"]), (["Bow folds", "Glue"], ["Fold twice"])]


def test_a_failed_request_keeps_finished_ones_and_a_retry_continues(world):
    for number in range(3):
        world.episode(f"e{number}", (f"Point {number}", 2), day=number + 1)
    world.topics().save({"name": "Folding"})
    show_id = _show_id(world)
    world.replies = [*ONE_CLIP, "not json", {"clips": None}]
    with pytest.raises(TopicError):
        world.shows().match(show_id, {})
    page = world.shows().get(show_id)
    assert page["unchecked_count"] == 2
    assert [clip["text"] for clip in page["topics"][0]["clips"]] == ["Point 0"]
    world.replies = [_found([]), _found([])]
    assert world.shows().match(show_id, {})["unchecked_count"] == 0
    assert len(world.requests) == 6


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


@pytest.mark.parametrize("bad", [_found([1]), _found([1], [], []), {"clips": []}, {"clips": [{"clip": 1}] * 2}])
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
    world.replies = [_found([])]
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
