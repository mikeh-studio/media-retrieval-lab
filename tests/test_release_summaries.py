"""Automatic episode summaries with synthetic feeds, sources and a fake digest builder."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from local_preview.novelty import NoveltyError
from local_preview.release_summaries import MAX_ATTEMPTS, ReleaseSummaryService
from local_preview.subscriptions import SubscriptionStore
from tests.test_digest import RELEASE, _json_request, app as digest_app  # noqa: F401
from tests.test_subscriptions import PODCAST, Clock, _fetched, _rss, _success, local_api


DAY = 86400


@pytest.fixture
def world(tmp_path):
    """Feed polling and summaries that share a clock, a library and a runtime folder."""
    clock = Clock()
    library = SimpleNamespace(videos={})
    feed = []

    def ingest(subscription, item, show):
        library.videos[item["external_id"]] = {
            "title": item["title"],
            "source": {"show": {"name": show["title"]}, "published_at": item["published_at"]},
        }
        return _success(subscription, item, show)

    store = SubscriptionStore(
        tmp_path, fetch=lambda *a, **k: _fetched(_rss(*feed)), ingest_podcast=ingest, clock=clock,
    )
    build = Mock(side_effect=lambda payload: {
        "digest_id": f"digest_{payload['source_ids'][0]}",
        "provider": payload.get("provider") or "chatgpt",
        "model": payload.get("model") or "default",
        "releases": [{"tldr": "Two folds make a boat."}],
    })

    def service():
        return ReleaseSummaryService(
            tmp_path, library=library, subscription_store=lambda: store,
            build_digest=build, clock=clock,
        )

    def publish(guid):
        clock.advance(60)
        feed.append((guid, f"Episode {guid}", 800))
        for row in store.list():
            store.poll(row["id"])

    return SimpleNamespace(
        clock=clock, library=library, store=store, build=build,
        service=service, publish=publish, path=tmp_path / "release_summaries.json",
    )


def _tick(service):
    service.queue_new()
    service.run_queued()
    return service.list()


def test_only_releases_indexed_after_opting_in_are_summarized_once(world):
    sub = world.store.create({"url": PODCAST, "auto_ingest": True})
    world.publish("backlog")
    world.publish("before")
    assert "before" in world.library.videos
    service = world.service()
    assert _tick(service) == []

    world.clock.advance(60)
    world.store.update(sub["id"], {
        "auto_summarize": True, "summary_language": "ja",
        "summary_provider": "codex_cli", "summary_model": "small",
    })
    assert _tick(service) == []
    world.publish("after")
    [row] = _tick(service)
    assert row["source_id"] == "after"
    assert row["title"] == "Episode after"
    assert row["show"] == "Paper Radio"
    assert row["status"] == "ready"
    assert row["digest_id"] == "digest_after"
    assert row["tldr"] == "Two folds make a boat."
    world.build.assert_called_once_with({
        "source_ids": ["after"], "language": "ja", "provider": "codex_cli", "model": "small",
    })
    # Neither another check nor a restart pays for the same episode twice.
    _tick(service)
    _tick(world.service())
    world.build.assert_called_once()
    assert world.path.stat().st_mode & 0o777 == 0o600

    # Episodes indexed while the option was off stay unsummarized.
    world.store.update(sub["id"], {"auto_summarize": False})
    world.publish("while-off")
    world.clock.advance(60)
    world.store.update(sub["id"], {"auto_summarize": True})
    assert [row["source_id"] for row in _tick(service)] == ["after"]


def test_failure_is_shown_then_retried_daily_up_to_the_limit(world):
    world.store.create({"url": PODCAST, "auto_ingest": True, "auto_summarize": True})
    world.publish("seen")
    world.publish("fold")
    world.build.side_effect = NoveltyError("The classifier did not decide every claim.")
    service = world.service()
    for attempt in range(1, MAX_ATTEMPTS + 1):
        [row] = _tick(service)
        assert row["status"] == "failed"
        assert row["error"]["message"] == "The classifier did not decide every claim."
        _tick(service)
        assert world.build.call_count == attempt
        world.clock.advance(DAY)
    _tick(service)
    assert world.build.call_count == MAX_ATTEMPTS

    # A request starts over, with the provider chosen now.
    world.build.side_effect = lambda payload: {
        "digest_id": "digest_fold", "provider": payload["provider"], "model": "m",
        "releases": [{"tldr": "Better."}],
    }
    assert service.request({"source_id": "fold", "provider": "claude"})["status"] == "queued"
    [row] = _tick(service)
    assert (row["status"], row["provider"], row["error"]) == ("ready", "claude", None)


def test_unexpected_errors_do_not_expose_details_or_stop_the_queue(world):
    for guid in ("one", "two"):
        world.library.videos[guid] = {"title": guid, "published_at": "2026-11-17"}
    succeed = world.build.side_effect
    world.build.side_effect = [RuntimeError("secret path"), succeed({"source_ids": ["two"]})]
    service = world.service()
    service.request({"source_id": "one"})
    world.clock.advance(1)
    service.request({"source_id": "two"})
    rows = {row["source_id"]: row for row in _tick(service)}
    assert rows["one"]["error"]["code"] == "INTERNAL_ERROR"
    assert "secret" not in json.dumps(rows)
    assert rows["two"]["status"] == "ready"


def test_interrupted_summary_is_requeued_and_deleted_source_is_not_retried(world):
    for guid in ("cut-off", "deleted"):
        world.library.videos[guid] = {"title": guid}
    service = world.service()
    service.request({"source_id": "cut-off"})
    service._update("cut-off", status="running", attempts=1)
    service.request({"source_id": "deleted"})
    del world.library.videos["deleted"]

    restarted = world.service()
    restarted.recover()
    rows = {row["source_id"]: row for row in _tick(restarted)}
    assert rows["cut-off"]["status"] == "ready"
    assert rows["deleted"]["error"]["message"] == "This episode is no longer in the library."
    world.clock.advance(DAY)
    _tick(restarted)
    assert world.build.call_count == 1


def test_podcast_finished_between_polls_is_picked_up(world):
    world.store.create({"url": PODCAST, "auto_ingest": True, "auto_summarize": True})
    world.publish("seen")
    world.store.ingest_podcast = lambda *_: {
        "status": "ingesting", "reason": None, "source_id": "fold", "job_id": "job",
    }
    world.store.podcast_status = Mock(return_value=None)
    world.publish("fold")
    service = world.service()
    assert _tick(service) == []
    world.library.videos["fold"] = {"title": "Fold"}
    world.store.podcast_status.return_value = {"status": "ingested", "reason": None, "source_id": "fold"}
    assert [row["status"] for row in _tick(service)] == ["ready"]


@pytest.mark.parametrize("options", [
    {"auto_summarize": True}, {"auto_ingest": True, "auto_summarize": "yes"},
    {"summary_language": "fr"}, {"summary_provider": "unknown"}, {"summary_model": 3},
])
def test_invalid_summary_settings_are_rejected(world, options):
    with pytest.raises(ValueError):
        world.store.create({"url": PODCAST, **options})


def test_subscription_saved_before_summaries_reads_as_off(world):
    sub = world.store.create({"url": PODCAST, "auto_ingest": True})
    state = json.loads(world.store.subscriptions_path.read_text())
    for key in ("auto_summarize", "summary_language", "summary_provider", "summary_model", "summarize_since"):
        del state["subscriptions"][sub["id"]][key]
    world.store.subscriptions_path.write_text(json.dumps(state))
    assert world.store.list()[0]["auto_summarize"] is False
    assert _tick(world.service()) == []
    updated = world.store.update(sub["id"], {"auto_summarize": True})
    assert updated["summarize_since"] == world.clock().isoformat()


def test_requested_summary_uses_the_real_digest_builder(digest_app, monkeypatch):  # noqa: F811
    service, _ = digest_app
    monkeypatch.setattr(local_api, "SERVICE", service)
    path = "/v1/release-summaries"
    body = {"source_id": RELEASE, "language": "en", "provider": "chatgpt"}
    assert _json_request("POST", path, body, authenticated=False)[0] == 403
    assert _json_request("POST", path, {})[0] == 400
    assert _json_request("POST", path, {"source_id": "missing"})[0] == 404
    status, data = _json_request("POST", path, body)
    assert (status, data["summary"]["status"]) == (202, "queued")
    service.release_summaries().run_queued()
    [row] = _json_request("GET", path)[1]["summaries"]
    assert row["status"] == "ready"
    digest = _json_request("GET", f"/v1/digest/{row['digest_id']}")[1]["digest"]
    assert [release["source_id"] for release in digest["releases"]] == [RELEASE]
    assert digest["releases"][0]["highlights"]


def test_a_finished_summary_is_rebuilt_once_it_is_out_of_date(world):
    world.library.videos["a"] = {"title": "A", "source": {}}
    usable = {}
    service = ReleaseSummaryService(
        world.path.parent, library=world.library, subscription_store=lambda: world.store,
        build_digest=world.build, latest_releases=lambda: usable, clock=world.clock,
    )
    service.request({"source_id": "a"})
    service.run_queued()
    usable["a"] = {}
    assert service.request({"source_id": "a"})["status"] == "ready"
    usable.clear()
    assert service.request({"source_id": "a"})["status"] == "queued"
    service.run_queued()
    assert world.build.call_count == 2
