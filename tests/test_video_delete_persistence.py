"""Deleting through the service must survive a library reload."""

import os
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

os.environ["YT_RAG_SKIP_GLOBAL_SERVICE"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "local_preview"))
from local_api import LocalRAGService
from local_preview.runtime_paths import RuntimePaths
from multilingual.video_library import VideoLibrary


class EmptyProcessor:
    embed_dim = 128

    def embedding_metadata(self):
        return {"backend": "hashing", "model": "local_hash", "dim": 128}


VIDEO_ID = "ABCDEFGHIJK"


def open_service(tmp_path):
    library = VideoLibrary(data_dir=str(tmp_path), processor=EmptyProcessor())
    service = LocalRAGService(engine=SimpleNamespace(library=library), data_dir=tmp_path)
    service.paths = RuntimePaths.for_data_dir(tmp_path, legacy_dir=tmp_path / "legacy")
    return service


@pytest.fixture
def service(tmp_path):
    app = open_service(tmp_path)
    library = app.engine.library
    library.videos[VIDEO_ID] = {"title": "Sailing", "language": "en", "chunks": []}
    library.save()
    app.save_ask_history({"video_id": VIDEO_ID, "question": "old"})
    return app


def test_delete_survives_restart(tmp_path, service):
    other = service.save_ask_history({"video_id": "unlisted", "question": "keep"})
    service.save_search_feedback({
        "video_id": VIDEO_ID, "query": "boat", "retrieval_mode": "dense", "label": "relevant",
    })
    service = open_service(tmp_path)
    service._mark_video_router_stale = Mock()
    service.delete_video(VIDEO_ID)
    service._mark_video_router_stale.assert_called_once_with()
    assert not service._feedback_loaded
    assert service.list_ask_history() == [other]
    restarted = open_service(tmp_path)
    assert VIDEO_ID not in restarted.engine.library.videos
    assert restarted.list_ask_history() == [other]
    assert restarted.list_search_feedback()[0]["video_id"] == VIDEO_ID


def test_history_delete_failure_leaves_library_unchanged(tmp_path, service):
    history = service.list_ask_history()
    with service.store.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER fail_delete BEFORE DELETE ON ask_history
            BEGIN SELECT RAISE(ABORT, 'delete failed'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="delete failed"):
        service.delete_video(VIDEO_ID)
    for app in (service, open_service(tmp_path)):
        assert VIDEO_ID in app.engine.library.videos
        assert app.list_ask_history() == history


def test_failed_library_save_loses_history_and_allows_retry(tmp_path, service, monkeypatch):
    library = service.engine.library
    monkeypatch.setattr(library, "save", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        service.delete_video(VIDEO_ID)
    assert service.list_ask_history() == []
    reopened = open_service(tmp_path)
    assert reopened.list_ask_history() == []
    assert reopened.engine.library.videos[VIDEO_ID]["title"] == "Sailing"
    restarted = open_service(tmp_path)
    restarted.delete_video(VIDEO_ID)
    assert VIDEO_ID not in open_service(tmp_path).engine.library.videos


def test_reingest_only_keeps_new_questions(tmp_path, service):
    library = service.engine.library
    service.delete_video(VIDEO_ID)
    library.videos[VIDEO_ID] = {"title": "Re-ingested", "language": "en", "chunks": []}
    library.save()
    assert service.list_ask_history() == []
    new = service.save_ask_history({"video_id": VIDEO_ID, "question": "new"})
    assert service.list_ask_history() == [new]
    assert open_service(tmp_path).list_ask_history() == [new]


def test_failed_save_never_reloads_the_library(service, monkeypatch):
    library = service.engine.library
    monkeypatch.setattr(library, "save", Mock(side_effect=OSError("disk full")))
    monkeypatch.setattr(library, "load", Mock(side_effect=AssertionError("reloaded")))
    with pytest.raises(OSError, match="disk full"):
        service.delete_video(VIDEO_ID)
    library.load.assert_not_called()


def test_delete_saves_while_holding_the_router_lock(service):
    library = service.engine.library
    original_save = library.save

    def check_save():
        assert service.video_router_lock.locked()
        with service.store.read() as conn:
            assert not conn.execute("SELECT 1 FROM ask_history").fetchone()
        original_save()

    library.save = Mock(side_effect=check_save)
    service.delete_video(VIDEO_ID)
    library.save.assert_called_once_with()


def test_router_drops_deleted_video(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_VIDEO_ROUTER_SCORE", "profile")
    processor = EmptyProcessor()
    processor.generate_embeddings = lambda rows: [[1.0] * 128 for _ in rows]
    processor.encode_query = lambda query, language: [[1.0] * 128]
    library = VideoLibrary(data_dir=str(tmp_path), processor=processor)
    library.videos["ABCDEFGHIJK"] = {"title": "Sailing", "language": "en", "chunks": []}
    library.save()
    service = LocalRAGService(engine=SimpleNamespace(library=library), data_dir=tmp_path)
    service.paths = RuntimePaths.for_data_dir(tmp_path, legacy_dir=tmp_path / "legacy")
    assert service.route_videos("Sailing")["video_ids"] == ["ABCDEFGHIJK"]
    service.source_background_cache = {"ABCDEFGHIJK": "Sailing"}
    service.title_cache["ABCDEFGHIJK"] = "Sailing"
    service.delete_video(VIDEO_ID)
    routed = service.route_videos("Sailing")
    assert routed["video_ids"] == []
    assert routed["fallback_reason"] == "no_video_profiles"
    assert service.source_background_cache == {}
    assert "ABCDEFGHIJK" not in service.title_cache
