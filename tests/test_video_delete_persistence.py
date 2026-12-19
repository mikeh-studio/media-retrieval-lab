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


def test_delete_survives_restart(tmp_path):
    library = VideoLibrary(data_dir=str(tmp_path), processor=EmptyProcessor())
    library.videos["ABCDEFGHIJK"] = {
        "title": "Synthetic empty transcript",
        "url": "https://www.youtube.com/watch?v=ABCDEFGHIJK",
        "language": "en",
        "chunks": [],
    }
    library.save()
    assert (
        "ABCDEFGHIJK" in VideoLibrary(str(tmp_path), processor=EmptyProcessor()).videos
    )
    service = LocalRAGService(engine=SimpleNamespace(library=library), data_dir=tmp_path)
    service.paths = RuntimePaths.for_data_dir(tmp_path, legacy_dir=tmp_path / "legacy")
    service._mark_video_router_stale = Mock()
    service._delete_ask_history = Mock()
    service.delete_video("ABCDEFGHIJK")
    assert (
        "ABCDEFGHIJK"
        not in VideoLibrary(str(tmp_path), processor=EmptyProcessor()).videos
    )
    service._mark_video_router_stale.assert_called_once_with()
    service._delete_ask_history.assert_called_once_with("ABCDEFGHIJK")


def test_delete_saves_while_holding_the_router_lock(tmp_path):
    library = VideoLibrary(data_dir=str(tmp_path), processor=EmptyProcessor())
    library.videos["ABCDEFGHIJK"] = {
        "title": "Synthetic empty transcript",
        "url": "https://www.youtube.com/watch?v=ABCDEFGHIJK",
        "language": "en",
        "chunks": [],
    }
    library.save()
    service = LocalRAGService(engine=SimpleNamespace(library=library), data_dir=tmp_path)
    service.paths = RuntimePaths.for_data_dir(tmp_path, legacy_dir=tmp_path / "legacy")
    service._mark_video_router_stale = Mock()
    service._delete_ask_history = Mock()
    held = []
    original_save = library.save
    library.save = lambda: (held.append(service.video_router_lock.locked()), original_save())
    service.delete_video("ABCDEFGHIJK")
    assert held == [True]


def test_router_drops_video_when_confirmation_fails(tmp_path, monkeypatch):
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
    with service.store.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER fail_confirmation BEFORE UPDATE OF confirmed_at ON deleted_sources
            BEGIN SELECT RAISE(ABORT, 'confirmation failed'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="confirmation failed"):
        service.delete_video("ABCDEFGHIJK")
    routed = service.route_videos("Sailing")
    assert routed["video_ids"] == []
    assert routed["fallback_reason"] == "no_video_profiles"
    assert service.source_background_cache == {}
    assert "ABCDEFGHIJK" not in service.title_cache
