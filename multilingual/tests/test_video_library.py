"""Tests for the multilingual VideoLibrary class."""

import os
import json
import tempfile
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

import faiss


class FakeProcessor:
    """Minimal fake processor for testing without loading real models."""

    def __init__(self):
        self.embed_dim = 768
        self.tokenizers = {"ja": True, "en": True}

    def embedding_metadata(self):
        return {
            "backend": "hashing",
            "model": "local_hash",
            "dim": int(self.embed_dim),
        }

    def extract_video_id(self, url):
        import re

        patterns = [
            r"(?:youtube\.com\/watch\?v=)([a-zA-Z0-9_-]+)",
            r"(?:youtu\.be\/)([a-zA-Z0-9_-]+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, url)
            if match:
                return match.group(1)
        if re.match(r"^[a-zA-Z0-9_-]{11}$", url):
            return url
        return None

    def process_transcript(self, transcript, language):
        lines = []
        for seg in transcript:
            text = (
                seg.get("text", "")
                if isinstance(seg, dict)
                else getattr(seg, "text", "")
            )
            start = float(
                seg.get("start", 0.0)
                if isinstance(seg, dict)
                else getattr(seg, "start", 0.0)
            )
            duration = float(
                seg.get("duration", 0.0)
                if isinstance(seg, dict)
                else getattr(seg, "duration", 0.0)
            )
            if text.strip():
                lines.append(
                    {
                        "start": start,
                        "duration": duration,
                        "raw_text": text.strip(),
                        "embed_text": text.strip(),
                    }
                )
        return lines

    def chunk_by_time_with_overlap(self, lines, window=60, overlap=15):
        chunks = []
        for line in lines:
            chunks.append(
                {
                    "start": line["start"],
                    "end": line["start"] + line["duration"],
                    "raw_text": line["raw_text"],
                    "embed_text": line["embed_text"],
                }
            )
        return chunks

    def generate_embeddings(self, chunks):
        n = len(chunks)
        rng = np.random.RandomState(42)
        emb = rng.randn(n, self.embed_dim).astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / norms

    def encode_query(self, query, language=None):
        self.last_query_language = language
        rng = np.random.RandomState(hash(query) % 2**31)
        emb = rng.randn(1, self.embed_dim).astype("float32")
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / norms


def _make_transcript(n_segments=5, start_offset=0.0, language="ja"):
    """Create a fake transcript with n segments."""
    segments = []
    for i in range(n_segments):
        if language == "ja":
            text = f"テスト文{i + 1}"
        else:
            text = f"Test sentence {i + 1}"
        segments.append(
            {
                "text": text,
                "start": start_offset + i * 10.0,
                "duration": 8.0,
            }
        )
    return segments


@pytest.fixture
def tmp_data_dir():
    with tempfile.TemporaryDirectory() as d:
        yield d


@pytest.fixture
def library(tmp_data_dir):
    from multilingual.video_library import VideoLibrary

    return VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())


class TestVideoLibraryBasics:
    """Test basic library operations."""

    def test_empty_library(self, library):
        assert library.list_videos() == []
        assert library.total_chunks == 0
        assert library.index is None

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_add_video(self, mock_api_cls, library):
        from multilingual.video_library import CHUNKING_VERSION

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api

        vid = library.add_video("https://www.youtube.com/watch?v=abc12345678")
        assert vid == "abc12345678"
        assert len(library.videos) == 1
        assert library.total_chunks == 5
        assert library.index is not None
        assert library.index.ntotal == 5
        # Default language is "ja"
        assert library.videos["abc12345678"]["language"] == "ja"
        assert library.videos["abc12345678"]["full_transcript"]["segment_count"] == 5
        assert library.videos["abc12345678"]["summary_cache"] == {}
        assert library.videos["abc12345678"]["chunking"]["version"] == CHUNKING_VERSION
        assert library.video_chunking_is_stale("abc12345678") is False

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_add_english_video(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(4, language="en")
        mock_api_cls.return_value = mock_api

        vid = library.add_video(
            "https://www.youtube.com/watch?v=eng12345678", language="en"
        )
        assert vid == "eng12345678"
        assert library.videos["eng12345678"]["language"] == "en"
        assert library.total_chunks == 4
        # Verify transcript was fetched with English codes
        mock_api.fetch.assert_called_once_with("eng12345678", languages=["en", "en-US"])

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_add_duplicate_video(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3)
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        assert len(library.videos) == 1

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_add_multiple_videos(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.side_effect = [_make_transcript(3), _make_transcript(4)]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        library.add_video("https://www.youtube.com/watch?v=xyz98765432")
        assert len(library.videos) == 2
        assert library.total_chunks == 7
        assert library.index.ntotal == 7

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_add_mixed_language_videos(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.side_effect = [
            _make_transcript(3, language="ja"),
            _make_transcript(4, language="en"),
        ]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        assert len(library.videos) == 2
        assert library.videos["jpn12345678"]["language"] == "ja"
        assert library.videos["eng12345678"]["language"] == "en"
        assert library.total_chunks == 7

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_remove_video(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3)
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        library.remove_video("abc12345678")
        assert len(library.videos) == 0
        assert library.total_chunks == 0
        assert library.index is None

    def test_remove_nonexistent_video(self, library):
        with pytest.raises(KeyError):
            library.remove_video("nonexistent_id")

    def test_invalid_url(self, library):
        with pytest.raises(ValueError):
            library.add_video("not-a-url")

    def test_unsupported_language(self, library):
        with pytest.raises(ValueError, match="Unsupported language"):
            library.add_video(
                "https://www.youtube.com/watch?v=abc12345678", language="xx"
            )

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_list_videos_shows_language(self, mock_api_cls, library):
        from multilingual.video_library import CHUNKING_VERSION

        mock_api = MagicMock()
        mock_api.fetch.side_effect = [
            _make_transcript(3, language="ja"),
            _make_transcript(2, language="en"),
        ]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        videos = library.list_videos()
        assert len(videos) == 2
        langs = {v["video_id"]: v["language"] for v in videos}
        assert langs["jpn12345678"] == "ja"
        assert langs["eng12345678"] == "en"
        chunking_versions = {v["video_id"]: v["chunking_version"] for v in videos}
        assert chunking_versions["jpn12345678"] == CHUNKING_VERSION
        assert chunking_versions["eng12345678"] == CHUNKING_VERSION
        assert all(v["chunking_stale"] is False for v in videos)


class TestVideoLibrarySearch:
    """Test search functionality."""

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_returns_results(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        results = library.search("テスト", k=3)
        assert len(results) == 3
        assert all("video_id" in r for r in results)
        assert all("language" in r for r in results)
        assert all("text" in r for r in results)

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_can_scope_to_single_video(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.side_effect = [_make_transcript(3), _make_transcript(3)]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        library.add_video("https://www.youtube.com/watch?v=xyz98765432")
        results = library.search("テスト", k=3, video_id="abc12345678")

        assert results
        assert all(row["video_id"] == "abc12345678" for row in results)

    def test_search_empty_library(self, library):
        results = library.search("テスト", k=3)
        assert results == []

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_k_capped(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(2)
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=abc12345678")
        results = library.search("テスト", k=100)
        assert len(results) <= 2

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_mixed_language(self, mock_api_cls, library):
        """Search across a library with both Japanese and English videos."""
        mock_api = MagicMock()
        mock_api.fetch.side_effect = [
            _make_transcript(3, language="ja"),
            _make_transcript(3, language="en"),
        ]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        results = library.search("test", k=6)
        assert len(results) == 6
        # Results include language info
        languages = {r["language"] for r in results}
        assert len(languages) >= 1

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_results_include_language(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3, language="en")
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        results = library.search("test", k=3)
        assert all(r["language"] == "en" for r in results)


class TestVideoLibraryPersistence:
    """Test save/load functionality."""

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_save_and_load(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import CHUNKING_VERSION, VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api

        lib1 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib1.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib1.videos["abc12345678"]["summary_cache"] = {
            "en:chatgpt:5": {
                "version": 1,
                "generated_at": "2026-01-01T00:00:00+00:00",
                "source_fingerprint": "abc123",
                "result": {"summary": []},
            }
        }
        lib1.save()

        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert len(lib2.videos) == 1
        assert lib2.index is not None
        assert lib2.index.ntotal == 5
        assert len(lib2.chunk_map) == 5
        assert lib2.videos["abc12345678"]["full_transcript"]["segment_count"] == 5
        assert lib2.videos["abc12345678"]["summary_cache"] == {}
        assert lib2.videos["abc12345678"]["chunking"]["version"] == CHUNKING_VERSION
        assert lib2.video_chunking_is_stale("abc12345678") is False

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_load_legacy_layout_preserves_summary_cache(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib._rebuild_chunk_map()
        embeddings = lib.processor.generate_embeddings(
            lib.videos["abc12345678"]["chunks"]
        )
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, os.path.join(tmp_data_dir, "library.faiss"))

        legacy_meta = {
            "library_metadata": {
                "chunking": lib.current_chunking_metadata(),
            },
            "videos": {
                "abc12345678": {
                    "url": lib.videos["abc12345678"]["url"],
                    "title": lib.videos["abc12345678"]["title"],
                    "language": lib.videos["abc12345678"]["language"],
                    "chunks": lib.videos["abc12345678"]["chunks"],
                    "full_transcript": lib.videos["abc12345678"]["full_transcript"],
                    "summary_cache": {
                        "en:chatgpt:5": {
                            "version": 1,
                            "generated_at": "2026-01-01T00:00:00+00:00",
                            "source_fingerprint": "abc123",
                            "result": {"summary": []},
                        }
                    },
                }
            },
            "chunk_map": lib.chunk_map,
        }
        with open(
            os.path.join(tmp_data_dir, "library_meta.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump(legacy_meta, fh, ensure_ascii=False, indent=2)

        loaded = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert "en:chatgpt:5" in loaded.videos["abc12345678"]["summary_cache"]

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_save_preserves_language(self, mock_api_cls, tmp_data_dir):
        """Verify language metadata survives save/load cycle."""
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.side_effect = [
            _make_transcript(3, language="ja"),
            _make_transcript(2, language="en"),
        ]
        mock_api_cls.return_value = mock_api

        lib1 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib1.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        lib1.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        lib1.save()

        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert lib2.videos["jpn12345678"]["language"] == "ja"
        assert lib2.videos["eng12345678"]["language"] == "en"

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_save_creates_files(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3)
        mock_api_cls.return_value = mock_api

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib.save()

        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        record_path = os.path.join(
            tmp_data_dir, "library", "videos", "abc12345678", "record.json"
        )
        assert os.path.exists(manifest_path)
        assert os.path.exists(record_path)
        assert os.path.exists(os.path.join(tmp_data_dir, "index", "library.faiss"))
        assert (os.stat(manifest_path).st_mode & 0o777) == 0o600
        with open(record_path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
        assert "summary_cache" not in record

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_load_backfills_missing_summary_cache(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3)
        mock_api_cls.return_value = mock_api

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib._rebuild_chunk_map()
        embeddings = lib.processor.generate_embeddings(
            lib.videos["abc12345678"]["chunks"]
        )
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        faiss.write_index(index, os.path.join(tmp_data_dir, "library.faiss"))
        legacy_meta = {
            "library_metadata": {
                "chunking": lib.current_chunking_metadata(),
            },
            "videos": {
                "abc12345678": {
                    "url": lib.videos["abc12345678"]["url"],
                    "title": lib.videos["abc12345678"]["title"],
                    "language": lib.videos["abc12345678"]["language"],
                    "chunks": lib.videos["abc12345678"]["chunks"],
                    "full_transcript": lib.videos["abc12345678"]["full_transcript"],
                }
            },
            "chunk_map": lib.chunk_map,
        }
        with open(
            os.path.join(tmp_data_dir, "library_meta.json"), "w", encoding="utf-8"
        ) as fh:
            json.dump(legacy_meta, fh, ensure_ascii=False, indent=2)

        loaded = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert loaded.videos["abc12345678"]["summary_cache"] == {}

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_load_legacy_chunking_metadata_marks_video_stale(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import LEGACY_CHUNKING_VERSION, VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3)
        mock_api_cls.return_value = mock_api

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib.save()

        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(manifest_path, "r", encoding="utf-8") as fh:
            meta = json.load(fh)
        meta.pop("library_metadata", None)
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=2)
        record_path = os.path.join(
            tmp_data_dir, "library", "videos", "abc12345678", "record.json"
        )
        with open(record_path, "r", encoding="utf-8") as fh:
            record = json.load(fh)
        record.pop("chunking", None)
        with open(record_path, "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2)

        loaded = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert (
            loaded.videos["abc12345678"]["chunking"]["version"]
            == LEGACY_CHUNKING_VERSION
        )
        assert loaded.video_chunking_is_stale("abc12345678") is True

    def test_load_nonexistent(self, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert len(lib.videos) == 0

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_save_empty_library(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        lib = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        lib.save()
        assert os.path.exists(os.path.join(tmp_data_dir, "library", "library.json"))


class TestDominantLanguage:
    """Test _dominant_language() heuristic."""

    def test_empty_library(self, library):
        assert library._dominant_language() is None

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_single_language(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3, language="en")
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        assert library._dominant_language() == "en"

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_mixed_language_majority_wins(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.side_effect = [
            _make_transcript(3, language="ja"),
            _make_transcript(2, language="ja"),
            _make_transcript(2, language="en"),
        ]
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        library.add_video("https://www.youtube.com/watch?v=jpn22345678", language="ja")
        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        assert library._dominant_language() == "ja"


class TestSearchLanguageThreading:
    """Test that search() passes language to encode_query."""

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_passes_dominant_language(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3, language="en")
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=eng12345678", language="en")
        library.search("test query", k=2)
        assert library.processor.last_query_language == "en"

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_search_with_explicit_language(self, mock_api_cls, library):
        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(3, language="ja")
        mock_api_cls.return_value = mock_api

        library.add_video("https://www.youtube.com/watch?v=jpn12345678", language="ja")
        library.search("test query", k=2, language="en")
        assert library.processor.last_query_language == "en"

    def test_search_empty_library_no_crash(self, library):
        results = library.search("test", k=3, language="en")
        assert results == []


class TestEmbeddingMetadataReconciliation:
    """Tests for embedding metadata persistence and index staleness handling."""

    @staticmethod
    def _build_library(tmp_data_dir, mock_api_cls, processor=None):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api
        lib = VideoLibrary(data_dir=tmp_data_dir, processor=processor or FakeProcessor())
        lib.add_video("https://www.youtube.com/watch?v=abc12345678")
        lib.save()
        return lib

    @staticmethod
    def _manifest_path(tmp_data_dir):
        return os.path.join(tmp_data_dir, "library", "library.json")

    @staticmethod
    def _index_path(tmp_data_dir):
        return os.path.join(tmp_data_dir, "index", "library.faiss")

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_save_persists_embedding_metadata(self, mock_api_cls, tmp_data_dir):
        self._build_library(tmp_data_dir, mock_api_cls)
        with open(self._manifest_path(tmp_data_dir)) as f:
            manifest = json.load(f)
        assert manifest["library_metadata"]["embedding"] == {
            "backend": "hashing",
            "model": "local_hash",
            "dim": 768,
        }

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_dim_mismatch_triggers_rebuild(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        self._build_library(tmp_data_dir, mock_api_cls)

        small = FakeProcessor()
        small.embed_dim = 128
        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=small)
        assert lib2.index is not None
        assert lib2.index.d == 128
        with open(self._manifest_path(tmp_data_dir)) as f:
            manifest = json.load(f)
        assert manifest["library_metadata"]["embedding"]["dim"] == 128

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_vector_count_drift_triggers_rebuild(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        lib = self._build_library(tmp_data_dir, mock_api_cls)
        expected_chunks = len(lib.chunk_map)

        # Corrupt the on-disk index with a wrong vector count.
        stale = faiss.IndexFlatIP(768)
        stale.add(np.zeros((expected_chunks + 3, 768), dtype="float32"))
        faiss.write_index(stale, self._index_path(tmp_data_dir))

        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert lib2.index.ntotal == expected_chunks

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_index_dimension_drift_triggers_rebuild(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import VideoLibrary

        lib = self._build_library(tmp_data_dir, mock_api_cls)
        expected_chunks = len(lib.chunk_map)

        # Keep matching manifest metadata but replace the FAISS file with a
        # different dimension, as can happen after a partial/corrupt write.
        stale = faiss.IndexFlatIP(128)
        stale.add(np.zeros((expected_chunks, 128), dtype="float32"))
        faiss.write_index(stale, self._index_path(tmp_data_dir))

        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert lib2.index.d == 768
        assert lib2.index.ntotal == expected_chunks

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_hash_fallback_preserves_model_built_index(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        self._build_library(tmp_data_dir, mock_api_cls)

        # Pretend the saved index was built by a real sentence-transformers model.
        manifest_path = self._manifest_path(tmp_data_dir)
        with open(manifest_path) as f:
            manifest = json.load(f)
        model_metadata = {
            "backend": "sentence_transformers",
            "model": "intfloat/multilingual-e5-base",
            "dim": 768,
        }
        manifest["library_metadata"]["embedding"] = model_metadata
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert lib2.index is None
        assert lib2._preserve_saved_index is True
        assert lib2.index_embedding_metadata == model_metadata
        assert lib2.search("テスト", k=3) == []

        # save() must neither delete the good index nor rewrite its metadata.
        lib2.save()
        assert os.path.exists(self._index_path(tmp_data_dir))
        with open(manifest_path) as f:
            manifest = json.load(f)
        assert manifest["library_metadata"]["embedding"] == model_metadata

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_legacy_manifest_assumes_e5_base_and_preserves(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import VideoLibrary

        self._build_library(tmp_data_dir, mock_api_cls)

        # Strip embedding metadata to simulate a pre-upgrade manifest.
        manifest_path = self._manifest_path(tmp_data_dir)
        with open(manifest_path) as f:
            manifest = json.load(f)
        del manifest["library_metadata"]["embedding"]
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        # Hashing processor vs assumed legacy e5-base metadata -> preserve path.
        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert lib2.index is None
        assert lib2._preserve_saved_index is True
        assert os.path.exists(self._index_path(tmp_data_dir))

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_missing_index_with_chunks_rebuilds_when_model_available(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import VideoLibrary

        self._build_library(tmp_data_dir, mock_api_cls)
        os.remove(self._index_path(tmp_data_dir))

        # A processor claiming a real model backend heals the missing index.
        model_processor = FakeProcessor()
        model_processor.embedding_metadata = lambda: {
            "backend": "sentence_transformers",
            "model": "intfloat/multilingual-e5-large",
            "dim": 768,
        }
        lib2 = VideoLibrary(data_dir=tmp_data_dir, processor=model_processor)
        assert lib2.index is not None
        assert lib2.index.ntotal == len(lib2.chunk_map)
        assert os.path.exists(self._index_path(tmp_data_dir))


class TestPerModelIndexScope:
    """A non-default embedding model keeps its own index beside the default."""

    @staticmethod
    def _processor(model_name, dim):
        processor = FakeProcessor()
        processor.embed_dim = dim
        processor.embed_model_name = model_name
        processor.embedding_metadata = lambda: {
            "backend": "sentence_transformers",
            "model": model_name,
            "dim": dim,
        }
        return processor

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_other_model_does_not_touch_default_index(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api
        default = VideoLibrary(
            data_dir=tmp_data_dir, processor=self._processor(DEFAULT_EMBED_MODEL, 768)
        )
        default.add_video("https://www.youtube.com/watch?v=abc12345678")
        default.save()
        default_index = os.path.join(tmp_data_dir, "index", "library.faiss")
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(default_index, "rb") as f:
            default_bytes = f.read()
        with open(manifest_path) as f:
            default_manifest = json.load(f)

        other = VideoLibrary(
            data_dir=tmp_data_dir,
            processor=self._processor("Qwen/Qwen3-Embedding-0.6B", 1024),
        )
        from multilingual.text_processing import embedding_artifact_scope

        scoped_dir = os.path.join(
            tmp_data_dir, "index", embedding_artifact_scope("Qwen/Qwen3-Embedding-0.6B")
        )
        assert other._index_dir() == scoped_dir
        assert other.index.d == 1024
        assert os.path.exists(os.path.join(scoped_dir, "library.faiss"))
        with open(os.path.join(scoped_dir, "embedding.json")) as f:
            assert json.load(f)["embedding"]["model"] == "Qwen/Qwen3-Embedding-0.6B"
        with open(default_index, "rb") as f:
            assert f.read() == default_bytes
        with open(manifest_path) as f:
            assert json.load(f) == default_manifest

        # Reloading either model reuses its own index without a rebuild.
        again = VideoLibrary(
            data_dir=tmp_data_dir,
            processor=self._processor("Qwen/Qwen3-Embedding-0.6B", 1024),
        )
        assert again.index_embedding_metadata["model"] == "Qwen/Qwen3-Embedding-0.6B"
        back = VideoLibrary(
            data_dir=tmp_data_dir, processor=self._processor(DEFAULT_EMBED_MODEL, 768)
        )
        assert back.index.d == 768
        with open(default_index, "rb") as f:
            assert f.read() == default_bytes

    QWEN = "Qwen/Qwen3-Embedding-0.6B"

    def _open(self, tmp_data_dir, model, dim):
        from multilingual.video_library import VideoLibrary

        return VideoLibrary(data_dir=tmp_data_dir, processor=self._processor(model, dim))

    @staticmethod
    def _edit_first_chunk(library, text):
        """Replace one chunk's text, keeping the chunk count, then persist."""
        video_id = next(iter(library.videos))
        library.videos[video_id]["chunks"][0]["embed_text"] = text
        library._rebuild_index()
        library.save()

    def _build_default(self, tmp_data_dir, mock_api_cls, video_ids=("abc12345678",)):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        for video_id in video_ids:
            library.add_video(f"https://www.youtube.com/watch?v={video_id}")
        library.save()
        return library

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_inactive_model_index_rebuilds_after_text_edit(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls)
        self._open(tmp_data_dir, self.QWEN, 1024)
        self._edit_first_chunk(self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768), "new text")
        capsys.readouterr()

        self._open(tmp_data_dir, self.QWEN, 1024)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out
        # Once rebuilt, the same model reopens without another rebuild.
        self._open(tmp_data_dir, self.QWEN, 1024)
        assert "Index is stale" not in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_default_index_rebuilds_after_edit_under_other_model(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls)
        self._edit_first_chunk(self._open(tmp_data_dir, self.QWEN, 1024), "edited elsewhere")
        capsys.readouterr()

        self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_unfingerprinted_default_index_still_detects_later_edits(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls)
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        manifest["library_metadata"].pop("index_fingerprint")
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

        self._edit_first_chunk(self._open(tmp_data_dir, self.QWEN, 1024), "edited elsewhere")
        capsys.readouterr()
        self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    def test_hash_embeddings_keep_default_directory(self, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        processor = FakeProcessor()
        processor.embed_model_name = "BAAI/bge-m3"
        library = VideoLibrary(data_dir=tmp_data_dir, processor=processor)
        assert library._index_dir() == os.path.join(tmp_data_dir, "index")

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_removing_a_source_purges_every_model_router(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL, embedding_artifact_scope
        from multilingual.video_routing import ROUTER_ARTIFACT_FILES

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        self._open(tmp_data_dir, self.QWEN, 1024)
        directories = [
            os.path.join(tmp_data_dir, "index"),
            os.path.join(tmp_data_dir, "index", embedding_artifact_scope(self.QWEN)),
        ]
        for directory in directories:
            for name in ROUTER_ARTIFACT_FILES:
                with open(os.path.join(directory, name), "w") as f:
                    f.write("transcript excerpt")

        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        library.remove_video("def12345678")
        library.save()
        for directory in directories:
            for name in ROUTER_ARTIFACT_FILES:
                assert not os.path.exists(os.path.join(directory, name))

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_leftover_source_folder_does_not_purge_routers_on_later_saves(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_routing import ROUTER_ARTIFACT_FILES

        library = self._build_default(tmp_data_dir, mock_api_cls)
        leftover = os.path.join(tmp_data_dir, "library", "videos", "gone1234567")
        os.makedirs(leftover)
        with open(os.path.join(leftover, "stt_words.json"), "w") as f:
            f.write("[]")
        router_file = os.path.join(tmp_data_dir, "index", ROUTER_ARTIFACT_FILES[1])
        with open(router_file, "w") as f:
            f.write("{}")
        library.save()
        library.save()
        assert os.path.exists(router_file)

    def test_scope_follows_processor_metadata_without_model_attribute(self, tmp_data_dir):
        from multilingual.text_processing import embedding_artifact_scope
        from multilingual.video_library import VideoLibrary

        processor = self._processor(self.QWEN, 1024)
        del processor.embed_model_name
        library = VideoLibrary(data_dir=tmp_data_dir, processor=processor)
        assert library._index_dir() == os.path.join(
            tmp_data_dir, "index", embedding_artifact_scope(self.QWEN)
        )

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_router_purge_skips_linked_model_directories(
        self, mock_api_cls, tmp_data_dir, tmp_path
    ):
        from multilingual.video_routing import ROUTER_ARTIFACT_FILES

        library = self._build_default(
            tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678")
        )
        outside = tmp_path / "other_library_index"
        outside.mkdir()
        outside_file = outside / ROUTER_ARTIFACT_FILES[2]
        outside_file.write_text("someone else's excerpts")
        models_dir = os.path.join(tmp_data_dir, "index", "models")
        os.makedirs(models_dir, exist_ok=True)
        os.symlink(str(outside), os.path.join(models_dir, "linked"))

        library.remove_video("def12345678")
        library.save()
        assert outside_file.exists()

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_scoped_index_without_fingerprint_rebuilds(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import embedding_artifact_scope

        self._build_default(tmp_data_dir, mock_api_cls)
        self._open(tmp_data_dir, self.QWEN, 1024)
        meta_path = os.path.join(
            tmp_data_dir, "index", embedding_artifact_scope(self.QWEN), "embedding.json"
        )
        with open(meta_path) as f:
            bare = json.load(f)["embedding"]
        with open(meta_path, "w") as f:
            json.dump(bare, f)
        capsys.readouterr()

        self._open(tmp_data_dir, self.QWEN, 1024)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_failed_purge_keeps_the_source_listed(self, mock_api_cls, tmp_data_dir):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        library.remove_video("def12345678")

        def fail():
            raise OSError("cannot remove router file")

        library._purge_deleted_source_artifacts = fail
        with pytest.raises(OSError):
            library.save()
        reopened = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        assert "def12345678" in reopened.videos

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_removing_a_source_drops_inactive_chunk_indexes(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL, embedding_artifact_scope

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        self._open(tmp_data_dir, self.QWEN, 1024)
        scoped_dir = os.path.join(tmp_data_dir, "index", embedding_artifact_scope(self.QWEN))
        assert os.path.exists(os.path.join(scoped_dir, "library.faiss"))

        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        library.remove_video("def12345678")
        library.save()
        assert not os.path.exists(os.path.join(scoped_dir, "library.faiss"))
        assert not os.path.exists(os.path.join(scoped_dir, "embedding.json"))
        assert os.path.exists(os.path.join(tmp_data_dir, "index", "library.faiss"))

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_upgrade_adopts_unscoped_index_without_rebuilding(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        import shutil

        from multilingual.text_processing import embedding_artifact_scope

        # Recreate the old single-directory layout for a non-default model:
        # its index in index/ and its metadata in library.json.
        self._build_default(tmp_data_dir, mock_api_cls)
        qwen = self._open(tmp_data_dir, self.QWEN, 1024)
        scoped_dir = os.path.join(tmp_data_dir, "index", embedding_artifact_scope(self.QWEN))
        shutil.copy(
            os.path.join(scoped_dir, "library.faiss"),
            os.path.join(tmp_data_dir, "index", "library.faiss"),
        )
        shutil.rmtree(os.path.join(tmp_data_dir, "index", "models"))
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        manifest["library_metadata"]["embedding"] = qwen.processor.embedding_metadata()
        manifest["library_metadata"].pop("index_fingerprint", None)
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)
        capsys.readouterr()

        adopted = self._open(tmp_data_dir, self.QWEN, 1024)
        output = capsys.readouterr().out
        assert "Generating embeddings" not in output and "Index is stale" not in output
        assert adopted.index.d == 1024
        assert not os.path.exists(scoped_dir)

    @staticmethod
    def _rewrite_manifest_embedding(tmp_data_dir, embedding):
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(manifest_path) as f:
            manifest = json.load(f)
        manifest["library_metadata"].pop("index_fingerprint", None)
        if embedding is None:
            manifest["library_metadata"].pop("embedding", None)
        else:
            manifest["library_metadata"]["embedding"] = embedding
        with open(manifest_path, "w") as f:
            json.dump(manifest, f)

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_adopted_index_rebuilds_when_its_prompt_changed(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        gemma = "google/embeddinggemma-300m"
        self._build_default(tmp_data_dir, mock_api_cls)
        # A pre-prompt EmbeddingGemma index left in index/ by the old layout.
        self._rewrite_manifest_embedding(
            tmp_data_dir, self._processor(gemma, 768).embedding_metadata()
        )
        capsys.readouterr()

        self._open(tmp_data_dir, gemma, 768)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_metadata_free_manifest_adopts_legacy_e5_base_index(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        self._build_default(tmp_data_dir, mock_api_cls)
        self._rewrite_manifest_embedding(tmp_data_dir, None)
        capsys.readouterr()

        library = self._open(tmp_data_dir, "intfloat/multilingual-e5-base", 768)
        output = capsys.readouterr().out
        assert "Generating embeddings" not in output and "Index is stale" not in output
        assert library.index.ntotal == len(library.chunk_map)

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_hash_index_returns_after_delete_under_other_model(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api
        hashed = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        for video_id in ("abc12345678", "def12345678"):
            hashed.add_video(f"https://www.youtube.com/watch?v={video_id}")
        hashed.save()

        qwen = self._open(tmp_data_dir, self.QWEN, 1024)
        qwen.remove_video_and_save("def12345678")

        reopened = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        assert reopened.index is not None
        assert reopened.index.ntotal == len(reopened.chunk_map) > 0

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_failed_delete_restores_the_live_library(self, mock_api_cls, tmp_data_dir):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        chunks_before = list(library.chunk_map)
        working_purge = library._purge_deleted_source_artifacts

        def fail():
            raise OSError("cannot remove router file")

        library._purge_deleted_source_artifacts = fail
        with pytest.raises(OSError):
            library.remove_video_and_save("def12345678")
        assert "def12345678" in library.videos
        assert library.chunk_map == chunks_before

        library._purge_deleted_source_artifacts = working_purge
        library.remove_video_and_save("def12345678")
        assert "def12345678" not in self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768).videos

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_metadata_free_default_index_is_fingerprinted_before_other_edits(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        self._build_default(tmp_data_dir, mock_api_cls)
        self._rewrite_manifest_embedding(tmp_data_dir, None)
        self._edit_first_chunk(self._open(tmp_data_dir, self.QWEN, 1024), "edited elsewhere")
        capsys.readouterr()

        self._open(tmp_data_dir, "intfloat/multilingual-e5-base", 768)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_record_cleanup_failure_after_commit_keeps_delete(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        record = os.path.join(tmp_data_dir, "library", "videos", "def12345678", "record.json")
        real_remove = os.remove

        def remove(path, *args, **kwargs):
            if path == record:
                raise OSError("read-only record")
            return real_remove(path, *args, **kwargs)

        from multilingual.video_library import LibraryCleanupError

        with patch("multilingual.video_library.os.remove", side_effect=remove):
            with pytest.raises(LibraryCleanupError) as raised:
                library.remove_video_and_save("def12345678")
        # The message reaches the API, so it carries no local paths.
        assert "record.json" not in str(raised.value)
        # The delete is committed, so the live library agrees with the disk.
        assert "def12345678" not in library.videos
        assert "def12345678" not in self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768).videos

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_legacy_layout_index_is_adopted_without_writes(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        import shutil

        self._build_default(tmp_data_dir, mock_api_cls)
        library = self._open(tmp_data_dir, "intfloat/multilingual-e5-large", 768)
        legacy_meta = {
            "library_metadata": {"chunking": library.current_chunking_metadata()},
            "videos": {
                video_id: {
                    "url": data["url"],
                    "title": data["title"],
                    "language": data["language"],
                    "chunks": data["chunks"],
                }
                for video_id, data in library.videos.items()
            },
        }
        shutil.move(
            os.path.join(tmp_data_dir, "index", "library.faiss"),
            os.path.join(tmp_data_dir, "library.faiss"),
        )
        shutil.rmtree(os.path.join(tmp_data_dir, "index"))
        shutil.rmtree(os.path.join(tmp_data_dir, "library"))
        with open(os.path.join(tmp_data_dir, "library_meta.json"), "w") as f:
            json.dump(legacy_meta, f)
        capsys.readouterr()

        adopted = self._open(tmp_data_dir, "intfloat/multilingual-e5-base", 768)
        output = capsys.readouterr().out
        assert "Generating embeddings" not in output and "Index is stale" not in output
        assert adopted.index.ntotal == len(adopted.chunk_map)
        assert not os.path.exists(os.path.join(tmp_data_dir, "library"))
        assert not os.path.exists(os.path.join(tmp_data_dir, "index"))

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_inspection_load_never_rebuilds_or_writes(self, mock_api_cls, tmp_data_dir):
        from multilingual.video_library import VideoLibrary

        mock_api = MagicMock()
        mock_api.fetch.return_value = _make_transcript(5)
        mock_api_cls.return_value = mock_api
        hashed = VideoLibrary(data_dir=tmp_data_dir, processor=FakeProcessor())
        hashed.add_video("https://www.youtube.com/watch?v=abc12345678")
        hashed.save()
        index_file = os.path.join(tmp_data_dir, "index", "library.faiss")
        os.remove(index_file)

        inspected = VideoLibrary(
            data_dir=tmp_data_dir, processor=FakeProcessor(), reconcile_index=False
        )
        assert inspected.index is None
        assert not os.path.exists(index_file)

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_load_time_rebuild_does_not_rewrite_the_shared_manifest(
        self, mock_api_cls, tmp_data_dir
    ):
        self._build_default(tmp_data_dir, mock_api_cls)
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        before = os.stat(manifest_path).st_mtime_ns
        with open(manifest_path) as f:
            manifest_before = f.read()

        self._open(tmp_data_dir, self.QWEN, 1024)
        with open(manifest_path) as f:
            assert f.read() == manifest_before
        assert os.stat(manifest_path).st_mtime_ns == before

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_interrupted_sidecar_write_forces_a_rebuild(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import embedding_artifact_scope
        from multilingual.video_library import _atomic_library_path

        self._build_default(tmp_data_dir, mock_api_cls)
        qwen = self._open(tmp_data_dir, self.QWEN, 1024)
        sidecar = os.path.join(
            tmp_data_dir, "index", embedding_artifact_scope(self.QWEN), "embedding.json"
        )
        real_atomic = _atomic_library_path

        def failing(path):
            if path == sidecar:
                raise OSError("disk full")
            return real_atomic(path)

        qwen._rebuild_index()
        with patch("multilingual.video_library._atomic_library_path", side_effect=failing):
            with pytest.raises(OSError):
                qwen._write_index_artifacts(qwen.index_embedding_metadata, "x")
        assert not os.path.exists(sidecar)
        capsys.readouterr()
        self._open(tmp_data_dir, self.QWEN, 1024)
        assert "Index is stale" in capsys.readouterr().out

    def test_linked_active_model_directory_is_refused(self, tmp_data_dir, tmp_path):
        from multilingual.text_processing import embedding_artifact_scope
        from multilingual.video_library import VideoLibrary

        outside = tmp_path / "someone_else"
        outside.mkdir()
        scoped = os.path.join(tmp_data_dir, "index", embedding_artifact_scope(self.QWEN))
        os.makedirs(os.path.dirname(scoped), exist_ok=True)
        os.symlink(str(outside), scoped)
        library = VideoLibrary.__new__(VideoLibrary)
        library.data_dir = tmp_data_dir
        library.processor = self._processor(self.QWEN, 1024)
        with pytest.raises(ValueError, match="linked"):
            library._index_dir()

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_default_load_rebuild_keeps_sources_added_meanwhile(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls)
        self._edit_first_chunk(self._open(tmp_data_dir, self.QWEN, 1024), "edited elsewhere")
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        processor = self._processor(DEFAULT_EMBED_MODEL, 768)
        real_generate = processor.generate_embeddings

        def generate_while_another_process_ingests(chunks):
            # Another process lists a new source while this rebuild embeds.
            with open(manifest_path) as f:
                manifest = json.load(f)
            manifest["videos"].append("new12345678")
            with open(manifest_path, "w") as f:
                json.dump(manifest, f)
            return real_generate(chunks)

        processor.generate_embeddings = generate_while_another_process_ingests
        from multilingual.video_library import VideoLibrary

        VideoLibrary(data_dir=tmp_data_dir, processor=processor)
        with open(manifest_path) as f:
            assert "new12345678" in json.load(f)["videos"]

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_baseline_fingerprint_is_saved_before_records_change(
        self, mock_api_cls, tmp_data_dir, capsys
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls)
        self._rewrite_manifest_embedding(
            tmp_data_dir, self._processor(DEFAULT_EMBED_MODEL, 768).embedding_metadata()
        )
        qwen = self._open(tmp_data_dir, self.QWEN, 1024)
        video_id = next(iter(qwen.videos))
        qwen.videos[video_id]["chunks"][0]["embed_text"] = "edited elsewhere"
        qwen._rebuild_index()

        def fail(*args, **kwargs):
            raise OSError("disk full")

        qwen._write_index_artifacts = fail
        with pytest.raises(OSError):
            qwen.save()
        capsys.readouterr()

        self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        assert "chunk text or passage prompt changed" in capsys.readouterr().out

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_unremovable_router_file_fails_the_delete_before_commit(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL
        from multilingual.video_routing import ROUTER_ARTIFACT_FILES

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        router_file = os.path.join(tmp_data_dir, "index", ROUTER_ARTIFACT_FILES[2])
        with open(router_file, "w") as f:
            f.write("excerpts")
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        real_remove = os.remove

        def remove(path, *args, **kwargs):
            if path == router_file:
                raise PermissionError("not allowed")
            return real_remove(path, *args, **kwargs)

        with patch("multilingual.video_library.os.remove", side_effect=remove):
            with pytest.raises(PermissionError):
                library.remove_video_and_save("def12345678")
        assert "def12345678" in self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768).videos

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_inspection_reports_no_index_metadata_without_an_index(
        self, mock_api_cls, tmp_data_dir
    ):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL
        from multilingual.video_library import VideoLibrary

        self._build_default(tmp_data_dir, mock_api_cls)
        os.remove(os.path.join(tmp_data_dir, "index", "library.faiss"))
        inspected = VideoLibrary(
            data_dir=tmp_data_dir,
            processor=self._processor(DEFAULT_EMBED_MODEL, 768),
            reconcile_index=False,
        )
        assert inspected.index is None and inspected.index_embedding_metadata is None

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_unreadable_manifest_aborts_a_scoped_save(self, mock_api_cls, tmp_data_dir):
        self._build_default(tmp_data_dir, mock_api_cls)
        qwen = self._open(tmp_data_dir, self.QWEN, 1024)
        manifest_path = os.path.join(tmp_data_dir, "library", "library.json")
        with open(manifest_path) as f:
            fingerprint = json.load(f)["library_metadata"]["index_fingerprint"]
        real_open = open

        def flaky_open(path, *args, **kwargs):
            if path == manifest_path and (not args or args[0] == "r"):
                raise PermissionError("cannot read manifest")
            return real_open(path, *args, **kwargs)

        with patch("builtins.open", side_effect=flaky_open):
            with pytest.raises(PermissionError):
                qwen.save()
        with open(manifest_path) as f:
            assert json.load(f)["library_metadata"]["index_fingerprint"] == fingerprint

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_linked_router_artifact_is_unlinked_not_followed(
        self, mock_api_cls, tmp_data_dir, tmp_path
    ):
        from multilingual.video_routing import ROUTER_ARTIFACT_FILES

        library = self._build_default(
            tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678")
        )
        target = tmp_path / "unrelated.json"
        target.write_text("keep me")
        link = os.path.join(tmp_data_dir, "index", ROUTER_ARTIFACT_FILES[1])
        os.symlink(str(target), link)

        library.remove_video_and_save("def12345678")
        assert not os.path.lexists(link)
        assert target.read_text() == "keep me"

    @patch("multilingual.video_library.YouTubeTranscriptApi")
    def test_uninspectable_model_folders_fail_the_delete(self, mock_api_cls, tmp_data_dir):
        from multilingual.text_processing import DEFAULT_EMBED_MODEL

        self._build_default(tmp_data_dir, mock_api_cls, ("abc12345678", "def12345678"))
        self._open(tmp_data_dir, self.QWEN, 1024)
        library = self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768)
        models_dir = os.path.join(tmp_data_dir, "index", "models")
        os.chmod(models_dir, 0o600)  # listable names, but no search permission
        try:
            with pytest.raises(PermissionError):
                library.remove_video_and_save("def12345678")
        finally:
            os.chmod(models_dir, 0o700)
        assert "def12345678" in self._open(tmp_data_dir, DEFAULT_EMBED_MODEL, 768).videos
