"""SQLite persistence and legacy JSON compatibility for search feedback and Ask."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
import json
import multiprocessing
from pathlib import Path
import sqlite3
import stat
import subprocess
import sys
import threading
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID

import pytest

from local_preview.runtime_paths import RuntimePaths
from local_preview.store import Database, StoreError
from local_preview.store.history import StoreUnavailableError


@pytest.fixture(autouse=True)
def isolated_server(monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")


def host(root, library=None):
    from local_preview.local_api import LocalRAGService

    engine = SimpleNamespace(library=library or SimpleNamespace(videos={}))
    service = LocalRAGService(engine=engine, data_dir=root)
    service.paths = RuntimePaths.for_data_dir(root, legacy_dir=root / "legacy")
    return service


def legacy_feedback():
    old = {"video_id": "b", "chunk_index": "3", "label": "relevant",
           "id": "old", "created_at": "2026-01-01"}
    bad_date = dict(old, chunk_index=None, start="1.5", created_at="unknown")
    return [
        None, {}, {"video_id": "v"}, dict(old, start="bad"),
        dict(old, id="new", label="NOT_RELEVANT", updated_at="2026-01-02Z"),
        old, bad_date, dict(bad_date, id="last", label="not_relevant"),
        dict(old, query=" Fresh  Query ", query_tokens=[" A ", "", "B"],
             token_version="current", feedback_key="legacy", retrieval_mode="dense",
             rank="1", score="0.4", lexical_score="", dense_score="bad", language="en"),
        {"video_id": "a", "label": "relevant", "query": "Test", "query_tokens": ["stale"],
         "token_version": "old", "retrieval_mode": "invalid", "chunk_key": "custom",
         "query_hash": "kept", "chunk_index": "bad", "rank": "bad", "url": "link"},
    ]


def legacy_history():
    return {
        "b": [None, {}, {"question": " "}, *[
            {"id": str(i), "created_at": f"2026-01-{i:02}", "question": f" Q{i} "}
            for i in range(1, 23)
        ]],
        " a ": [
            {"question": " 日本語 ", "created_at": "2026-01-22", "status": "invalid",
             "confidence": "invalid", "answer": " OK ", "warnings": ["", " w "],
             "k": -1, "sources": [None, {}, {"video_id": "a", "start": "1", "chunk_index": "2"}],
             "citations": [False, {}, {"video_id": "a", "citation_id": "bad", "chunk_index": "bad"},
                           {"video_id": "a", "citation_id": "5", "chunk_index": "3", "start": 2}],
             "retrieval_details": {"x": True}, "retrieved_chunks": [{"text": "foo"}]},
            {"question": "tie", "id": "t", "created_at": "2026-01-22", "url": "u",
             "source_fingerprint": "known", "confidence": "high", "chunking_version": "v1"},
        ],
        "ignored": {}, "empty": [False], "": [{"question": "missing video"}],
    }


REVIEW = {"video_id": "v", "query": "boat", "label": "relevant", "retrieval_mode": "dense",
          "chunk_index": 0}


def test_import_matches_legacy_loaders_and_exports(tmp_path, monkeypatch):
    from local_preview import cli
    from local_preview.services import feedback

    # Captured from f552f37 with the same clock, UUID and tokenizer version.
    # Expand the identical per-question defaults from a single frozen row.
    fixture = Path(__file__).parent / "fixtures/feedback_history.frozen.json"
    expected = json.loads(fixture.read_text(encoding="utf-8"))
    template = expected["ask_history"]["b"][0]
    expected["ask_history"]["b"] = [
        dict(template, id=str(i), question=f"Q{i}", created_at=f"2026-01-{i:02}")
        for i in range(22, 2, -1)
    ]
    monkeypatch.setattr(feedback, "lexical_token_version", lambda: "current")
    monkeypatch.setattr(feedback, "now_iso", lambda: "2026-01-02Z")
    monkeypatch.setattr("uuid.uuid4", lambda: UUID(int=1))
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    service = host(tmp_path / "data")
    paths = service.paths
    assert not paths.runtime_dir.exists()
    paths.runtime_dir.mkdir(parents=True)
    paths.legacy_dir.mkdir()
    paths.legacy_feedback_file.write_text(json.dumps(legacy_feedback()))
    paths.ask_history_file.write_bytes(json.dumps(legacy_history(), ensure_ascii=False).encode() + b"\r\n")
    service.list_feedback_videos()
    listed = service.list_ask_history(limit=100)
    assert [r["question"] for r in listed[:3]] == ["Q22", "日本語", "tie"]
    assert service.ask_history == expected["ask_history"]
    assert service.feedback == expected["search_feedback"]
    assert list(service.feedback) == list(expected["search_feedback"])

    out = tmp_path / "out"
    assert cli.main(["store", "export", "--out", str(out)]) == 0
    with service.store.read() as conn:
        for domain, source, count in [("search_feedback", paths.legacy_feedback_file, 4),
                                      ("ask_history", paths.ask_history_file, 22)]:
            stamp, directory, files, size = conn.execute(
                "SELECT imported_at, backup_dir, source_files, row_count FROM imports WHERE domain=?",
                (domain,),
            ).fetchone()
            assert stamp and json.loads(files) == [str(source)] and size == count
            assert Path(directory).parent == paths.backups_dir
            assert Path(directory).name.endswith("-" + domain)
            backup = Path(directory) / source.name
            exported = out / source.name
            assert backup.read_bytes() == source.read_bytes()
            assert stat.S_IMODE(backup.stat().st_mode) == 0o600
            assert stat.S_IMODE(exported.stat().st_mode) == 0o600
            assert exported.read_bytes() == json.dumps(
                expected[domain], ensure_ascii=False, indent=2
            ).encode()

    paths.feedback_file.write_text("{}")
    paths.ask_history_file.write_text("{}")
    restarted = host(paths.data_dir)
    resolve = Mock(side_effect=AssertionError("JSON consulted again"))
    for module in ("ask", "feedback"):
        monkeypatch.setattr(f"local_preview.services.{module}.resolve_import_source", resolve)
    assert restarted.list_search_feedback() == service.list_search_feedback()
    assert restarted.list_ask_history(limit=100) == listed
    resolve.assert_not_called()


def test_normal_import_duplicate_uses_file_order_for_missing_date(tmp_path, monkeypatch):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    monkeypatch.setattr("local_preview.services.feedback.now_iso", lambda: "2026-02-01")
    service.paths.feedback_file.write_text(json.dumps([
        dict(REVIEW, id="undated"),
        dict(REVIEW, id="last", created_at="2026-01-01"),
    ]))
    row, = service.list_search_feedback()
    assert row["id"] == "last"


def test_missing_files_are_recorded_independently(tmp_path):
    service = host(tmp_path)
    assert service.list_ask_history() == []
    with service.store.read() as conn:
        assert conn.execute("SELECT domain, row_count, backup_dir, source_files FROM imports").fetchall() == [
            ("ask_history", 0, None, "[]")
        ]
    assert service.list_search_feedback() == []
    assert not service.paths.backups_dir.exists()
    with service.store.read() as conn:
        assert conn.execute("SELECT row_count, backup_dir, source_files FROM imports").fetchall() == [
            (0, None, "[]"), (0, None, "[]")
        ]


@pytest.mark.parametrize("operation", ["save", "delete", "ask", "answer"])
def test_pending_import_http_errors_and_restart(tmp_path, monkeypatch, operation):
    from local_preview import local_api

    service = host(tmp_path)
    monkeypatch.setattr(local_api, "SERVICE", service)
    paths = service.paths
    paths.runtime_dir.mkdir()
    paths.legacy_dir.mkdir()
    ask = operation in ("ask", "answer")
    source = paths.legacy_ask_history_file if ask else paths.feedback_file
    source.write_bytes(b"\xff" if ask else b"{")
    if ask:
        assert service.list_ask_history() == []
        service.save_search_feedback(REVIEW)
        service.retrieve = Mock(return_value={"retrieval_mode": "dense", "details": {}, "results": []})
        service.ask_with_sources = Mock(return_value={
            "provider": "chatgpt", "model": "test", "status": "answered",
            "confidence": "high", "answer": "a", "citations": [], "warnings": [],
            "retrieved_chunks": [], "sources": [],
        })
    else:
        service._dense_search = lambda query, k, language: [
            {"video_id": "v", "chunk_index": 0, "score": 0.5, "rank": 1}
        ]
        result = service.retrieve("boat", k=1, retrieval_mode="dense", feedback_tuning=True)
        row, = result["results"]
        assert row["score"] == 0.5 and row["feedback_adjustment"] == 0
        assert not row["feedback_signal"]["applied"] and service.list_search_feedback() == []
        service.save_ask_history({"video_id": "v", "question": "independent"})

    replies = []
    payload = {"question": "new", "video_id": "v", "agentic": False} if ask else REVIEW
    request = SimpleNamespace(
        path=f"/v1/{operation}" if ask else "/v1/feedback/search-review?video_id=v",
        _read_json_body=lambda: payload,
        _json=lambda body, status=200: replies.append((status, body)),
    )
    handler = local_api.Handler.do_DELETE if operation == "delete" else local_api.Handler.do_POST
    handler(request)
    (status, body), = replies
    assert status == 503
    if ask:
        service.ask_with_sources.assert_not_called()
        service.retrieve.assert_not_called()
    message = body["error"]["message"]
    assert body == {"ok": False, "error": {"code": "STORE_IMPORT_PENDING", "message": message}}
    assert f"repair or move {source}, then restart" in message
    assert source.read_bytes() == (b"\xff" if ask else b"{")
    assert not paths.backups_dir.exists()
    domain = source.stem
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM imports WHERE domain=?", (domain,)).fetchone()
        assert not conn.execute(f"SELECT 1 FROM {domain}").fetchone()

    source.write_text(json.dumps({"v": [{"question": "old"}]} if ask else [REVIEW]))
    restarted = host(tmp_path)
    if ask:
        old, = restarted.list_ask_history()
        assert old["question"] == "old" and old["created_at"]
        restarted.save_ask_history({"video_id": "v", "question": "new"})
        assert len(host(tmp_path).list_ask_history()) == 2
    else:
        old, = restarted.list_search_feedback()
        assert old["query"] == "boat"
        restarted.save_search_feedback(dict(REVIEW, chunk_index=1))
        assert restarted.delete_search_feedback(video_id="v") == 2
        assert host(tmp_path).list_search_feedback() == []


@pytest.mark.parametrize("operation", ["save", "delete", "ask"])
def test_pending_writes_never_open_store(tmp_path, monkeypatch, operation):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    service.paths.feedback_file.write_text("{")
    service.paths.ask_history_file.write_text("{")
    assert service.list_search_feedback() == service.list_ask_history() == []
    monkeypatch.setattr(service.store, "read", Mock(side_effect=AssertionError("read")))
    monkeypatch.setattr(service.store, "transaction", Mock(side_effect=AssertionError("write")))
    with pytest.raises(StoreUnavailableError, match="repair or move"):
        if operation == "ask":
            service.save_ask_history({"video_id": "v", "question": "q"})
        elif operation == "delete":
            service.delete_search_feedback(video_id="v")
        else:
            service.save_search_feedback(REVIEW)


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
def test_writes_require_ledger_even_after_store_change(tmp_path, domain):
    service = host(tmp_path)
    service.list_search_feedback()
    service.list_ask_history()
    with service.store.transaction() as conn:
        conn.execute("DELETE FROM imports WHERE domain=?", (domain,))
    with pytest.raises(StoreUnavailableError, match=domain):
        if domain == "search_feedback":
            service.save_search_feedback(REVIEW)
        else:
            service.save_ask_history({"video_id": "v", "question": "q"})
    with service.store.read() as conn:
        assert not conn.execute(f"SELECT 1 FROM {domain}").fetchone()


def _race_import(root, barrier):
    from local_preview.store.history import import_json_once, insert_history, upsert_feedback

    paths = RuntimePaths.for_data_dir(root)
    store = Database(paths.database_file)

    def both_saw_missing_ledger(path):
        barrier.wait(timeout=45)
        return path

    def write_feedback(conn, records):
        for record in records.values():
            upsert_feedback(conn, record)
        return len(records)

    def write_history(conn, history):
        insert_history(conn, "v", history["v"], limit=20)
        return len(history["v"])

    import_json_once(
        store, "search_feedback", paths.backups_dir,
        source=lambda: both_saw_missing_ledger(paths.feedback_file),
        normalize=dict, insert=write_feedback,
    )
    import_json_once(
        store, "ask_history", paths.backups_dir,
        source=lambda: both_saw_missing_ledger(paths.ask_history_file),
        normalize=dict, insert=write_history,
    )
    assert "local_preview.local_api" not in sys.modules and "torch" not in sys.modules


def test_two_processes_import_each_domain_once(tmp_path):
    paths = RuntimePaths.for_data_dir(tmp_path)
    paths.runtime_dir.mkdir()
    paths.feedback_file.write_text(json.dumps({"k": dict(REVIEW, key="k", updated_at="today")}))
    paths.ask_history_file.write_text(json.dumps({"v": [{"question": "q", "created_at": "today"}]}))
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    children = [ctx.Process(target=_race_import, args=(tmp_path, barrier)) for _ in range(2)]
    for child in children:
        child.start()
    for child in children:
        child.join(timeout=90)
        assert child.exitcode == 0
    with Database(paths.database_file).read() as conn:
        assert conn.execute("SELECT domain, row_count FROM imports ORDER BY domain").fetchall() == [
            ("ask_history", 1), ("search_feedback", 1)
        ]
        assert conn.execute("SELECT count(*) FROM ask_history").fetchone() == (1,)
        assert conn.execute("SELECT count(*) FROM search_feedback").fetchone() == (1,)
    assert len(list(paths.backups_dir.iterdir())) == 2


def test_feedback_persistence_rerank_and_lazy_snapshot(tmp_path, monkeypatch):
    service = host(tmp_path)
    assert not service.store.path.exists()
    row = {"video_id": "v", "chunk_index": 0, "score": 0.5, "rank": 2}
    other = dict(row, chunk_index=1, score=0.6, rank=1)

    def search(app, tuning=True):
        app._dense_search = lambda query, k, language: [other, row]
        return app.retrieve("boat", k=2, retrieval_mode="dense", feedback_tuning=tuning)["results"]

    search(service, tuning=False)
    assert not service.store.path.exists()
    first = service.save_search_feedback(dict(REVIEW, model="model-a"))
    assert "token_version" not in first
    tuned = search(service)
    assert tuned[0]["chunk_index"] == 0 and tuned[0]["feedback_signal"]["applied"]
    restarted = host(tmp_path)
    assert search(restarted) == tuned
    assert not restarted._ask_history_loaded
    monkeypatch.setattr(restarted.store, "read", Mock(side_effect=AssertionError("second read")))
    monkeypatch.setattr(restarted.store, "transaction", Mock(side_effect=AssertionError("write")))
    assert search(restarted) == tuned

    updated = service.save_search_feedback(dict(REVIEW, label="not_relevant"))
    for field in ("id", "model", "created_at"):
        assert updated[field] == first[field]
    service.save_search_feedback(dict(REVIEW, chunk_index=1))
    writer = host(tmp_path)
    assert writer.list_search_feedback(label="not_relevant")[0]["id"] == first["id"]
    assert writer.delete_search_feedback(video_id="v", label="not_relevant") == 1
    assert [r["chunk_index"] for r in host(tmp_path).list_search_feedback()] == [1]
    assert search(restarted) == tuned


def test_ask_cap_and_ties_survive_restart(tmp_path):
    service = host(tmp_path)
    service.save_ask_history({"video_id": "v", "question": "first", "created_at": "same"})
    service.save_ask_history({"video_id": "a", "question": "other", "created_at": "same"})
    for i in range(23):
        service.save_ask_history({"video_id": "v", "question": str(i), "created_at": "same"})
    service.save_ask_history({"video_id": "v", "question": "older", "created_at": "earlier"})
    rows = service.list_ask_history(limit=100)
    assert [r["question"] for r in rows] == [*map(str, range(22, 2, -1)), "other"]
    restarted = host(tmp_path)
    assert restarted.ask_history_summary("v") == {"ask_history_count": 20, "last_ask_at": "same"}
    assert restarted.list_ask_history(limit=100) == rows
    restarted._delete_ask_history("v")
    assert host(tmp_path).list_ask_history() == rows[-1:]


def test_rollback_keeps_both_caches_and_index(tmp_path, monkeypatch):
    service = host(tmp_path)
    service.save_search_feedback(REVIEW)
    service.save_ask_history({"video_id": "v", "question": "original"})
    original = deepcopy((service.feedback, service.feedback_index, service.ask_history))
    transaction = service.store.transaction

    @contextmanager
    def fail_at_commit():
        with transaction() as conn:
            yield conn
            raise sqlite3.OperationalError("commit failed")

    monkeypatch.setattr(service.store, "transaction", fail_at_commit)
    for change in (
        lambda: service.save_search_feedback(dict(REVIEW, label="not_relevant")),
        lambda: service.delete_search_feedback(video_id="v"),
        lambda: service.save_ask_history({"video_id": "v", "question": "changed"}),
        lambda: service._delete_ask_history("v"),
    ):
        with pytest.raises(sqlite3.OperationalError, match="commit failed"):
            change()
        assert (service.feedback, service.feedback_index, service.ask_history) == original
    restarted = host(tmp_path)
    assert restarted.list_ask_history() == service.list_ask_history()
    assert restarted.list_search_feedback()[0]["label"] == "relevant"


def test_failed_import_rolls_back_records_and_retries(tmp_path):
    service = host(tmp_path)
    with service.store.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER fail_ledger BEFORE INSERT ON imports
            BEGIN SELECT RAISE(ABORT, 'ledger failure'); END
        """)
    service.paths.ask_history_file.write_text(json.dumps({"v": [{"question": "q"}]}))
    for _ in range(3):
        with pytest.raises(sqlite3.IntegrityError, match="ledger failure"):
            service.list_ask_history()
    assert not list(service.paths.backups_dir.glob("*"))
    assert not service._ask_history_loaded
    with service.store.transaction() as conn:
        assert conn.execute("SELECT * FROM ask_history").fetchall() == []
        conn.execute("DROP TRIGGER fail_ledger")
    assert len(service.list_ask_history()) == 1


@pytest.mark.parametrize("crash", [None, "library_save", "history_delete"])
def test_delete_video_recovery_only_touches_marked_history(tmp_path, crash):
    # The saved library is separate from the mutated in-memory dictionary.
    persisted = {"v": {}}
    library = SimpleNamespace(videos=persisted.copy())
    library.remove_video = library.videos.pop
    library.save = persisted.clear
    initial = host(tmp_path, library)
    initial.save_search_feedback(REVIEW)
    for video_id in ("v", "unlisted"):
        initial.save_ask_history({"video_id": video_id, "question": video_id})
    service = host(tmp_path, library)
    if crash:
        failure = Mock(side_effect=RuntimeError("crash"))
        if crash == "library_save":
            library.save = failure
        else:
            service._delete_ask_history = failure
        with pytest.raises(RuntimeError, match="crash"):
            service.delete_video("v")
    else:
        service.delete_video("v")
        assert service.list_ask_history(video_id="v") == []
    assert not service._feedback_loaded
    with service.store.read() as conn:
        pending = conn.execute("SELECT video_id FROM deleted_sources").fetchall()
        assert pending == ([("v",)] if crash else [])
        assert conn.execute("SELECT count(*) FROM ask_history").fetchone() == (2 if crash else 1,)

    restarted = host(tmp_path, SimpleNamespace(videos=persisted))
    assert bool(restarted.list_ask_history(video_id="v")) == (crash == "library_save")
    assert restarted.ask_history_summary("unlisted")["ask_history_count"] == 1
    assert restarted.list_search_feedback()[0]["video_id"] == "v"
    with restarted.store.read() as conn:
        assert conn.execute("SELECT * FROM deleted_sources").fetchall() == []


def test_empty_library_and_unknown_delete_preserve_history(tmp_path):
    service = host(tmp_path)
    row = service.save_ask_history({"video_id": "missing", "question": "why?"})
    service.engine.library.remove_video = service.engine.library.videos.pop
    with pytest.raises(KeyError):
        service.delete_video("missing")
    assert host(tmp_path).list_ask_history() == [row]


@pytest.mark.parametrize("save_failed", [False, True])
def test_delete_survives_failed_history_import(tmp_path, monkeypatch, save_failed):
    library = SimpleNamespace(videos={"v": {}}, save=Mock())
    library.remove_video = library.videos.pop
    service = host(tmp_path, library)
    path = service.paths.ask_history_file
    path.parent.mkdir()
    path.write_text("{")
    service.save_search_feedback(REVIEW)
    assert service.list_ask_history() == []
    if save_failed:
        library.save.side_effect = RuntimeError("save failed")
        with pytest.raises(RuntimeError, match="save failed"):
            service.delete_video("v")
    else:
        transaction = Mock(wraps=service.store.transaction)
        monkeypatch.setattr(service.store, "transaction", transaction)
        service.delete_video("v")
        assert "v" not in library.videos
        assert transaction.call_count == 2  # Mark and confirm only, no history write.
    library.save.assert_called_once()
    with service.store.read() as conn:
        assert conn.execute(
            "SELECT video_id, confirmed_at IS NULL FROM deleted_sources"
        ).fetchall() == [("v", save_failed)]
        assert not conn.execute("SELECT 1 FROM ask_history").fetchone()
    persisted = SimpleNamespace(videos={"v": {}} if save_failed else {})
    assert host(tmp_path, persisted).list_ask_history() == []
    path.write_text(json.dumps({"v": [{"question": "marked"}], "a": [{"question": "kept"}]}))
    restarted = host(tmp_path, persisted)
    questions = {row["question"] for row in restarted.list_ask_history()}
    assert questions == ({"kept", "marked"} if save_failed else {"kept"})
    assert restarted.list_search_feedback()[0]["video_id"] == "v"
    with service.store.read() as conn:
        assert conn.execute("SELECT * FROM deleted_sources").fetchall() == []
        count = conn.execute("SELECT row_count FROM imports WHERE domain='ask_history'").fetchone()
        assert count == (len(questions),)


def test_history_import_and_tombstone_cleanup_are_atomic(tmp_path):
    service = host(tmp_path)
    with service.store.transaction() as conn:
        conn.execute("INSERT INTO deleted_sources (video_id, deleted_at) VALUES ('v', 'today')")
        conn.execute("""
            CREATE TRIGGER fail_cleanup BEFORE DELETE ON deleted_sources
            BEGIN SELECT RAISE(ABORT, 'cleanup failed'); END
        """)
    service.paths.ask_history_file.write_text(json.dumps({
        "v": [{"question": "deleted"}], "a": [{"question": "kept"}],
    }))
    with pytest.raises(sqlite3.IntegrityError, match="cleanup failed"):
        service.list_ask_history()
    with service.store.read() as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []
        assert conn.execute("SELECT * FROM ask_history").fetchall() == []
        assert conn.execute("SELECT video_id FROM deleted_sources").fetchall() == [("v",)]


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
@pytest.mark.parametrize("all_bad", [False, True])
def test_skipped_rows_warn_and_total_failure_retries(tmp_path, caplog, domain, all_bad):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    path = service.paths.runtime_dir / f"{domain}.json"
    ask = domain == "ask_history"
    valid = {"question": "q"} if ask else REVIEW
    bad = {"question": "bad", "k": "invalid"} if ask else dict(REVIEW, start="bad")
    rows = [None, bad] if all_bad else [None, bad, valid]
    path.write_text(json.dumps({"v": rows} if ask else rows))
    listed = service.list_ask_history() if ask else service.list_search_feedback()
    assert len(listed) == (0 if all_bad else 1)
    with service.store.read() as conn:
        assert conn.execute("SELECT row_count FROM imports").fetchall() == ([] if all_bad else [(1,)])
    assert any(domain in r.message and "skipped 2" in r.message.lower()
               for r in caplog.records if r.levelname == "WARNING")
    if all_bad:
        with pytest.raises(StoreUnavailableError, match="repair or move"):
            if ask:
                service.save_ask_history({"video_id": "v", "question": "q"})
            else:
                service.save_search_feedback(REVIEW)
        path.write_text(json.dumps({"v": [valid]} if ask else [valid]))
        restarted = host(tmp_path)
        assert len(restarted.list_ask_history() if ask else restarted.list_search_feedback()) == 1


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
@pytest.mark.parametrize("operation", ["export", "import", "import_with_source"])
def test_refuse_untracked_domain_rows(tmp_path, monkeypatch, capsys, domain, operation):
    from local_preview import cli

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    service = host(tmp_path / "data")
    service.save_search_feedback(REVIEW)
    service.save_ask_history({"video_id": "v", "question": "q"})
    with service.store.transaction() as conn:
        conn.execute("DELETE FROM imports WHERE domain=?", (domain,))
    if operation == "export":
        out = tmp_path / "out"
        assert cli.main(["store", "export", "--out", str(out)]) == 1
        assert domain in capsys.readouterr().err
        assert not out.exists()
    else:
        if operation == "import_with_source":
            (service.paths.runtime_dir / f"{domain}.json").write_text("{}")
        for _ in range(3):
            restarted = host(service.paths.data_dir)
            with pytest.raises(StoreError, match=domain):
                if domain == "ask_history":
                    restarted.list_ask_history()
                else:
                    restarted.list_search_feedback()
        assert not service.paths.backups_dir.exists()
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM imports WHERE domain=?", (domain,)).fetchone()
        assert conn.execute(f"SELECT count(*) FROM {domain}").fetchone() == (1,)


@pytest.mark.parametrize("imported", [True, False])
def test_export_blocks_pending_deletion_but_exports_feedback(tmp_path, monkeypatch, capsys, imported):
    from local_preview import cli

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    service = host(tmp_path / "data")
    service.save_search_feedback(REVIEW)
    if not imported:
        service.paths.ask_history_file.write_text("{")
    else:
        service.save_ask_history({"video_id": "v", "question": "pending"})
    service.list_ask_history()
    with service.store.transaction() as conn:
        conn.execute("INSERT INTO deleted_sources (video_id, deleted_at) VALUES ('v', 'today')")
    out = tmp_path / "out"
    assert cli.main(["store", "export", "--out", str(out)]) == 1
    error = capsys.readouterr().err.lower()
    assert "start the server" in error and "deletion" in error
    assert not (out / "ask_history.json").exists()
    assert json.loads((out / "search_feedback.json").read_text())
    with service.store.read() as conn:
        assert conn.execute("SELECT video_id FROM deleted_sources").fetchall() == [("v",)]


@pytest.mark.parametrize("bad", [{"language": 42}, {"query_language": ["en"]}])
def test_bad_feedback_language_keeps_search_and_reviews_available(tmp_path, bad):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    service.paths.feedback_file.write_text(json.dumps([dict(REVIEW, **bad), dict(REVIEW, chunk_index=1)]))
    service._dense_search = lambda query, k, language: [
        {"video_id": "v", "chunk_index": 1, "score": 0.5, "rank": 1}
    ]
    result = service.retrieve("boat", k=1, retrieval_mode="dense", feedback_tuning=True)
    assert result["results"][0]["feedback_signal"]["applied"]
    assert service.list_feedback_videos()[0]["video_id"] == "v"
    assert any(r["chunk_index"] == 1 for r in service.list_search_feedback())
    service.save_search_feedback(REVIEW)
    assert service.delete_search_feedback(video_id="v") == 2


def test_bad_history_language_keeps_library_available(tmp_path):
    library = SimpleNamespace(
        videos={"v": {"title": "Example title"}},
        get_video_chunking_metadata=lambda video_id: {"version": "v1"},
        video_chunking_is_stale=lambda video_id: False,
    )
    service = host(tmp_path, library)
    service.paths.runtime_dir.mkdir()
    service.paths.ask_history_file.write_text(json.dumps({
        "v": [{"question": "bad language", "language": 42}, {"question": "valid"}],
    }))
    assert service.list_videos()[0]["ask_history_count"] >= 1
    assert "valid" in [r["question"] for r in service.list_ask_history()]


def test_unexpected_normalization_failure_retries_on_restart(tmp_path, caplog):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    path = service.paths.feedback_file
    raw = json.dumps([REVIEW])
    path.write_text(raw)
    service._normalize_feedback_file = Mock(side_effect=AttributeError("bad source"))
    assert service.list_search_feedback() == []
    assert "bad source" in caplog.text and path.read_text() == raw
    with service.store.read() as conn:
        assert conn.execute("SELECT * FROM imports").fetchall() == []
    assert len(host(tmp_path).list_search_feedback()) == 1


def test_first_history_read_does_not_wait_for_ingest(tmp_path):
    service = host(tmp_path)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with service.library_write_lock:
            summary = pool.submit(service.ask_history_summary, "v").result(timeout=5)
    assert summary == {"ask_history_count": 0, "last_ask_at": None}


def test_feedback_sequence_survives_upsert_and_vacuum(tmp_path):
    service = host(tmp_path)
    for i in range(3):
        service.save_search_feedback(dict(REVIEW, chunk_index=i, video_id="other" if i == 0 else "v"))
    service.delete_search_feedback(video_id="other")
    with service.store.read() as conn:
        before = conn.execute("SELECT seq, key FROM search_feedback ORDER BY seq").fetchall()
    service.save_search_feedback(dict(REVIEW, chunk_index=1, label="not_relevant"))
    with closing(sqlite3.connect(service.store.path)) as conn:
        conn.execute("VACUUM")
        assert conn.execute("SELECT seq, key FROM search_feedback ORDER BY seq").fetchall() == before
    restarted = host(tmp_path)
    restarted.list_search_feedback()
    assert list(restarted.feedback) == [key for _, key in before]


@pytest.mark.parametrize("save_failed", [False, True])
def test_pending_delete_recovery_with_video_present(tmp_path, save_failed):
    library = SimpleNamespace(videos={"v": {}}, save=Mock())
    library.remove_video = library.videos.pop
    service = host(tmp_path, library)
    source = service.paths.ask_history_file
    source.parent.mkdir()
    source.write_text("{")
    if save_failed:
        library.save.side_effect = RuntimeError("save failed")
        with pytest.raises(RuntimeError, match="save failed"):
            service.delete_video("v")
    else:
        service.delete_video("v")
        library.videos["v"] = {"title": "re-ingested"}
        library.save()

    source.write_text(json.dumps({"v": [{"question": "old"}]}))
    persisted = {"v": {}} if save_failed else library.videos.copy()
    restarted = host(tmp_path, SimpleNamespace(videos=persisted))
    assert [r["question"] for r in restarted.list_ask_history()] == (["old"] if save_failed else [])
    with restarted.store.read() as conn:
        assert conn.execute("SELECT row_count FROM imports").fetchall() == [(int(save_failed),)]
        assert not conn.execute("SELECT 1 FROM deleted_sources").fetchone()


@pytest.mark.parametrize("failure", ["dangling", "unreadable"])
def test_inaccessible_runtime_source_blocks_legacy_import(tmp_path, monkeypatch, failure):
    from local_preview import cli

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    service = host(tmp_path / "data")
    service.paths = RuntimePaths.for_data_dir(
        tmp_path / "data", legacy_dir=tmp_path / "local_preview" / "data"
    )
    source = service.paths.feedback_file
    source.parent.mkdir(parents=True)
    legacy = service.paths.legacy_feedback_file
    legacy.parent.mkdir(parents=True)
    legacy.write_text(json.dumps([REVIEW]))
    if failure == "dangling":
        source.symlink_to(tmp_path / "missing")
    else:
        source.write_text("[]")
        # Simulate a denied read even under root and an exists() that suppresses OSError.
        exists, read = Path.exists, Path.read_bytes

        def denied(path):
            if path == source:
                raise PermissionError("unreadable")
            return read(path)

        monkeypatch.setattr(Path, "exists", lambda p: p != source and exists(p))
        monkeypatch.setattr(Path, "read_bytes", denied)

    reports = []
    cli._check_store(lambda *row: reports.append(row))
    (_, status, detail), = reports
    assert service.list_search_feedback() == []
    assert status == "warn" and str(source) in detail
    with pytest.raises(StoreUnavailableError) as exc:
        service.save_search_feedback(REVIEW)
    assert str(source) in str(exc.value)
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM imports").fetchone()
    assert not service.paths.backups_dir.exists()


def test_dangling_backups_symlink_does_not_hang(tmp_path):
    paths = RuntimePaths.for_data_dir(tmp_path, legacy_dir=tmp_path / "legacy")
    paths.runtime_dir.mkdir()
    paths.ask_history_file.write_text("{}")
    paths.backups_dir.symlink_to(tmp_path / "missing", target_is_directory=True)
    probe = """
import sys
from pathlib import Path
from local_preview.store import Database
from local_preview.store.history import import_json_once

runtime = Path(sys.argv[1])
store = Database(runtime / 'mrl.sqlite3')
error = import_json_once(
    store, 'ask_history', runtime / 'backups', source=lambda: runtime / 'ask_history.json',
    normalize=dict, insert=lambda conn, records: 0,
)
assert error and 'backups' in error
with store.read() as conn:
    assert not conn.execute('SELECT 1 FROM imports').fetchone()
"""
    result = subprocess.run(
        [sys.executable, "-c", probe, str(paths.runtime_dir)], timeout=5,
        check=True, capture_output=True, text=True,
    )
    assert str(paths.backups_dir) in result.stderr


def test_backup_name_collisions_are_bounded(tmp_path, monkeypatch):
    service = host(tmp_path)
    paths = service.paths
    paths.backups_dir.mkdir(parents=True)
    paths.ask_history_file.write_text("{}")
    mkdir = Path.mkdir
    attempts = []

    def collide(path, *args, **kwargs):
        if path.parent == paths.backups_dir:
            attempts.append(path)
            assert len(attempts) <= 5
            raise FileExistsError(path)
        return mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", collide)
    with pytest.raises(StoreUnavailableError, match="backups"):
        service.save_ask_history({"video_id": "v", "question": "q"})
    assert len(attempts) == 5
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM imports").fetchone()


def test_scoped_ask_checks_ledger_before_generation(tmp_path, monkeypatch):
    from local_preview import local_api

    service = host(tmp_path)
    service.list_ask_history()
    with service.store.transaction() as conn:
        conn.execute("DELETE FROM imports WHERE domain='ask_history'")
    monkeypatch.setattr(local_api, "SERVICE", service)
    service.retrieve = Mock(return_value={"retrieval_mode": "dense", "details": {}, "results": []})
    service.ask_with_sources = Mock(return_value={})
    replies = []
    local_api.Handler.do_POST(SimpleNamespace(
        path="/v1/ask",
        _read_json_body=lambda: {"question": "new", "video_id": "v", "agentic": False},
        _json=lambda body, status=200: replies.append((status, body)),
    ))
    service.ask_with_sources.assert_not_called()
    service.retrieve.assert_not_called()
    (status, body), = replies
    assert status == 503 and body["error"]["code"] == "STORE_IMPORT_PENDING"


def test_reingested_history_survives_failed_delete(tmp_path):
    library = SimpleNamespace(videos={"v": {}}, save=Mock())
    library.remove_video = library.videos.pop
    service = host(tmp_path, library)
    old = service.save_ask_history({"video_id": "v", "question": "old"})
    with service.store.transaction() as conn:
        conn.execute("""
            CREATE TRIGGER fail_delete BEFORE DELETE ON ask_history
            BEGIN SELECT RAISE(ABORT, 'delete failed'); END
        """)
    with pytest.raises(sqlite3.IntegrityError, match="delete failed"):
        service.delete_video("v")
    with service.store.transaction() as conn:
        assert conn.execute("SELECT confirmed_at FROM deleted_sources").fetchone()[0]
        conn.execute("DROP TRIGGER fail_delete")
        conn.execute("""
            CREATE TRIGGER fail_insert BEFORE INSERT ON ask_history
            BEGIN SELECT RAISE(ABORT, 'insert failed'); END
        """)
    library.videos["v"] = {"title": "re-ingested"}
    library.save()
    with pytest.raises(sqlite3.IntegrityError, match="insert failed"):
        service.save_ask_history({"video_id": "v", "question": "failed"})
    assert service.list_ask_history() == [old]
    with service.store.transaction() as conn:
        assert conn.execute("SELECT confirmed_at FROM deleted_sources").fetchone()[0]
        assert json.loads(conn.execute("SELECT record FROM ask_history").fetchone()[0]) == old
        conn.execute("DROP TRIGGER fail_insert")
    new = service.save_ask_history({"video_id": "v", "question": "new"})
    assert host(tmp_path, library).list_ask_history() == [new]
    assert service.list_ask_history() == [new]
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM deleted_sources").fetchone()


def test_save_keeps_history_for_unconfirmed_mark_on_present_video(tmp_path):
    library = SimpleNamespace(videos={"v": {}}, save=Mock(side_effect=OSError("disk full")))
    library.remove_video = library.videos.pop
    service = host(tmp_path, library)
    old = service.save_ask_history({"video_id": "v", "question": "old"})
    with pytest.raises(OSError, match="disk full"):
        service.delete_video("v")
    with service.store.read() as conn:
        assert conn.execute("SELECT confirmed_at FROM deleted_sources").fetchone() == (None,)
    library.videos["v"] = {"title": "still on disk"}
    new = service.save_ask_history({"video_id": "v", "question": "new"})
    assert service.list_ask_history(video_id="v") == [new, old]
    assert host(tmp_path, library).list_ask_history(video_id="v") == [new, old]
    with service.store.read() as conn:
        assert not conn.execute("SELECT 1 FROM deleted_sources").fetchone()


def test_unmarked_save_does_not_wait_for_ingest(tmp_path):
    service = host(tmp_path)
    service.save_ask_history({"video_id": "v", "question": "warm"})
    done = threading.Event()

    def save():
        service.save_ask_history({"video_id": "v", "question": "during ingest"})
        done.set()

    with service.library_write_lock:
        worker = threading.Thread(target=save, daemon=True)
        worker.start()
        assert done.wait(10), "Ask save waited on library_write_lock"
    worker.join(10)


def test_mark_created_after_check_is_resolved_under_library_lock(tmp_path, monkeypatch):
    library = SimpleNamespace(videos={}, save=Mock())
    service = host(tmp_path, library)
    service.save_ask_history({"video_id": "v", "question": "old"})
    real_store = service._store_ask_history
    calls = []

    def racing_store(record, *, resolve_mark):
        calls.append(resolve_mark)
        if not resolve_mark:
            with service.store.transaction() as conn:
                conn.execute(
                    "INSERT INTO deleted_sources (video_id, deleted_at, confirmed_at)"
                    " VALUES ('v', 'now', 'now')"
                )
        return real_store(record, resolve_mark=resolve_mark)

    monkeypatch.setattr(service, "_store_ask_history", racing_store)
    new = service.save_ask_history({"video_id": "v", "question": "new"})
    assert calls == [False, True]
    assert service.list_ask_history(video_id="v") == [new]
    assert host(tmp_path, library).list_ask_history(video_id="v") == [new]


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
def test_api_rejects_lone_surrogate(tmp_path, monkeypatch, domain):
    from local_preview import local_api

    service = host(tmp_path)
    monkeypatch.setattr(local_api, "SERVICE", service)
    if domain == "ask_history":
        path = "/v1/ask"
        payload = {"video_id": "v", "question": "\ud800", "agentic": False}
        service.retrieve = Mock(return_value={"retrieval_mode": "dense", "details": {}, "results": []})
        service.ask_with_sources = Mock(return_value={
            "provider": "openai", "model": "test", "status": "answered", "confidence": "low",
            "answer": "a", "citations": [], "warnings": [], "retrieved_chunks": [], "sources": [],
        })
    else:
        path = "/v1/feedback/search-review"
        payload = dict(REVIEW, video_title="\ud800")
    replies = []
    local_api.Handler.do_POST(SimpleNamespace(
        path=path, _read_json_body=lambda: payload,
        _json=lambda body, status=200: replies.append((status, body)),
    ))
    (status, body), = replies
    assert status == 400 and body["error"]["code"] == "INVALID_INPUT"
    json.dumps(body, ensure_ascii=False).encode("utf-8")
    assert not service.feedback and not service.ask_history
    with service.store.read() as conn:
        assert not conn.execute(f"SELECT 1 FROM {domain}").fetchone()


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
def test_import_skips_lone_surrogate(tmp_path, caplog, domain):
    service = host(tmp_path)
    service.paths.runtime_dir.mkdir()
    if domain == "ask_history":
        service.paths.ask_history_file.write_text(json.dumps({
            "v": [{"question": "\ud800"}, {"question": "日本語"}],
        }))
        assert [r["question"] for r in service.list_ask_history()] == ["日本語"]
    else:
        service.paths.feedback_file.write_text(json.dumps([
            dict(REVIEW, video_title="\ud800"), dict(REVIEW, chunk_index=1),
        ]))
        assert [r["chunk_index"] for r in service.list_search_feedback()] == [1]
    assert f"{domain}: skipped 1 invalid" in caplog.text


@pytest.mark.parametrize("domain", ["search_feedback", "ask_history"])
@pytest.mark.parametrize("source", [False, True])
def test_doctor_reports_untracked_rows(tmp_path, monkeypatch, domain, source):
    from local_preview import cli

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    service = host(tmp_path / "data")
    service.save_search_feedback(REVIEW)
    service.save_ask_history({"video_id": "v", "question": "q"})
    with service.store.transaction() as conn:
        conn.execute("DELETE FROM imports WHERE domain = ?", (domain,))
    if source:
        (service.paths.runtime_dir / f"{domain}.json").write_text("{}")
    reports = []
    cli._check_store(lambda *row: reports.append(row))
    (_, status, detail), = reports
    assert status == "error", detail
    assert domain in detail and "rows without an import" in detail
    assert "back up" in detail.lower()
