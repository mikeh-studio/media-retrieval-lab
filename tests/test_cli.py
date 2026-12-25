"""Regression checks for the installed CLI's command handlers."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from http.client import HTTPConnection
import json
import multiprocessing
import os
from pathlib import Path
from queue import Queue
import socket
import sqlite3
import sys
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from local_preview import cli
from local_preview.store import Database, MigrationError, StoreError


def test_packaging_matches_runtime(monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    from local_preview.local_api import ASK_PROVIDERS

    root = Path(__file__).resolve().parents[1]
    requirements = {
        line.strip() for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("-", "#"))
    }
    floors = {
        line.split(">=")[0]: line
        for line in (root / "requirements-security.txt").read_text().splitlines()
        if ">=" in line and not line.startswith("#")
    }
    config = tomllib.loads((root / "pyproject.toml").read_text())
    assert requirements == set(cli.DEPENDENCIES)
    assert set(config["project"]["dependencies"]) == {floors.get(dep, dep) for dep in requirements}
    assert floors["setuptools"] in config["build-system"]["requires"]
    assert cli.PROVIDER_KEYS.keys() | cli.CLI_MODELS.keys() == ASK_PROVIDERS


@pytest.mark.parametrize(
    "args", [[], ["ingest"], ["eval"], ["eval", "unknown"], ["serve", "--port", "invalid"]]
)
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2


def test_serve(monkeypatch, capsys):
    run = Mock(return_value=0)
    monkeypatch.setitem(sys.modules, "local_preview.local_api", SimpleNamespace(run_server=run))
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--host", "0.0.0.0"])
    assert exc.value.code == 2
    assert "--allow-remote" in capsys.readouterr().err
    run.assert_not_called()

    assert cli.main(["serve"]) == 0
    run.assert_called_once_with("127.0.0.1", 8000, socket.AF_INET)
    assert cli.main(["serve", "--host", "::1"]) == 0
    run.assert_called_with("::1", 8000, socket.AF_INET6)
    assert cli.main(["serve", "--host", "0.0.0.0", "--allow-remote", "--port", "9012"]) == 0
    run.assert_called_with("0.0.0.0", 9012, socket.AF_INET)


def test_serve_resolves_all_addresses_and_binds_the_checked_ip(monkeypatch, capsys):
    serve = Mock(return_value=0)
    monkeypatch.setattr(cli, "_serve", serve)
    answers = [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 8000, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.1", 8000)),
    ]
    resolve = Mock(return_value=answers)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--host", "localhost"])
    assert exc.value.code == 2
    assert "--allow-remote" in capsys.readouterr().err
    serve.assert_not_called()
    answers.pop()
    assert cli.main(["serve", "--host", "localhost"]) == 0
    serve.assert_called_once_with("::1", 8000, socket.AF_INET6)
    with pytest.raises(SystemExit):
        cli.main(["serve", "--host", "alias.example"])
    assert "localhost" in capsys.readouterr().err
    resolve.side_effect = socket.gaierror("unknown host")
    with pytest.raises(SystemExit) as exc:
        cli.main(["serve", "--host", "unknown.example", "--allow-remote"])
    assert exc.value.code == 2
    assert "cannot resolve" in capsys.readouterr().err


def test_serve_warns_about_other_loopback_addresses(monkeypatch, capsys):
    monkeypatch.setattr(cli, "_serve", Mock(return_value=0))
    assert cli.main(["serve", "--host", "127.0.0.2"]) == 0
    assert "browser boundary" in capsys.readouterr().err


@pytest.mark.parametrize("host", ["127.0.0.1", "::1"])
def test_serve_static_page_over_loopback(host, monkeypatch, tmp_path):
    if host == "::1":
        if not socket.has_ipv6:
            pytest.skip("IPv6 unavailable")
        try:
            with socket.socket(socket.AF_INET6) as probe:
                probe.bind((host, 0))
        except OSError as exc:
            pytest.skip(f"IPv6 loopback unavailable: {exc}")

    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    from local_preview import local_api

    monkeypatch.setenv("YT_RAG_FEED_POLL_MINUTES", "0")
    monkeypatch.setattr(local_api, "SERVICE", SimpleNamespace(
        subscription_store=None,
        release_summaries=lambda: SimpleNamespace(start=lambda: None, stop=lambda: None),
    ))
    writer = local_api.library_writer
    monkeypatch.setattr(local_api, "library_writer", lambda: writer(tmp_path))
    ready = Queue()
    serve_forever = local_api.ThreadingHTTPServer.serve_forever

    def signal_ready(server):
        ready.put(server)
        serve_forever(server, poll_interval=0.01)

    monkeypatch.setattr(local_api.ThreadingHTTPServer, "serve_forever", signal_ready)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(cli.main, ["serve", "--host", host, "--port", "0"])
        result.add_done_callback(lambda _: ready.put(None))
        server = ready.get(timeout=5)
        if server is None:
            pytest.fail(f"server exited early: {result.result()}")
        try:
            assert server.server_address[0] == host
            with closing(HTTPConnection(host, server.server_port, timeout=3)) as client:
                client.request("GET", "/index.html")
                response = client.getresponse()
                assert response.status == 200
                assert response.read() == (local_api.WEB_DIR / "index.html").read_bytes()
        finally:
            server.shutdown()
        assert result.result(timeout=3) == 0


@pytest.fixture
def doctor(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    for key in list(os.environ):
        if key.startswith(("YT_RAG_EMBED", "YT_RAG_RERANK", "YT_RAG_EVIDENCE_SELECTION")):
            monkeypatch.delenv(key)
    monkeypatch.delenv("YT_RAG_FORCE_HASH_EMBEDDINGS", raising=False)
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    def run(expected):
        assert cli.main(["doctor", "--offline", "--json"]) == expected
        report = json.loads(capsys.readouterr().out)
        assert report["ready"] == (expected == 0)
        return {row["name"]: row for row in report["checks"]}

    return run


def test_doctor_json(tmp_path, monkeypatch, capsys, doctor):
    secret = "example-secret-do-not-log"
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.delenv("SAKANA_API_KEY", raising=False)
    monkeypatch.setenv("FUGU_API_KEY", secret)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setattr(cli.shutil, "which", lambda _: None)

    assert cli.main(["doctor", "--offline", "--json"]) == 1
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    out, err = capsys.readouterr()
    assert secret not in out + err
    report = json.loads(out)
    assert not report["ready"]
    checks = {row["name"]: row for row in report["checks"]}
    assert set(checks) == set(cli.DEPENDENCIES) | {
        "python", "workspace", "dictionary", "embedding", "cross-encoder", "ffmpeg", "ffprobe", "data",
        "chatgpt", "claude", "sakana", "codex_cli", "claude_cli", "store",
    }
    assert checks["chatgpt"]["detail"] == checks["sakana"]["detail"] == "present"
    assert checks["claude"]["detail"] == "missing"
    assert checks["ffmpeg"]["status"] == checks["ffprobe"]["status"] == "warn"
    assert checks["embedding"]["status"] == "error"
    assert checks["cross-encoder"]["status"] == "warn"
    assert not (tmp_path / "data").exists()

    monkeypatch.setattr(cli, "_cached", lambda *args: True)
    assert cli.main(["doctor"]) == 0
    assert secret not in capsys.readouterr().out


@pytest.mark.parametrize("state, status, detail", [
    ("missing", "ok", "not created yet"),
    ("current", "ok", "schema v3"),
    ("behind", "warn", "will migrate on first use"),
    ("newer", "error", "newer than supported"),
    ("mismatch", "error", "checksum"),
])
def test_doctor_store(doctor, tmp_path, monkeypatch, state, status, detail):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    # Server state follows ROOT_DIR even when doctor runs elsewhere.
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    db = Database(path)
    if state == "behind":
        path.parent.mkdir(parents=True)
        path.touch()
    elif state != "missing":
        with db.transaction() as conn:
            if state == "newer":
                conn.execute("UPDATE schema_migrations SET version = 9999 WHERE version = 3")
                conn.execute("PRAGMA user_version = 9999")
            elif state == "mismatch":
                conn.execute("UPDATE schema_migrations SET checksum = 'changed'")

    before = path.read_bytes() if path.exists() else None
    check = doctor(1 if status == "error" else 0)["store"]
    assert check["status"] == status
    assert detail in check["detail"]
    assert not (other / "data").exists()
    if before is None:
        assert not (tmp_path / "data").exists()
    else:
        assert list(path.parent.iterdir()) == [path]
        assert path.read_bytes() == before


@pytest.mark.parametrize("state", ["missing", "current", "empty_wal", "live_wal"])
def test_doctor_pending_imports_are_read_only(doctor, tmp_path, monkeypatch, state):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    runtime = tmp_path / "data" / "runtime"
    runtime.mkdir(parents=True)
    db = Database(runtime / "mrl.sqlite3")
    feedback = runtime / "search_feedback.json"
    history = runtime / "ask_history.json"
    feedback.write_text("{")
    history.write_text("{}")

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes() if p.is_file() else None)
                for p in runtime.rglob("*") if p.name != "mrl.sqlite3-shm"}

    def check():
        before = snapshot()
        result = doctor(0)["store"]
        assert snapshot() == before
        return result

    if state == "missing":
        report = check()
        assert report["status"] == "warn"
        assert "ask_history: import pending" in report["detail"]
        assert not db.path.exists()
    db.migrate()
    with closing(sqlite3.connect(db.path)) as writer:
        writer.execute("INSERT INTO imports VALUES ('ask_history', 'today', NULL, '[]', 0)")
        writer.commit()
        if state == "empty_wal":
            writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        elif state != "live_wal":
            writer.close()
        report = check()
        assert report["status"] == "warn"
        assert "search_feedback: import pending" in report["detail"]
        assert "runtime/search_feedback.json" in report["detail"]
        assert "ask_history" not in report["detail"]
    with db.transaction() as conn:
        conn.execute("INSERT INTO imports VALUES ('search_feedback', 'today', NULL, '[]', 0)")
    assert check()["status"] == "ok"


def test_doctor_rejects_runtime_file(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    runtime = tmp_path / "data" / "runtime"
    runtime.parent.mkdir()
    runtime.write_text("keep")
    check = doctor(1)["store"]
    assert check["status"] == "error"
    assert "directory" in check["detail"]
    assert runtime.read_text() == "keep"


def test_doctor_rejects_database_directory(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    path.mkdir(parents=True)
    check = doctor(1)["store"]
    assert check["status"] == "error"
    assert "regular file" in check["detail"]
    assert list(path.iterdir()) == []


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="requires non-root POSIX modes")
@pytest.mark.parametrize("target, existing", [
    ("database", True), ("runtime", True), ("runtime", False), ("data", False), ("linked", True),
])
def test_doctor_rejects_unwritable_store(doctor, tmp_path, monkeypatch, target, existing):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    data = tmp_path / "data"
    runtime = data / "runtime"
    path = runtime / "mrl.sqlite3"
    linked = data / "linked"
    if target == "linked":
        Database(linked / path.name).migrate()
        runtime.mkdir(parents=True)
        path.symlink_to(linked / path.name)
    elif existing:
        Database(path).migrate()
    else:
        (data if target == "data" else runtime).mkdir(parents=True)
    restricted = {"database": path, "runtime": runtime, "data": data, "linked": linked}[target]
    before = set(data.rglob("*"))
    mode = restricted.stat().st_mode
    try:
        restricted.chmod(0o400 if target == "database" else 0o500)
        check = doctor(1)["store"]
        assert check["status"] == "error"
        assert "writable" in check["detail"]
        assert set(data.rglob("*")) == before
    finally:
        restricted.chmod(mode)


@pytest.mark.skipif(os.name != "posix" or os.geteuid() == 0, reason="requires non-root POSIX modes")
@pytest.mark.parametrize("suffix", ["-wal", "-shm"])
def test_doctor_rejects_readonly_store_sidecar(doctor, tmp_path, monkeypatch, suffix):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    path.parent.mkdir(parents=True)
    target = tmp_path / "linked" / path.name
    with Database(target).transaction():
        path.symlink_to(target)
        assert doctor(0)["store"]["status"] == "ok"
        sidecar = Path(f"{target}{suffix}")
        mode = sidecar.stat().st_mode
        try:
            sidecar.chmod(0o400)
            check = doctor(1)["store"]
            assert check["status"] == "error"
            assert suffix in check["detail"]
            assert "writable" in check["detail"]
        finally:
            sidecar.chmod(mode)


def test_doctor_rejects_sidecar_directory(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    sidecar = Path(f"{path}-shm")
    sidecar.mkdir(parents=True)
    check = doctor(1)["store"]
    assert check["status"] == "error"
    assert "regular file" in check["detail"]
    assert list(path.parent.iterdir()) == [sidecar]


def test_doctor_reports_malformed_history(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    expected = set(doctor(0))
    db = Database(tmp_path / "data" / "runtime" / "mrl.sqlite3")
    with db.transaction() as conn:
        conn.execute("ALTER TABLE schema_migrations RENAME TO original")
        conn.execute("""
            CREATE TABLE schema_migrations AS
            SELECT CAST(version AS TEXT) AS version, name, checksum, applied_at FROM original
        """)
    checks = doctor(1)
    assert set(checks) == expected
    assert checks["store"]["status"] == "error"
    assert "mismatch" in checks["store"]["detail"]


@pytest.mark.parametrize("error", [StoreError("WAL needs recovery"), MigrationError("bad history")])
def test_doctor_reports_store_error_detail(doctor, monkeypatch, error):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    monkeypatch.setattr(Database, "schema_status", Mock(side_effect=error))
    check = doctor(1)["store"]
    assert check["status"] == "error"
    assert f"{type(error).__name__}: {error}" in check["detail"]


def test_doctor_redacts_unexpected_store_exception(doctor, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    expected = set(doctor(0))
    monkeypatch.setattr(Database, "schema_status", Mock(side_effect=TypeError("secret")))
    checks = doctor(1)
    assert set(checks) == expected
    assert checks["store"]["status"] == "error"
    assert checks["store"]["detail"] == "cannot inspect schema (TypeError)"
    assert "secret" not in json.dumps(checks)


def test_doctor_reports_unreadable_store(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"invalid database")
    check = doctor(1)["store"]
    assert check["status"] == "error"
    assert "cannot inspect schema" in check["detail"]
    assert "DatabaseError: file is not a database" in check["detail"]
    assert path.read_bytes() == b"invalid database"


def test_doctor_workspace(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    workspace = doctor(0)["workspace"]
    assert workspace["status"] == "warn"
    assert "mrl serve and mrl eval will refuse" in workspace["detail"]
    (tmp_path / ".git").mkdir()
    assert doctor(0)["workspace"]["status"] == "ok"
    subdir = tmp_path / "subdir"
    subdir.mkdir()
    monkeypatch.chdir(subdir)
    assert doctor(0)["workspace"]["status"] == "warn"


def test_doctor_ignores_example_keys(doctor, monkeypatch):
    from dotenv import dotenv_values

    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    example = dotenv_values(Path(__file__).resolve().parents[1] / ".env.example")
    for keys in cli.PROVIDER_KEYS.values():
        for key in keys:
            monkeypatch.setenv(key, example.get(key, ""))
    checks = doctor(0)
    for provider in cli.PROVIDER_KEYS:
        assert checks[provider]["status"] == "warn"
        assert checks[provider]["detail"] == "missing"
    monkeypatch.setenv("FUGU_API_KEY", "configured")
    assert doctor(0)["sakana"]["status"] == "ok"


def test_doctor_optional_dependencies_and_hash_override(doctor, monkeypatch):
    monkeypatch.setenv("YT_RAG_EMBED_LOCAL_PATH", "/missing")
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "1")
    monkeypatch.setattr(cli.shutil, "which", lambda _: None)
    import_module = cli.import_module

    def without_ocr(name):
        if name == "easyocr":
            raise ImportError
        return import_module(name)

    monkeypatch.setattr(cli, "import_module", without_ocr)
    checks = doctor(0)
    assert checks["embedding"]["status"] == "info"
    assert checks["embedding"]["detail"] == "hash embeddings forced"
    for key in ("easyocr", "ffmpeg", "ffprobe", "cross-encoder"):
        assert checks[key]["status"] == "warn"


@pytest.mark.parametrize("key, value", [
    ("YT_RAG_RERANKER", "cross_encoder"), ("YT_RAG_RERANKER", " YES "),
    ("YT_RAG_EVIDENCE_SELECTION", "cross_encoder"),
])
def test_doctor_requires_enabled_reranker(doctor, monkeypatch, key, value):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "on")
    monkeypatch.setenv(key, value)
    assert doctor(1)["cross-encoder"]["status"] == "error"


def test_doctor_checks_search_and_ask_revisions(doctor, monkeypatch):
    monkeypatch.setenv("YT_RAG_FORCE_HASH_EMBEDDINGS", "true")
    monkeypatch.setenv("YT_RAG_RERANKER", "1")
    monkeypatch.setenv("YT_RAG_EVIDENCE_SELECTION", "cross_encoder")
    monkeypatch.setenv("YT_RAG_RERANKER_MODEL", "org/custom")
    assert doctor(1)["evidence-selection"]["status"] == "error"
    monkeypatch.setenv("YT_RAG_RERANKER_REVISION", "a" * 40)
    cached = Mock(side_effect=[True, False])
    monkeypatch.setattr(cli, "_cached", cached)
    checks = doctor(1)
    assert checks["cross-encoder"]["status"] == "ok"
    assert checks["ask-cross-encoder"]["status"] == "error"
    assert [call.args for call in cached.call_args_list] == [
        ("org/custom", None), ("org/custom", "a" * 40),
    ]


@pytest.mark.parametrize("populated", ["sentence", "hub"])
def test_doctor_sentence_transformers_cache_precedence(doctor, tmp_path, monkeypatch, populated):
    monkeypatch.setenv("SENTENCE_TRANSFORMERS_HOME", str(tmp_path / "sentence"))
    monkeypatch.setenv("YT_RAG_EMBED_MODEL", "org/encoder")
    monkeypatch.setenv("YT_RAG_RERANKER", "cross_encoder")
    monkeypatch.setenv("YT_RAG_RERANKER_MODEL", "org/reranker")
    for model in ("encoder", "reranker"):
        repo = tmp_path / populated / f"models--org--{model}"
        snapshot = repo / "snapshots/abc"
        snapshot.mkdir(parents=True)
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (snapshot / name).touch()
        (repo / "refs").mkdir()
        (repo / "refs/main").write_text("abc")

    cached = populated == "sentence"
    checks = doctor(0 if cached else 1)
    for name in ("embedding", "cross-encoder"):
        assert checks[name]["status"] == ("ok" if cached else "error")


def test_doctor_embedding_cache_and_local_override(doctor, tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_EMBED_MODEL", " org/encoder ")
    monkeypatch.setenv("YT_RAG_EMBED_REVISION", "custom")
    repo = tmp_path / "hub/models--org--encoder"
    snapshot = repo / "snapshots/abc"
    snapshot.mkdir(parents=True)
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (snapshot / name).touch()
    assert doctor(1)["embedding"]["status"] == "error"
    (repo / "refs").mkdir()
    (repo / "refs/custom").write_text("abc")
    assert doctor(0)["embedding"]["status"] == "ok"
    monkeypatch.setenv("YT_RAG_EMBED_LOCAL_PATH", str(tmp_path / "local"))
    assert doctor(1)["embedding"]["status"] == "error"
    (tmp_path / "local").mkdir()
    assert doctor(1)["embedding"]["status"] == "error"
    monkeypatch.setenv("YT_RAG_EMBED_LOCAL_PATH", str(snapshot))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "empty"))
    assert doctor(0)["embedding"]["status"] == "ok"


@pytest.mark.parametrize("weights", ["model.safetensors", "pytorch_model.bin"])
def test_doctor_requires_all_indexed_shards(doctor, tmp_path, monkeypatch, weights):
    monkeypatch.setenv("YT_RAG_EMBED_LOCAL_PATH", str(tmp_path))
    (tmp_path / "config.json").touch()
    (tmp_path / "tokenizer.json").touch()
    index = tmp_path / f"{weights}.index.json"
    index.write_text("invalid")
    assert doctor(1)["embedding"]["status"] == "error"
    index.write_text('{"weight_map": {}}')
    assert doctor(1)["embedding"]["status"] == "error"

    stem, suffix = weights.split(".")
    first = f"{stem}-00001-of-00002.{suffix}"
    second = f"{stem}-00002-of-00002.{suffix}"
    index.write_text(json.dumps({"weight_map": {"a": first, "b": first, "c": second}}))
    (tmp_path / first).touch()
    assert doctor(1)["embedding"]["status"] == "error"
    (tmp_path / second).touch()
    assert doctor(0)["embedding"]["status"] == "ok"


def test_doctor_handles_broken_import_and_unwritable_data(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    (tmp_path / "data").write_text("not a directory")
    monkeypatch.setattr(cli, "import_module", Mock(side_effect=ImportError("secret")))
    assert cli.main(["doctor", "--json"]) == 1
    out, err = capsys.readouterr()
    assert "secret" not in out + err
    checks = {row["name"]: row for row in json.loads(out)["checks"]}
    assert checks["numpy"]["status"] == checks["data"]["status"] == "error"


def test_cached_snapshot_requires_model_files(tmp_path, monkeypatch):
    monkeypatch.delenv("SENTENCE_TRANSFORMERS_HOME", raising=False)
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--model"
    snapshot = repo / "snapshots" / "abc"
    snapshot.mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs/main").write_text("abc\n")
    (snapshot / "config.json").touch()
    (snapshot / "tokenizer.json").touch()
    assert not cli._cached("org/model")
    (snapshot / "model.safetensors").touch()
    assert cli._cached("org/model")
    assert not cli._cached("org/model", "other")


def test_eval_list(capsys, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    assert cli.main(["eval", "--list"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "real_runner", "experiments", "summary.runner", "stt.runner", "digest.runner",
    ]


@pytest.mark.parametrize("args", [["serve"], *[["eval", name] for name in cli.RUNNERS]])
@pytest.mark.parametrize("wheel", [True, False], ids=["wheel", "wrong-cwd"])
def test_requires_same_checkout_root(monkeypatch, tmp_path, capsys, args, wheel):
    (tmp_path / ".git").mkdir()
    subdir = tmp_path / "vendor"
    subdir.mkdir()
    # Even inside a checkout, a wheel cannot inherit the enclosing .git.
    root = subdir if wheel else tmp_path
    monkeypatch.chdir(subdir)
    monkeypatch.setattr(cli, "ROOT_DIR", root)
    monkeypatch.setattr(cli, "_serve", Mock(side_effect=AssertionError))
    monkeypatch.setattr(cli, "import_module", Mock(side_effect=AssertionError))
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert f"run mrl {args[0]} from the source checkout after `pip install -e .`" in error
    assert f"code root {root}, cwd {subdir}" in error


@pytest.mark.parametrize("name", cli.RUNNERS)
def test_eval_dispatch(name, monkeypatch, tmp_path):
    (tmp_path / ".git").touch()  # Linked worktrees use a file.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    runner = Mock(return_value=7)
    monkeypatch.setitem(sys.modules, f"evals.{name}", SimpleNamespace(main=runner))
    args = ["--", "compare", "--help", "--list", "a path"]
    assert cli.main(["eval", name, *args]) == 7
    runner.assert_called_once_with(args)


@pytest.mark.parametrize("action", ["export", "backup"])
def test_store_missing_database_is_an_error(tmp_path, monkeypatch, capsys, action):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    assert cli.main(["store", action, "--out", str(tmp_path / "out")]) == 1
    assert "Database missing" in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_store_commands_use_server_root_without_loading_engine(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    monkeypatch.setitem(sys.modules, "local_preview.local_api", None)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    db = Database(tmp_path / "data" / "runtime" / "mrl.sqlite3")
    with db.transaction() as conn:
        conn.execute("INSERT INTO imports VALUES ('search_feedback', 'today', NULL, '[]', 0)")
    legacy = tmp_path / "local_preview" / "data"
    assert cli.main(["store", "export", "--out", "out"]) == 0
    assert "Skipped ask_history: not imported yet and no JSON source exists." in capsys.readouterr().out
    legacy.mkdir(parents=True)
    (legacy / "ask_history.json").write_text("{}")
    assert cli.main(["store", "export", "--out", "out2"]) == 0
    assert f"{legacy / 'ask_history.json'} is still its source." in capsys.readouterr().out
    assert not Path("out/ask_history.json").exists()
    assert Path("out/search_feedback.json").read_text() == "{}"
    Path("out/search_feedback.json").write_text("preserve me")
    assert cli.main(["store", "export", "--out", "out"]) == 1
    assert "overwrite" in capsys.readouterr().err
    assert Path("out/search_feedback.json").read_text() == "preserve me"
    assert cli.main(["store", "backup", "--out", "copy.sqlite3"]) == 0
    assert Path("copy.sqlite3").stat().st_mode & 0o777 == 0o600
    with Database("copy.sqlite3").read() as conn:
        assert conn.execute("SELECT domain FROM imports").fetchall() == [("search_feedback",)]
    assert cli.main(["store", "backup", "--out", "copy.sqlite3"]) == 1
    assert not Path("data").exists()


def test_export_skips_unimported_domains_without_upgrading_jobs_database(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    directory = Path(cli.__file__).parent / "store" / "migrations"
    for name in ("0001_imports_ledger.sql", "0002_jobs.sql"):
        (tmp_path / name).write_bytes((directory / name).read_bytes())
    path = tmp_path / "data" / "runtime" / "mrl.sqlite3"
    Database(path, migrations_dir=tmp_path).migrate()
    out = tmp_path / "out"
    assert cli.main(["store", "export", "--out", str(out)]) == 0
    assert capsys.readouterr().out.count("Skipped") == 2
    assert not out.exists()
    assert Database(path).schema_status()["version"] == 2


@pytest.mark.parametrize("empty_wal", [False, True])
def test_doctor_during_commits(tmp_path, monkeypatch, empty_wal):
    from local_preview.store import database

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    db = Database(tmp_path / "data/runtime/mrl.sqlite3")
    db.migrate()
    # Synchronize commits with schema reads instead of relying on scheduler timing.
    requests, committed = Queue(), Queue()

    def write():
        with closing(sqlite3.connect(db.path, isolation_level=None)) as writer:
            writer.execute("CREATE TABLE activity (id INTEGER PRIMARY KEY)")
            if empty_wal:
                writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            committed.put(True)
            while requests.get(timeout=5):
                writer.execute("INSERT INTO activity DEFAULT VALUES")
                committed.put(True)

    schema = database._schema
    calls = 0

    def during_read(conn, migrations):
        nonlocal calls
        calls += 1
        if not empty_wal or calls == 1:
            requests.put(True)
            committed.get(timeout=5)
            if empty_wal:
                raise sqlite3.DatabaseError("database disk image is malformed")
        return schema(conn, migrations)

    monkeypatch.setattr(database, "_schema", during_read)
    reports = []
    with ThreadPoolExecutor(max_workers=1) as pool:
        writer = pool.submit(write)
        try:
            committed.get(timeout=5)
            cli._check_store(lambda *row: reports.append(row))
        finally:
            requests.put(False)
            writer.result(timeout=5)
    (_, status, detail), = reports
    if empty_wal:
        assert status == "ok", detail
    else:
        assert status == "warn" and "store busy" in detail.lower(), detail
    assert 1 < calls <= 5


@pytest.mark.parametrize("wal", ["absent", "empty", "live"])
def test_doctor_read_only_open_modes(tmp_path, monkeypatch, wal):
    db = Database(tmp_path / "store.sqlite3")
    db.migrate()
    with closing(sqlite3.connect(db.path, isolation_level=None)) as writer:
        writer.execute("CREATE TABLE activity (id INTEGER PRIMARY KEY)")
        if wal == "absent":
            writer.close()
        elif wal == "empty":
            writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        connect = Mock(wraps=sqlite3.connect)
        monkeypatch.setattr(sqlite3, "connect", connect)
        assert db.schema_status()["state"] == "current"
        options = "mode=ro&immutable=1" if wal == "absent" else "mode=ro"
        assert connect.call_args.args[0] == f"{db.path.resolve().as_uri()}?{options}"
        if wal == "absent":
            assert list(tmp_path.iterdir()) == [db.path]


def _cycle_writer(path, ready, start):
    for i in range(150):
        with closing(sqlite3.connect(path)) as conn:
            conn.execute("INSERT INTO activity DEFAULT VALUES")
            conn.commit()
            if i == 0:
                ready.set()
                assert start.wait(timeout=10)


def test_doctor_during_last_writer_close(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    db = Database(tmp_path / "data/runtime/mrl.sqlite3")
    with db.transaction() as conn:
        conn.execute("CREATE TABLE activity (id INTEGER PRIMARY KEY)")
    ctx = multiprocessing.get_context("spawn")
    ready, start = ctx.Event(), ctx.Event()
    writer = ctx.Process(target=_cycle_writer, args=(db.path, ready, start))
    reports = []
    writer.start()
    try:
        assert ready.wait(timeout=10)
        start.set()
        for _ in range(40):
            cli._check_store(lambda *row: reports.append(row))
    finally:
        writer.join(timeout=15)
        if writer.is_alive():
            writer.terminate()
            writer.join()
    assert writer.exitcode == 0
    with closing(sqlite3.connect(db.path)) as reader:
        assert reader.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
        assert reader.execute("SELECT count(*) FROM activity").fetchone() == (150,)
    assert len(reports) == 40
    assert not [detail for _, status, detail in reports if status == "error"]


@pytest.mark.parametrize("code", [sqlite3.SQLITE_BUSY_SNAPSHOT, sqlite3.SQLITE_LOCKED])
def test_doctor_retries_sqlite_contention(tmp_path, monkeypatch, code):
    from local_preview.store import database

    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    Database(tmp_path / "data/runtime/mrl.sqlite3").migrate()
    error = sqlite3.OperationalError("database is locked")
    error.sqlite_errorcode = code
    schema = Mock(side_effect=[error, (3, "current"), *([error] * 5)])
    monkeypatch.setattr(database, "_schema", schema)
    reports = []
    for _ in range(2):
        cli._check_store(lambda *row: reports.append(row))
    assert [status for _, status, _ in reports] == ["ok", "warn"]
    assert schema.call_count == 7


@pytest.mark.parametrize("race", ["disappearing_sidecar", "starting_writer"])
def test_doctor_handles_sidecar_turnover(tmp_path, monkeypatch, race):
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    db = Database(tmp_path / "data/runtime/mrl.sqlite3")
    db.migrate()
    shm = Path(f"{db.path}-shm")
    reports = []
    with closing(sqlite3.connect(db.path, isolation_level=None)) as writer:
        writer.execute("CREATE TABLE activity (id INTEGER PRIMARY KEY)")
        if race == "disappearing_sidecar":
            access = os.access

            def last_close(path, mode):
                if path == shm:
                    writer.close()
                return access(path, mode)

            monkeypatch.setattr(os, "access", last_close)
        else:
            exists = Path.exists
            missing = True

            def opening(path):
                nonlocal missing
                if path == shm and missing:
                    missing = False
                    return False
                return exists(path)

            monkeypatch.setattr(Path, "exists", opening)
        cli._check_store(lambda *row: reports.append(row))
    (_, status, detail), = reports
    assert status == "ok", detail
