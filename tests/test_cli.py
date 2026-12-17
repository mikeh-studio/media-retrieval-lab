"""Regression checks for the installed CLI's command handlers."""

import json
import os
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from local_preview import cli


def test_packaging_matches_runtime(monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    from local_preview.local_api import ASK_PROVIDERS
    from multilingual.text_processing import DEFAULT_EMBED_MODEL

    root = Path(__file__).resolve().parents[1]
    requirements = {
        line.strip() for line in (root / "requirements.txt").read_text().splitlines()
        if line.strip() and not line.startswith(("-", "#"))
    }
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    assert set(project["dependencies"]) == requirements == set(cli.DEPENDENCIES)
    assert cli.E5_MODEL == DEFAULT_EMBED_MODEL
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
    run.assert_called_once_with("127.0.0.1", 8000)
    assert cli.main(["serve", "--host", "::1"]) == 0
    run.assert_called_with("::1", 8000)
    assert cli.main(["serve", "--host", "0.0.0.0", "--allow-remote", "--port", "9012"]) == 0
    run.assert_called_with("0.0.0.0", 9012)


def test_doctor_json(tmp_path, monkeypatch, capsys):
    secret = "example-secret-do-not-log"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ROOT_DIR", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", secret)
    monkeypatch.delenv("SAKANA_API_KEY", raising=False)
    monkeypatch.setenv("FUGU_API_KEY", secret)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(cli.shutil, "which", lambda _: None)

    assert cli.main(["doctor", "--offline", "--json"]) == 1
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    out, err = capsys.readouterr()
    assert secret not in out + err
    report = json.loads(out)
    assert not report["ready"]
    checks = {row["name"]: row for row in report["checks"]}
    assert set(checks) == set(cli.DEPENDENCIES) | {
        "python", "dictionary", "embedding", "cross-encoder", "ffmpeg", "data",
        "chatgpt", "claude", "sakana", "codex_cli", "claude_cli",
    }
    assert checks["chatgpt"]["detail"] == checks["sakana"]["detail"] == "present"
    assert checks["claude"]["detail"] == "missing"
    assert checks["ffmpeg"]["status"] == "warn"
    assert checks["embedding"]["status"] == checks["cross-encoder"]["status"] == "error"
    assert not (tmp_path / "data").exists()

    monkeypatch.setattr(cli, "_cached", lambda *args: True)
    assert cli.main(["doctor"]) == 0
    assert secret not in capsys.readouterr().out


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


def test_eval_list(capsys):
    assert cli.main(["eval", "--list"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "real_runner", "experiments", "summary.runner", "stt.runner", "digest.runner",
    ]


@pytest.mark.parametrize("name", cli.RUNNERS)
def test_eval_dispatch(name, monkeypatch):
    runner = Mock(return_value=7)
    monkeypatch.setitem(sys.modules, f"evals.{name}", SimpleNamespace(main=runner))
    args = ["--", "compare", "--help", "--list", "a path"]
    assert cli.main(["eval", name, *args]) == 7
    runner.assert_called_once_with(args)
