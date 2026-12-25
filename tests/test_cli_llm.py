"""Exercise CLI flags, provenance and failure shapes with fake subprocesses."""

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_preview.ask_telemetry import AskTelemetry
from local_preview.cli_llm import ClaudeRunner, CliLLM, resolve_cli_model
from local_preview.codex_runner import CodexRunner, CodexRunnerError
from tests.test_eval_generator_api import _request
from tests.test_local_api_summary_and_retrieval import _make_service, local_api


def test_codex_provider_uses_stdin_and_safe_flags(monkeypatch):
    calls = []
    monkeypatch.setenv("YT_RAG_CODEX_LLM_MODEL", "fixture-luna")
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "token")

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == "exec":
            return subprocess.CompletedProcess(command, 0, "Invented output.", "")
        return subprocess.CompletedProcess(command, 0, "codex-cli 1.2.3", "")

    cli = CliLLM(
        codex=CodexRunner(command_runner=run, path_getter=lambda: "/fake/codex")
    )
    monkeypatch.setattr("local_preview.cli_llm.CLI_LLM", cli)
    result = _make_service(enabled=False)._llm_text_response(
        provider="codex_cli",
        system_prompt="Summarize",
        user_message="Untrusted transcript.",
        max_tokens=100,
        temperature=0,
    )
    assert result == {
        "provider": "codex_cli",
        "model": "fixture-luna",
        "cli_version": "codex-cli 1.2.3",
        "text": "Invented output.",
    }
    command, options = calls[-1]
    assert command[:2] == ["/fake/codex", "exec"] and command[-1] == "-"
    for flag in (
        "--ephemeral",
        "--ignore-user-config",
        "--strict-config",
        "--skip-git-repo-check",
    ):
        assert flag in command
    assert command[command.index("--sandbox") + 1] == "read-only"
    assert "features.shell_tool=false" in command
    effort = command.index('model_reasoning_effort="medium"')
    assert command[effort - 1] == "--config"
    assert "Untrusted transcript." not in command
    assert (
        "Untrusted transcript." in options["input"]
        and "untrusted data" in options["input"]
    )
    assert options["timeout"] == 300
    assert all("KEY" not in key and "TOKEN" not in key for key in options["env"])


def test_summary_route_preserves_provider_timeout_without_retries(monkeypatch):
    calls = []

    def run(command, **options):
        if command[1] == "exec":
            calls.append(command)
            raise subprocess.TimeoutExpired(command, options["timeout"])
        return subprocess.CompletedProcess(command, 0, "codex-cli 1.2.3", "")

    cli = CliLLM(
        codex=CodexRunner(command_runner=run, path_getter=lambda: "/fake/codex")
    )
    service = _make_service(enabled=False)
    service.engine = SimpleNamespace(
        library=SimpleNamespace(
            videos={
                "invented": {
                    "full_transcript": {
                        "segments": [
                            {
                                "text": "The invented lamp casts a shadow.",
                                "start": 0,
                                "end": 10,
                            }
                        ]
                    }
                },
            }
        )
    )
    monkeypatch.setattr("local_preview.cli_llm.CLI_LLM", cli)
    monkeypatch.setattr(local_api, "SERVICE", service)
    status, _, payload = _request(
        "POST",
        "/v1/summaries/transcript",
        {
            "provider": "codex_cli",
            "video_id": "invented",
            "language": "en",
        },
    )
    assert status == 504 and json.loads(payload)["error"]["code"] == "CODEX_TIMEOUT"
    assert len(calls) == 1


def test_claude_safe_subscription_mode_and_schema(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setenv("ANTHROPIC_API_KEY", "key")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "fixture-dir")
    monkeypatch.setenv("CODEX_HOME", "fixture-codex")

    def run(command, **kwargs):
        calls.append((command, kwargs))
        if command[1] == "--help":
            flags = ClaudeRunner.REQUIRED_FLAGS | {
                "--json-schema",
                "--disable-slash-commands",
            }
            output = "\n".join(f"  {flag}  description" for flag in sorted(flags))
        elif command[1] == "--version":
            output = "1.2.3 (Claude Code)"
        else:
            output = json.dumps(
                {
                    "is_error": False,
                    "result": "plain",
                    "structured_output": {"a": "invented"},
                    "usage": {"input_tokens": 13, "output_tokens": 7, "cache_read_input_tokens": 2},
                }
            )
        return subprocess.CompletedProcess(command, 0, output, "")

    schema = tmp_path / "schema.json"
    schema.write_text('{"type":"object"}')
    cli = CliLLM(
        claude=ClaudeRunner(command_runner=run, path_getter=lambda: "/fake/claude")
    )
    prompts = {
        "provider": "claude_cli",
        "model": "opus",
        "system_prompt": "Test",
        "user_message": "Invented transcript",
    }
    with AskTelemetry() as trace:
        result = cli.text_response(**prompts, schema_path=schema)
        assert trace.finish({}, trace.started)["usage"] == {
            "input_tokens": 15, "output_tokens": 7, "cached_input_tokens": 2, "usage_source": "provider",
            "translation_calls": 0, "translation_cache_hits": 0,
        }
    assert result["cli_version"] == "1.2.3 (Claude Code)"
    assert result["model"] == "opus"
    assert json.loads(result["text"]) == {"a": "invented"}
    assert cli.text_response(**prompts)["text"] == "plain"
    assert len(calls) == 4
    command, options = calls[-2]
    assert command[:5] == ["/fake/claude", "-p", "--model", "opus", "--output-format"]
    assert {"--safe-mode", "--strict-mcp-config", "--no-session-persistence"} <= set(
        command
    )
    assert command[command.index("--tools") + 1] == ""
    assert command[command.index("--setting-sources") + 1] == ""
    assert command[command.index("--json-schema") + 1] == schema.read_text()
    assert (
        json.loads(command[command.index("--settings") + 1])["disableAllHooks"] is True
    )
    assert "--bare" not in command
    assert "--effort" not in command
    assert "Invented transcript" not in command
    assert "Invented transcript" in options["input"]
    assert Path(options["cwd"]).name.startswith("yt-rag-claude-")
    assert (
        not {"ANTHROPIC_API_KEY", "CLAUDE_CONFIG_DIR", "CODEX_HOME"}
        & options["env"].keys()
    )


@pytest.mark.parametrize(
    "failure,code,status",
    [
        ("old", "CLAUDE_UNAVAILABLE", 503),
        ("timeout", "CLAUDE_TIMEOUT", 504),
        ("json", "INVALID_CLAUDE_OUTPUT", 502),
        ("exit", "CLAUDE_EXEC_FAILED", 502),
    ],
)
def test_claude_rejects_unsafe_or_failed_requests(failure, code, status):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[1] == "--help":
            flags = ClaudeRunner.REQUIRED_FLAGS - (
                {"--safe-mode"} if failure == "old" else set()
            )
            output = "\n".join(f"  {flag}" for flag in flags)
        elif command[1] == "--version":
            output = "fixture-version"
        elif failure == "timeout":
            raise subprocess.TimeoutExpired(command, 300)
        else:
            output = "sensitive subprocess detail"
        return subprocess.CompletedProcess(
            command,
            int(failure == "exit" and command[1] == "-p"),
            output,
            "sensitive stderr",
        )

    claude = ClaudeRunner(command_runner=run, path_getter=lambda: "/fake/claude")
    with pytest.raises(CodexRunnerError) as exc:
        claude.run_text("Untrusted content.", "sonnet")
    assert (exc.value.code, exc.value.status) == (code, status)
    assert "sensitive" not in str(exc.value)
    assert (len(calls) == 2) == (failure == "old")


@pytest.mark.parametrize("is_error", [False, True])
def test_claude_ask_tracks_usage_independently_of_success(monkeypatch, is_error):
    envelope = {"is_error": is_error, "result": "plain"}
    if is_error:
        envelope["usage"] = {"input_tokens": 5, "output_tokens": 1}

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, json.dumps(envelope), "")

    claude = ClaudeRunner(command_runner=run, path_getter=lambda: "/fake/claude")
    monkeypatch.setattr(claude, "capabilities", lambda _: ("fixture", set()))
    with AskTelemetry() as trace:
        if is_error:
            with pytest.raises(CodexRunnerError) as exc:
                claude.run_text("prompt", "sonnet")
            assert exc.value.code == "INVALID_CLAUDE_OUTPUT"
        else:
            assert claude.run_text("prompt", "sonnet") == ("plain", "fixture")
    assert trace.finish({}, trace.started)["usage"] == {
        "input_tokens": 5 if is_error else None, "output_tokens": 1 if is_error else None,
        "cached_input_tokens": None, "usage_source": "provider" if is_error else "unavailable",
        "translation_calls": 0, "translation_cache_hits": 0,
    }


def test_claude_env_keeps_account_name_for_keychain_login(monkeypatch):
    monkeypatch.setenv("USER", "someone")
    monkeypatch.setenv("LOGNAME", "someone")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "should-not-pass")
    env = ClaudeRunner._env()
    assert env["USER"] == "someone" and env["LOGNAME"] == "someone"
    assert "ANTHROPIC_API_KEY" not in env


@pytest.mark.parametrize("runner", [ClaudeRunner, CodexRunner])
def test_missing_cli_does_not_count_as_provider_dispatch(runner):
    with AskTelemetry() as trace, pytest.raises(CodexRunnerError):
        runner(path_getter=lambda: None).run_text("prompt", "fixture")
    assert trace.finish({}, trace.started)["usage"]["usage_source"] == "none"


@pytest.mark.parametrize("event_type, trailing", [
    ("usage", "\n"), ("missing_usage", ""), ("no_turn", "\n\n"),
])
def test_codex_ask_reads_turn_usage_and_keeps_final_answer(event_type, trailing):
    answer = '  {"answer":"最終"} ' + trailing
    report_usage = event_type == "usage"

    def run(command, **kwargs):
        if command[1] != "exec":
            return subprocess.CompletedProcess(command, 0, "codex-cli 1.2.3", "")
        if "--json" not in command:
            return subprocess.CompletedProcess(command, 0, answer, "")
        Path(command[command.index("--output-last-message") + 1]).write_text(answer, encoding="utf-8")
        event = {"type": "turn.started" if event_type == "no_turn" else "turn.completed"}
        if report_usage:
            event["usage"] = {"input_tokens": 8, "output_tokens": 3, "cached_input_tokens": 0}
        return subprocess.CompletedProcess(command, 0, json.dumps(event), "")

    cli = CliLLM(codex=CodexRunner(command_runner=run, path_getter=lambda: "/fake/codex"))
    prompts = dict(provider="codex_cli", system_prompt="system", user_message="user")
    plain = cli.text_response(**prompts)
    with AskTelemetry() as trace:
        result = cli.text_response(**prompts)
        usage = trace.finish({}, trace.started)["usage"]
    assert result["text"] == plain["text"] == answer
    assert usage == {
        "input_tokens": 8 if report_usage else None, "output_tokens": 3 if report_usage else None,
        "cached_input_tokens": 0 if report_usage else None,
        "usage_source": "provider" if report_usage else "unavailable",
        "translation_calls": 0, "translation_cache_hits": 0,
    }


def test_claude_pins_effort_when_the_cli_supports_it(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, '{"is_error": false, "result": "plain"}', "")

    claude = ClaudeRunner(command_runner=run, path_getter=lambda: "/fake/claude")
    monkeypatch.setattr(claude, "capabilities", lambda _: ("fixture", {"--effort"}))
    claude.run_text("prompt", "haiku")
    assert calls[0][calls[0].index("--effort") + 1] == "medium"


def test_codex_schema_runs_do_not_pin_effort(tmp_path):
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, "{}", "")

    runner = CodexRunner(command_runner=run, path_getter=lambda: "/fake/codex")
    runner.run("prompt", tmp_path / "schema.json")
    assert not any("model_reasoning_effort" in part for part in calls[-1])


def test_default_cli_models(monkeypatch):
    monkeypatch.delenv("YT_RAG_CODEX_LLM_MODEL", raising=False)
    monkeypatch.delenv("YT_RAG_CLAUDE_CLI_MODEL", raising=False)
    assert resolve_cli_model("claude_cli") == "haiku"
    assert resolve_cli_model("codex_cli") == "gpt-6-luna"
