"""Command-line entry point for Media Retrieval Lab."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from importlib import import_module, metadata
import ipaddress
import json
import os
from pathlib import Path
import platform
import shutil
import sys

from local_preview.cli_llm import CLI_MODELS
from local_preview.environment import load_app_environment
from multilingual.reranker import DEFAULT_RERANKER_MODEL, DEFAULT_RERANKER_REVISION

ROOT_DIR = Path(__file__).resolve().parents[1]
RUNNERS = ("real_runner", "experiments", "summary.runner", "stt.runner", "digest.runner")
DEPENDENCIES = {
    "youtube-transcript-api": "youtube_transcript_api",
    "fugashi": "fugashi",
    "unidic-lite": "unidic_lite",
    "faiss-cpu": "faiss",
    "sentence-transformers": "sentence_transformers",
    "numpy": "numpy",
    "anthropic": "anthropic",
    "openai": "openai",
    "python-dotenv": "dotenv",
    "easyocr": "easyocr",
}
PROVIDER_KEYS = {
    "chatgpt": ("OPENAI_API_KEY",),
    "claude": ("ANTHROPIC_API_KEY",),
    "sakana": ("SAKANA_API_KEY", "FUGU_API_KEY"),
}
# Keep doctor usable even if text_processing cannot import sentence-transformers.
E5_MODEL = "intfloat/multilingual-e5-large"


def _is_loopback(host):
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _serve(host, port):
    # Match script startup: defer service creation until run_server holds the lock.
    flag = "YT_RAG_SKIP_GLOBAL_SERVICE"
    previous = os.environ.get(flag)
    os.environ[flag] = "1"
    try:
        from local_preview.local_api import run_server
    finally:
        if previous is None:
            os.environ.pop(flag, None)
        else:
            os.environ[flag] = previous
    return run_server(host, port)


def _cached(model, revision=None):
    """Check local snapshot files without importing or invoking a model loader."""
    home = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache")
    hf_home = Path(os.getenv("HF_HOME") or home / "huggingface")
    cache = Path(
        os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or hf_home / "hub"
    )
    repo = cache.expanduser() / ("models--" + model.replace("/", "--"))
    try:
        if revision is None:
            revision = (repo / "refs/main").read_text().strip()
        snapshot = repo / "snapshots" / revision
        return all(
            any((snapshot / name).is_file() for name in alternatives)
            for alternatives in (
                ("config.json",),
                ("model.safetensors", "pytorch_model.bin"),
                ("tokenizer.json", "sentencepiece.bpe.model", "vocab.txt"),
            )
        )
    except (OSError, ValueError):
        return False


def _data_writable(root):
    # A fresh checkout may not have data/ yet. Do not create or modify it.
    data = root / "data"
    target = data if data.exists() or data.is_symlink() else root
    return target.is_dir() and os.access(target, os.W_OK | os.X_OK)


def _checks():
    checks = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    add("python", "ok" if sys.version_info >= (3, 11) else "error", platform.python_version())
    for package, module in DEPENDENCIES.items():
        try:
            import_module(module)
            add(package, "ok", metadata.version(package))
        except Exception as exc:
            # Import errors can include configuration values. Only report their type.
            add(package, "error", type(exc).__name__)

    try:
        from fugashi import Tagger
        from unidic_lite import DICDIR

        Tagger(f'-d "{DICDIR}"')("日本語")
        add("dictionary", "ok", "fugashi + unidic-lite")
    except Exception as exc:
        add("dictionary", "error", type(exc).__name__)

    for name, model, revision in (
        ("embedding", E5_MODEL, None),
        ("cross-encoder", DEFAULT_RERANKER_MODEL, DEFAULT_RERANKER_REVISION),
    ):
        cached = _cached(model, revision)
        add(name, "ok" if cached else "error", f"{model} ({'cached' if cached else 'missing'})")

    ffmpeg = shutil.which("ffmpeg")
    add("ffmpeg", "ok" if ffmpeg else "warn", "present" if ffmpeg else "missing")
    for provider, keys in PROVIDER_KEYS.items():
        present = any(os.getenv(key, "").strip() for key in keys)
        add(provider, "ok" if present else "warn", "present" if present else "missing")
    for provider in CLI_MODELS:
        add(provider, "info", "CLI login (no API key)")

    # VideoLibrary uses the working directory, while server state uses ROOT_DIR.
    writable = all(_data_writable(root) for root in {Path.cwd(), ROOT_DIR})
    add("data", "ok" if writable else "error", "writable" if writable else "not writable")
    return checks


def _doctor(offline, as_json):
    # Keep third-party startup messages out of the report, especially JSON.
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        load_app_environment(ROOT_DIR)
        if offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
        checks = _checks()
    ready = all(check["status"] != "error" for check in checks)
    if as_json:
        print(json.dumps({"ready": ready, "checks": checks}))
    else:
        print(f"{'CHECK':<24} {'STATUS':<7} DETAILS")
        for check in checks:
            print("{name:<24} {status:<7} {detail}".format(**check))
        print("Ready" if ready else "Not ready")
    return 0 if ready else 1


def main(argv=None):
    """Run a CLI command and return its exit status."""
    parser = argparse.ArgumentParser(prog="mrl", description="Media Retrieval Lab")
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Start the local UI and API", allow_abbrev=False)
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8000, help="Port (default: %(default)s)")
    serve.add_argument("--allow-remote", action="store_true", help="Allow a non-loopback bind")

    doctor = commands.add_parser("doctor", help="Check dependencies and local model files")
    doctor.add_argument("--offline", action="store_true", help="Set HF_HUB_OFFLINE=1")
    doctor.add_argument("--json", action="store_true", help="Print a JSON report")

    evaluate = commands.add_parser("eval", help="Run an evaluation", allow_abbrev=False)
    evaluate.add_argument("--list", action="store_true", help="List available runners")
    evaluate.add_argument(
        "runner", nargs=argparse.REMAINDER, metavar="NAME",
        help="Runner name followed by its arguments",
    )
    args = parser.parse_args(argv)

    if args.command == "serve":
        if not args.allow_remote and not _is_loopback(args.host):
            serve.error("non-loopback hosts require --allow-remote")
        if not 0 <= args.port <= 65535:
            serve.error("port must be between 0 and 65535")
        return _serve(args.host, args.port)
    if args.command == "doctor":
        return _doctor(args.offline, args.json)
    if args.list and not args.runner:
        print(*RUNNERS, sep="\n")
        return 0
    if args.list or not args.runner or args.runner[0] not in RUNNERS:
        evaluate.error("specify a runner from 'mrl eval --list'")
    name, *remaining = args.runner
    return import_module(f"evals.{name}").main(remaining)
