"""Command-line entry point for Media Retrieval Lab."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from fnmatch import fnmatchcase
from importlib import import_module, metadata
import ipaddress
import json
import os
from pathlib import Path
import platform
import shutil
import socket
import sqlite3
import stat
import sys

from local_preview.cli_llm import CLI_MODELS
from local_preview.environment import load_app_environment
from local_preview.evidence_selection import EvidenceSelection
from local_preview.runtime_paths import RuntimePaths
from local_preview.store import Database, InspectionUnavailable, StoreError
from local_preview.store.exports import export_json
from local_preview.store.history import resolve_import_source
from multilingual.embedding_config import EmbeddingConfig
from multilingual.reranker import CrossEncoderReranker, default_reranker_mode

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


def _workspace():
    """Keep cwd-relative library paths and source-relative locks and contracts together."""
    cwd = Path.cwd().resolve()
    git = ROOT_DIR / ".git"
    valid = cwd == ROOT_DIR and (git.is_dir() or git.is_file())
    return valid, f"code root {ROOT_DIR}, cwd {cwd}"


def _resolve_bind(host, port, allow_remote):
    """Validate every answer, then bind a numeric address without a second lookup."""
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise ValueError(f"cannot resolve host {host!r}: {exc}") from exc
    if not answers:
        raise ValueError(f"no addresses for host {host!r}")
    if not allow_remote:
        if not all(ipaddress.ip_address(row[4][0]).is_loopback for row in answers):
            raise ValueError("non-loopback hosts require --allow-remote")
        if host.lower() != "localhost":
            try:
                ipaddress.ip_address(host)
            except ValueError:
                raise ValueError("hostnames other than localhost require --allow-remote") from None

    family, _, _, _, address = answers[0]
    ip = address[0]
    if ipaddress.ip_address(ip).is_loopback and (
        host.lower() not in {"127.0.0.1", "localhost", "::1"} or ip not in {"127.0.0.1", "::1"}
    ):
        print(
            "Warning: the browser boundary rejects this Host. Use 127.0.0.1, localhost or ::1.",
            file=sys.stderr,
        )
    if family == socket.AF_INET6 and len(address) > 3 and address[3]:
        ip = f"{ip}%{address[3]}"
    return ip, family


def _serve(host, port, family):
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
    return run_server(host, port, family)


def _has_weights(directory, name):
    """Accept a single weight file or an index with all its local shards."""
    if (directory / name).is_file():
        return True
    try:
        index = json.loads((directory / f"{name}.index.json").read_text(encoding="utf-8"))
        weights = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weights, dict) or not weights:
            return False
        shards = set(weights.values())
        return all(
            isinstance(shard, str)
            and not Path(shard).is_absolute()
            and ".." not in Path(shard).parts
            and (directory / shard).is_file()
            for shard in shards
        )
    except (OSError, ValueError, TypeError):
        return False


def _model_files(directory):
    try:
        tokenizers = ("tokenizer.json", "sentencepiece.bpe.model", "vocab.txt", "tokenizer.model")
        weights = ("model.safetensors", "pytorch_model.bin")
        return (
            (directory / "config.json").is_file()
            and any((directory / name).is_file() for name in tokenizers)
            and any(_has_weights(directory, name) for name in weights)
        )
    except OSError:
        return False


def _cached(model, revision=None):
    """Check local snapshot files without importing or invoking a model loader."""
    # Both SentenceTransformer and CrossEncoder pass this override as cache_folder.
    cache = os.getenv("SENTENCE_TRANSFORMERS_HOME")
    if cache is None:
        home = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache"))
        hf_home = Path(os.getenv("HF_HOME", home / "huggingface"))
        legacy = os.getenv("HUGGINGFACE_HUB_CACHE", hf_home / "hub")
        cache = os.path.expandvars(os.path.expanduser(os.getenv("HF_HUB_CACHE", legacy)))
    repo = Path(cache) / ("models--" + model.replace("/", "--"))
    try:
        revision = revision or "main"
        if Path(revision).is_absolute() or ".." in Path(revision).parts:
            return False
        ref = repo / "refs" / revision
        if ref.is_file():
            revision = ref.read_text().strip()
        if not revision or Path(revision).name != revision or revision == "..":
            return False
        return _model_files(repo / "snapshots" / revision)
    except (OSError, ValueError):
        return False


def _check_models(add):
    def snapshot(name, model, revision, missing="error"):
        cached = _cached(model, revision)
        label = f"{model}@{revision}" if revision else model
        add(name, "ok" if cached else missing, f"{label} ({'cached' if cached else 'missing'})")

    config = EmbeddingConfig.resolve()
    if config.force_hash:
        add("embedding", "info", "hash embeddings forced")
    elif config.local_path:
        present = _model_files(Path(config.local_path))
        detail = "local model files present" if present else "missing or incomplete model directory"
        add("embedding", "ok" if present else "error", f"YT_RAG_EMBED_LOCAL_PATH ({detail})")
    else:
        snapshot("embedding", config.model, config.revision or None)

    # Search loads the current model, while routed Ask pins a specific commit.
    search = default_reranker_mode() == "cross_encoder"
    if search:
        reranker = CrossEncoderReranker()
        snapshot("cross-encoder", reranker.model_name, reranker.revision)
    try:
        evidence = EvidenceSelection.resolve()
    except ValueError as exc:
        add("evidence-selection", "error", str(exc))
        return
    ask = evidence.evidence_selection == "cross_encoder"
    if ask or not search:
        snapshot(
            "ask-cross-encoder" if search else "cross-encoder",
            evidence.reranker_model, evidence.reranker_revision,
            "error" if ask else "warn",
        )


def _data_writable(root):
    # A fresh checkout may not have data/ yet. Do not create or modify it.
    data = root / "data"
    target = data if data.exists() or data.is_symlink() else root
    return target.is_dir() and os.access(target, os.W_OK | os.X_OK)


def _store_access_error(path: Path) -> str | None:
    # Find the nearest existing parent without creating a probe file.
    directory = path.parent
    while not directory.exists() and not directory.is_symlink() and directory != directory.parent:
        directory = directory.parent
    if not directory.is_dir():
        return "store parent is not a directory"
    if not os.access(directory, os.W_OK | os.X_OK):
        return "store directory must be writable and searchable"
    if path.exists() or path.is_symlink():
        if not path.is_file():
            return "database must be a regular file"
        if not os.access(path, os.R_OK | os.W_OK):
            return "database must be readable and writable"
    # SQLite creates WAL sidecars beside the target of a database symlink.
    target = path.resolve()
    if path.is_symlink() and not os.access(target.parent, os.W_OK | os.X_OK):
        return "database target directory must be writable and searchable"
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{target}{suffix}")
        try:
            entry = sidecar.lstat()
            if not stat.S_ISREG(entry.st_mode):
                return f"database {suffix} must be a regular file"
            if not os.access(sidecar, os.R_OK | os.W_OK) and sidecar.lstat().st_ino == entry.st_ino:
                return f"database {suffix} must be readable and writable"
        except FileNotFoundError:
            # The last connection can close between lstat and access.
            continue
    return None


def _check_store(add):
    try:
        paths = RuntimePaths.for_data_dir(
            ROOT_DIR / "data", legacy_dir=ROOT_DIR / "local_preview" / "data"
        )
        error = _store_access_error(paths.database_file)
        if error:
            add("store", "error", error)
            return
        report = Database(paths.database_file).schema_status(include_imports=True)
        state = report["state"]
        if state == "newer":
            detail = f"schema v{report['version']} is newer than supported v{report['latest']}"
            add("store", "error", detail)
            return
        if state == "mismatch":
            add("store", "error", "migration checksum or version history mismatch")
            return

        if report["untracked"]:
            names = ", ".join(report["untracked"])
            add("store", "error", f"{names}: SQLite holds rows without an import record. "
                "Preserve the JSON and back up the database before investigating.")
            return

        detail = {
            "missing": "not created yet",
            "current": f"schema v{report['version']}",
            "behind": "will migrate on first use",
        }[state]
        pending = []
        for domain, primary, legacy in (
            ("search_feedback", paths.feedback_file, paths.legacy_feedback_file),
            ("ask_history", paths.ask_history_file, paths.legacy_ask_history_file),
        ):
            if domain in report["imports"]:
                continue
            source = resolve_import_source(primary, legacy)
            if source is not None:
                pending.append(f"{domain}: import pending ({source}, see the server log)")
        status = "warn" if pending or state == "behind" else "ok"
        add("store", status, ". ".join([detail, *pending]))
    except InspectionUnavailable as exc:
        add("store", "warn", str(exc))
    except (StoreError, sqlite3.Error) as exc:
        add("store", "error", f"cannot inspect schema ({type(exc).__name__}: {exc})")
    except Exception as exc:
        add("store", "error", f"cannot inspect schema ({type(exc).__name__})")


def _checks():
    checks = []

    def add(name, status, detail):
        checks.append({"name": name, "status": status, "detail": detail})

    add("python", "ok" if sys.version_info >= (3, 11) else "error", platform.python_version())
    valid, paths = _workspace()
    if valid:
        add("workspace", "ok", str(ROOT_DIR))
    else:
        add("workspace", "warn", f"mrl serve and mrl eval will refuse to run ({paths})")
    for package, module in DEPENDENCIES.items():
        try:
            import_module(module)
            add(package, "ok", metadata.version(package))
        except Exception as exc:
            # Import errors can include configuration values. Only report their type.
            add(package, "warn" if package == "easyocr" else "error", type(exc).__name__)

    try:
        from fugashi import Tagger
        from unidic_lite import DICDIR

        Tagger(f'-d "{DICDIR}"')("日本語")
        add("dictionary", "ok", "fugashi + unidic-lite")
    except Exception as exc:
        add("dictionary", "error", type(exc).__name__)

    _check_models(add)
    for tool in ("ffmpeg", "ffprobe"):
        found = shutil.which(tool)
        detail = "present" if found else "missing (needed for OCR/frame extraction)"
        add(tool, "ok" if found else "warn", detail)
    for provider, keys in PROVIDER_KEYS.items():
        values = (os.getenv(key, "").strip() for key in keys)
        present = any(value and not fnmatchcase(value, "your_*_here") for value in values)
        add(provider, "ok" if present else "warn", "present" if present else "missing")
    for provider in CLI_MODELS:
        add(provider, "info", "CLI login (no API key)")

    # VideoLibrary uses the working directory, while server state uses ROOT_DIR.
    writable = all(_data_writable(root) for root in {Path.cwd(), ROOT_DIR})
    add("data", "ok" if writable else "error", "writable" if writable else "not writable")
    _check_store(add)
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


def _store(action: str, out: Path) -> int:
    paths = RuntimePaths.for_data_dir(ROOT_DIR / "data", legacy_dir=ROOT_DIR / "local_preview" / "data")
    store = Database(paths.database_file)
    sources = {
        "search_feedback": (paths.feedback_file, paths.legacy_feedback_file),
        "ask_history": (paths.ask_history_file, paths.legacy_ask_history_file),
    }
    try:
        if not store.path.is_file():
            raise FileNotFoundError(f"Database missing: {store.path}")
        if action == "backup":
            store.backup(out)
            print(f"Backed up database to {out}")
        else:
            for domain, path in export_json(store, out).items():
                if path is None:
                    source = resolve_import_source(*sources[domain])
                    if source is None:
                        print(f"Skipped {domain}: not imported yet and no JSON source exists.")
                    else:
                        print(f"Skipped {domain}: not imported yet. {source} is still its source.")
                else:
                    print(f"Exported {path}")
    except (OSError, sqlite3.Error, StoreError, ValueError) as exc:
        print(f"mrl store {action}: {exc}", file=sys.stderr)
        return 1
    return 0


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

    store = commands.add_parser("store", help="Export or back up the local database")
    actions = store.add_subparsers(dest="action", required=True)
    export = actions.add_parser("export", help="Write search feedback and Ask history as JSON")
    export.add_argument("--out", required=True, type=Path, metavar="DIR")
    backup = actions.add_parser("backup", help="Copy the SQLite database")
    backup.add_argument("--out", required=True, type=Path, metavar="FILE")

    evaluate = commands.add_parser("eval", help="Run an evaluation", allow_abbrev=False)
    evaluate.add_argument("--list", action="store_true", help="List available runners")
    evaluate.add_argument(
        "runner", nargs=argparse.REMAINDER, metavar="NAME",
        help="Runner name followed by its arguments",
    )
    args = parser.parse_args(argv)

    if args.command == "store":
        return _store(args.action, args.out)
    if args.command == "doctor":
        return _doctor(args.offline, args.json)
    if args.command == "eval":
        if args.list and not args.runner:
            print(*RUNNERS, sep="\n")
            return 0
        if args.list or not args.runner or args.runner[0] not in RUNNERS:
            evaluate.error("specify a runner from 'mrl eval --list'")

    valid, paths = _workspace()
    if not valid:
        parser.error(
            f"run mrl {args.command} from the source checkout after `pip install -e .`; got {paths}"
        )
    if args.command == "serve":
        if not 0 <= args.port <= 65535:
            serve.error("port must be between 0 and 65535")
        try:
            host, family = _resolve_bind(args.host, args.port, args.allow_remote)
        except ValueError as exc:
            serve.error(str(exc))
        return _serve(host, args.port, family)

    name, *remaining = args.runner
    return import_module(f"evals.{name}").main(remaining)


if __name__ == "__main__":
    raise SystemExit(main())
