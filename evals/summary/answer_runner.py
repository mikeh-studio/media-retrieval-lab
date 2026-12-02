"""Draft, freeze, run and compare reviewed Ask evaluations."""

import argparse
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import time

from evals.contracts import ROOT, ContractError, file_sha256, require_private
from evals.summary.ask_dataset import LibraryRecords, freeze, load_frozen, require_ask_output
from evals.summary.ask_repeats import HeldoutAudit, compare, local_ask, run_repeats
from evals.summary.answer_quality import (
    AUDIT_SEED,
    BEHAVIOR_SAMPLE_COUNTS,
    METRIC_ORDER,
    audit_sample,
    judge_case,
    load_ask_predictions,
    load_judgments,
    load_qa_gold,
    score,
)
from evals.summary.predictions import encode_rows, record_sha256
from evals.summary.runner import JUDGES, PROVIDERS, _output_lock, _service
from local_preview.cli_llm import CLI_LLM
from local_preview.codex_runner import CodexRunnerError
from local_preview.cross_source_labels import QUESTION_TYPES, SPLITS
from local_preview.label_drafts import LabelDraftError, LabelDraftService
from local_preview.local_files import json_bytes, write_atomic


def _render(result):
    lines = ["# Answer quality", ""]
    if result["judge"]:
        judge = result["judge"]
        lines.append(
            f"Judge `{judge.get('provider')}:{judge.get('model')}`, prompt "
            f"`{result['prompt_version']}`. Publish judged rates only after the owner "
            "agrees with at least 0.85 of the audit sample."
        )
    else:
        lines.append("No judgments supplied; judged rates are unavailable.")
    for group, metrics in result["metrics"].items():
        lines += ["", f"## {group}", ""]
        for name in METRIC_ORDER:
            value = metrics[name]
            if value is None:
                rendered = "unavailable"
            elif name == "cases":
                rendered = str(value)
            else:
                rendered = f"{value:.4f}"
            if name in BEHAVIOR_SAMPLE_COUNTS:
                rendered += f" (n={metrics[BEHAVIOR_SAMPLE_COUNTS[name]]})"
            lines.append(f"- `{name}` {rendered}")
    return "\n".join(lines) + "\n"


def _write_report(out, result, sample):
    paths = {
        out / "results.json": json_bytes(result),
        out / "summary.md": _render(result).encode("utf-8"),
    }
    if sample is not None:
        paths[out / "judge_audit_sample.jsonl"] = encode_rows(sample)
    with _output_lock(out):
        for path in paths:
            require_private(path)
            if path.exists() or path.is_symlink():
                raise ContractError(f"Refusing to overwrite {path.name}")
        for path, content in paths.items():
            write_atomic(path, content)


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("judge", "report", "run"):
        command = commands.add_parser(name)
        inputs = command.add_mutually_exclusive_group(required=True)
        inputs.add_argument(
            "--gold", type=Path, nargs="+",
            help="Finalized multi_source_qa JSONL files with sibling manifests",
        )
        inputs.add_argument("--manifest", type=Path, help="Frozen Ask dataset manifest")
        command.add_argument("--split", choices=SPLITS)
        command.add_argument("--confirm-heldout", action="store_true")
        command.add_argument(
            "--out", type=Path, required=True,
            help="Output JSONL file" if name == "judge" else "Output directory",
        )
        if name != "run":
            command.add_argument("--predictions", type=Path, required=True)
        if name == "judge":
            command.add_argument("--judge", choices=JUDGES[1:], required=True)
            command.add_argument("--model")
        elif name == "report":
            command.add_argument("--judgments", type=Path)
        else:
            command.add_argument("--repeats", type=int, default=1)
            command.add_argument("--predictions", type=Path, nargs="+",
                                 help="One independent saved Ask JSONL per repeat")
            command.add_argument("--judge", choices=JUDGES, default="none")
            command.add_argument("--model", help="Judge model override")
            command.add_argument("--port", type=int, default=8000)
            command.add_argument("--ask-provider", choices=PROVIDERS, default="codex_cli")
            command.add_argument("--ask-model")
            command.add_argument("--retrieval-mode", choices=("hybrid", "lexical", "dense"),
                                 default="hybrid")
            command.add_argument("--retrieval-profile", choices=("baseline_rrf", "optimized_v1"))
            command.add_argument("--video-routing", choices=("multi_vector", "none"),
                                 default="multi_vector")
            command.add_argument("--top-k", type=int, default=8)
            command.add_argument("--video-top-k", type=int, default=3)
            command.add_argument("--agentic", action="store_true")

    frozen = commands.add_parser("freeze")
    frozen.add_argument("--gold", type=Path, nargs="+", required=True)
    frozen.add_argument("--library", type=Path, default=ROOT / "data" / "library")
    frozen.add_argument("--out", type=Path, required=True)

    comparison = commands.add_parser("compare")
    comparison.add_argument("baseline", type=Path)
    comparison.add_argument("candidate", type=Path)
    comparison.add_argument("--seed", type=int, default=42)
    comparison.add_argument("--samples", type=int, default=10000)
    comparison.add_argument("--out", type=Path)

    draft = commands.add_parser("draft")
    draft.add_argument("--sources", nargs="+", required=True)
    draft.add_argument("--types", nargs="+", required=True, metavar="TYPE=COUNT")
    draft.add_argument("--language", required=True)
    draft.add_argument("--drafter", choices=("codex_cli", "claude_cli"), default="codex_cli")
    draft.add_argument("--model")
    draft.add_argument("--library", type=Path, default=ROOT / "data" / "library")
    draft.add_argument("--workspace", type=Path, required=True, help="Private label workspace")
    return parser


def _draft(args):
    mix = {}
    for entry in args.types:
        kind, _, count = entry.partition("=")
        if kind not in QUESTION_TYPES or kind in mix or not count.isdecimal():
            raise ContractError("--types requires distinct recognized TYPE=COUNT entries")
        mix[kind] = int(count)
    require_ask_output(args.workspace / "runtime" / "label_drafts" / "drafts")
    require_ask_output(args.workspace / "evaluation" / "labels")
    library = LibraryRecords(args.library)
    service = LabelDraftService(
        ROOT, args.workspace / "runtime", args.workspace / "evaluation",
        library.get, CLI_LLM.text_response, lambda: datetime.now(timezone.utc).isoformat(),
    )
    job = service.start_job(
        "multi_source_qa", args.sources, args.language, question_mix=mix,
        drafter=args.drafter, model=args.model,
    )
    while job["status"] in ("queued", "running"):
        time.sleep(0.1)
        job = service.get_job(job["job_id"])
    if job["status"] != "completed":
        raise ContractError(job["error_message"])
    print(json.dumps({"draft_id": job["draft_id"], "workspace": str(args.workspace.resolve())}))


def _select_gold(args):
    if (args.split == "heldout") != args.confirm_heldout:
        raise ContractError("Heldout access requires --split heldout --confirm-heldout together")
    split = args.split or "dev"
    if args.manifest:
        full_gold, digest = load_frozen(args.manifest)
    else:
        full_gold = load_qa_gold(args.gold)
        digest = record_sha256([full_gold[key] for key in sorted(full_gold)])
    gold = {
        case_id: row for case_id, row in full_gold.items()
        if row.get("split", "dev") == split
    }
    if not gold:
        raise ContractError(f"No questions in the {split} split")
    return full_gold, gold, digest, split


def _llm(args):
    service = _service({})

    def llm(**prompts):
        return service._llm_text_response(
            **prompts, provider=args.judge, model=args.model, max_tokens=2200, temperature=0,
        )

    return llm


def _run(args, all_gold, gold, digest, split):
    paths = args.predictions
    if args.repeats < 1 or (paths and len(paths) != args.repeats):
        raise ContractError("Provide one saved prediction file per repeat and a positive repeat count")
    if paths and len({path.resolve() for path in paths}) != len(paths):
        raise ContractError("Prediction files must be distinct for each repeat")
    if not 1 <= args.port <= 65535 or not 1 <= args.top_k <= 12 or not 1 <= args.video_top_k <= 10:
        raise ContractError("Invalid port, top-k or video-top-k")
    ask_settings = {
        "provider": args.ask_provider, "model": args.ask_model,
        "retrieval_mode": args.retrieval_mode, "retrieval_profile": args.retrieval_profile,
        "video_routing": args.video_routing, "top_k": args.top_k, "video_top_k": args.video_top_k,
        "agentic": args.agentic, "reranker": "none",
    }
    config = {
        "split": split, "confirm_heldout": args.confirm_heldout, "repeats": args.repeats,
        "judge": args.judge, "judge_model": args.model,
        "ask": None if paths else {"port": args.port, **ask_settings},
        "saved_prediction_sha256": [file_sha256(path) for path in paths or []],
    }
    run_repeats(
        all_gold=all_gold, gold=gold, dataset_hash=digest, config=config, out=args.out, paths=paths,
        ask=partial(local_ask, args.port, ask_settings),
        llm=_llm(args) if args.judge != "none" else None,
    )


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "draft":
            _draft(args)
            return
        if args.command == "freeze":
            manifest = freeze(load_qa_gold(args.gold), args.library, args.out)
            print(json.dumps({key: manifest[key] for key in ("dataset_sha256", "balance")}, indent=2))
            return
        if args.command == "compare":
            if args.samples < 1:
                raise ContractError("--samples must be positive")
            result = compare(args.baseline, args.candidate, seed=args.seed, samples=args.samples)
            if args.out:
                require_ask_output(args.out)
                write_atomic(args.out, json_bytes(result), overwrite=False)
            else:
                print(json.dumps(result, indent=2))
            return
        all_gold, gold, digest, split = _select_gold(args)
        if args.command == "run":
            _run(args, all_gold, gold, digest, split)
            return
        predictions = load_ask_predictions(args.predictions, all_gold, selected=gold)
        if not predictions:
            raise ContractError(f"No predictions for the {split} split")
        audit_path = (
            args.out.with_suffix(".heldout-access.jsonl")
            if args.command == "judge" else args.out / "heldout-access.jsonl"
        )
        audit = HeldoutAudit(audit_path, split, digest, args.command, validate_output=require_private)
        if args.command == "judge":
            require_private(args.out)
            if args.out.exists() or args.out.is_symlink():
                raise ContractError("Refusing to overwrite existing JSONL output")
            llm = _llm(args)
            rows = []
            for case_id in sorted(predictions):
                audit.record(case_id, 1)
                rows.append(judge_case(gold[case_id], predictions[case_id], llm))
            with _output_lock(args.out.parent):
                if args.out.exists() or args.out.is_symlink():
                    raise ContractError("Refusing to overwrite existing JSONL output")
                write_atomic(args.out, encode_rows(rows))
            return
        require_private(args.out / "results.json")
        for case_id in sorted(predictions):
            audit.record(case_id, 1)
        judgments = (
            load_judgments(args.judgments, gold, predictions) if args.judgments else None
        )
        result = score(gold, predictions, judgments)
        result.update(dataset_sha256=digest, split=split, heldout_accesses=audit.events)
        result["inputs"] = {
            "gold_sha256": {path.name: file_sha256(path) for path in args.gold or [args.manifest]},
            "predictions_sha256": file_sha256(args.predictions),
            "judgments_sha256": file_sha256(args.judgments) if args.judgments else None,
        }
        sample = audit_sample(judgments) if judgments else None
        if sample is not None:
            result["audit_sample"] = {
                "count": len(sample), "seed": AUDIT_SEED, "sha256": record_sha256(sample),
            }
        _write_report(args.out, result, sample)
    except (ValueError, OSError, CodexRunnerError, LabelDraftError) as exc:
        parser.exit(2, f"answer quality evaluation: {exc}\n")


if __name__ == "__main__":
    main()
