"""Draft, freeze, generate, judge and compare reviewed Ask evaluations."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import json
from pathlib import Path
import time

from evals.contracts import ROOT, ContractError, file_sha256, require_private
from evals.summary.ask_dataset import (
    LibraryRecords, check_frozen, freeze, load_frozen, require_ask_output,
)
from evals.summary.ask_repeats import HeldoutAudit, compare, local_ask, run_repeats
from evals.summary.answer_quality import (
    AUDIT_SEED,
    BEHAVIOR_SAMPLE_COUNTS,
    METRIC_ORDER,
    STATUSES,
    audit_sample,
    judge_case,
    load_ask_predictions,
    load_judgments,
    load_qa_gold,
    read_qa_gold,
    score,
)
from evals.summary.predictions import encode_rows, record_sha256
from evals.summary.runner import JUDGES, PROVIDERS, _output_lock, _service
from evals.video_routing.replay import (
    add_retrieval_arguments,
    check_output,
    chunk_merge_mode,
    load_translations,
    retrieve_case,
    selection_options,
    snapshot_service,
)
from local_preview import cli_llm
from local_preview.ask_telemetry import AskTelemetry
from local_preview.codex_runner import CodexRunnerError
from local_preview.cross_source_labels import QUESTION_TYPES, SPLITS
from local_preview.evidence_selection import EVIDENCE_OPTIONS
from local_preview.evidence_workspace import EvidenceWorkspace
from local_preview.label_drafts import LabelDraftError, LabelDraftService
from local_preview.local_files import json_bytes, write_atomic
from local_preview.services.search import DEFAULT_VIDEO_ROUTING_TOP_K, MAX_ASK_K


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
            command.add_argument("--ask-provider", choices=PROVIDERS,
                                 help="Answer provider (required with --library, loopback default codex_cli)")
            command.add_argument("--ask-model")
            command.add_argument("--retrieval-mode", choices=("hybrid", "lexical", "dense"),
                                 default="hybrid")
            command.add_argument("--retrieval-profile", choices=("baseline_rrf", "optimized_v1"))
            command.add_argument("--video-routing", choices=("multi_vector", "none"),
                                 default="multi_vector")
            command.add_argument("--top-k", type=int,
                                 help="Answer chunk limit (required with --library, loopback default 8)")
            command.add_argument("--video-top-k", type=int,
                                 help="Routed source limit (default 3, or the page's "
                                      f"{DEFAULT_VIDEO_ROUTING_TOP_K} with --answer-path search)")
            command.add_argument("--agentic", action="store_true")
            command.add_argument(
                "--answer-path", choices=("ask", "search"), default="ask",
                help="search answers as the Search page does, from every routed passage "
                     "(requires --library)",
            )
            add_retrieval_arguments(command, require_library=False)

    predict = commands.add_parser("predict")
    predict.add_argument("--gold", type=Path, nargs="+", required=True,
                         help="Finalized multi_source_qa JSONL files with sibling manifests")
    predict.add_argument("--split", choices=SPLITS)
    predict.add_argument("--confirm-heldout", action="store_true")
    predict.add_argument("--out", type=Path, required=True, help="Output JSONL file")
    predict.add_argument("--provider", required=True)
    predict.add_argument("--model")
    add_retrieval_arguments(predict)

    frozen = commands.add_parser("freeze")
    frozen.add_argument("--gold", type=Path, nargs="+", required=True)
    frozen.add_argument("--library", type=Path, default=ROOT / "data" / "library")
    frozen.add_argument("--pin", type=Path, help="Keep splits from a previous frozen Ask manifest")
    frozen.add_argument("--out", type=Path, required=True)

    check = commands.add_parser("check", help="Audit frozen splits against current library families")
    check.add_argument("--manifest", type=Path, required=True)
    check.add_argument("--library", type=Path, required=True)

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
        library.get, cli_llm.CLI_LLM.text_response, lambda: datetime.now(timezone.utc).isoformat(),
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
    if getattr(args, "manifest", None):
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


def _llm(args, *, service=None):
    if service is None:
        service = _service({})

    def llm(**prompts):
        return service._llm_text_response(
            **prompts, provider=args.judge, model=args.model, max_tokens=2200, temperature=0,
        )

    return llm


def _search_page_additions(first, retrieval):
    """The routed passages the Search page adds to its first results (``improve`` in find.jsx)."""
    expansion = (retrieval["details"].get("video_routing") or {}).get("query_expansion") or {}
    rows = retrieval["results"]
    if expansion.get("error"):
        rows = [row for row in rows if row.get("language") == expansion.get("query_language")]
    shown = {(row["video_id"], row["chunk_index"]) for row in first}
    # With nothing new to add, the page leaves its list alone.
    if all((row["video_id"], row["chunk_index"]) in shown for row in rows):
        return []
    return rows


def _search_page_answer(service, question, retrieve, *, provider, model, **first_search):
    """Answer as the Search page does when every result stays selected."""
    with AskTelemetry() as trace:
        # The page shows a quick search first and adds the routed passages to it.
        first = service.retrieve(question, k=5, feedback_tuning=False, **first_search)["results"]
        retrieval = retrieve()
        retrieved_at = time.perf_counter()
        added = _search_page_additions(first, retrieval)
        if first or added:
            workspace = EvidenceWorkspace(service)
            refs = lambda rows: [
                {"video_id": row["video_id"], "chunk_index": row["chunk_index"]} for row in rows
            ]
            snapshot = workspace.create({
                "query": question,
                "video_ids": list(dict.fromkeys(row["video_id"] for row in [*first, *added])),
                **({"passages": refs(added), "first_passages": refs(first)}
                   if added else {"passages": refs(first)}),
            })
            request = {
                "snapshot_id": snapshot["snapshot_id"],
                "passage_ids": [row["id"] for row in snapshot["passages"]],
                "provider": provider, "model": model,
            }
            estimate = workspace.estimate(request)
            answer = workspace.answer({
                **request, "estimate_id": estimate["estimate_id"], "cost_acknowledged": True,
            })
        else:
            # The page offers no answer button without results.
            answer = service.ask_with_sources(question, [], provider=provider, model=model)
        answer.update(trace.finish(retrieval["details"], retrieved_at))
    return retrieval, answer


def _in_process_ask(
    service, options, translations, question, language, *,
    provider, model, top_k=10, video_routing="multi_vector", video_top_k=None,
    agentic=False, answer_path="ask", **retrieval_settings,
):
    """Run the production retrieval and grounding methods without HTTP."""
    from local_preview.services.ask import answer_retrieval

    if answer_path == "search":
        # The page sends no language, so the server works it out from the question.
        language = service._infer_query_language(question)

    def retrieve():
        if video_routing == "multi_vector":
            if video_top_k is not None:
                retrieval_settings["video_top_k"] = video_top_k
            return retrieve_case(
                service, {"question": question, "language": language}, options, translations,
                offline=False, provider=provider, model=model, k=top_k, agentic=agentic,
                **retrieval_settings,
            )
        if agentic:
            return service.retrieve_agentic(
                question, k=top_k, language=language, **retrieval_settings,
            )["retrieval"]
        return service.retrieve(question, k=top_k, language=language, **retrieval_settings)

    if answer_path == "search":
        retrieval, answer = _search_page_answer(
            service, question, retrieve, provider=provider, model=model,
            **{key: retrieval_settings[key] for key in ("retrieval_mode", "retrieval_profile")
               if key in retrieval_settings},
        )
    else:
        retrieval, answer = answer_retrieval(
            service, question, retrieve, provider=provider, model=model,
        )
    return {
        "ok": True, "question": question, "k": top_k,
        "retrieval_mode": retrieval["retrieval_mode"],
        "retrieval_details": retrieval["details"],
        "result_count": len(retrieval["results"]),
        **answer,
    }


def generate_predictions(service, gold, options, translations, *, provider, model, audit=None):
    """Produce saved Ask responses using the production grounding decision.

    Each held-out case is recorded in ``audit`` before Ask sees its question.
    """
    for case_id, case in sorted(gold.items()):
        if audit is not None:
            audit.record(case_id, 1)
        prediction = _in_process_ask(
            service, options, translations, case["question"], case["language"],
            provider=provider, model=model,
        )
        if prediction.get("status") not in STATUSES:
            raise ContractError(f"Ask generation failed for {case['id']}")
        yield {
            "case_id": case_id,
            "label_id": case["id"],
            "selected_source_ids": case["selected_source_ids"],
            "selection": asdict(options),
            "prediction": prediction,
        }


def _predict(args):
    _, gold, digest, split = _select_gold(args)
    check_output(args.out, args.library)
    options = selection_options(args)
    translations = load_translations(args.translations)
    audit = HeldoutAudit(
        args.out.with_suffix(".heldout-access.jsonl"), split, digest, "predict",
        validate_output=require_private,
    )
    with snapshot_service(args, options, offline=False) as (service, embedding):
        rows = list(generate_predictions(
            service, gold, options, translations,
            provider=args.provider.strip().lower(), model=args.model, audit=audit,
        ))
        for row in rows:
            row["embedding"] = embedding
    with _output_lock(args.out.parent):
        check_output(args.out, args.library)
        write_atomic(args.out, encode_rows(rows))


def _run(args, all_gold, gold, digest, split):
    paths = args.predictions
    if args.repeats < 1 or (paths and len(paths) != args.repeats):
        raise ContractError("Provide one saved prediction file per repeat and a positive repeat count")
    if paths and len({path.resolve() for path in paths}) != len(paths):
        raise ContractError("Prediction files must be distinct for each repeat")
    if args.library and paths:
        raise ContractError("--library and --predictions are mutually exclusive")
    if not args.library and (
        args.translations or args.chunk_merge or
        any(getattr(args, key) is not None for key in EVIDENCE_OPTIONS)
    ):
        raise ContractError("Evidence selection and translation options on run require --library")
    if args.answer_path == "search" and (not args.library or args.video_routing != "multi_vector"):
        raise ContractError("--answer-path search requires --library and --video-routing multi_vector")
    if args.library and (
        args.ask_provider is None or not (args.ask_model or "").strip() or args.top_k is None
    ):
        raise ContractError("In-process Ask requires explicit --ask-provider, --ask-model and --top-k")
    top_k = 8 if args.top_k is None else args.top_k
    video_top_k = args.video_top_k
    if video_top_k is None:
        video_top_k = DEFAULT_VIDEO_ROUTING_TOP_K if args.answer_path == "search" else 3
    if not 1 <= args.port <= 65535 or not 1 <= top_k <= MAX_ASK_K or not 1 <= video_top_k <= 10:
        raise ContractError("Invalid port, top-k or video-top-k")
    ask_settings = {
        "provider": args.ask_provider or "codex_cli",
        "model": args.ask_model.strip() if args.library else args.ask_model,
        "retrieval_mode": args.retrieval_mode, "retrieval_profile": args.retrieval_profile,
        "video_routing": args.video_routing, "top_k": top_k, "video_top_k": video_top_k,
        "agentic": args.agentic, "reranker": "none",
    }
    config = {
        "split": split, "confirm_heldout": args.confirm_heldout, "repeats": args.repeats,
        "judge": args.judge, "judge_model": args.model,
        "ask": None if paths else {"port": args.port, **ask_settings},
        "saved_prediction_sha256": [file_sha256(path) for path in paths or []],
    }
    repeat = partial(
        run_repeats,
        all_gold=all_gold, gold=gold, dataset_hash=digest, config=config, out=args.out, paths=paths,
    )
    if args.answer_path == "search":
        ask_settings["answer_path"] = "search"
    if args.library is None:
        repeat(
            ask=lambda question, _language: local_ask(args.port, ask_settings, question),
            llm=_llm(args) if args.judge != "none" else None,
        )
        return

    check_output(args.out / "aggregate.json", args.library)
    options = selection_options(args)
    if options.evidence_selection == "cross_encoder" and args.video_routing != "multi_vector":
        raise ContractError("cross_encoder evidence selection requires --video-routing multi_vector")
    translations = load_translations(args.translations)
    with snapshot_service(args, options, offline=False) as (service, embedding):
        from local_preview.services.search import multilingual_pool_gap

        pool_gap = multilingual_pool_gap()
        config["ask"] = {
            **ask_settings, **asdict(options), "chunk_merge": chunk_merge_mode(args),
            "pool_gap": "off" if pool_gap is None else pool_gap,
            "library": str(args.library.resolve()), "embedding": embedding,
            "translations_sha256": {str(path): file_sha256(path) for path in args.translations},
        }
        repeat(
            ask=partial(_in_process_ask, service, options, translations, **ask_settings),
            llm=_llm(args, service=service) if args.judge != "none" else None,
        )


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "predict":
            _predict(args)
            return
        if args.command == "draft":
            _draft(args)
            return
        if args.command == "freeze":
            manifest = freeze(read_qa_gold(args.gold), args.library, args.out, pinned=args.pin)
            keys = ("dataset_sha256", "balance", "pinned_from", "legacy_adopted")
            print(json.dumps({key: manifest[key] for key in keys if key in manifest}, indent=2))
            return
        if args.command == "check":
            result = check_frozen(args.manifest, args.library)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            if result["bridges"]:
                parser.exit(1)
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
        if args.command == "judge":
            require_private(args.out)
            if args.out.exists() or args.out.is_symlink():
                raise ContractError("Refusing to overwrite existing JSONL output")
        audit_path = (
            args.out.with_suffix(".heldout-access.jsonl")
            if args.command == "judge" else args.out / "heldout-access.jsonl"
        )
        audit = HeldoutAudit(audit_path, split, digest, args.command, validate_output=require_private)
        predictions = load_ask_predictions(args.predictions, all_gold, selected=gold, audit=audit)
        if not predictions:
            raise ContractError(f"No predictions for the {split} split")
        if args.command == "judge":
            llm = _llm(args)
            rows = []
            for case_id in sorted(predictions):
                rows.append(judge_case(gold[case_id], predictions[case_id], llm))
            with _output_lock(args.out.parent):
                if args.out.exists() or args.out.is_symlink():
                    raise ContractError("Refusing to overwrite existing JSONL output")
                write_atomic(args.out, encode_rows(rows))
            return
        require_private(args.out / "results.json")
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
