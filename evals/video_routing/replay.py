"""Replay cross-source Ask retrieval from reviewed labels without answer calls."""

import argparse
import os
import shutil
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from evals.contracts import ROOT, REVISION, ContractError, file_sha256, read_json, require_private
from evals.real_runner import _latencies, offline_runtime, resolve_snapshot, verify_index
from evals.statistics import bootstrap_paired_delta_ci
from evals.summary.answer_quality import load_qa_gold
from evals.summary.ask_repeats import HeldoutAudit
from evals.summary.cross_source import _gold_spans, answer_source_coverage, answer_span_recall
from evals.summary.dataset import read_jsonl, require_input_path, text
from evals.summary.predictions import record_sha256
from evals.summary.runner import _output_lock
from evals.video_routing.scoring import _recall_at_k, _video_mrr
from local_preview.evidence_selection import EVIDENCE_OPTIONS, EvidenceSelection
from local_preview.local_files import json_bytes, write_atomic


EMBEDDING = {
    "model": "intfloat/multilingual-e5-large",
    "revision": "3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3",
}
SHORTLIST_CUTOFFS = (1, 3, 5)
ROUTING_KEYS = (
    "routed_gold_source_recall",
    *(f"shortlist_recall@{k}" for k in SHORTLIST_CUTOFFS),
    "shortlist_mrr",
)


def add_retrieval_arguments(parser, *, require_library=True):
    """Use the same selector options for replay and answer generation."""
    parser.add_argument("--library", type=Path, required=require_library,
                        help="Library data directory containing library/ and index/")
    parser.add_argument("--chunk-merge", choices=("rrf", "dense"))
    parser.add_argument("--translations", type=Path, nargs="+", default=(),
                        help="Saved Ask predictions or JSONL query translations")
    parser.add_argument("--evidence-selection", choices=("merge", "cross_encoder"))
    parser.add_argument("--rerank-candidates", help="Positive integer")
    parser.add_argument("--rerank-min-per-source", help="Nonnegative integer")
    parser.add_argument("--rerank-max-per-source", help="Positive integer or none")
    parser.add_argument("--rerank-query-mode", metavar="{raw,strip_names}")
    parser.add_argument("--reranker-model")
    parser.add_argument("--reranker-revision")


def selection_options(args):
    return EvidenceSelection.resolve({key: getattr(args, key) for key in EVIDENCE_OPTIONS})


def chunk_merge_mode(args):
    configured = args.chunk_merge or os.environ.get("YT_RAG_MULTILINGUAL_CHUNK_MERGE", "")
    return configured.strip().lower() or "rrf"


def load_translations(paths):
    """Read saved translations keyed by the exact query and its language."""
    translations = {}
    for path in paths:
        for row in read_jsonl(path):
            prediction = row.get("prediction")
            if prediction is not None:
                expansion = (
                    (prediction.get("retrieval_details") or {}).get("video_routing") or {}
                ).get("query_expansion") or {}
                if not expansion.get("translation_applied"):
                    continue
                query = prediction["question"]
                language = expansion["query_language"]
                variants = {
                    variant["language"]: variant["query"] for variant in expansion["variants"]
                    if variant["kind"] == "translated"
                }
            else:
                query, language = row.get("query"), row.get("language")
                variants = row.get("translations")
            key = (text(query, "translation query"), text(language, "translation language"))
            if not isinstance(variants, dict):
                raise ContractError("translations must map languages to query strings")
            entry = translations.setdefault(key, {})
            for target, value in variants.items():
                value = text(value, "translated query")
                if target in entry and entry[target] != value:
                    raise ContractError("Conflicting cached translations for one query")
                entry[target] = value
    return translations


def load_key_points(paths):
    cases = {}
    for path in paths:
        manifest_path = path.with_suffix(".manifest.json")
        require_input_path(manifest_path)
        manifest = read_json(manifest_path)
        if manifest.get("task") != "summary_keypoints" or manifest.get("sha256") != file_sha256(path):
            raise ContractError(f"{path.name} does not match its summary_keypoints manifest")
        dataset_id = text(manifest.get("dataset_id"), "manifest.dataset_id")
        for row in read_jsonl(path):
            if row.get("review_decision") in ("approved", "edited"):
                case_id = f"{dataset_id}/{text(row.get('id'), 'key point ID')}"
                if case_id in cases:
                    raise ContractError(f"Duplicate key point {case_id}")
                cases[case_id] = {
                    "question": text(row.get("text"), "key point text"),
                    "language": text(row.get("language"), "key point language"),
                    "gold_spans": [{
                        "source_id": row["source_id"],
                        "start": row["span_start"],
                        "end": row["span_end"],
                    }],
                }
    if not cases:
        raise ContractError("No approved summary key points were supplied")
    return cases


@contextmanager
def snapshot_service(args, options, *, offline):
    """Open a disposable copy because index reconciliation can write artifacts."""
    source = args.library.resolve()
    manifest_path = source / "library" / "library.json"
    if not manifest_path.is_file():
        raise ContractError(f"Missing split library manifest in {args.library}")
    saved = (read_json(manifest_path).get("library_metadata") or {}).get("embedding") or {}
    if saved.get("model") != EMBEDDING["model"] or saved.get("backend") != "sentence_transformers":
        raise ContractError(f"Expected a saved {EMBEDDING['model']} index")
    index_revision = saved.get("revision")
    if index_revision and not REVISION.fullmatch(index_revision):
        raise ContractError("Saved embedding revision must be a pinned model commit")
    embedding = {**EMBEDDING, "revision": index_revision or EMBEDDING["revision"]}
    snapshot = resolve_snapshot(**embedding)
    if options.evidence_selection == "cross_encoder":
        resolve_snapshot(options.reranker_model, options.reranker_revision)
    runtime = offline_runtime(embedding, snapshot) if offline else nullcontext()
    settings = {
        "PYTHON_DOTENV_DISABLED": "1",
        "YT_RAG_SKIP_GLOBAL_SERVICE": "1",
        "YT_RAG_FORCE_HASH_EMBEDDINGS": "0",
        "YT_RAG_EMBED_MODEL": embedding["model"],
        # Preserve legacy saved vectors whose index metadata predates revision tracking.
        # The query encoder still loads the exact cached snapshot via its local path.
        "YT_RAG_EMBED_REVISION": index_revision or "",
        "YT_RAG_EMBED_LOCAL_PATH": str(snapshot),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "YT_RAG_RERANKER": "none",
        "YT_RAG_FEEDBACK_TUNING": "0",
        "YT_RAG_MULTILINGUAL_CHUNK_MERGE": chunk_merge_mode(args),
    }
    with runtime, patch.dict(os.environ, settings), tempfile.TemporaryDirectory(
        prefix="ask-eval-library-"
    ) as working:
        from local_preview.local_api import LocalRAGService
        from multilingual.rag_engine import RAGEngine
        from multilingual.text_processing import TextProcessor
        from multilingual.video_library import VideoLibrary

        processor = TextProcessor()
        metadata = processor.embedding_metadata()
        if metadata.get("backend") != "sentence_transformers":
            raise ContractError("Pinned embedding model is unavailable")
        for name in ("library", "index"):
            if (source / name).is_dir():
                shutil.copytree(source / name, Path(working) / name)
        library = VideoLibrary(data_dir=working, processor=processor)
        verify_index(library, metadata)
        service = LocalRAGService(engine=RAGEngine(library=library), data_dir=working)
        if options.evidence_selection == "cross_encoder":
            reranker = service._get_evidence_reranker(options)
            if reranker._ensure_score_fn() is None:
                raise ContractError(f"Cannot load pinned cross-encoder: {reranker.load_error}")
        yield service, {**embedding, "index_revision": metadata.get("revision")}


def retrieve_case(service, case, options, translations, *, offline, provider, model,
                  k=10, **retrieval_settings):
    """Run the same routed retrieval used by Ask with optional frozen translations."""
    question, language = case["question"], case["language"]
    language = service._canonical_video_language(
        language, fallback=service._infer_query_language(question)
    )
    targets = tuple(sorted(service._video_ids_by_language(language).keys() - {language}))
    if targets and (offline or (question, language) in translations):
        cache = getattr(service, "query_translation_cache", None)
        if cache is None:
            cache = service.query_translation_cache = {}
        cache[(question, language, targets, provider, str(model or ""))] = {
            target: value for target, value in translations.get((question, language), {}).items()
            if target in targets
        }
    retrieval = service.retrieve_video_first(
        question, k=k, language=language, provider=provider, model=model,
        evidence_options=options, **retrieval_settings,
    )["retrieval"]
    for stage in retrieval["details"]["video_routing"]["stages"]:
        trace = stage.get("evidence_selection") or {}
        if trace.get("candidate_count") and trace["effective_mode"] != "cross_encoder":
            raise ContractError(f"Reranking failed during {stage['scope']}: {trace['error']}")
    return retrieval


def _replay_row(case_id, case, retrieval):
    gold = _gold_spans(case["gold_spans"])
    sources = {span["video_id"] for span in gold}
    rows = retrieval["results"][:10]
    details = retrieval["details"]
    route = details["video_routing"]
    shortlist = route["selected_video_ids"]
    trace = details.get("evidence_selection") or {}
    variants = route["query_expansion"]["variants"]
    recall = answer_span_recall(gold, rows)
    # Count sources from the last routed stage, including expansion, as the
    # answer-quality scorer does; the initial shortlist misses expanded sources.
    routed = next(
        (stage["video_ids"] for stage in reversed(route.get("stages") or [])
         if stage.get("video_ids") is not None),
        shortlist,
    )
    return {
        "case_id": case_id,
        **{key: case[key] for key in ("question_type", "expected_behavior") if key in case},
        **{
            f"shortlist_recall@{k}": _recall_at_k(sources, shortlist, k) if sources else None
            for k in SHORTLIST_CUTOFFS
        },
        "shortlist_mrr": _video_mrr(sources, shortlist) if sources else None,
        "routed_gold_source_recall": len(sources.intersection(routed)) / len(sources)
        if sources else None,
        "top10_gold_source_recall": answer_source_coverage(gold, rows),
        "labeled_passage_recall_at_10": recall,
        "labeled_passage_hit_at_10": recall > 0 if recall is not None else None,
        "off_source_chunks_at_10": sum(row["video_id"] not in sources for row in rows)
        if sources else None,
        "result_count": len(rows),
        "translated_variants": sum(variant["kind"] == "translated" for variant in variants),
        "untranslated_variants": sum(variant["kind"] == "untranslated_fallback" for variant in variants),
        "rerank_latency_ms": trace.get("total_latency_ms"),
        "final_scope": route["stages"][-1]["scope"],
    }


def compare_routing(baseline_rows, candidate_rows, key, seed=0, samples=10000):
    """Return the paired candidate-minus-baseline delta and its 95% interval."""

    def scored(rows):
        return [(row["case_id"], float(row[key])) for row in rows if row[key] is not None]

    interval = bootstrap_paired_delta_ci(
        scored(baseline_rows), scored(candidate_rows), seed=seed, samples=samples,
    )
    return {
        "delta": interval["mean"],
        "lower": interval["lower"],
        "upper": interval["upper"],
        "n": interval["n"],
    }


def _means(rows, keys):
    metrics = {}
    for key in keys:
        values = [row[key] for row in rows if row[key] is not None]
        metrics[key] = mean(values) if values else None
    return metrics


def run_replay(service, groups, options, translations, audit=None):
    """Return case metrics and per-group percentile latencies for frozen queries.

    Held-out Ask cases are recorded in ``audit`` before they are retrieved.
    """
    result = {}
    for group, cases in groups.items():
        rows = []
        for case_id, case in sorted(cases.items()):
            if audit is not None and group == "ask":
                audit.record(case_id, 1)
            rows.append(_replay_row(
                case_id, case,
                retrieve_case(
                    service, case, options, translations, offline=True,
                    provider="chatgpt", model=None,
                ),
            ))
        metrics = _means(rows, (
            *ROUTING_KEYS, "top10_gold_source_recall",
            "labeled_passage_recall_at_10", "labeled_passage_hit_at_10",
            "off_source_chunks_at_10", "result_count",
        ))
        by_type = {}
        for row in rows:
            if "question_type" in row:
                by_type.setdefault(row["question_type"], []).append(row)
        metrics["by_question_type"] = {
            label: {"count": len(group_rows), **_means(group_rows, ROUTING_KEYS)}
            for label, group_rows in by_type.items()
        }
        for key in ("translated_variants", "untranslated_variants"):
            metrics[key] = sum(row[key] for row in rows)
        metrics["rerank_latency_ms"] = _latencies(
            [row["rerank_latency_ms"] for row in rows if row["rerank_latency_ms"] is not None]
        )
        result[group] = {"cases": len(rows), "metrics": metrics, "per_case": rows}
    return result


def check_output(path, library):
    """Keep evaluation output private and outside input library directories."""
    destination = path.resolve()
    if any(destination.is_relative_to(root.resolve()) for root in (library, ROOT / "data")):
        raise ContractError("Evaluation output must be outside the library")
    require_private(path)
    if path.exists() or path.is_symlink():
        raise ContractError(f"Refusing to overwrite {path.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_retrieval_arguments(parser)
    parser.add_argument("--gold", type=Path, nargs="+", required=True)
    parser.add_argument("--key-points", type=Path, nargs="+", required=True)
    parser.add_argument("--split", choices=("dev", "heldout"))
    parser.add_argument("--confirm-heldout", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if (args.split == "heldout") != args.confirm_heldout:
            raise ContractError("Heldout access requires --split heldout --confirm-heldout together")
        split = args.split or "dev"
        check_output(args.out, args.library)
        options = selection_options(args)
        all_gold = load_qa_gold(args.gold)
        ask = {case_id: row for case_id, row in all_gold.items() if row.get("split", "dev") == split}
        if not ask:
            raise ContractError(f"No questions in the {split} split")
        digest = record_sha256([all_gold[key] for key in sorted(all_gold)])
        audit = HeldoutAudit(
            args.out.with_suffix(".heldout-access.jsonl"), split, digest, "replay",
            validate_output=require_private,
        )
        groups = {"ask": ask, "key_points": load_key_points(args.key_points)}
        translations = load_translations(args.translations)
        with snapshot_service(args, options, offline=True) as (service, embedding):
            from local_preview.services.search import multilingual_pool_gap

            pool_gap = multilingual_pool_gap()
            result = {
                "library": str(args.library.resolve()),
                "source_count": len(service.engine.library.videos),
                "embedding": embedding,
                "selection": asdict(options),
                "chunk_merge": os.environ["YT_RAG_MULTILINGUAL_CHUNK_MERGE"],
                "pool_gap": "off" if pool_gap is None else pool_gap,
                "input_sha256": {
                    name: [file_sha256(path) for path in paths]
                    for name, paths in (("gold", args.gold), ("key_points", args.key_points),
                                        ("translations", args.translations))
                },
                "split": split,
                "groups": run_replay(service, groups, options, translations, audit),
                "heldout_accesses": audit.events,
            }
        with _output_lock(args.out.parent):
            check_output(args.out, args.library)
            write_atomic(args.out, json_bytes(result))
    except (ValueError, OSError) as exc:
        parser.exit(2, f"Ask retrieval replay: {exc}\n")


if __name__ == "__main__":
    main()
