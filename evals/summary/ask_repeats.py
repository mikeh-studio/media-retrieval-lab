"""Run Ask evaluations from generated or saved predictions, then compare repeats."""

from datetime import datetime, timezone
from http.client import HTTPConnection, HTTPException
import json
from statistics import mean, stdev

from evals.contracts import ContractError, SHA256, file_sha256, read_json, require_private
from evals.statistics import _percentile, bootstrap_question_delta_ci
from evals.summary.answer_quality import (
    BEHAVIOR_SAMPLE_COUNTS, audit_sample, judge_case, load_ask_predictions,
    metric_counts, score, validate_prediction,
)
from evals.summary.ask_dataset import require_ask_output
from evals.summary.predictions import encode_rows, record_sha256
from evals.summary.runner import _output_lock
from local_preview.ask_telemetry import TIMING_FIELDS, TOKEN_FIELDS
from local_preview.local_files import json_bytes, write_atomic


AGGREGATE_SCHEMA = "ask-repeat-aggregate/v1"


def local_ask(port, settings, question):
    """Use the normal Ask route and its same-origin session on loopback."""
    origin = f"http://127.0.0.1:{port}"
    connection = HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        connection.request("GET", "/browser-session")
        response = connection.getresponse()
        cookie = response.getheader("Set-Cookie", "").partition(";")[0]
        session = json.loads(response.read())
        if (
            response.status != 200 or not cookie or not isinstance(session, dict)
            or not session.get("csrf_token")
        ):
            raise ContractError("Could not start a local Ask session")
        connection.request(
            "POST", "/v1/ask",
            body=json_bytes({**settings, "question": question}),
            headers={
                "Content-Type": "application/json", "Cookie": cookie,
                "Origin": origin, "X-CSRF-Token": session["csrf_token"],
            },
        )
        response = connection.getresponse()
        prediction = json.loads(response.read())
        if response.status != 200:
            raise ContractError(f"Local Ask returned HTTP {response.status}")
        return prediction
    except HTTPException as exc:
        raise ContractError("Local Ask returned an invalid HTTP response") from exc
    finally:
        connection.close()


def _reserve(path, validate_output=require_ask_output):
    validate_output(path)
    if path.exists() or path.is_symlink():
        raise ContractError(f"Refusing to overwrite {path.name}")


class HeldoutAudit:
    """Record each heldout case before it is evaluated, including failed attempts."""

    def __init__(self, path, split, dataset_hash, command, *, validate_output=require_ask_output):
        self.path = path
        self.enabled = split == "heldout"
        self.dataset_hash = dataset_hash
        self.command = command
        self.events = []
        if self.enabled:
            _reserve(path, validate_output)

    def record(self, case_id, repeat):
        if not self.enabled:
            return
        self.events.append({
            "dataset_sha256": self.dataset_hash, "split": "heldout",
            "command": self.command, "repeat": repeat, "case_id": case_id,
            "accessed_at": datetime.now(timezone.utc).isoformat(),
        })
        write_atomic(self.path, encode_rows(self.events), overwrite=len(self.events) > 1)


def _distribution(values):
    available = [value for value in values if value is not None]
    return {
        "mean": mean(available) if available else None,
        "min": min(available, default=None),
        "max": max(available, default=None),
        "stdev": stdev(available) if len(available) > 1 else (0.0 if available else None),
        "n": len(available),
    }


def _sample_distribution(samples):
    values = sorted(value for value in samples if value is not None)
    return {
        **_distribution(values),
        "p50": _percentile(values, 0.50) if values else None,
        "p95": _percentile(values, 0.95) if values else None,
    }


def _telemetry_summary(cases, *, token_distributions=False):
    timings = {
        field: _sample_distribution((row.get("timings") or {}).get(field) for row in cases)
        for field in TIMING_FIELDS
    }
    usages = [row.get("usage") or {} for row in cases]
    usage = {
        "known_cases": sum(any(row.get(key) is not None for key in TOKEN_FIELDS) for row in usages),
    }
    for field in TOKEN_FIELDS:
        values = [row[field] for row in usages if row.get(field) is not None]
        usage[field] = {
            "sum": sum(values) if values else None,
            "mean": mean(values) if values else None,
            "n": len(values),
        }
        if token_distributions:
            usage[field].update(_sample_distribution(values))
    return {"timings": timings, "usage": usage}


def _pooled_telemetry(cases):
    groups = {"with_call": [], "without_call": [], "unknown": []}
    for row in cases:
        calls = (row.get("usage") or {}).get("translation_calls")
        group = "unknown" if calls is None else "with_call" if calls else "without_call"
        groups[group].append(row)
    return {
        **_telemetry_summary(cases),
        "by_translation": {
            name: {"cases": len(rows), **_telemetry_summary(rows, token_distributions=True)}
            for name, rows in groups.items()
        },
    }


def _repeat_aggregate(reports, dataset_hash, config, access, telemetry=None):
    groups = {
        name: {
            metric: _distribution([report["metrics"][name][metric] for report in reports])
            for metric in metrics
        }
        for name, metrics in reports[0]["metrics"].items()
        if name == "all" or name.startswith(("language:", "question_type:"))
    }
    if telemetry is None:
        telemetry = _pooled_telemetry([row for report in reports for row in report["cases"]])
    return {
        "schema": AGGREGATE_SCHEMA, "dataset_sha256": dataset_hash,
        "config": config, "metrics": groups, **telemetry,
        "question_counts": [
            {row["case_id"]: metric_counts(row) for row in report["cases"]}
            for report in reports
        ],
        "heldout_accesses": access,
    }


UNOBSERVED = "unobserved"


def served_pool_gap(predictions):
    """Return the pool gap the Ask server reported, or ``unobserved``.

    Only multilingual retrieval reports it. Mixed values mean the server changed mid-run.
    """
    values = set()
    for row in predictions.values():
        details = (row["prediction"].get("retrieval_details") or {}).get("video_routing") or {}
        multilingual = details.get("multilingual_retrieval") or {}
        if multilingual.get("enabled") and "pool_gap" in multilingual:
            gap = multilingual["pool_gap"]
            values.add("off" if gap is None else gap)
    if len(values) > 1:
        raise ContractError(f"Ask server reported more than one pool gap: {sorted(map(str, values))}")
    return values.pop() if values else UNOBSERVED


def run_repeats(*, all_gold, gold, dataset_hash, config, out, paths, ask, llm):
    """Evaluate complete, independent runs and retain both raw and scored artifacts."""
    aggregate_path = out / "aggregate.json"
    _reserve(aggregate_path)
    reports = []
    with _output_lock(out):
        _reserve(aggregate_path)
        run_dirs = [out / f"run-{number:03}" for number in range(1, config["repeats"] + 1)]
        for directory in run_dirs:
            _reserve(directory)
        audit = HeldoutAudit(out / "heldout-access.jsonl", config["split"], dataset_hash, "run")
        # Validate every saved repeat before judging or writing the first one.
        saved_runs = []
        telemetry = None
        for number, path in enumerate(paths or (), start=1):
            start = len(audit.events)
            saved = load_ask_predictions(path, all_gold, selected=gold, audit=audit, repeat=number)
            if saved.keys() != gold.keys():
                raise ContractError(f"Repeat {number} predictions must cover the selected split")
            saved_runs.append((dict(sorted(saved.items())), audit.events[start:]))
        if saved_runs:
            try:
                telemetry = _pooled_telemetry([
                    row["prediction"] for saved, _ in saved_runs for row in saved.values()
                ])
                json_bytes(telemetry)
            except (ValueError, OverflowError) as exc:
                raise ContractError("Saved pooled telemetry must serialize to finite JSON numbers") from exc
        for number, directory in enumerate(run_dirs, start=1):
            judgments = {}
            if saved_runs:
                predictions, accesses = saved_runs[number - 1]
            else:
                start = len(audit.events)
                predictions = {}
                for case_id, case in sorted(gold.items()):
                    audit.record(case_id, number)
                    row = {
                        "case_id": case_id, "label_id": case["id"],
                        "selected_source_ids": case["selected_source_ids"],
                        "prediction": ask(case["question"], case["language"]),
                    }
                    validate_prediction(case, row)
                    predictions[case_id] = row
                accesses = audit.events[start:]
            if not saved_runs and config.get("ask") is not None and "pool_gap" not in config["ask"]:
                # Loopback runs record the serving process's setting, not the client's.
                served = served_pool_gap(predictions)
                recorded = config.setdefault("served_pool_gap", served)
                if recorded != served:
                    raise ContractError(
                        f"Ask server pool gap changed between repeats: {recorded} then {served}"
                    )
            write_atomic(directory / "predictions.jsonl", encode_rows(predictions.values()), overwrite=False)
            if llm is not None:
                judgments = {
                    case_id: judge_case(gold[case_id], row, llm)
                    for case_id, row in predictions.items()
                }
                write_atomic(directory / "judgments.jsonl", encode_rows(judgments.values()), overwrite=False)
            result = score(gold, predictions, judgments or None)
            if judgments:
                sample = audit_sample(judgments)
                write_atomic(directory / "judge_audit_sample.jsonl", encode_rows(sample), overwrite=False)
                result["audit_sample"] = {"count": len(sample), "sha256": record_sha256(sample)}
            result.update(
                dataset_sha256=dataset_hash, config=config, repeat=number,
                heldout_accesses=accesses,
                prediction_sha256=file_sha256(directory / "predictions.jsonl"),
            )
            write_atomic(directory / "results.json", json_bytes(result), overwrite=False)
            reports.append(result)
        result = _repeat_aggregate(reports, dataset_hash, config, audit.events, telemetry)
        write_atomic(aggregate_path, json_bytes(result), overwrite=False)


def _pooled_repeat_mean(runs, ids):
    rates = []
    for questions in runs:
        numerator, denominator = 0, 0
        for case_id in ids:
            pair = questions[case_id]
            if pair is None:
                break
            numerator += pair[0]
            denominator += pair[1]
        else:
            if denominator:
                rates.append(numerator / denominator)
    return mean(rates) if rates else None


def _config_changes(baseline, candidate):
    return {
        key: {"baseline": baseline.get(key), "candidate": candidate.get(key)}
        for key in sorted(baseline.keys() | candidate.keys())
        if baseline.get(key) != candidate.get(key)
    }


def compare(baseline_path, candidate_path, *, seed, samples):
    """Bootstrap the difference of repeat-mean pooled rates over paired questions."""
    aggregates = []
    for path in (baseline_path, candidate_path):
        require_private(path)
        item = read_json(path)
        if (
            not isinstance(item, dict) or item.get("schema") != AGGREGATE_SCHEMA
            or not SHA256.fullmatch(str(item.get("dataset_sha256")))
        ):
            raise ContractError("Expected an Ask repeat aggregate with a dataset hash")
        aggregates.append(item)

    baseline, candidate = aggregates
    if baseline["dataset_sha256"] != candidate["dataset_sha256"]:
        raise ContractError("Dataset hashes differ")
    split = baseline["config"]["split"]
    left, right = baseline["question_counts"], candidate["question_counts"]
    ids = left[0].keys()
    if split != candidate["config"]["split"] or any(run.keys() != ids for run in left + right):
        raise ContractError("Aggregates must cover the same split and question IDs")

    metrics = {}
    keys = baseline["metrics"]["all"].keys() | candidate["metrics"]["all"].keys()
    for metric in sorted(keys - {"cases", *BEHAVIOR_SAMPLE_COUNTS.values()}):
        left_runs, right_runs = (
            [{case_id: counts.get(metric) for case_id, counts in run.items()} for run in runs]
            for runs in (left, right)
        )

        def delta(sample):
            a = _pooled_repeat_mean(left_runs, sample)
            b = _pooled_repeat_mean(right_runs, sample)
            return b - a if a is not None and b is not None else None

        metrics[metric] = bootstrap_question_delta_ci(ids, delta, seed=seed, samples=samples)
        if metrics[metric]["mean"] is None:
            unavailable = [
                name for name, runs in (("baseline", left_runs), ("candidate", right_runs))
                if _pooled_repeat_mean(runs, ids) is None
            ]
            metrics[metric].update(
                status="skipped",
                reason=f"No eligible observations in {' and '.join(unavailable)}",
            )
    changes = _config_changes(baseline["config"], candidate["config"])
    ask_change = changes.get("ask")
    if ask_change and all(isinstance(settings, dict) for settings in ask_change.values()):
        changes["ask"] = _config_changes(ask_change["baseline"], ask_change["candidate"])
    return {
        "schema": "ask-paired-comparison/v1", "dataset_sha256": baseline["dataset_sha256"],
        "split": split, "bootstrap_seed": seed, "bootstrap_samples": samples,
        "config_differences": changes,
        "metrics": metrics,
    }
