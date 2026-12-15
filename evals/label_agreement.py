"""Blind-audit sampling and owner-vs-model agreement for retrieval relevance labels.

Labels are graded 0 (no answer support), 1 (partial) or 2 (sufficient standalone
support). ``sample`` draws a stratified, shuffled audit sample that the owner
grades blind in the Label review page; ``report`` compares those owner grades with
the model grades.

Input rows (JSONL) are objects with ``item_id`` (unique string), ``query``,
``language``, ``chunk_text``, ``model_grade`` (0, 1 or 2) and optional stratum
fields such as ``language_direction`` or ``flagged`` (bool).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

from evals.contracts import ContractError, require_private
from evals.statistics import _percentile

SCHEMA = "retrieval-relevance-audit/v1"
GRADES = (0, 1, 2)
MAX_SAMPLE_ROWS = 500
# The only fields the owner sees before grading an item. Everything else (model
# grade, rationale, confidence, flags, stratum, ...) stays on the server until reveal.
VISIBLE_FIELDS = ("item_id", "query", "language", "chunk_text", "language_direction")
MAX_SAMPLE_BYTES = 10_000_000


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{name} must be a nonempty string")
    return value


def _grade(value, name):
    if type(value) is not int or value not in GRADES:
        raise ContractError(f"{name} must be the integer 0, 1 or 2")
    return value


def validate_rows(rows, *, require_model_grade=True, limit=MAX_SAMPLE_ROWS):
    """Check identity and content of audit rows; returns them as a list.

    ``limit`` caps the row count (None for an unbounded label pool).
    """
    if not isinstance(rows, list) or not rows:
        raise ContractError("Provide a nonempty list of label rows")
    if limit is not None and len(rows) > limit:
        raise ContractError(f"At most {MAX_SAMPLE_ROWS} rows are allowed")
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ContractError("Each row must be an object")
        item_id = _text(row.get("item_id"), "item_id")
        if item_id in seen:
            raise ContractError(f"Duplicate item_id: {item_id}")
        seen.add(item_id)
        for field in ("query", "language", "chunk_text"):
            _text(row.get(field), field)
        if require_model_grade or "model_grade" in row:
            _grade(row.get("model_grade"), "model_grade")
        if "flagged" in row and not isinstance(row["flagged"], bool):
            raise ContractError("flagged must be a boolean")
    return rows


RESERVED_FIELDS = (
    "owner_grade", "review_note", "revised", "post_reveal_grade", "post_reveal_at",
    "label_provenance", "review_decision", "task",
)


def strip_reserved(row):
    """Drop review fields a sample row may carry over from an earlier audit."""
    return {key: value for key, value in row.items() if key not in RESERVED_FIELDS}


def jsonl_lines(text):
    """Non-blank lines, split only on LF or CRLF (U+2028 and U+2029 stay in strings)."""
    return [line for line in re.split(r"\r?\n", text) if line.strip()]


def parse_jsonl(text):
    """Parse JSONL text into rows."""
    try:
        return [json.loads(line) for line in jsonl_lines(text)]
    except json.JSONDecodeError as exc:
        raise ContractError(f"Invalid JSONL: {exc}") from exc


def sample_sha256(source):
    """SHA-256 of a sample's canonical JSONL (parsed rows, sorted keys, compact LF lines).

    Pass parsed rows or the file text; both give the same value, so key order and
    spacing in the file do not change a sample's identity.
    """
    rows = parse_jsonl(source) if isinstance(source, str) else source
    # Sorted by item_id so row order never changes a sample's identity.
    rows = sorted(rows, key=lambda row: str(row.get("item_id")) if isinstance(row, dict) else "")
    canonical = "\n".join(json.dumps(row, ensure_ascii=False, sort_keys=True) for row in rows)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def file_sha256(text):
    """SHA-256 of the file text as written (provenance only, never identity)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def blind_view(row):
    """Only the allowlisted passage fields of a row."""
    return {key: row[key] for key in VISIBLE_FIELDS if key in row}


def _stratum(row, keys):
    return tuple(str(row.get(key)) for key in keys)


def allocate(sizes, n):
    """Allocate ``n`` draws across strata (``{key: size}``) deterministically.

    Rule: if n >= total, take everything. If n < number of strata, one draw each
    from the n largest strata (ties by key). Otherwise every stratum gets at least
    one; the rest is proportional to size (largest remainder), capped at the
    stratum size, with ties broken by key.
    """
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)
    keys = sorted(sizes)
    if n < len(keys):
        chosen = sorted(keys, key=lambda key: (-sizes[key], key))[:n]
        return {key: 1 if key in chosen else 0 for key in keys}
    ideal = {key: n * sizes[key] / total for key in keys}
    alloc = {key: min(sizes[key], max(1, int(ideal[key]))) for key in keys}
    while sum(alloc.values()) < n:
        room = [key for key in keys if alloc[key] < sizes[key]]
        alloc[max(room, key=lambda key: (ideal[key] - alloc[key], -keys.index(key)))] += 1
    while sum(alloc.values()) > n:
        trim = [key for key in keys if alloc[key] > 1]
        alloc[min(trim, key=lambda key: (ideal[key] - alloc[key], keys.index(key)))] -= 1
    return alloc


def stratified_sample(rows, n, strata_keys, seed):
    """Deterministic stratified sample of ``n`` rows, shuffled, with ``stratum`` added.

    Strata are the distinct tuples of ``strata_keys`` values (see ``allocate`` for
    the allocation rule). Within a stratum, draws use a generator seeded from
    ``seed`` and the stratum key, so the result does not depend on input order.
    """
    if type(n) is not int or n < 1:
        raise ContractError("n must be a positive integer")
    if type(seed) is not int:
        raise ContractError("seed must be an integer")
    if n > MAX_SAMPLE_ROWS:
        raise ContractError(f"n may be at most {MAX_SAMPLE_ROWS}")
    rows = validate_rows(list(rows), limit=None)  # the pool may be large; only n is capped
    groups = {}
    for row in sorted(rows, key=lambda row: row["item_id"]):
        groups.setdefault(_stratum(row, strata_keys), []).append(row)
    alloc = allocate({key: len(group) for key, group in groups.items()}, n)
    picked = []
    for key, group in groups.items():
        label = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
        rng = random.Random(f"{seed}|{label}")
        for row in rng.sample(group, alloc[key]):
            picked.append({**row, "stratum": label})
    picked.sort(key=lambda row: row["item_id"])
    random.Random(f"{seed}|order").shuffle(picked)
    return picked


def confusion_matrix(pairs):
    """3x3 counts; rows are model grades, columns are owner grades."""
    matrix = [[0] * 3 for _ in GRADES]
    for model, owner in pairs:
        matrix[model][owner] += 1
    return matrix


def _kappa_from_matrix(matrix, weight):
    k = len(matrix)
    total = sum(map(sum, matrix))
    rows = [sum(row) for row in matrix]
    cols = [sum(matrix[i][j] for i in range(k)) for j in range(k)]
    observed = sum(weight(i, j) * matrix[i][j] / total for i in range(k) for j in range(k))
    expected = sum(weight(i, j) * rows[i] * cols[j] / total**2 for i in range(k) for j in range(k))
    if expected == 0:
        return None  # chance-expected disagreement is zero: kappa is undefined
    return 1 - observed / expected


def cohen_kappa(matrix):
    """Unweighted kappa from a confusion matrix, or None if undefined."""
    return _kappa_from_matrix(matrix, lambda i, j: 0 if i == j else 1)


def weighted_kappa(matrix):
    """Linearly weighted kappa (disagreement weight |i - j| / (k - 1)), or None."""
    k = len(matrix)
    return _kappa_from_matrix(matrix, lambda i, j: abs(i - j) / (k - 1))


def _binary(pairs, threshold):
    matrix = [[0, 0], [0, 0]]
    for model, owner in pairs:
        matrix[int(model >= threshold)][int(owner >= threshold)] += 1
    total = len(pairs)
    return {
        "threshold": f"grade >= {threshold}",
        "matrix": matrix,
        "agreement": (matrix[0][0] + matrix[1][1]) / total,
        "kappa": cohen_kappa(matrix),
    }


def stratified_kappa_ci(pairs, strata, *, seed=0, samples=2000):
    """95% percentile interval for kappa, resampling items within their strata.

    Each replicate redraws every stratum to its original size with replacement, so
    the interval is conditional on the sample's stratum quotas.
    """
    groups = {}
    for pair, stratum in zip(pairs, strata):
        groups.setdefault(stratum, []).append(pair)
    ordered = [groups[key] for key in sorted(groups)]
    rng = random.Random(seed)
    estimates = []
    for _ in range(samples):
        drawn = [pair for group in ordered for pair in rng.choices(group, k=len(group))]
        value = cohen_kappa(confusion_matrix(drawn))
        if value is not None:
            estimates.append(value)
    estimates.sort()
    return {
        "lower": _percentile(estimates, 0.025) if estimates else None,
        "upper": _percentile(estimates, 0.975) if estimates else None,
        "valid_samples": len(estimates),
        "method": "bootstrap resampling items within strata; conditional on the stratum quotas",
    }


def agreement(pairs, *, bootstrap_samples=2000, seed=0, strata=None):
    """Agreement metrics for ``(model_grade, owner_grade)`` pairs.

    ``strata`` optionally gives one stratum label per pair for the bootstrap.
    """
    pairs = list(pairs)
    if not pairs:
        raise ContractError("No graded pairs to compare")
    matrix = confusion_matrix(pairs)
    total = len(pairs)
    per_grade = {}
    for grade in GRADES:
        count = sum(matrix[grade])
        per_grade[str(grade)] = {
            "n": count,
            "agreement": matrix[grade][grade] / count if count else None,
        }

    interval = stratified_kappa_ci(
        pairs, strata if strata is not None else ["all"] * total,
        seed=seed, samples=bootstrap_samples,
    )
    return {
        "n": total,
        "exact_agreement": sum(matrix[i][i] for i in GRADES) / total,
        "kappa": cohen_kappa(matrix),
        "kappa_ci95": interval,
        "weighted_kappa": weighted_kappa(matrix),
        "confusion_matrix": {"rows": "model_grade", "columns": "owner_grade", "counts": matrix},
        "per_model_grade": per_grade,
        "binary_positive": _binary(pairs, 1),
        "binary_sufficient": _binary(pairs, 2),
    }


def owner_grades(rows):
    """Map item_id to the owner grade from decision rows or an ``{id: grade}`` object."""
    if isinstance(rows, dict):
        rows = [{"item_id": key, "owner_grade": value} for key, value in rows.items()]
    grades = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ContractError("Owner decisions must be objects")
        item_id = _text(row.get("item_id"), "item_id")
        if item_id in grades:
            raise ContractError(f"Duplicate owner decision: {item_id}")
        grades[item_id] = _grade(row.get("owner_grade"), "owner_grade")
    return grades


def build_report(sample, owner, *, bootstrap_samples=2000, seed=0):
    """Join sample rows with owner grades by item_id and compute agreement."""
    sample = validate_rows(list(sample))
    grades = owner_grades(owner)
    owner_rows = owner if isinstance(owner, list) else []
    expected = sample_sha256(sample)
    for row in owner_rows:
        if isinstance(row, dict) and not row.get("label_provenance") and (
            {"review_decision", "task"} & row.keys()
        ):
            raise ContractError(
                "Owner row looks like a finalized dataset row but has no label_provenance; "
                "use the finalized dataset file unchanged, or a plain item_id/owner_grade list"
            )
    verified = bool(owner_rows) and all(
        isinstance(row, dict)
        and (row.get("label_provenance") or {}).get("audit_sample_sha256") == expected
        for row in owner_rows
    )
    for row in owner_rows:
        recorded = (row.get("label_provenance") or {}).get("audit_sample_sha256") if isinstance(row, dict) else None
        if recorded is not None and recorded != expected:
            raise ContractError(
                "Owner decisions were made on a different sample "
                f"(sha256 {recorded[:12]} vs supplied sample {expected[:12]})"
            )
    revised = sum(1 for row in owner_rows if isinstance(row, dict) and row.get("revised") is True)
    known = {row["item_id"] for row in sample}
    unknown = sorted(set(grades) - known)
    if unknown:
        raise ContractError(f"Owner decisions for items not in the sample: {unknown[:3]}")
    graded = [row for row in sample if row["item_id"] in grades]
    if not graded:
        raise ContractError("No owner decisions match the sample")
    pairs = [(row["model_grade"], grades[row["item_id"]]) for row in graded]
    return {
        "schema": "retrieval-relevance-agreement/v1",
        "sample_size": len(sample),
        "graded": len(graded),
        "ungraded": len(sample) - len(graded),
        "scored_grade": "first blind owner_grade; post-reveal changes are not scored",
        "revised_after_reveal": revised,
        "provenance_verified": verified,
        **agreement(
            pairs, bootstrap_samples=bootstrap_samples, seed=seed,
            strata=[str(row.get("stratum", "all")) for row in graded],
        ),
    }


def read_json_rows(path):
    """Read a JSON array, a JSON object, or JSONL."""
    with open(path, encoding="utf-8", newline="") as handle:  # no newline translation
        text = handle.read()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return parse_jsonl(text)
    if isinstance(value, dict) and "item_id" in value:
        return [value]  # a single-record JSONL file; an {id: grade} map has no item_id key
    return value


def write_json_rows(path, rows):
    payload = bytearray()
    for row in rows:
        line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        payload.extend(line.encode("utf-8"))
        if len(payload) > MAX_SAMPLE_BYTES:
            raise ContractError(
                "Audit sample exceeds 10 MB; reduce the sample size or trim the export."
            )
    Path(path).write_bytes(payload)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m evals.label_agreement")
    commands = parser.add_subparsers(dest="command", required=True)
    sample = commands.add_parser("sample", help="draw a stratified audit sample")
    sample.add_argument("--labels", required=True, type=Path)
    sample.add_argument("--n", required=True, type=int)
    sample.add_argument("--strata", default="language_direction,model_grade,flagged")
    sample.add_argument("--seed", type=int, default=42)
    sample.add_argument("--out", required=True, type=Path)
    report = commands.add_parser("report", help="compare owner and model grades")
    report.add_argument("--sample", required=True, type=Path)
    report.add_argument("--owner", required=True, type=Path)
    report.add_argument("--out", required=True, type=Path)
    report.add_argument("--bootstrap-samples", type=int, default=2000)
    report.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        for path in (args.labels, args.out) if args.command == "sample" else (
            args.sample, args.owner, args.out,
        ):
            require_private(path)
        if args.command == "sample":
            keys = [key for key in args.strata.split(",") if key]
            rows = stratified_sample(read_json_rows(args.labels), args.n, keys, args.seed)
            write_json_rows(args.out, rows)
            print(f"Wrote {len(rows)} rows to {args.out}")
        else:
            result = build_report(
                read_json_rows(args.sample), read_json_rows(args.owner),
                bootstrap_samples=args.bootstrap_samples, seed=args.seed,
            )
            args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(f"Wrote agreement report for {result['graded']} items to {args.out}")
    except (ContractError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
