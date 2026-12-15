"""Freeze reviewed Ask questions into reproducible source-family splits."""

from collections import Counter
from functools import cache
import logging
from pathlib import Path
import unicodedata

from evals.contracts import ROOT, ContractError, read_json, require_private
from evals.summary.dataset import objects, span, text
from evals.summary.predictions import record_sha256
from local_preview.cross_source_labels import EXPECTED_BEHAVIORS, QUESTION_TYPES, SPLITS
from local_preview.local_files import json_bytes, write_atomic
from multilingual.source_model import SOURCE_ID_RE


SCHEMA = "ask-frozen-dataset/v1"
# Freeze assigns the split and computes the digest. Compare the declared
# source_family before freeze expands it with library aliases.
FREEZE_FIELDS = frozenset({"split", "reviewed_sha256"})


def require_ask_output(path):
    """Keep the live library and label store read-only."""
    if path.resolve().is_relative_to((ROOT / "data").resolve()):
        raise ContractError("Choose an output path outside the live data directory")
    require_private(path)


def source_ids(value, name, *, nonempty=True):
    if (
        not isinstance(value, list) or (nonempty and not value)
        or any(not isinstance(key, str) or not SOURCE_ID_RE.fullmatch(key) for key in value)
        or len(set(value)) != len(value)
    ):
        raise ContractError(f"{name} must contain distinct source IDs")
    return value


def families(value):
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values:
        raise ContractError("source_family must be a name or a nonempty list of names")
    return sorted({
        unicodedata.normalize("NFKC", " ".join(text(name, "source_family").split())).casefold()
        for name in values
    })


def _gold_with_defaults(row):
    abstain = row.get("expected_behavior") == "abstain"
    defaults = {"required_facts": [], "gold_spans": []} if abstain else {}
    return {"answerable": not abstain, **defaults, **row}


def validate_gold_row(row):
    """Validate new metadata while preserving the content of legacy gold rows."""
    text(row.get("question"), "gold.question")
    text(row.get("language"), "gold.language")
    behavior = row.get("expected_behavior", "answer")
    if behavior not in EXPECTED_BEHAVIORS:
        raise ContractError("Unknown gold.expected_behavior")
    if "question_type" in row and row["question_type"] not in QUESTION_TYPES:
        raise ContractError("Unknown gold.question_type")
    if "split" in row and row["split"] not in SPLITS:
        raise ContractError("Unknown gold.split")
    if "source_family" in row:
        families(row["source_family"])
    row = _gold_with_defaults(row)
    answerable = row["answerable"]
    if type(answerable) is not bool or (
        "expected_behavior" in row and answerable != (behavior != "abstain")
    ):
        raise ContractError("gold.answerable conflicts with expected_behavior")
    facts = row.get("required_facts")
    if not isinstance(facts, list) or any(
        not isinstance(fact, str) or not fact.strip() for fact in facts
    ):
        raise ContractError("gold.required_facts must be a list of text")
    if answerable and not facts:
        raise ContractError("An answerable question requires required_facts")
    selected = source_ids(row.get("selected_source_ids"), "gold.selected_source_ids")
    for item in objects(row.get("gold_spans", []), "gold.gold_spans", nonempty=(
        answerable and ("question_type" in row or "expected_behavior" in row)
    )):
        text(item.get("source_id"), "gold_span.source_id")
        span(item, "gold_span", strict=True)
    if "checked_source_ids" in row:
        checked = source_ids(row["checked_source_ids"], "gold.checked_source_ids",
                             nonempty=behavior != "answer")
        if not set(checked).issubset(selected):
            raise ContractError("Checked sources must be in the selected sources")
    return row


def gold_source_ids(row):
    """Use evidence-bearing source IDs, independent of the drafting selection."""
    return {item["source_id"] for item in row.get("gold_spans", [])}


class LibraryRecords:
    """Load selected records from the existing split-layout library."""

    def __init__(self, library_dir):
        self.path = library_dir
        manifest = read_json(self.path / "library.json")
        videos = manifest.get("videos") if isinstance(manifest, dict) else None
        self.source_ids = set(source_ids(videos, "library.json videos", nonempty=False))

    def get(self, source_id):
        if source_id not in self.source_ids or not SOURCE_ID_RE.fullmatch(source_id):
            return None
        return read_json(self.path / "videos" / source_id / "record.json")


def _family_lookup(library_dir, *, require_records=False):
    library = LibraryRecords(library_dir)

    @cache
    def lookup(source_id):
        try:
            record = library.get(source_id)
        except ContractError as exc:
            raise ContractError(f"Cannot load source {source_id}: {exc}") from exc
        if require_records and record is None:
            raise ContractError(f"Missing audit source: {source_id}")
        record = record or {}
        source = record.get("source") or {}
        names, identities = [], []
        for kind in ("show", "channel"):
            metadata = source.get(kind)
            if isinstance(metadata, dict) and (name := metadata.get("name") or metadata.get("id")):
                names.extend(families(name))
                if identity := metadata.get("id"):
                    identities.append((kind, identity))
        return names, identities

    return lookup


def _case_families(row, lookup):
    declared = set(families(row["source_family"])) if "source_family" in row else set()
    explicit = bool(declared)
    identities = []
    ids = gold_source_ids(row).union(row.get("checked_source_ids", []))
    for key in sorted(ids):
        identities.append(("source", key))
        derived, aliases = lookup(key)
        if not derived and not explicit:
            raise ContractError(f"No show or channel family for {key}; supply source_family")
        declared.update(derived)
        identities.extend(aliases)
    return sorted(declared), identities


def _reviewed_hash(row):
    """Hash the reviewer's declaration before replacing it with resolved family aliases."""
    return record_sha256({key: value for key, value in row.items() if key not in FREEZE_FIELDS})


def _verify_legacy_case(case_id, row, previous):
    # Report the case and field even when an edit would also fail validation.
    row = _gold_with_defaults(row)
    for field in sorted((previous.keys() | row.keys()) - FREEZE_FIELDS):
        if (field in previous) != (field in row) or (
            field in row and record_sha256(row[field]) != record_sha256(previous[field])
        ):
            raise ContractError(f"Pinned case {case_id} changed {field}")


def _family_keys(names, identities):
    return [("name", name) for name in names] + identities


def _family_components(case_keys):
    """Group cases transitively by every name, alias and typed identity they touch."""
    groups = {}
    for keys in case_keys.values():
        for family in keys:
            if family not in groups:
                groups[family] = {family}
        merged = set().union(*(groups[key] for key in keys))
        for family in merged:
            groups[family] = merged

    components = {}
    for case_id, keys in case_keys.items():
        component = tuple(sorted(groups[keys[0]]))
        components.setdefault(component, []).append(case_id)
    return components


def _split_rows(gold, lookup, *, pinned=None):
    pinned = pinned or {}
    missing = pinned.keys() - gold.keys()
    if missing:
        raise ContractError(f"Pinned case missing from gold: {min(missing)}")

    case_keys = {}
    for case_id, row in sorted(gold.items()):
        previous = pinned.get(case_id)
        if previous is not None and "reviewed_sha256" not in previous:
            _verify_legacy_case(case_id, row, previous)
        row = validate_gold_row(row)
        reviewed_hash = _reviewed_hash(row)
        if (
            previous is not None and "reviewed_sha256" in previous
            and reviewed_hash != previous["reviewed_sha256"]
        ):
            raise ContractError(f"Pinned case {case_id} changed question or gold")
        names, identities = _case_families(row, lookup)
        if previous is not None:
            # Carry old aliases forward so later extensions also detect bridges.
            names = sorted(set(names).union(families(previous["source_family"])))
        if not names:
            raise ContractError(f"No gold or checked sources for {case_id}; supply source_family")
        case_keys[case_id] = _family_keys(names, identities)
        gold[case_id] = {
            **row, "reviewed_sha256": reviewed_hash,
            "source_family": names[0] if len(names) == 1 else names,
        }

    components = _family_components(case_keys)
    dev, free = set(), []
    for key, cases in components.items():
        splits = {pinned[case_id]["split"] for case_id in cases if case_id in pinned}
        if len(splits) > 1:
            new_cases = [case_id for case_id in cases if case_id not in pinned]
            raise ContractError(
                f"Source families bridge pinned dev and heldout splits: {', '.join(new_cases or cases)}"
            )
        if not splits:
            free.append(key)
        elif "dev" in splits:
            dev.update(cases)

    # Count forced dev cases toward the target. Only free components can move.
    options = {len(dev): ()}
    for key in sorted(free, key=record_sha256):
        size = len(components[key])
        for count, chosen in list(options.items()):
            options.setdefault(count + size, (*chosen, key))
    feasible = [count for count in options if 0 < count < len(gold)]
    if not feasible:
        raise ContractError(
            "Cannot freeze with an empty dev or heldout split. "
            "Reviewed questions must cover at least two independent source-family groups."
        )
    dev_size = min(feasible, key=lambda count: (abs(5 * count - 3 * len(gold)), -count))
    for key in options[dev_size]:
        dev.update(components[key])
    return [
        {**row, "split": "dev" if case_id in dev else "heldout"}
        for case_id, row in sorted(gold.items())
    ]


def _balance(rows, pinned=None):
    result = {}
    for split in SPLITS:
        selected = [row for row in rows if row["split"] == split]
        result[split] = {
            "questions": len(selected),
            "language": dict(Counter(row["language"] for row in selected)),
            "question_type": dict(Counter(row.get("question_type", "untyped") for row in selected)),
        }
        if pinned:
            count = sum(row["case_id"] in pinned for row in selected)
            result[split].update(pinned=count, new=len(selected) - count)
    return result


def freeze(gold, library_dir, output, *, pinned=None):
    """Freeze connected families, optionally preserving a previous manifest's splits."""
    require_ask_output(output)
    previous, digest = load_frozen(pinned) if pinned is not None else ({}, None)
    legacy = [key for key, row in previous.items() if "reviewed_sha256" not in row]
    if legacy and len(legacy) != len(previous):
        raise ContractError(f"Pinned case {legacy[0]} lacks reviewed_sha256 in a mixed manifest")
    rows = _split_rows(dict(gold), _family_lookup(library_dir), pinned=previous)
    manifest = {
        "schema": SCHEMA,
        "dataset_sha256": record_sha256(rows),
        "balance": _balance(rows, previous),
        "cases": rows,
    }
    if digest is not None:
        manifest["pinned_from"] = digest
    if legacy:
        manifest["legacy_adopted"] = True
    write_atomic(output, json_bytes(manifest), overwrite=False)
    balance = manifest["balance"]
    dev_share = balance["dev"]["questions"] / len(rows)
    logger = logging.getLogger(__name__)
    if not 0.5 <= dev_share <= 0.7:
        logger.warning("Dev contains %.1f%% of questions, outside the 50–70%% range.", 100 * dev_share)
    languages = sorted({row["language"] for row in rows})
    for split in SPLITS:
        for language in languages:
            if language not in balance[split]["language"]:
                logger.warning("The %s split has zero questions in language %s.", split, language)
    return manifest


def _read_frozen(path: Path):
    """Verify the original cases digest and validate each row before checking links."""
    require_private(path)
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema") != SCHEMA:
        raise ContractError("Expected an Ask frozen dataset manifest")
    rows = objects(manifest.get("cases"), "frozen.cases", nonempty=True)
    if manifest.get("dataset_sha256") != record_sha256(rows):
        raise ContractError("Frozen dataset content hash mismatch")
    gold = {}
    for row in rows:
        case_id = text(row.get("case_id"), "gold.case_id")
        if (
            row.get("review_decision") not in ("approved", "edited")
            or row.get("split") not in SPLITS
            or case_id in gold
        ):
            raise ContractError("Frozen cases must be unique, reviewed and assigned to a split")
        if "source_family" not in row:
            raise ContractError(f"Frozen case {case_id} lacks source_family")
        gold[case_id] = validate_gold_row(row)
    return gold, manifest["dataset_sha256"]


def load_frozen(path: Path):
    """Verify the dataset hash and return the frozen, reviewed rows by case ID."""
    gold, digest = _read_frozen(path)
    splits = {}
    for row in gold.values():
        for family in families(row["source_family"]):
            if splits.setdefault(family, row["split"]) != row["split"]:
                raise ContractError("A source family appears in both frozen splits")
    return gold, digest


def check_frozen(path, library_dir):
    """Report cross-split components and the keys shared by their cases."""
    gold, digest = _read_frozen(path)
    lookup = _family_lookup(library_dir, require_records=True)
    case_keys = {
        case_id: _family_keys(*_case_families(row, lookup))
        for case_id, row in sorted(gold.items())
    }
    bridges = []
    for keys, cases in _family_components(case_keys).items():
        if len({gold[case_id]["split"] for case_id in cases}) < 2:
            continue
        members = {key: [] for key in keys}
        for case_id in cases:
            for key in set(case_keys[case_id]):
                members[key].append(case_id)
        links = []
        for (kind, value), linked in members.items():
            if len(linked) > 1:
                links.append({
                    "kind": "name" if kind == "name" else f"{kind}_id",
                    "value": value, "case_ids": linked,
                })
        bridges.append({
            "cases": [{"case_id": key, "split": gold[key]["split"]} for key in cases],
            "linking_keys": links,
        })
    return {"dataset_sha256": digest, "bridge_count": len(bridges), "bridges": bridges}
