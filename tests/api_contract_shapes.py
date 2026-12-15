"""Value-free JSON shapes and the compatibility rules shared with the updater."""

import json

_TYPES = {str: "string", bool: "boolean", int: "number", float: "number", type(None): "null"}

# Only widen fields observed as null. A populated citation, job or routing
# stage must still satisfy its full nested contract, even for these names.
_NULLABLE = {
    "number": {
        "audio_duration_seconds", "transcription_seconds", "estimated_cost",
        "chunk_index", "citation_validity", "dense_score", "duration_seconds",
        "hybrid_score", "lexical_score", "pool_strength", "pre_rerank_rank",
        "pre_rerank_score", "rank", "rerank_score", "score", "segment_index",
    },
    "string": {
        "answer_language", "audio_sha256", "cache_generated_at", "chunking_version",
        "completed_at", "created_at", "dataset_id", "domain_tag", "draft_id", "effort",
        "engine", "error", "error_code", "error_message", "error_type", "etag",
        "expires_at", "fallback", "fallback_reason", "fetched_at", "first_seen",
        "frame_id", "frame_path", "fusion_profile", "guid", "id", "language",
        "last_ask_at", "last_modified", "last_polled_at", "last_seen", "media_url",
        "metadata_provider", "model", "name", "price_basis", "reason", "retry_at",
        "show", "source_id", "status", "stt_engine", "stt_model", "title_exclude",
        "title_include", "transcript_provider", "updated_at", "url", "video_id",
        "video_id_filter",
    },
    "object": {"fusion_weights", "latest_run", "playback", "review", "window"},
    "array": {"video_ids_filter"},
}


def _array_shape(items):
    unique = {json.dumps(item, sort_keys=True): item for item in items}
    return {"[]": [unique[key] for key in sorted(unique)]}


def shape(value, field=None):
    """Objects are key maps. The reserved [] key holds distinct array item shapes."""
    if isinstance(value, dict):
        return {key: shape(child, key) for key, child in value.items()}
    if isinstance(value, list):
        return _array_shape(shape(item) for item in value)
    kind = _TYPES[type(value)]
    if kind == "null":
        for other, fields in _NULLABLE.items():
            if field in fields:
                return ["null", other]
    return kind


def changes(before, after, path):
    """Return (breaking changes, additions), with paths for both pytest and the CLI."""
    if before == after:
        return [], []
    if isinstance(before, list):
        actual = after
        if isinstance(after, dict):
            actual = "array" if "[]" in after else "object"
        if actual in before:
            return [], []
    if not isinstance(before, dict) or not isinstance(after, dict):
        return [f"{path}: {before!r} -> {after!r}"], []
    if "[]" in before or "[]" in after:
        if "[]" not in before or "[]" not in after:
            return [f"{path}: changed array type"], []
        return _item_changes(before["[]"], after["[]"], path + "[]")
    lost = [f"{path}.{key} removed" for key in sorted(before.keys() - after.keys())]
    added = [f"{path}.{key} added" for key in sorted(after.keys() - before.keys())]
    for key in sorted(before.keys() & after.keys()):
        errors, extras = changes(before[key], after[key], f"{path}.{key}")
        lost.extend(errors)
        added.extend(extras)
    return lost, added


def _match_items(comparisons):
    """Assign distinct compatible items, moving earlier matches when necessary."""
    matched = {}

    def assign(old, seen):
        candidates = comparisons[old]
        for new in sorted(range(len(candidates)), key=lambda i: len(candidates[i][1])):
            if candidates[new][0] or new in seen:
                continue
            seen.add(new)
            if new not in matched or assign(matched[new], seen):
                matched[new] = old
                return True
        return False

    for old in range(len(comparisons)):
        assign(old, set())
    return matched


def _item_changes(before, after, path):
    # Every observed variant must still occur, and every new item must satisfy
    # a previous variant. An empty fixture provides no item contract yet.
    if not before:
        return [], [f"{path} item shape added"]
    if not after:
        return [f"{path} lost all item shapes"], []
    comparisons = [[changes(old, new, path) for new in after] for old in before]
    errors, added = set(), set()
    matched = _match_items(comparisons)
    for old in set(range(len(before))) - set(matched.values()):
        failures, _ = min(comparisons[old], key=lambda pair: len(pair[0]))
        errors.update(failures or [f"{path} lost a distinct item shape"])
    for new, candidates in enumerate(zip(*comparisons)):
        if new in matched:
            added.update(candidates[matched[new]][1])
            continue
        failures, extras = min(candidates, key=lambda pair: (len(pair[0]), len(pair[1])))
        errors.update(failures)
        added.update(extras)
    return sorted(errors), sorted(added)


def preserve_nullable(before, after):
    """Keep unions from a compatible baseline while accepting new fields."""
    if before == after or isinstance(before, list):
        return before
    if not isinstance(before, dict):
        return after
    if "[]" in before:
        old, new = before["[]"], after["[]"]
        if not old:
            return after
        comparisons = [[changes(a, b, "[]") for b in new] for a in old]
        matched = _match_items(comparisons)
        # Unmatched observations are already covered, not additional requirements.
        refreshed = _array_shape(preserve_nullable(old[j], new[i]) for i, j in matched.items())
        if len(refreshed["[]"]) != len(old) or changes(refreshed, after, "[]")[0]:
            return before
        return refreshed
    return {key: preserve_nullable(before[key], value) if key in before else value
            for key, value in after.items()}
