"""Request-local measurements for the synchronous Ask pipeline."""

from contextlib import contextmanager
from contextvars import ContextVar
import time

TIMING_FIELDS = ("route_ms", "retrieve_ms", "rerank_ms", "generate_ms", "total_ms")
TOKEN_FIELDS = ("input_tokens", "output_tokens", "cached_input_tokens")
TRANSLATION_FIELDS = ("translation_calls", "translation_cache_hits")
_active = ContextVar("ask_telemetry", default=None)


def _field(obj, name):
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def _count(obj, name):
    value = _field(obj, name)
    return value if type(value) is int and value >= 0 else None


def provider_usage(raw, provider):
    """Normalize SDK objects and CLI envelopes. Input includes cache reads and writes."""
    if provider in {"claude", "claude_cli"}:
        inputs = _count(raw, "input_tokens")
        cached = _count(raw, "cache_read_input_tokens")
        writes = _count(raw, "cache_creation_input_tokens")
        if inputs is not None:
            inputs += (cached or 0) + (writes or 0)
        outputs = _count(raw, "output_tokens")
    elif provider == "codex_cli":
        inputs = _count(raw, "input_tokens")
        outputs = _count(raw, "output_tokens")
        cached = _count(raw, "cached_input_tokens")
    else:
        inputs = _count(raw, "prompt_tokens")
        outputs = _count(raw, "completion_tokens")
        cached = _count(_field(raw, "prompt_tokens_details"), "cached_tokens")
    return {"input_tokens": inputs, "output_tokens": outputs, "cached_input_tokens": cached}


def combined_usage(calls):
    """A request total is known only when every provider call reported that counter."""
    if not calls:
        return {**dict.fromkeys(TOKEN_FIELDS, 0), "usage_source": "none"}
    usage = {}
    for key in TOKEN_FIELDS:
        values = [call.get(key) for call in calls]
        usage[key] = sum(values) if None not in values else None
    known = any(value is not None for value in usage.values())
    usage["usage_source"] = "provider" if known else "unavailable"
    return usage


def begin_provider_call():
    """Reserve a call before dispatch so a failed call cannot understate token totals."""
    trace = _active.get()
    if trace is None:
        return None
    usage = {}
    trace.calls.append(usage)
    return usage


@contextmanager
def track_translation_calls():
    """Count dispatched calls during query expansion, including failed attempts."""
    trace = _active.get()
    if trace is None:
        yield
        return
    before = len(trace.calls)
    try:
        yield
    finally:
        trace.translation_calls += len(trace.calls) - before


def record_translation_cache_hit():
    trace = _active.get()
    if trace is not None:
        trace.translation_cache_hits += 1


def record_stage(field, duration_ms):
    trace = _active.get()
    if trace is not None:
        trace.stages[field] = trace.stages.get(field, 0.0) + duration_ms


@contextmanager
def time_stage(field, *, enabled=True):
    if not enabled or _active.get() is None:
        yield
        return
    started = time.perf_counter()
    try:
        yield
    finally:
        record_stage(field, (time.perf_counter() - started) * 1000)


class AskTelemetry:
    """Collect all attempts in this request, including discarded retrieval scopes."""

    def __enter__(self):
        self.started = time.perf_counter()
        self.stages = {}
        self.calls = []
        self.translation_calls = 0
        self.translation_cache_hits = 0
        self.token = _active.set(self)
        return self

    def __exit__(self, *exc):
        _active.reset(self.token)

    def finish(self, details, retrieved_at):
        route = details.get("video_routing") or {}
        route_ms = self.stages.get("route_ms", 0.0) + sum(
            route.get(key) or 0 for key in ("latency_ms", "expanded_latency_ms")
        )
        rerank_ms = self.stages.get("rerank_ms")
        # A routed or agentic result's duration covers only its retained search.
        # The enclosing interval includes discarded attempts, assessments and merges.
        if route or details.get("agentic_retrieval") or details.get("duration_ms") is None:
            retrieval_ms = (retrieved_at - self.started) * 1000 - route_ms
        else:
            retrieval_ms = details["duration_ms"]
        return {
            "timings": {
                "route_ms": route_ms if route else None,
                "retrieve_ms": max(0.0, retrieval_ms - (rerank_ms or 0)),
                "rerank_ms": rerank_ms,
                "generate_ms": self.stages.get("generate_ms"),
                "total_ms": (time.perf_counter() - self.started) * 1000,
            },
            "usage": {
                **combined_usage(self.calls),
                "translation_calls": self.translation_calls,
                "translation_cache_hits": self.translation_cache_hits,
            },
        }
