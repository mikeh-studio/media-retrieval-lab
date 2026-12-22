"""Selectable LLMs, their request limits and list prices."""

from __future__ import annotations

OPENAI_DEFAULT_MODEL = "gpt-6-luna"
CLAUDE_DEFAULT_MODEL = "claude-haiku-5-5"
CLI_PROVIDERS = {"codex_cli": "Codex CLI", "claude_cli": "Claude CLI"}

# Selectable models per provider for the QA and TLDR tabs. Requests may also
# use the env-configured default even when it is not listed here.
LLM_MODEL_OPTIONS = {
    "claude": [{"id": CLAUDE_DEFAULT_MODEL, "label": "Claude Haiku 5.5"}],
    "chatgpt": [{"id": OPENAI_DEFAULT_MODEL, "label": "GPT-6 Luna"}],
    "sakana": [
        {"id": "fugu", "label": "Sakana Fugu"},
        {"id": "fugu-ultra", "label": "Sakana Fugu Ultra"},
        {"id": "fugu-ultra-20260615", "label": "Sakana Fugu Ultra 20260615"},
    ],
}

# Evals run at this effort, so the app uses it too.
REASONING_EFFORT = "medium"
# These models count hidden reasoning toward the output limit. Callers size
# max_tokens for the visible text, so requests add this allowance on top.
REASONING_HEADROOM_TOKENS = 8000
_REASONING_MODELS = (OPENAI_DEFAULT_MODEL, CLAUDE_DEFAULT_MODEL)

# USD per million tokens (input, output) at standard rates, checked 2026-12-22:
# https://developers.openai.com/api/docs/models/gpt-6-luna.md
# https://platform.claude.com/docs/en/about-claude/pricing
# Haiku charges more above 100K input tokens and Luna above 272K.
_PRICES = {OPENAI_DEFAULT_MODEL: (0.10, 0.50), CLAUDE_DEFAULT_MODEL: (0.10, 0.50)}
PRICES_CHECKED = "2026-12-22"
PRICED_INPUT_TOKENS_MAX = 100_000


def supports_temperature(provider: str, model: str) -> bool:
    """Return whether a request to this model may set a temperature."""
    scoped = str(model or "").strip().lower()
    if provider == "claude":
        # Opus 4.7 and every later model reject sampling parameters.
        return scoped.startswith(
            ("claude-3", "claude-haiku-4", "claude-sonnet-4", "claude-opus-4")
        ) and not scoped.startswith(("claude-opus-4-7", "claude-opus-4-8"))
    if provider == "sakana":
        # Sakana's OpenAI-compatible Chat Completions endpoint accepts
        # temperature, though Fugu currently ignores sampling controls.
        return True
    # OpenAI reasoning families reject temperature in chat completions.
    return not scoped.startswith(("gpt-5", "gpt-6", "o1", "o3", "o4"))


def reasoning_headroom(provider: str, model: str) -> int:
    """Return the extra output tokens a request reserves for hidden reasoning."""
    if provider in {"chatgpt", "claude"} and model in _REASONING_MODELS:
        return REASONING_HEADROOM_TOKENS
    return 0


def estimate_cost(
    provider: str, model: str, *, input_tokens: int, max_output_tokens: int
) -> dict:
    """Price one request at its output limit, or report that the price is unknown.

    ``max_output_tokens`` is the visible-text budget; the reasoning allowance is
    added here, so the estimate is an upper bound on output spend.
    """
    if provider in CLI_PROVIDERS:
        return {
            "estimated_cost": 0.0,
            "price_basis": f"Included in your {CLI_PROVIDERS[provider]} subscription.",
        }
    price = _PRICES.get(model) if provider in {"chatgpt", "claude"} else None
    if price is None or input_tokens > PRICED_INPUT_TOKENS_MAX:
        return {"estimated_cost": None, "price_basis": None}
    output_tokens = max_output_tokens + reasoning_headroom(provider, model)
    cost = (input_tokens * price[0] + output_tokens * price[1]) / 1_000_000
    return {
        "estimated_cost": round(cost, 6),
        "price_basis": (
            f"Upper bound at ${price[0]:.2f} input and ${price[1]:.2f} output per "
            f"million tokens, checked {PRICES_CHECKED}."
        ),
    }
