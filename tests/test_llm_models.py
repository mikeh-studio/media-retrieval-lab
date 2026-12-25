"""Request shaping, streaming and prices for the selectable models."""

from contextlib import nullcontext
from types import SimpleNamespace as NS

import pytest

from local_preview import local_api
from local_preview.llm_models import estimate_cost, supports_temperature


class Service(local_api.LocalRAGService):
    def __init__(self, client, claude_model="claude-haiku-5-5"):
        self.engine = NS(model=claude_model, client=client)
        self.openai_model = "gpt-6-luna"
        self._client = client

    @property
    def openai_client(self):
        return self._client


def ask(client, provider, **options):
    return Service(client)._llm_text_response(
        provider=provider, system_prompt="s", user_message="u",
        max_tokens=240, temperature=0.2, **options,
    )


@pytest.mark.parametrize("provider,model,expected", [
    ("claude", "claude-haiku-5-5", False), ("claude", "claude-sonnet-5-6", False),
    ("claude", "claude-opus-4-8", False), ("claude", "claude-sonnet-4-6", True),
    ("chatgpt", "gpt-6-luna", False), ("chatgpt", "gpt-4o-mini", True), ("sakana", "fugu", True),
])
def test_temperature_support(provider, model, expected):
    assert supports_temperature(provider, model) is expected


def test_openai_request_reserves_reasoning_tokens_and_streams_text():
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        if not kwargs.get("stream"):
            return NS(usage=None, choices=[NS(message=NS(content="hi"), finish_reason="stop")])
        chunk = lambda text, reason=None: NS(  # noqa: E731
            usage=None, choices=[NS(delta=NS(content=text), finish_reason=reason)])
        return iter([chunk("he"), chunk(None), chunk("llo"), chunk(None, options["reason"]),
                     NS(usage=NS(prompt_tokens=3, completion_tokens=5), choices=[])])

    client = NS(chat=NS(completions=NS(create=create)))
    assert ask(client, "chatgpt")["text"] == "hi"
    assert sent[0]["max_completion_tokens"] == 8240
    assert sent[0]["reasoning_effort"] == "medium" and "temperature" not in sent[0]

    options, seen = {"reason": "stop"}, []
    assert ask(client, "chatgpt", on_text=seen.append)["text"] == "hello"
    assert seen == ["he", "llo"] and sent[1]["stream"] is True
    options["reason"] = "length"
    with pytest.raises(ValueError, match="truncated"):
        ask(client, "chatgpt", on_text=seen.append)


def test_claude_request_skips_thinking_blocks_and_reports_refusals():
    sent = []
    response = NS(stop_reason="end_turn", usage=None, content=[
        NS(type="thinking", thinking=""), NS(type="text", text="hello")])

    def record(result):
        def call(**kwargs):
            sent.append(kwargs)
            return result
        return call

    stream = NS(text_stream=["he", "llo"], get_final_message=lambda: response)
    client = NS(messages=NS(create=record(response), stream=record(nullcontext(stream))))
    seen = []
    assert ask(client, "claude")["text"] == ask(client, "claude", on_text=seen.append)["text"] == "hello"
    assert seen == ["he", "llo"]
    for request in sent:
        assert request["max_tokens"] == 8240 and "temperature" not in request
        assert request["output_config"] == {"effort": "medium"}
    response.stop_reason = "refusal"
    with pytest.raises(ValueError, match="declined"):
        ask(client, "claude")


def test_costs_are_upper_bounds_and_unknown_models_stay_unpriced():
    luna = estimate_cost("chatgpt", "gpt-6-luna", input_tokens=10_000, max_output_tokens=500)
    assert luna["estimated_cost"] == pytest.approx(0.001 + 8500 * 0.5 / 1e6)
    assert "2026-12-22" in luna["price_basis"]
    cli = estimate_cost("codex_cli", "gpt-6-luna", input_tokens=10_000, max_output_tokens=500)
    assert cli["estimated_cost"] == 0 and "Codex CLI" in cli["price_basis"]
    for model, tokens in (("gpt-custom", 10), ("claude-haiku-5-5", 100_001)):
        provider = "claude" if model.startswith("claude") else "chatgpt"
        assert estimate_cost(provider, model, input_tokens=tokens, max_output_tokens=1) == {
            "estimated_cost": None, "price_basis": None}
