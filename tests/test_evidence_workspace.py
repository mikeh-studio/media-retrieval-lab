from types import SimpleNamespace

import pytest

from local_preview import cli_llm
from local_preview.evidence_workspace import EvidenceWorkspace, page_order, settings
from local_preview.llm_models import CLAUDE_DEFAULT_MODEL, estimate_cost


class FakeService:
    def __init__(self):
        self.engine = SimpleNamespace(
            library=SimpleNamespace(
                videos={
                    "vid": {
                        "chunks": [
                            {"raw_text": "First", "start": 1, "end": 2},
                            {"raw_text": "Second", "start": 3, "end": 4},
                        ],
                        "language": "en",
                    }
                }
            )
        )
        self.calls = []

    def _all_chunks(self, video_id):
        return [
            {
                "video_id": video_id,
                "chunk_index": i,
                "text": c["raw_text"],
                "start": c["start"],
                "end": c["end"],
                "url": f"https://www.youtube.com/watch?v={video_id}&t={c['start']}s",
            }
            for i, c in enumerate(self.engine.library.videos[video_id]["chunks"])
        ]

    def _infer_query_language(self, query):
        return "en"

    def _resolve_llm_model(self, provider, model):
        if provider not in ("openai", "chatgpt", "claude", "sakana", "codex_cli"):
            raise ValueError("invalid provider")
        return model or "model"

    def ask_with_sources(self, query, sources, **kwargs):
        self.calls.append((query, sources, kwargs))
        return {"status": "answered", "answer": "Answer. [1]", "citations": []}

    def retrieve(self, *args, **kwargs):
        raise AssertionError("Must not retrieve again")


def test_host_creates_one_workspace_under_lock(monkeypatch, tmp_path):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    from local_preview import local_api

    service = local_api.LocalRAGService(engine=object(), data_dir=tmp_path)

    def create_workspace(host):
        assert host.lock.locked()
        return EvidenceWorkspace(host)

    monkeypatch.setattr(local_api, "EvidenceWorkspace", create_workspace)
    workspace = service.evidence_workspace()
    assert workspace.service is service
    assert service.evidence_workspace() is workspace


def selection(workspace):
    return workspace.create(
        {
            "query": "Who?",
            "video_ids": ["vid"],
            "passages": [{"video_id": "vid", "chunk_index": 0, "text": "First"}],
        }
    )


def test_exact_selection_and_context_do_not_trigger_retrieval():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    snap = selection(workspace)
    passage_id = snap["passages"][0]["id"]
    context = workspace.context(
        {"snapshot_id": snap["snapshot_id"], "passage_id": passage_id}
    )
    assert [x["text"] for x in context["passages"]] == ["First", "Second"]
    body = {
        "snapshot_id": snap["snapshot_id"],
        "passage_ids": [passage_id],
        "provider": "openai",
        "max_output_tokens": 123,
    }
    estimate = workspace.estimate(body)
    body.update(estimate_id=estimate["estimate_id"], cost_acknowledged=True)
    assert estimate["estimated_cost"] is None
    workspace.answer(body)
    query, rows, kwargs = service.calls[0]
    assert query == "Who?" and [r["text"] for r in rows] == ["First"]
    assert kwargs["max_output_tokens"] == 123 and kwargs["strict_evidence"] is True
    with pytest.raises(ValueError, match="Unknown passage"):
        workspace.answer({**body, "passage_ids": [context["passages"][1]["id"]]})


def test_reject_tampered_scope_and_stale_snapshots():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    with pytest.raises(ValueError, match="does not match"):
        workspace.create(
            {
                "query": "q",
                "video_ids": ["vid"],
                "passages": [{"video_id": "vid", "chunk_index": 0, "text": "forged"}],
            }
        )
    with pytest.raises(ValueError, match="scope"):
        workspace.create(
            {
                "query": "q",
                "video_ids": ["vid"],
                "passages": [{"video_id": "other", "chunk_index": 0}],
            }
        )
    snap = selection(workspace)
    service.engine.library.videos["vid"]["chunks"][1]["raw_text"] = "reindexed"
    with pytest.raises(ValueError, match="stale"):
        workspace.get(snap["snapshot_id"])
    del service.engine.library.videos["vid"]
    with pytest.raises(ValueError, match="no longer exists"):
        workspace.get(snap["snapshot_id"])


def test_estimate_and_ack_are_required_and_bound_to_exact_request():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    snap = selection(workspace)
    body = {
        "snapshot_id": snap["snapshot_id"],
        "passage_ids": [snap["passages"][0]["id"]],
        "provider": "openai",
        "max_output_tokens": 100,
    }
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer(body)
    estimate = workspace.estimate(body)
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer({**body, "estimate_id": estimate["estimate_id"]})
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer(
            {
                **body,
                "max_output_tokens": 101,
                "estimate_id": estimate["estimate_id"],
                "cost_acknowledged": True,
            }
        )
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer(
            {
                **body,
                "answer_language": "ja",
                "estimate_id": estimate["estimate_id"],
                "cost_acknowledged": True,
            }
        )
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer(
            {
                **body,
                "provider": "claude",
                "estimate_id": estimate["estimate_id"],
                "cost_acknowledged": True,
            }
        )
    with pytest.raises(ValueError, match="acknowledge"):
        workspace.answer(
            {
                **body,
                "model": "another-model",
                "estimate_id": estimate["estimate_id"],
                "cost_acknowledged": True,
            }
        )
    assert not service.calls
    workspace.answer(
        {**body, "estimate_id": estimate["estimate_id"], "cost_acknowledged": True}
    )
    assert len(service.calls) == 1


def test_neighbor_requires_fresh_snapshot_and_old_scope_does_not_mutate():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    snap = selection(workspace)
    neighbor = workspace.context(
        {"snapshot_id": snap["snapshot_id"], "passage_id": snap["passages"][0]["id"]}
    )["passages"][1]
    new = workspace.create(
        {"query": "Who?", "video_ids": ["vid"], "passages": [neighbor]}
    )
    assert new["snapshot_id"] != snap["snapshot_id"]
    assert workspace.get(snap["snapshot_id"])["passages"][0]["text"] == "First"
    with pytest.raises(ValueError, match="Unknown passage"):
        workspace.estimate(
            {"snapshot_id": snap["snapshot_id"], "passage_ids": [neighbor["id"]]}
        )


@pytest.mark.parametrize("invalid", [0, -1, 4097, True, 1.5, "100"])
def test_invalid_output_limits_rejected(invalid):
    workspace = EvidenceWorkspace(FakeService())
    snap = selection(workspace)
    with pytest.raises(ValueError, match="max_output_tokens"):
        workspace.estimate(
            {
                "snapshot_id": snap["snapshot_id"],
                "passage_ids": [snap["passages"][0]["id"]],
                "provider": "openai",
                "max_output_tokens": invalid,
            }
        )


def test_malformed_references_are_client_errors():
    workspace = EvidenceWorkspace(FakeService())
    with pytest.raises(ValueError):
        workspace.create(
            {
                "query": "q",
                "video_ids": ["vid"],
                "passages": [{"video_id": [], "chunk_index": 0}],
            }
        )
    with pytest.raises(ValueError):
        workspace.get([])
    snap = selection(workspace)
    with pytest.raises(ValueError):
        workspace.estimate({"snapshot_id": snap["snapshot_id"], "passage_ids": [[]]})


def test_snapshot_store_is_bounded():
    workspace = EvidenceWorkspace(FakeService())
    first = selection(workspace)
    for i in range(50):
        workspace.create(
            {
                "query": f"Question {i}",
                "video_ids": ["vid"],
                "passages": [{"video_id": "vid", "chunk_index": 0}],
            }
        )
    assert len(workspace.snapshots) == 50
    with pytest.raises(ValueError, match="not found"):
        workspace.get(first["snapshot_id"])


def _request(workspace, **options):
    snap = selection(workspace)
    return {
        "snapshot_id": snap["snapshot_id"],
        "passage_ids": [snap["passages"][0]["id"]],
        **options,
    }


@pytest.mark.parametrize("provider, model", [
    ("claude", CLAUDE_DEFAULT_MODEL), ("codex_cli", "gpt-6-luna"),
])
def test_known_cost_needs_a_reviewed_estimate_but_no_acknowledgement(provider, model):
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    body = _request(workspace, provider=provider, model=model, max_output_tokens=300)
    with pytest.raises(ValueError, match="Review the current estimate"):
        workspace.answer(body)
    estimate = workspace.estimate(body)
    assert {key: estimate[key] for key in ("estimated_cost", "price_basis")} == estimate_cost(
        provider, model,
        input_tokens=estimate["input_tokens_estimate"], max_output_tokens=300,
    )
    assert (estimate["estimated_cost"] == 0) == (provider == "codex_cli")
    workspace.answer({**body, "estimate_id": estimate["estimate_id"]})
    with pytest.raises(ValueError, match="Review the current estimate"):
        workspace.answer({**body, "estimate_id": estimate["estimate_id"], "max_output_tokens": 301})
    assert len(service.calls) == 1


def test_unknown_price_still_needs_acknowledgement():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    body = _request(workspace, provider="claude", model="claude-unpriced")
    estimate = workspace.estimate(body)
    body["estimate_id"] = estimate["estimate_id"]
    assert estimate["estimated_cost"] is None and estimate["price_basis"] is None
    with pytest.raises(ValueError, match="cost is unavailable, acknowledge"):
        workspace.answer(body)
    workspace.answer({**body, "cost_acknowledged": True})
    assert len(service.calls) == 1


def test_input_estimate_counts_japanese_by_size():
    service = FakeService()
    service.engine.library.videos["vid"]["chunks"][0]["raw_text"] = "あ" * 1000
    workspace = EvidenceWorkspace(service)
    snap = workspace.create({
        "query": "Who?", "video_ids": ["vid"],
        "passages": [{"video_id": "vid", "chunk_index": 0}],
    })
    estimate = workspace.estimate({
        "snapshot_id": snap["snapshot_id"], "passage_ids": [snap["passages"][0]["id"]],
        "provider": "claude",
    })
    assert estimate["input_tokens_estimate"] == 1502 + 600


def test_answer_forwards_a_stream_callback_only_when_given():
    service = FakeService()
    workspace = EvidenceWorkspace(service)
    body = _request(workspace, provider="codex_cli")
    body["estimate_id"] = workspace.estimate(body)["estimate_id"]
    workspace.answer(body)
    pieces = []
    workspace.answer(body, on_text=pieces.append)
    assert "on_text" not in service.calls[0][2]
    service.calls[1][2]["on_text"]("text")
    assert pieces == ["text"]


def test_settings_list_installed_cli_providers(monkeypatch):
    service = FakeService()
    service._study_provider_available = lambda provider: False
    monkeypatch.setattr(cli_llm, "CLI_LLM", SimpleNamespace(installed=lambda: ["codex_cli"]))
    providers = settings(service, {"claude": [{"id": "m"}]})["providers"]
    assert [row["id"] for row in providers] == ["chatgpt", "claude", "sakana", "codex_cli"]
    assert providers[-1] == {
        "id": "codex_cli", "configured": True, "default_model": "model", "models": [],
    }


def test_wider_results_join_the_first_ones_without_moving_the_top_two():
    def row(name, language="en"):
        return {"id": name, "language": language}

    first = [row("a"), row("b"), row("c"), row("d", "ja")]
    improved = [row("x", "ja"), row("y"), row("b"), row("z"), row("d", "ja")]
    merged = page_order(first, improved, "en")
    assert [item["id"] for item in merged] == ["a", "b", "y", "z", "c", "d", "x"]
    alone = page_order([], improved, "en")
    assert [item["id"] for item in alone] == ["y", "b", "z", "x", "d"]


def test_snapshot_merges_first_passages_and_reports_the_question_language():
    workspace = EvidenceWorkspace(FakeService())
    passage = {"video_id": "vid", "chunk_index": 1}
    first = {"video_id": "vid", "chunk_index": 0}
    body = {"query": "Who?", "video_ids": ["vid"], "passages": [passage]}
    snap = workspace.create({**body, "first_passages": [first]})
    assert [row["text"] for row in snap["passages"]] == ["First", "Second"]
    assert snap["query_language"] == "en"
    empty = workspace.create({**body, "first_passages": []})
    assert [row["text"] for row in empty["passages"]] == ["Second"]
    with pytest.raises(ValueError, match="first_passages"):
        workspace.create({**body, "first_passages": "vid"})
    with pytest.raises(ValueError, match="scope"):
        workspace.create({**body, "first_passages": [{"video_id": "other", "chunk_index": 0}]})


def test_a_failed_citation_check_still_returns_the_answer():
    workspace = EvidenceWorkspace(FakeService())
    snap = selection(workspace)
    body = {
        "snapshot_id": snap["snapshot_id"],
        "passage_ids": [snap["passages"][0]["id"]],
        "provider": "openai",
    }
    estimate = workspace.estimate(body)
    answer = workspace.answer(
        {**body, "estimate_id": estimate["estimate_id"], "cost_acknowledged": True}
    )
    assert answer["answer"] == "Answer. [1]"
    assert answer["doubtful_markers"] == []
