"""Exercise the frozen Ask workflow with synthetic data and mocked providers."""

from contextlib import contextmanager
from pathlib import Path
import json
from types import SimpleNamespace

import pytest

from evals.contracts import ContractError, file_sha256
from evals.summary import answer_quality, answer_runner, ask_dataset, ask_repeats
from evals.summary.answer_quality import (
    JUDGE_TASK, aggregate, judge_case, load_judgments, load_qa_gold, score, validate_prediction,
)
from evals.summary.ask_dataset import load_frozen
from evals.summary.judge import DATA_RULE
from evals.summary.predictions import encode_rows
from local_preview.label_drafts import LabelDraftError, LabelDraftService
from tests.test_label_drafts import wait_for_job


ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = "drafts"


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def library(root, names):
    write_json(root / "library.json", {"videos": list(names)})
    for index, (source_id, name) in enumerate(names.items()):
        write_json(root / "videos" / source_id / "record.json", {
            "source": {"show" if source_id.startswith("pod_") else "channel": {"name": name}},
            "language": "ja" if index == 1 else "en",
            "full_transcript": {"segments": [{"start": 2, "end": 4, "text": "The lid has a groove."}]},
        })


def label(index, source_ids, **overrides):
    return {
        "id": f"item_{index}", "question": f"Question {index}?", "review_decision": "approved",
        "task": "multi_source_qa", "language": "en", "selected_source_ids": source_ids,
        "required_facts": ["There is a groove."],
        "gold_spans": [{"source_id": source, "start": 2, "end": 4} for source in source_ids],
        **overrides,
    }


def gold_file(root, rows, dataset="demo"):
    root.mkdir(parents=True, exist_ok=True)
    gold = root / f"{dataset}.jsonl"
    gold.write_bytes(encode_rows(rows))
    write_json(root / f"{dataset}.manifest.json", {
        "dataset_id": dataset, "task": "multi_source_qa", "sha256": file_sha256(gold),
    })
    return gold


def invoke(*args):
    answer_runner.main([str(arg) for arg in args])


@pytest.fixture
def frozen(tmp_path):
    lib = tmp_path / "library"
    library(lib, {"a": "Show A", "b": "Show A", "pod_c": "Show C",
                  "d": "Channel D", "e": "Channel E"})
    first = gold_file(tmp_path, [
        label(1, ["a", "pod_c"], question_type="cross_source"),
        label(2, ["b"], question_type="speaker", language="ja"),
        label(3, ["pod_c"], question_type="temporal"),
    ], "first")
    second = gold_file(tmp_path, [
        label(1, ["d"], question_type="unanswerable", expected_behavior="abstain",
              checked_source_ids=["d"], required_facts=[], gold_spans=[]),
        label(2, ["e"], question_type="false_premise", expected_behavior="correct_premise",
              checked_source_ids=["e"]),
    ], "second")
    manifest = tmp_path / "ask.frozen.json"
    invoke("freeze", "--gold", first, second, "--library", lib, "--out", manifest)
    return manifest, (first, second), lib


def test_freeze_groups_connected_families_and_is_order_independent(frozen, tmp_path, capsys):
    manifest, paths, lib = frozen
    other = tmp_path / "other.frozen.json"
    invoke("freeze", "--gold", *reversed(paths), "--library", lib, "--out", other)
    data = read_json(manifest)
    assert data == read_json(other)
    assert all(row["split"] == "dev" for row in data["cases"][:3])
    assert data["cases"][0]["source_family"] == ["show a", "show c"]
    assert data["balance"]["dev"]["language"] == {"en": 2, "ja": 1}
    assert data["balance"]["heldout"]["question_type"] == {"unanswerable": 1, "false_premise": 1}
    assert "dataset_sha256" in capsys.readouterr().out
    assert load_frozen(manifest)[1] == data["dataset_sha256"]
    data["cases"][0]["question"] = "Edited after freeze?"
    write_json(manifest, data)
    with pytest.raises(ContractError, match="hash mismatch"):
        load_frozen(manifest)


def test_freeze_uses_explicit_family_when_metadata_is_missing(tmp_path):
    lib = tmp_path / "library"
    library(lib, {"a": "Channel A"})
    gold = gold_file(tmp_path, [label(1, ["gone"], source_family="My Show"), label(2, ["a"])])
    out = tmp_path / "frozen.json"
    invoke("freeze", "--gold", gold, "--library", lib, "--out", out)
    assert read_json(out)["cases"][0]["source_family"] == "my show"


def test_freeze_anchors_abstention_to_first_checked_source(tmp_path):
    lib = tmp_path / "library"
    library(lib, {"a": "First Alphabetically", "b": "Another Channel", "z": "Checked First"})
    gold = gold_file(tmp_path, [
        label(1, ["z"]), label(2, ["a"]), label(3, ["b"]),
        label(4, ["a", "b", "z"], expected_behavior="abstain",
              checked_source_ids=["z", "a", "b"], required_facts=[], gold_spans=[],
              source_family=["First Alphabetically", "Another Channel", "Checked First"]),
    ])
    out = tmp_path / "frozen.json"
    invoke("freeze", "--gold", gold, "--library", lib, "--out", out)
    anchor, first, second, abstain = read_json(out)["cases"]
    assert abstain["source_family"] == "checked first"
    assert abstain["checked_source_ids"] == ["z", "a", "b"]
    assert abstain["split"] == anchor["split"]
    assert first["split"] == second["split"] != abstain["split"]


def test_freeze_rejects_an_empty_split(tmp_path, capsys):
    lib = tmp_path / "library"
    library(lib, {"a": "Channel A", "b": "Channel B"})
    gold = gold_file(tmp_path, [label(1, ["a", "b"]), label(2, ["b"])])
    output = tmp_path / "frozen.json"
    with pytest.raises(SystemExit) as exc:
        invoke("freeze", "--gold", gold, "--library", lib, "--out", output)
    assert exc.value.code == 2
    assert "empty dev or heldout split" in capsys.readouterr().err
    assert not output.exists()


def test_freeze_warns_about_question_and_language_imbalance(tmp_path, caplog):
    lib = tmp_path / "library"
    library(lib, {"a": "Channel A", "b": "Channel B"})
    gold = gold_file(tmp_path, [
        *(label(i, ["a"]) for i in range(8)),
        label(8, ["b"], language="ja"), label(9, ["b"], language="ja"),
    ])
    output = tmp_path / "frozen.json"
    invoke("freeze", "--gold", gold, "--library", lib, "--out", output)
    assert read_json(output)["balance"]["dev"]["questions"] == 8
    assert "80.0% of questions, outside the 50–70% range" in caplog.text
    assert "dev split has zero questions in language ja" in caplog.text
    assert "heldout split has zero questions in language en" in caplog.text


@pytest.mark.parametrize("field, value", [
    ("question_type", "bogus"), ("expected_behavior", "decline"),
    ("source_family", []), ("split", "both"),
])
def test_invalid_optional_row_metadata_is_rejected(tmp_path, field, value):
    path = gold_file(tmp_path, [label(1, ["a"], **{field: value})])
    with pytest.raises(ContractError, match=field):
        load_qa_gold([path])


def test_abstain_defaults_missing_facts_and_spans(tmp_path):
    row = label(1, ["a"], question_type="unanswerable", expected_behavior="abstain")
    del row["gold_spans"], row["required_facts"]
    path = gold_file(tmp_path, [row])
    case = load_qa_gold([path])["demo/item_1"]
    assert case["required_facts"] == case["gold_spans"] == []
    assert case["answerable"] is False


def draft_proposal():
    def ref(key):
        return {"source_id": key, "start_line": 1, "end_line": 1}

    return {"notes": "", "cases": [
        {"question": "What shape did it have?", "question_type": "single_source",
         "expected_behavior": "answer", "required_facts": ["It has a groove."],
         "gold_spans": [ref("a")], "checked_source_ids": []},
        {"question": "Where were the screws manufactured?", "question_type": "unanswerable",
         "expected_behavior": "abstain", "required_facts": [], "gold_spans": [],
         "checked_source_ids": ["a", "b"]},
        {"question": "Why did they leave the lid flat?", "question_type": "false_premise",
         "expected_behavior": "correct_premise", "required_facts": ["The lid has a groove."],
         "gold_spans": [ref("a")], "checked_source_ids": ["a"]},
        {"question": "What did both sources mention?", "question_type": "cross_language",
         "expected_behavior": "answer", "required_facts": ["Both mention a groove."],
         "gold_spans": [ref("a"), ref("b")], "checked_source_ids": []},
    ]}


def test_draft_cli_and_owner_review_preserve_types_and_provenance(tmp_path, monkeypatch, capsys):
    path = tmp_path / "library"
    library(path, {"a": "One", "b": "Two"})
    proposal = draft_proposal()
    calls = []

    def fake(**kwargs):
        calls.append(kwargs)
        return {"text": json.dumps(proposal), "provider": "codex_cli",
                "model": kwargs["model"], "cli_version": "test"}

    monkeypatch.setattr(answer_runner.CLI_LLM, "text_response", fake)
    workspace = tmp_path / WORKSPACE
    invoke("draft", "--sources", "a", "b", "--types",
           "single_source=1", "unanswerable=1", "false_premise=1", "cross_language=1",
           "--language", "en", "--drafter", "codex_cli", "--model", "gpt-6.2-sol",
           "--library", path, "--workspace", workspace)
    draft_id = json.loads(capsys.readouterr().out)["draft_id"]
    call, = calls
    assert call["provider"] == "codex_cli" and call["model"] == "gpt-6.2-sol"
    assert call["schema_path"].name == "label_typed_qa.schema.json"
    assert "unanswerable=1" in call["user_message"] and "Transcript language: ja" in call["user_message"]
    records = answer_runner.LibraryRecords(path)
    service = LabelDraftService(
        ROOT, workspace / "runtime", workspace / "evaluation", records.get, fake, lambda: "now"
    )
    draft = service.get_draft(draft_id)
    assert all(item["review"] is None for item in draft["items"])
    assert draft["items"][0]["gold_spans"] == [{"source_id": "a", "start": 2, "end": 4}]
    assert [g["source_id"] for g in service.context(draft_id, "item_2")["groups"]] == ["a", "b"]
    with pytest.raises(LabelDraftError, match="Decide every item"):
        service.finalize(draft_id)
    service.save_review(draft_id, [
        {"id": item["id"], "decision": "edited", "edits": {"question": item["question"] + " (reviewed)"}}
        for item in draft["items"]
    ])
    out = service.finalize(draft_id)
    gold = load_qa_gold([service.labels_dir / "multi_source_qa" / f'{out["dataset_id"]}.jsonl'])
    assert {row["question_type"] for row in gold.values()} == {row["question_type"] for row in proposal["cases"]}
    assert all(row["label_provenance"]["model_override"] == "gpt-6.2-sol" for row in gold.values())


@pytest.mark.parametrize("error", ["missing_checked", "outside_checked", "wrong_count", "partial_transcript"])
def test_negative_drafts_require_checked_transcripts_and_exact_mix(tmp_path, monkeypatch, error):
    proposal = draft_proposal()
    proposal["cases"] = proposal["cases"][1:2]
    if error in ("missing_checked", "outside_checked"):
        proposal["cases"][0]["checked_source_ids"] = [] if error == "missing_checked" else ["outside"]
    if error == "partial_transcript":
        monkeypatch.setattr("local_preview.label_drafts.MAX_CONTEXT_CHARS", 40)
    records = {"a": {"full_transcript": {"segments": [
        {"start": 1, "end": 2, "text": "This line is longer than the available transcript budget."}
    ]}}}
    calls = []

    def drafter(**kwargs):
        calls.append(kwargs)
        return {"text": json.dumps(proposal), "provider": "codex_cli", "model": "fake"}

    service = LabelDraftService(ROOT, tmp_path / "runtime", tmp_path / "eval",
                                records.get, drafter, lambda: "test")
    result = wait_for_job(service, service.start_job(
        "multi_source_qa", ["a"], "en",
        question_mix={"unanswerable": 2 if error == "wrong_count" else 1},
    )["job_id"])
    assert result["status"] == "failed" and service.list_drafts() == []
    assert bool(calls) == (error != "partial_transcript")


def mock_prediction(question, *, answer="There is a groove.", status="answered"):
    return {"ok": True, "question": question, "answer": answer, "citations": [], "status": status}


def mock_judge(*, system_prompt, user_message):
    data = json.loads(user_message)
    if system_prompt == DATA_RULE + JUDGE_TASK:
        reply = {
            "facts": [{"id": f["id"], "conveyed": "groove" in data["answer"]} for f in data["facts"]],
            "claims": [{"id": c["id"], "decision": "unsupported", "supporting_citations": []}
                       for c in data["claims"]],
        }
    else:
        reply = {"passed": data["answer"] in ("There is no coverage.", "The lid has a groove, not a flat surface.")}
    return {"text": json.dumps(reply), "provider": "fake", "model": "test"}


@pytest.mark.parametrize("behavior, answers, key", [
    ("abstain", ["There is no coverage.", "There is no coverage. They used brass."],
     "correct_abstention_rate"),
    ("correct_premise", ["The lid has a groove, not a flat surface.", "I cannot tell."],
     "premise_correction_rate"),
])
def test_behavior_judgment_is_separate_and_pinned(tmp_path, behavior, answers, key):
    row = label(1, ["a"], expected_behavior=behavior)
    path = gold_file(tmp_path, [row])
    gold = load_qa_gold([path])
    case_id, case = next(iter(gold.items()))
    for index, answer in enumerate(answers):
        calls = []

        def judge(**kwargs):
            calls.append(kwargs)
            return mock_judge(**kwargs)

        prediction = {"prediction": mock_prediction(
            case["question"], answer=answer,
            status="answered" if index == 0 else "insufficient_evidence",
        )}
        decision = judge_case(case, prediction, judge)
        assert len(calls) == 2 and calls[0]["system_prompt"] == DATA_RULE + JUDGE_TASK
        assert calls[1]["system_prompt"].startswith(DATA_RULE)
        predictions = {case_id: prediction}
        judgments = {case_id: decision}
        count = key.removesuffix("_rate") + "_n"
        judged = score(gold, predictions, judgments)["metrics"]["all"]
        assert judged[key] == 1 - index and judged[count] == 1
        unjudged = score(gold, predictions)["metrics"]["all"]
        assert unjudged[key] is None and unjudged[count] == 0
        saved = tmp_path / "judgment.jsonl"
        saved.write_bytes(encode_rows([decision]))
        assert load_judgments(saved, gold, predictions)[case_id]["behavior"]["passed"] == (index == 0)
        decision["behavior"]["passed"] = "true"
        saved.write_bytes(encode_rows([decision]))
        with pytest.raises(ContractError, match="Behavior judgment"):
            load_judgments(saved, gold, predictions)


def test_repeats_keep_raw_outputs_and_pooled_routing_metrics(frozen, tmp_path, monkeypatch):
    manifest = frozen[0]
    calls = []

    def ask(port, settings, question):
        calls.append((port, settings, question))
        hit = (len(calls) - 1) // 3 != 1
        telemetry = {
            "timings": {"total_ms": len(calls), "rerank_ms": 0 if hit else None},
            "usage": {
                "input_tokens": len(calls) if hit else None, "cached_input_tokens": 0 if hit else None,
                "translation_calls": int(len(calls) <= 3), "translation_cache_hits": int(len(calls) > 3),
            },
        }
        return {**mock_prediction(question), **telemetry, "retrieval_details": {"video_routing": {
            "selected_video_ids": ["off"],
            "stages": [{"video_ids": ["off"]},
                       {"video_ids": ["a", "a", "b", "pod_c", "off"] if hit else ["off"]},
                       {"video_ids": None}],
        }}, "retrieved_chunks": [{"video_id": "a"}, {"video_id": "off"}, {"video_id": "off"}]}

    monkeypatch.setattr(answer_runner, "local_ask", ask)
    monkeypatch.setattr(answer_runner, "_llm", lambda _: mock_judge)
    out = tmp_path / "result"
    invoke("run", "--manifest", manifest, "--out", out, "--repeats", 3, "--split", "dev",
           "--judge", "codex_cli", "--model", "fake", "--port", 8080)
    aggregate = read_json(out / "aggregate.json")
    assert len(calls) == 9 and all(port == 8080 for port, _, _ in calls)
    assert aggregate["dataset_sha256"] == read_json(manifest)["dataset_sha256"]
    assert aggregate["config"]["judge_model"] == "fake"
    assert "language:ja" in aggregate["metrics"] and "question_type:speaker" in aggregate["metrics"]
    precision = aggregate["metrics"]["all"]["routing_precision"]
    assert precision == pytest.approx({"mean": 2 / 9, "min": 0, "max": 1 / 3,
                                       "stdev": 1 / (3 * 3**0.5), "n": 3})
    assert aggregate["metrics"]["all"]["off_source_chunks"]["mean"] == pytest.approx(8 / 3)
    assert aggregate["timings"]["total_ms"] == pytest.approx({
        "mean": 5, "min": 1, "max": 9, "stdev": 7.5**0.5, "p50": 5, "p95": 8.6, "n": 9,
    })
    assert aggregate["timings"]["rerank_ms"]["n"] == 6
    assert aggregate["timings"]["generate_ms"]["p95"] is None
    assert aggregate["usage"] == {
        "known_cases": 6, "input_tokens": {"sum": 30, "mean": 5, "n": 6},
        "output_tokens": {"sum": None, "mean": None, "n": 0},
        "cached_input_tokens": {"sum": 0, "mean": 0, "n": 6},
    }
    groups = aggregate["by_translation"]
    assert {key: group["cases"] for key, group in groups.items()} == {
        "with_call": 3, "without_call": 6, "unknown": 0,
    }
    assert groups["with_call"]["timings"]["total_ms"]["p50"] == 2
    assert groups["with_call"]["usage"]["input_tokens"]["p95"] == pytest.approx(2.9)
    assert groups["without_call"]["timings"]["total_ms"]["p50"] == 6.5
    assert groups["without_call"]["usage"]["known_cases"] == 3
    assert groups["without_call"]["usage"]["input_tokens"]["sum"] == 24
    assert groups["without_call"]["usage"]["input_tokens"]["n"] == 3
    assert aggregate["heldout_accesses"] == []
    for number in range(1, 4):
        directory = out / f"run-{number:03}"
        assert {path.name for path in directory.iterdir()} == {
            "predictions.jsonl", "judgments.jsonl", "judge_audit_sample.jsonl", "results.json"
        }
        prediction = json.loads((directory / "predictions.jsonl").read_text().splitlines()[0])["prediction"]
        assert prediction["timings"]["total_ms"] == 3 * number - 2
        assert prediction["usage"]["input_tokens"] == (None if number == 2 else 3 * number - 2)
        assert prediction["usage"]["translation_calls"] == int(number == 1)
        assert prediction["usage"]["translation_cache_hits"] == int(number > 1)
        result = read_json(directory / "results.json")
        assert result["repeat"] == number
        assert result["cases"][0]["routing_precision"] == (0 if number == 2 else 0.5)
        assert result["cases"][0]["non_gold_sources_routed"] == (1 if number == 2 else 2)


def test_in_process_repeats_record_selection_and_compare_settings(frozen, tmp_path, monkeypatch):
    manifest = frozen[0]
    library_root = tmp_path / "source-data"
    translations = tmp_path / "translations.jsonl"
    translations.write_bytes(encode_rows([{
        "query": "Question 1?", "language": "en", "translations": {"ja": "質問ですか？"},
    }]))
    calls = []
    service = SimpleNamespace(
        _canonical_video_language=lambda language, *, fallback: language or fallback,
        _infer_query_language=lambda question: "en",
        _video_ids_by_language=lambda language: {"en": ["a"], "ja": ["b"]},
        query_translation_cache={},
    )

    def retrieve(question, *, k, language, provider, model, evidence_options, **settings):
        assert (k, provider, model) == (10, "codex_cli", "gpt-6-luna")
        assert settings["video_top_k"] == 5
        calls.append((question, language, evidence_options))
        if question == "Question 1?":
            key = (question, "en", ("ja",), provider, model)
            assert service.query_translation_cache[key] == {"ja": "質問ですか？"}
        return {"retrieval": {
            "retrieval_mode": "hybrid", "results": [],
            "details": {"video_routing": {"stages": []}},
        }}

    service.retrieve_video_first = retrieve

    def answer(question, rows, *, provider, model, retrieval_mode):
        assert (provider, model, retrieval_mode) == ("codex_cli", "gpt-6-luna", "hybrid")
        return mock_prediction(question)

    def judge(*, provider, model, max_tokens, temperature, **prompts):
        assert (provider, model) == ("claude_cli", "sonnet")
        return mock_judge(**prompts)

    service.ask_with_sources = answer
    service._llm_text_response = judge

    @contextmanager
    def snapshot(args, options, *, offline):
        assert args.library == library_root and offline is False
        yield service, {"model": "cached-embedding"}

    monkeypatch.setattr(answer_runner, "snapshot_service", snapshot)
    monkeypatch.setattr(answer_runner, "local_ask", lambda *_: pytest.fail("Loopback called"))
    common = (
        "run", "--manifest", manifest, "--split", "dev", "--repeats", 2,
        "--library", library_root, "--translations", translations, "--chunk-merge", "rrf",
        "--ask-provider", "codex_cli", "--ask-model", "gpt-6-luna", "--top-k", 10,
        "--video-top-k", 5, "--judge", "claude_cli", "--model", "sonnet",
    )
    candidate = tmp_path / "candidate"
    monkeypatch.delenv("YT_RAG_MULTILINGUAL_POOL_GAP", raising=False)
    invoke(
        *common, "--out", candidate, "--evidence-selection", "cross_encoder",
        "--rerank-query-mode", "strip_names", "--rerank-candidates", 42,
        "--rerank-min-per-source", 1, "--rerank-max-per-source", 3,
        "--reranker-model", "BAAI/bge-reranker-v2-m3", "--reranker-revision", "a" * 40,
    )
    assert [(question, language) for question, language, _ in calls] == [
        ("Question 1?", "en"), ("Question 2?", "ja"), ("Question 3?", "en"),
    ] * 2
    config = read_json(candidate / "aggregate.json")["config"]
    expected = {
        "evidence_selection": "cross_encoder", "chunk_merge": "rrf",
        "rerank_query_mode": "strip_names", "rerank_candidates": 42,
        "rerank_min_per_source": 1, "rerank_max_per_source": 3,
        "reranker_model": "BAAI/bge-reranker-v2-m3", "reranker_revision": "a" * 40,
        "library": str(library_root), "translations_sha256": {
            str(translations): file_sha256(translations),
        },
        "provider": "codex_cli", "model": "gpt-6-luna", "top_k": 10, "pool_gap": "off",
    }
    assert {key: config["ask"][key] for key in expected} == expected
    assert config["judge"] == "claude_cli" and config["judge_model"] == "sonnet"
    for number in (1, 2):
        assert read_json(candidate / f"run-{number:03}" / "results.json")["config"] == config
    assert all(options.rerank_candidates == 42 for _, _, options in calls)

    baseline = tmp_path / "baseline"
    monkeypatch.setenv("YT_RAG_MULTILINGUAL_POOL_GAP", "0.02")
    invoke(*common, "--out", baseline, "--evidence-selection", "merge")
    comparison = ask_repeats.compare(
        baseline / "aggregate.json", candidate / "aggregate.json", seed=42, samples=10,
    )
    assert comparison["config_differences"]["ask"]["evidence_selection"] == {
        "baseline": "merge", "candidate": "cross_encoder",
    }
    assert comparison["config_differences"]["ask"]["rerank_query_mode"] == {
        "baseline": "raw", "candidate": "strip_names",
    }
    assert comparison["config_differences"]["ask"]["pool_gap"] == {
        "baseline": 0.02, "candidate": "off",
    }
    assert "top_k" not in comparison["config_differences"]["ask"]


def test_unjudged_report_and_run_keep_legacy_abstention_and_answerable_routing(tmp_path):
    labels = [
        label(1, ["a"]),
        label(2, ["a"], answerable=False, required_facts=[], gold_spans=[]),
        label(3, ["a"], answerable=False, required_facts=[], gold_spans=[]),
        label(4, ["a"], expected_behavior="abstain", required_facts=[], gold_spans=[]),
        label(5, ["a"], expected_behavior="correct_premise"),
    ]
    gold = gold_file(tmp_path, labels)
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(encode_rows([
        {
            "label_id": row["id"], "selected_source_ids": row["selected_source_ids"],
            "prediction": {
                **mock_prediction(row["question"], status=status),
                "retrieval_details": {"video_routing": {
                    "stages": [{"video_ids": scope}, {"video_ids": None}],
                }},
                "retrieved_chunks": [{"video_id": "off"}],
            },
        }
        for row, status, scope in zip(
            labels,
            ["answered", "insufficient_evidence", "answered", "insufficient_evidence", "answered"],
            [["a"], ["a"], ["a"], ["a", "b", "c"], ["a"]],
        )
    ]))
    common = ("--gold", gold, "--predictions", path)
    report_dir = tmp_path / "report"
    invoke("report", *common, "--out", report_dir)
    result = read_json(report_dir / "results.json")
    metrics = result["metrics"]["all"]
    assert metrics["routing_precision"] == 1.0
    assert metrics["non_gold_sources_routed"] == 1.0
    assert metrics["non_gold_sources_routed_abstain"] == 3.0
    assert metrics["off_source_chunks"] == 1.0
    assert result["cases"][3]["routing_precision"] is None
    assert result["cases"][3]["non_gold_sources_routed_abstain"] == 3
    assert metrics["correct_abstention_rate"] == 0.5 and metrics["correct_abstention_n"] == 2
    assert metrics["premise_correction_rate"] is None and metrics["premise_correction_n"] == 0
    summary = (report_dir / "summary.md").read_text()
    assert "`correct_abstention_rate` 0.5000 (n=2)" in summary
    assert "`premise_correction_rate` unavailable (n=0)" in summary

    run_dir = tmp_path / "run"
    invoke("run", *common, "--judge", "none", "--out", run_dir)
    aggregate_path = run_dir / "aggregate.json"
    repeated = read_json(aggregate_path)["metrics"]["all"]
    assert repeated["routing_precision"]["mean"] == 1.0
    assert repeated["non_gold_sources_routed_abstain"]["mean"] == 3.0
    assert repeated["correct_abstention_rate"]["mean"] == 0.5
    assert repeated["correct_abstention_n"]["mean"] == 2
    assert repeated["premise_correction_n"]["mean"] == 0
    comparison = ask_repeats.compare(aggregate_path, aggregate_path, seed=42, samples=100)["metrics"]
    assert comparison["correct_abstention_rate"]["mean"] == 0
    assert comparison["premise_correction_rate"]["status"] == "skipped"
    assert comparison["premise_correction_rate"]["reason"] == "No eligible observations in baseline and candidate"


def test_answer_metrics_keep_empty_group_shape():
    empty = aggregate([])
    assert empty.pop("cases") == 0
    assert empty.pop("correct_abstention_n") == empty.pop("premise_correction_n") == 0
    assert empty == dict.fromkeys((
        "answered_rate", "false_abstention_rate", "correct_abstention_rate",
        "required_fact_recall", "claim_support_rate", "claim_partial_rate",
        "claim_unsupported_rate", "claim_uncited_rate", "citation_precision",
        "marker_resolution_rate", "cited_claim_rate", "routing_precision",
        "non_gold_sources_routed", "non_gold_sources_routed_abstain",
        "off_source_chunks", "premise_correction_rate",
    ))


@pytest.mark.parametrize("split", ["dev", "heldout"])
def test_legacy_commands_accept_private_output_under_data(tmp_path, monkeypatch, split):
    repo = tmp_path / "worktree"
    repo.mkdir()
    data = tmp_path / "linked-library"
    data.mkdir()
    (repo / "data").symlink_to(data, target_is_directory=True)
    monkeypatch.setattr(ask_dataset, "ROOT", repo)
    monkeypatch.setattr(answer_runner, "_llm", lambda _: mock_judge)
    row = label(1, ["a"], split=split)
    gold = gold_file(tmp_path, [row])
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(encode_rows([{
        "label_id": row["id"], "selected_source_ids": row["selected_source_ids"],
        "prediction": mock_prediction(row["question"]),
    }]))
    output = repo / "data" / "ask"
    flags = ("--split", "heldout", "--confirm-heldout") if split == "heldout" else ()
    common = ("--gold", gold, "--predictions", path, *flags)
    with pytest.raises(ContractError, match="outside the live data"):
        ask_dataset.require_ask_output(output)
    judgments = output / "judgments.jsonl"
    invoke("judge", *common, "--judge", "codex_cli", "--out", judgments)
    invoke("report", *common, "--judgments", judgments, "--out", output / "report")
    assert judgments.is_file()
    result = read_json(output / "report" / "results.json")
    assert result["metrics"]["all"]["required_fact_recall"] == 1.0
    if split == "heldout":
        assert (output / "judgments.heldout-access.jsonl").is_file()
        assert (output / "report" / "heldout-access.jsonl").is_file()


def test_heldout_requires_both_flags_and_audits_each_run(frozen, tmp_path, monkeypatch):
    manifest = frozen[0]
    out = tmp_path / "heldout"
    seen = []

    def ask(port, settings, question):
        audit = [json.loads(line) for line in (out / "heldout-access.jsonl").read_text().splitlines()]
        assert len(audit) == len(seen) + 1
        seen.append(question)
        return mock_prediction(question)

    monkeypatch.setattr(answer_runner, "local_ask", ask)
    args = ("run", "--manifest", manifest, "--out", out, "--repeats", 2)
    for flags in (("--split", "heldout"), ("--confirm-heldout",)):
        with pytest.raises(SystemExit) as exc:
            invoke(*args, *flags)
        assert exc.value.code == 2
    assert seen == [] and not out.exists()
    invoke(*args, "--split", "heldout", "--confirm-heldout")
    report = read_json(out / "aggregate.json")
    assert len(seen) == len(report["heldout_accesses"]) == 4
    assert {event["case_id"] for event in report["heldout_accesses"]} == {"second/item_1", "second/item_2"}
    assert {event["repeat"] for event in report["heldout_accesses"]} == {1, 2}


def test_failed_heldout_ask_leaves_a_durable_event(frozen, tmp_path, monkeypatch):
    def ask(*_):
        raise ContractError("Mock Ask failure")

    monkeypatch.setattr(answer_runner, "local_ask", ask)
    out = tmp_path / "bad"
    with pytest.raises(SystemExit):
        invoke("run", "--manifest", frozen[0], "--out", out, "--split", "heldout", "--confirm-heldout")
    assert len((out / "heldout-access.jsonl").read_text().splitlines()) == 1
    assert not (out / "aggregate.json").exists()


@pytest.mark.parametrize("invalid_second", [True, False])
def test_saved_heldout_audit_precedes_validation(tmp_path, monkeypatch, invalid_second):
    gold = _split_gold(tmp_path)
    out = tmp_path / "saved"
    audit = out / "heldout-access.jsonl"
    paths = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    for number, path in enumerate(paths, 1):
        prediction = mock_prediction("Question 2?")
        if invalid_second and number == 2:
            prediction["usage"] = {"output_tokens": -1}
        path.write_bytes(encode_rows([
            {"label_id": "item_1", "selected_source_ids": ["a"], "prediction": mock_prediction("Question 1?")},
            {"label_id": "item_2", "selected_source_ids": ["a"], "prediction": prediction},
        ]))

    checked = []

    def check_audit(case, row):
        checked.append((case["case_id"], len(checked) + 1))
        events = [json.loads(line) for line in audit.read_text().splitlines()]
        assert [(event["case_id"], event["repeat"]) for event in events] == checked
        validate_prediction(case, row)

    monkeypatch.setattr(answer_quality, "validate_prediction", check_audit)
    args = ("run", "--gold", gold, "--split", "heldout", "--confirm-heldout",
            "--out", out, "--repeats", 2, "--predictions", *paths)
    if invalid_second:
        monkeypatch.setattr(answer_runner, "_llm", lambda _: lambda **kw: pytest.fail("Unexpected judge"))
        with pytest.raises(SystemExit):
            invoke(*args, "--judge", "codex_cli", "--model", "fake")
        assert list(out.iterdir()) == [audit]
    else:
        invoke(*args)
        events = [json.loads(line) for line in audit.read_text().splitlines()]
        assert len(events) == 2
        assert read_json(out / "aggregate.json")["heldout_accesses"] == events
        for number, event in enumerate(events, 1):
            result = read_json(out / f"run-{number:03}" / "results.json")
            assert result["heldout_accesses"] == [event]
    assert checked == [("split/item_2", 1), ("split/item_2", 2)]


def test_judge_rejects_existing_output_before_heldout_audit(tmp_path, capsys):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(encode_rows([{
        "label_id": "item_2", "selected_source_ids": ["a"], "prediction": mock_prediction("Wrong?"),
    }]))
    out = tmp_path / "judgments.jsonl"
    out.write_text("existing")
    with pytest.raises(SystemExit):
        invoke("judge", "--gold", _split_gold(tmp_path), "--split", "heldout", "--confirm-heldout",
               "--predictions", path, "--out", out, "--judge", "codex_cli")
    assert not out.with_suffix(".heldout-access.jsonl").exists()
    assert "Refusing to overwrite" in capsys.readouterr().err
    assert out.read_text() == "existing"


@pytest.mark.parametrize("command", ["judge", "report"])
def test_standalone_heldout_audits_question_mismatch(tmp_path, command, capsys):
    path = tmp_path / "predictions.jsonl"
    path.write_bytes(encode_rows([{
        "label_id": "item_2", "selected_source_ids": ["a"], "prediction": mock_prediction("Wrong?"),
    }]))
    out = tmp_path / command
    flags = ("--judge", "codex_cli") if command == "judge" else ()
    with pytest.raises(SystemExit):
        invoke(command, "--gold", _split_gold(tmp_path), "--split", "heldout", "--confirm-heldout",
               "--predictions", path, "--out", out, *flags)
    assert "different question" in capsys.readouterr().err
    audit = out.with_suffix(".heldout-access.jsonl") if flags else out / "heldout-access.jsonl"
    assert json.loads(audit.read_text())["case_id"] == "split/item_2"


def test_compare_bootstraps_pooled_rates_and_checks_dataset_hash(tmp_path):
    def make(path, rows, digest="a" * 64, *, judged=False):
        write_json(path, {
            "schema": ask_repeats.AGGREGATE_SCHEMA, "dataset_sha256": digest,
            "config": {"split": "dev"},
            "metrics": {"all": {"fact": {}, "premise_correction_rate": {}}},
            "question_counts": [{
                "a": {"fact": a, "premise_correction_rate": (1, 1) if judged else (0, 0)},
                "b": {"fact": b, "premise_correction_rate": (0, 0)},
            } for a, b in rows],
        })
        return path

    baseline = make(tmp_path / "base.json", [[(0, 1), (3, 3)], [(1, 1), (0, 3)]])
    candidate = make(tmp_path / "new.json", [[(1, 1), (3, 3)], [(1, 1), (2, 3)]], judged=True)
    output = tmp_path / "comparison.json"
    invoke("compare", baseline, candidate, "--samples", 400, "--out", output)
    expected = {"mean": 3 / 8, "lower": 1 / 3, "upper": 1 / 2, "n": 2, "valid_samples": 400}
    result = read_json(output)
    assert result["metrics"]["fact"] == pytest.approx(expected)
    skipped = result["metrics"]["premise_correction_rate"]
    assert skipped["status"] == "skipped" and skipped["reason"] == "No eligible observations in baseline"
    assert ask_repeats.compare(baseline, candidate, seed=42, samples=400) == result
    wrong = make(tmp_path / "wrong.json", [[(1, 1), (3, 3)]], digest="b" * 64)
    with pytest.raises(ContractError, match="Dataset hashes differ"):
        ask_repeats.compare(baseline, wrong, seed=42, samples=400)


def test_freeze_keeps_renamed_channels_with_the_same_id_together(tmp_path):
    lib = tmp_path / "library"
    library(lib, {"a": "Old Name", "b": "New Name", "c": "Another Channel"})
    for source_id in ("a", "b"):
        path = lib / "videos" / source_id / "record.json"
        payload = read_json(path)
        payload["source"]["channel"]["id"] = "stable-id"
        write_json(path, payload)
    path = gold_file(tmp_path, [label(1, ["a"]), label(2, ["b"]), label(3, ["c"])])
    output = tmp_path / "frozen.json"
    invoke("freeze", "--gold", path, "--library", lib, "--out", output)
    first, second, other = read_json(output)["cases"]
    assert first["split"] == second["split"] == "dev"
    assert other["split"] == "heldout"


@pytest.mark.parametrize("telemetry, field", [
    ({"usage": []}, "usage"),
    ({"timings": False}, "timings"),
    ({"usage": {"cached_input_tokens": True}}, "usage.cached_input_tokens"),
    ({"usage": {"output_tokens": -1}}, "usage.output_tokens"),
    ({"usage": {"translation_calls": 1.0}}, "usage.translation_calls"),
    ({"usage": {"translation_cache_hits": -1}}, "usage.translation_cache_hits"),
    ({"timings": {"retrieve_ms": -0.5}}, "timings.retrieve_ms"),
    ({"timings": {"total_ms": float("inf")}}, "timings.total_ms"),
    ({"timings": {"rerank_ms": float("nan")}}, "timings.rerank_ms"),
])
def test_prediction_rejects_invalid_telemetry(telemetry, field):
    case = {"case_id": "demo", "question": "How?"}
    with pytest.raises(ContractError, match=field):
        validate_prediction(case, {"prediction": {**mock_prediction("How?"), **telemetry}})


def test_no_provider_calls_count_as_known_zero_usage():
    summary = ask_repeats._pooled_telemetry([
        {"usage": {
            "input_tokens": 0, "output_tokens": 0, "cached_input_tokens": 0,
            "usage_source": "none", "translation_calls": 0, "translation_cache_hits": 1,
        }},
        {"usage": {"usage_source": "unavailable", "translation_calls": 0}},
    ])
    assert summary["usage"]["known_cases"] == 1
    assert summary["usage"]["output_tokens"] == {"n": 1, "mean": 0, "sum": 0}
    group = summary["by_translation"]["without_call"]
    assert group["cases"] == 2 and group["usage"]["known_cases"] == 1
    assert group["usage"]["input_tokens"]["p95"] == 0


def test_saved_repeats_validate_telemetry_before_judging_or_writing(tmp_path, monkeypatch, capsys):
    gold = gold_file(tmp_path, [label(1, ["a"])])
    row = {"label_id": "item_1", "selected_source_ids": ["a"],
           "prediction": {**mock_prediction("Question 1?"), "timings": None, "usage": None}}
    first, second = tmp_path / "one.jsonl", tmp_path / "two.jsonl"
    first.write_bytes(encode_rows([row]))
    out = tmp_path / "saved"
    args = ("run", "--gold", gold, "--out", out, "--repeats", 2, "--predictions", first, second)
    monkeypatch.setattr(answer_runner, "_llm", lambda _: lambda **kw: pytest.fail("Unexpected judge"))
    for invalid in ("8", 8.0):
        row["prediction"].update(timings={"total_ms": 1.5}, usage={"input_tokens": invalid})
        second.write_bytes(encode_rows([row]))
        with pytest.raises(SystemExit):
            invoke(*args, "--judge", "codex_cli", "--model", "fake")
        assert "usage.input_tokens" in capsys.readouterr().err
        assert not out.exists() or not list(out.iterdir())

    row["prediction"]["usage"]["input_tokens"] = 8
    second.write_bytes(encode_rows([row]))
    invoke(*args)
    aggregate = read_json(out / "aggregate.json")
    assert aggregate["usage"]["input_tokens"] == {"sum": 8, "mean": 8, "n": 1}
    assert aggregate["timings"]["total_ms"]["mean"] == 1.5
    assert aggregate["by_translation"]["unknown"]["cases"] == 2
    assert aggregate["by_translation"]["without_call"]["cases"] == 0


def test_saved_repeats_reject_pooled_overflow_before_judging_or_writing(tmp_path, monkeypatch, capsys):
    gold = gold_file(tmp_path, [label(1, ["a"])])
    paths = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    # Each counter is a valid integer, but their fractional mean overflows.
    for path, tokens in zip(paths, (10**400, 1)):
        path.write_bytes(encode_rows([{
            "label_id": "item_1", "selected_source_ids": ["a"],
            "prediction": {**mock_prediction("Question 1?"), "usage": {"output_tokens": tokens}},
        }]))
    out = tmp_path / "saved"
    monkeypatch.setattr(answer_runner, "_llm", lambda _: lambda **kw: pytest.fail("Unexpected judge"))
    with pytest.raises(SystemExit):
        invoke("run", "--gold", gold, "--out", out, "--repeats", 2, "--predictions", *paths,
               "--judge", "codex_cli", "--model", "fake")
    assert "pooled telemetry" in capsys.readouterr().err
    assert not out.exists() or not list(out.iterdir())


def test_saved_repeats_use_no_provider_and_require_complete_distinct_exports(
    frozen, tmp_path, monkeypatch, capsys,
):
    gold, _ = load_frozen(frozen[0])
    rows = [
        {"case_id": case_id, "label_id": row["id"], "selected_source_ids": row["selected_source_ids"],
         "prediction": mock_prediction(row["question"])}
        for case_id, row in gold.items()
    ]
    first, second = tmp_path / "first.jsonl", tmp_path / "second.jsonl"
    first.write_bytes(encode_rows(rows))
    second.write_bytes(encode_rows(rows[1:]))
    out = tmp_path / "saved"
    common = ("run", "--manifest", frozen[0], "--out", out, "--repeats", 2, "--predictions")
    monkeypatch.setattr(answer_runner, "local_ask", lambda *_: pytest.fail("Unexpected live Ask"))
    monkeypatch.setattr(answer_runner, "_llm", lambda *_: pytest.fail("Unexpected judge"))
    with pytest.raises(SystemExit):
        invoke(*common, first, first)
    assert "distinct" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        invoke(*common[:-4], tmp_path / "incomplete", "--repeats", 2, "--predictions", first, second)
    assert "cover the selected split" in capsys.readouterr().err
    second.write_bytes(encode_rows(rows[:3]))
    invoke(*common, first, second)
    aggregate = read_json(out / "aggregate.json")
    assert aggregate["usage"]["known_cases"] == 0
    assert all(field["n"] == 0 for field in aggregate["timings"].values())
    assert aggregate["config"]["ask"] is None
    assert aggregate["config"]["saved_prediction_sha256"] == [file_sha256(first), file_sha256(second)]
    assert aggregate["metrics"]["all"]["cases"]["mean"] == 3
    assert aggregate["metrics"]["all"]["required_fact_recall"]["mean"] is None


def test_loopback_ask_uses_same_origin_and_sends_only_request_fields(monkeypatch):
    prediction = {
        **mock_prediction("How?"),
        "timings": {"total_ms": 9.2, "rerank_ms": None},
        "usage": {"input_tokens": 8, "output_tokens": 3, "cached_input_tokens": 0, "usage_source": "provider"},
    }

    class Response:
        status = 200

        def __init__(self, payload):
            self.payload = payload

        def getheader(self, *_):
            return "local_browser_session_8000=test; HttpOnly"

        def read(self):
            return json.dumps(self.payload).encode()

    class Connection:
        def __init__(self, addr, port, timeout):
            assert (addr, port) == ("127.0.0.1", 8000)
            self.requests = []
            self.responses = iter([Response({"csrf_token": "token"}), Response(prediction)])

        def request(self, method, path, **kwargs):
            self.requests.append((method, path))
            if method == "POST":
                assert kwargs["headers"] == {
                    "Origin": "http://127.0.0.1:8000", "Cookie": "local_browser_session_8000=test",
                    "X-CSRF-Token": "token", "Content-Type": "application/json",
                }
                assert json.loads(kwargs["body"]) == {"question": "How?", "video_routing": "multi_vector"}

        def getresponse(self):
            return next(self.responses)

        def close(self):
            assert self.requests == [("GET", "/browser-session"), ("POST", "/v1/ask")]

    monkeypatch.setattr(ask_repeats, "HTTPConnection", Connection)
    assert ask_repeats.local_ask(8000, {"video_routing": "multi_vector"}, "How?") == prediction


@contextmanager
def _fake_snapshot(*_args, **_kwargs):
    yield object(), {"model": "fake-embedding"}


def _split_gold(tmp_path):
    return gold_file(tmp_path / "split", [
        label(1, ["a"], split="dev"), label(2, ["a"], split="heldout"),
    ], "split")


@pytest.mark.parametrize("flags, expected", [
    ((), {"split/item_1"}),
    (("--split", "heldout", "--confirm-heldout"), {"split/item_2"}),
])
def test_predict_uses_the_split_and_audits_heldout_first(tmp_path, monkeypatch, flags, expected):
    gold = _split_gold(tmp_path)
    out = tmp_path / "out" / "predictions.jsonl"
    audit = out.with_suffix(".heldout-access.jsonl")
    asked = []

    def ask(_service, _options, _translations, question, _language, **_):
        if flags:
            assert len(audit.read_text().splitlines()) == len(asked) + 1
        asked.append(question)
        return mock_prediction(question)

    monkeypatch.setattr(answer_runner, "snapshot_service", _fake_snapshot)
    monkeypatch.setattr(answer_runner, "_in_process_ask", ask)
    invoke("predict", "--gold", gold, "--library", tmp_path / "lib", "--out", out,
           "--provider", "codex_cli", *flags)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {row["case_id"] for row in rows} == expected
    assert audit.exists() == bool(flags)
    # The export loads back even when another dataset reuses the same item ID.
    other = gold_file(tmp_path / "other", [label(1, ["a"]), label(2, ["a"], split="heldout")], "other")
    all_gold = load_qa_gold([gold, other])
    assert ask_repeats.load_ask_predictions(out, all_gold, audit=None).keys() == expected


def test_predict_rejects_one_heldout_flag_without_the_other(tmp_path, monkeypatch):
    monkeypatch.setattr(answer_runner, "_in_process_ask", lambda *_a, **_k: pytest.fail("Ask called"))
    for flag in (("--split", "heldout"), ("--confirm-heldout",)):
        with pytest.raises(SystemExit) as exc:
            invoke("predict", "--gold", _split_gold(tmp_path), "--library", tmp_path / "lib",
                   "--out", tmp_path / "p.jsonl", "--provider", "codex_cli", *flag)
        assert exc.value.code == 2


def _multilingual(gap):
    return {"video_routing": {"multilingual_retrieval": {"enabled": True, "pool_gap": gap}}}


@pytest.mark.parametrize("gaps, expected", [
    ((None, None, None, None, None, None), "off"),
    ((0.02,) * 6, 0.02),
])
def test_loopback_runs_record_the_servers_pool_gap(frozen, tmp_path, monkeypatch, gaps, expected):
    replies = iter(gaps)

    def ask(_port, settings, question):
        assert "pool_gap" not in settings
        return {**mock_prediction(question), "retrieval_details": _multilingual(next(replies))}

    monkeypatch.setattr(answer_runner, "local_ask", ask)
    out = tmp_path / "loopback"
    invoke("run", "--manifest", frozen[0], "--out", out, "--repeats", 2)
    assert read_json(out / "aggregate.json")["config"]["served_pool_gap"] == expected
    assert read_json(out / "run-002" / "results.json")["config"]["served_pool_gap"] == expected


def test_loopback_run_stops_when_the_server_pool_gap_changes(frozen, tmp_path, monkeypatch):
    replies = iter([0.02, 0.02, 0.02, None, None, None])
    monkeypatch.setattr(answer_runner, "local_ask", lambda _p, _s, question: {
        **mock_prediction(question), "retrieval_details": _multilingual(next(replies)),
    })
    out = tmp_path / "changed"
    with pytest.raises(SystemExit) as exc:
        invoke("run", "--manifest", frozen[0], "--out", out, "--repeats", 2)
    assert exc.value.code == 2
    assert not (out / "aggregate.json").exists()


def test_loopback_runs_without_multilingual_retrieval_mark_the_gap_unobserved(
    frozen, tmp_path, monkeypatch,
):
    monkeypatch.setattr(answer_runner, "local_ask", lambda _p, _s, question: mock_prediction(question))
    out = tmp_path / "mono"
    invoke("run", "--manifest", frozen[0], "--out", out)
    assert read_json(out / "aggregate.json")["config"]["served_pool_gap"] == "unobserved"


@pytest.mark.parametrize("flags, expected", [
    ((), ["split/item_1"]),
    (("--split", "heldout", "--confirm-heldout"), ["split/item_2"]),
])
def test_replay_uses_the_split_and_audits_heldout_first(tmp_path, monkeypatch, flags, expected):
    from evals.video_routing import replay

    gold = _split_gold(tmp_path)
    out = tmp_path / "out" / "replay.json"
    audit = out.with_suffix(".heldout-access.jsonl")
    retrieved = []

    def retrieve(_service, case, *_args, **_kwargs):
        if flags:
            assert len(audit.read_text().splitlines()) == len(retrieved) + 1
        retrieved.append(case["case_id"])
        return {"results": [], "details": {"video_routing": {
            "selected_video_ids": [], "query_expansion": {"variants": []},
            "stages": [{"scope": "routed", "video_ids": []}],
        }}}

    monkeypatch.setattr(replay, "snapshot_service", lambda *a, **k: _fake_replay_snapshot())
    monkeypatch.setattr(replay, "retrieve_case", retrieve)
    monkeypatch.setattr(replay, "load_key_points", lambda _paths: {})
    monkeypatch.setenv("YT_RAG_MULTILINGUAL_CHUNK_MERGE", "rrf")
    (tmp_path / "kp.jsonl").write_text("")
    replay.main([str(arg) for arg in (
        "--gold", gold, "--key-points", tmp_path / "kp.jsonl", "--library", tmp_path / "lib",
        "--out", out, *flags,
    )])
    assert retrieved == expected
    result = read_json(out)
    assert [event["case_id"] for event in result["heldout_accesses"]] == (expected if flags else [])


@contextmanager
def _fake_replay_snapshot():
    yield SimpleNamespace(engine=SimpleNamespace(library=SimpleNamespace(videos={}))), {}
