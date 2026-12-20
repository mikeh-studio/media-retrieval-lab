"""Pin the local preview's on-disk layout independently of its consumers."""

import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace

import pytest

from local_preview.runtime_paths import RuntimePaths


def test_runtime_layout(tmp_path):
    data_dir = tmp_path / "data"
    legacy_dir = tmp_path / "legacy"
    paths = RuntimePaths.for_data_dir(data_dir, legacy_dir=legacy_dir)

    assert paths.data_dir == data_dir
    assert paths.legacy_dir == legacy_dir
    assert paths.runtime_dir == data_dir / "runtime"
    assert paths.database_file == data_dir / "runtime" / "mrl.sqlite3"
    assert paths.job_owners_dir == data_dir / "runtime" / "job-owners"
    assert paths.backups_dir == data_dir / "runtime" / "backups"
    assert paths.cache_dir == data_dir / "cache"
    assert paths.summary_cache_dir == data_dir / "cache" / "summaries"
    assert paths.study_section_cache_dir == data_dir / "cache" / "study_sections"
    assert paths.key_areas_cache_dir == data_dir / "cache" / "key_areas"
    assert paths.evaluation_reports_dir == data_dir / "runtime" / "evaluation_reports"
    assert paths.feedback_file == data_dir / "runtime" / "search_feedback.json"
    assert paths.legacy_feedback_file == legacy_dir / "search_feedback.json"
    assert paths.ask_history_file == data_dir / "runtime" / "ask_history.json"
    assert paths.legacy_ask_history_file == legacy_dir / "ask_history.json"
    assert paths.ingest_log_file == data_dir / "runtime" / "ingest_jobs.log"
    assert paths.legacy_ingest_log_file == legacy_dir / "ingest_jobs.log"
    assert paths.pipeline_runs_file == data_dir / "runtime" / "pipeline_runs.jsonl"
    assert paths.model_inference_results_file == data_dir / "runtime" / "model_inference_results.jsonl"
    assert paths.curated_evidence_manifest_file == data_dir / "runtime" / "curated_evidence_manifest.jsonl"
    assert paths.evidence_quality_report_file == data_dir / "runtime" / "evidence_quality_report.json"
    assert not data_dir.exists()
    assert not legacy_dir.exists()


def test_runtime_paths_are_frozen_and_preserve_relative_roots():
    paths = RuntimePaths.for_data_dir("relative/data", legacy_dir="old")
    assert paths.runtime_dir == Path("relative/data/runtime")
    assert paths.legacy_dir == Path("old")
    with pytest.raises(FrozenInstanceError):
        paths.data_dir = Path("other")


def test_runtime_paths_import_is_independent():
    probe = """
import sys
import local_preview.runtime_paths
assert not any(name.startswith("local_preview.services") for name in sys.modules)
assert "local_preview.local_api" not in sys.modules
assert "local_api" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", probe], cwd=Path(__file__).resolve().parents[1], check=True)


def test_host_leaves_store_unopened(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    from local_preview.local_api import LocalRAGService

    service = LocalRAGService(engine=object(), data_dir=tmp_path)
    assert service.store.path == tmp_path / "runtime" / "mrl.sqlite3"
    assert not service.store.path.exists()
    assert service.list_jobs() == []
    assert service.store.path.is_file()
    assert not service.paths.job_owners_dir.exists()


def test_host_and_factories_use_runtime_paths(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    monkeypatch.delenv("YT_RAG_LABEL_WORKSPACE", raising=False)
    from local_preview import local_api

    service = local_api.LocalRAGService(engine=object(), data_dir=tmp_path)
    paths = service.paths
    assert paths == RuntimePaths.for_data_dir(tmp_path)
    assert paths.legacy_dir == Path(local_api.__file__).resolve().parent / "data"
    assert service.subscription_store().subscriptions_path == paths.runtime_dir / "subscriptions.json"
    assert service.evaluation_report_store().directory == paths.evaluation_reports_dir
    assert service.eval_generator().runtime_dir == paths.runtime_dir / "eval_generator"
    assert service.label_drafts().draft_dir == paths.runtime_dir / "label_drafts" / "drafts"
    service.engine = SimpleNamespace(library=object())
    assert service.digests().directory == paths.runtime_dir / "digests"


def test_label_workspace_override(tmp_path, monkeypatch):
    monkeypatch.setenv("YT_RAG_SKIP_GLOBAL_SERVICE", "1")
    workspace = tmp_path / "workspace"
    monkeypatch.setenv("YT_RAG_LABEL_WORKSPACE", str(workspace))
    from local_preview.local_api import LocalRAGService

    service = LocalRAGService(engine=object(), data_dir=tmp_path)
    labels = service.label_drafts()
    assert labels.draft_dir == workspace / "runtime" / "label_drafts" / "drafts"
    assert labels.labels_dir == workspace / "evaluation" / "labels"
    assert service.paths.runtime_dir == tmp_path / "runtime"


@pytest.mark.parametrize("name", [
    "feedback_file", "legacy_feedback_file", "ask_history_file", "legacy_ask_history_file",
])
def test_history_guard_rejects_paths_outside_tmp_path(tmp_path, name):
    outside = tmp_path.parent / "outside"
    paths = RuntimePaths.for_data_dir(
        outside if not name.startswith("legacy") else tmp_path, legacy_dir=outside,
    )
    with pytest.raises(pytest.fail.Exception, match="History source outside tmp_path"):
        getattr(paths, name)
