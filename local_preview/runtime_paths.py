"""Runtime, cache, and legacy file locations for the local preview."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimePaths:
    """Describe the local storage layout without creating directories or files."""

    data_dir: Path
    legacy_dir: Path

    @classmethod
    def for_data_dir(
        cls, data_dir: Path | str, *, legacy_dir: Path | str | None = None
    ) -> RuntimePaths:
        """Use the original local_preview/data directory for legacy reads by default."""
        if legacy_dir is None:
            legacy_dir = Path(__file__).resolve().parent / "data"
        return cls(data_dir=Path(data_dir), legacy_dir=Path(legacy_dir))

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtime"

    @property
    def database_file(self) -> Path:
        return self.runtime_dir / "mrl.sqlite3"

    @property
    def job_owners_dir(self) -> Path:
        return self.runtime_dir / "job-owners"

    @property
    def backups_dir(self) -> Path:
        return self.runtime_dir / "backups"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def summary_cache_dir(self) -> Path:
        return self.cache_dir / "summaries"

    @property
    def study_section_cache_dir(self) -> Path:
        return self.cache_dir / "study_sections"

    @property
    def key_areas_cache_dir(self) -> Path:
        return self.cache_dir / "key_areas"

    @property
    def evaluation_reports_dir(self) -> Path:
        return self.runtime_dir / "evaluation_reports"

    @property
    def feedback_file(self) -> Path:
        return self.runtime_dir / "search_feedback.json"

    @property
    def legacy_feedback_file(self) -> Path:
        return self.legacy_dir / self.feedback_file.name

    @property
    def ask_history_file(self) -> Path:
        return self.runtime_dir / "ask_history.json"

    @property
    def legacy_ask_history_file(self) -> Path:
        return self.legacy_dir / self.ask_history_file.name

    @property
    def ingest_log_file(self) -> Path:
        return self.runtime_dir / "ingest_jobs.log"

    @property
    def legacy_ingest_log_file(self) -> Path:
        return self.legacy_dir / self.ingest_log_file.name

    @property
    def pipeline_runs_file(self) -> Path:
        return self.runtime_dir / "pipeline_runs.jsonl"

    @property
    def model_inference_results_file(self) -> Path:
        return self.runtime_dir / "model_inference_results.jsonl"

    @property
    def curated_evidence_manifest_file(self) -> Path:
        return self.runtime_dir / "curated_evidence_manifest.jsonl"

    @property
    def evidence_quality_report_file(self) -> Path:
        return self.runtime_dir / "evidence_quality_report.json"
