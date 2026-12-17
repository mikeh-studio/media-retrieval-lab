"""Read-only access to evidence curation artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional


EVIDENCE_INCLUDED_TRUE = {"1", "true", "yes", "included", "eligible"}
EVIDENCE_INCLUDED_FALSE = {"0", "false", "no", "excluded", "ineligible"}


def _coerce_evidence_bool_filter(value: Optional[str]) -> Optional[bool]:
    scoped = str(value or "").strip().lower()
    if not scoped:
        return None
    if scoped in EVIDENCE_INCLUDED_TRUE:
        return True
    if scoped in EVIDENCE_INCLUDED_FALSE:
        return False
    raise ValueError("included must be one of: true, false, included, excluded")


class EvidenceCurationServiceMixin:
    """Read curation reports, pipeline runs, manifests, and inferences."""

    REQUIRES_HOST = (
        "_count_jsonl_file",
        "_read_json_file",
        "_read_jsonl_file",
        "runtime_data_dir",
    )
    OPTIONAL_HOST = ()

    # Preserve the manifest reader's existing instance lookup.
    _coerce_evidence_bool_filter = staticmethod(_coerce_evidence_bool_filter)

    def _evidence_artifact_paths(self) -> Dict[str, Path]:
        return {
            "pipeline_runs": self.runtime_data_dir / "pipeline_runs.jsonl",
            "model_inference_results": self.runtime_data_dir
            / "model_inference_results.jsonl",
            "manifest": self.runtime_data_dir / "curated_evidence_manifest.jsonl",
            "quality_report": self.runtime_data_dir / "evidence_quality_report.json",
        }

    def evidence_curation_summary(self) -> dict:
        paths = self._evidence_artifact_paths()
        report = self._read_json_file(paths["quality_report"]) or {}
        runs = self._read_jsonl_file(paths["pipeline_runs"])
        latest_run = runs[-1] if runs else None
        artifacts = {
            name: {
                "path": str(path),
                "exists": path.exists(),
                "row_count": self._count_jsonl_file(path)
                if path.suffix == ".jsonl"
                else (1 if path.exists() else 0),
            }
            for name, path in paths.items()
        }
        return {
            "available": bool(report or artifacts["manifest"]["row_count"]),
            "report": report,
            "latest_run": latest_run,
            "artifacts": artifacts,
        }

    def list_evidence_curation_runs(self, *, limit: int = 25) -> List[dict]:
        safe_limit = max(1, min(int(limit), 500))
        rows = self._read_jsonl_file(self._evidence_artifact_paths()["pipeline_runs"])
        rows.sort(key=lambda row: str(row.get("started_at") or ""), reverse=True)
        return rows[:safe_limit]

    def list_evidence_manifest(
        self,
        *,
        video_id: Optional[str] = None,
        quality_label: Optional[str] = None,
        included: Optional[str] = None,
        topic: Optional[str] = None,
        q: Optional[str] = None,
        limit: int = 500,
        offset: int = 0,
    ) -> dict:
        safe_limit = max(1, min(int(limit), 5000))
        safe_offset = max(0, int(offset))
        scoped_video = str(video_id or "").strip()
        scoped_quality = str(quality_label or "").strip()
        scoped_topic = str(topic or "").strip().lower()
        scoped_query = str(q or "").strip().lower()
        scoped_included = self._coerce_evidence_bool_filter(included)

        rows = self._read_jsonl_file(self._evidence_artifact_paths()["manifest"])
        if scoped_video:
            rows = [
                row for row in rows if str(row.get("video_id") or "") == scoped_video
            ]
        if scoped_quality:
            rows = [
                row
                for row in rows
                if str(row.get("quality_label") or "") == scoped_quality
            ]
        if scoped_included is not None:
            rows = [
                row
                for row in rows
                if bool(
                    row.get("included")
                    if "included" in row
                    else row.get("retrieval_eligible")
                )
                is scoped_included
            ]
        if scoped_topic:
            rows = [
                row
                for row in rows
                if scoped_topic
                in {str(tag).lower() for tag in row.get("topic_tags") or []}
            ]
        if scoped_query:
            rows = [
                row
                for row in rows
                if scoped_query
                in " ".join(
                    [
                        str(row.get("evidence_id") or ""),
                        str(row.get("video_id") or ""),
                        str(row.get("video_title") or ""),
                        str(row.get("text") or ""),
                    ]
                ).lower()
            ]

        total = len(rows)
        paged_rows = rows[safe_offset : safe_offset + safe_limit]
        return {
            "count": len(paged_rows),
            "total": total,
            "limit": safe_limit,
            "offset": safe_offset,
            "rows": paged_rows,
        }

    def list_evidence_inferences(
        self,
        *,
        evidence_id: Optional[str] = None,
        pipeline_run_id: Optional[str] = None,
        limit: int = 100,
    ) -> List[dict]:
        safe_limit = max(1, min(int(limit), 1000))
        scoped_evidence_id = str(evidence_id or "").strip()
        scoped_pipeline_run_id = str(pipeline_run_id or "").strip()
        rows = self._read_jsonl_file(
            self._evidence_artifact_paths()["model_inference_results"]
        )
        if scoped_evidence_id:
            rows = [
                row
                for row in rows
                if str(row.get("evidence_id") or "") == scoped_evidence_id
            ]
        if scoped_pipeline_run_id:
            rows = [
                row
                for row in rows
                if str(row.get("pipeline_run_id") or "") == scoped_pipeline_run_id
            ]
        rows.sort(key=lambda row: str(row.get("created_at") or ""), reverse=True)
        return rows[:safe_limit]
