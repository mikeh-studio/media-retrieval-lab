"""Local video OCR jobs and multimodal search."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Optional
from urllib.parse import urlparse

from local_preview.audio_media import VIDEO_TYPES
from local_preview.services import _shared
from local_preview.services._shared import now_iso
from pipelines.embed_ocr import embed_ocr
from pipelines.extract_frames import extract_frames
from pipelines.run_ocr import run_ocr
from pipelines.video_ocr_common import (
    frames_metadata_path,
    ocr_index_metadata_path,
    ocr_index_path,
    ocr_output_path,
    validate_video_id as validate_local_video_id,
)
from retrieval.ocr_retriever import OCREvidenceRetriever
from retrieval.search_multimodal import merge_evidence


LOCAL_VIDEO_EXTENSIONS = VIDEO_TYPES.keys()


@dataclass
class LocalVideoOCRJob:
    job_id: str
    video_id: str
    video_path: str
    interval_sec: int
    status: str
    step: str
    frame_count: int
    ocr_count: int
    vector_count: int
    error_code: Optional[str]
    error_message: Optional[str]
    created_at: str
    updated_at: str
    completed_at: Optional[str] = None


class OcrServiceMixin:
    """Local video OCR jobs and multimodal search."""

    REQUIRES_HOST = (
        "_append_ingest_log",
        "engine",
        "ocr_jobs",
        "ocr_lock",
        "retrieve",
    )
    OPTIONAL_HOST = ()

    def _ensure_ocr_job_state(self) -> None:
        if not hasattr(self, "ocr_jobs") or not isinstance(self.ocr_jobs, dict):
            self.ocr_jobs = {}

    def list_ocr_jobs(self) -> List[LocalVideoOCRJob]:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            return sorted(
                self.ocr_jobs.values(),
                key=lambda job: job.created_at,
                reverse=True,
            )

    def get_ocr_job(self, job_id: str) -> Optional[LocalVideoOCRJob]:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            return self.ocr_jobs.get(job_id)

    def _store_ocr_job(self, job: LocalVideoOCRJob) -> None:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            self.ocr_jobs[job.job_id] = job

    def _update_ocr_job(self, job_id: str, **updates) -> None:
        self._ensure_ocr_job_state()
        with self.ocr_lock:
            job = self.ocr_jobs[job_id]
            for key, value in updates.items():
                setattr(job, key, value)
            job.updated_at = now_iso()

    @staticmethod
    def _normalize_local_video_path(video_path: str) -> Path:
        raw = str(video_path or "").strip()
        if not raw:
            raise ValueError("video_path is required")
        parsed = urlparse(raw)
        if parsed.scheme in {"http", "https"}:
            raise ValueError(
                "Local video OCR accepts local files only; do not provide public video URLs."
            )
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = _shared.ROOT_DIR / path
        path = path.resolve()
        if not path.exists():
            raise ValueError(f"video_path does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"video_path must be a file: {path}")
        if path.suffix.lower() not in LOCAL_VIDEO_EXTENSIONS:
            extensions = ", ".join(sorted(LOCAL_VIDEO_EXTENSIONS))
            raise ValueError(f"video_path must be a supported video file: {extensions}")
        return path

    def _local_ocr_data_dir(self) -> Path:
        return _shared.ROOT_DIR / "data"

    def start_local_video_ocr_job(
        self,
        *,
        video_id: str,
        video_path: str,
        interval_sec: int = 10,
    ) -> dict:
        scoped_video_id = validate_local_video_id(video_id)
        scoped_path = self._normalize_local_video_path(video_path)
        interval = max(1, int(interval_sec or 10))
        job_id = f"ocr_{uuid.uuid4()}"
        job = LocalVideoOCRJob(
            job_id=job_id,
            video_id=scoped_video_id,
            video_path=str(scoped_path),
            interval_sec=interval,
            status="queued",
            step="queued",
            frame_count=0,
            ocr_count=0,
            vector_count=0,
            error_code=None,
            error_message=None,
            created_at=now_iso(),
            updated_at=now_iso(),
        )
        self._store_ocr_job(job)
        self._append_ingest_log(
            level="info",
            event="local_ocr.job.created",
            message="local video OCR job created",
            job_id=job_id,
            video_id=scoped_video_id,
            interval_sec=interval,
        )

        thread = threading.Thread(
            target=self._run_local_video_ocr_job,
            args=(job_id,),
            daemon=True,
        )
        thread.start()
        return {"job": asdict(job)}

    def _run_local_video_ocr_job(self, job_id: str) -> None:
        job = self.get_ocr_job(job_id)
        if not job:
            return
        data_dir = self._local_ocr_data_dir()
        started_at = time.time()
        try:
            self._update_ocr_job(job_id, status="running", step="extract_frames")
            frames = extract_frames(
                video_path=job.video_path,
                video_id=job.video_id,
                interval_sec=job.interval_sec,
                data_dir=data_dir,
            )
            self._update_ocr_job(
                job_id,
                frame_count=len(frames),
                step="run_ocr",
            )

            ocr_rows = run_ocr(
                frames_path=frames_metadata_path(data_dir, job.video_id),
                output_path=ocr_output_path(data_dir, job.video_id),
            )
            self._update_ocr_job(
                job_id,
                ocr_count=len(ocr_rows),
                step="embed_ocr",
            )

            records = embed_ocr(
                video_id=job.video_id,
                ocr_path=ocr_output_path(data_dir, job.video_id),
                index_path=ocr_index_path(data_dir, job.video_id),
                metadata_path=ocr_index_metadata_path(data_dir, job.video_id),
                processor=self.engine.library.processor,
            )
            completed_at = now_iso()
            self._update_ocr_job(
                job_id,
                status="completed",
                step="completed",
                vector_count=len(records),
                completed_at=completed_at,
            )
            self._append_ingest_log(
                level="info",
                event="local_ocr.job.completed",
                message="local video OCR job completed",
                job_id=job_id,
                video_id=job.video_id,
                frame_count=len(frames),
                ocr_count=len(ocr_rows),
                vector_count=len(records),
                duration_ms=int((time.time() - started_at) * 1000),
            )
        except Exception as exc:
            self._update_ocr_job(
                job_id,
                status="failed",
                step="failed",
                error_code="LOCAL_VIDEO_OCR_FAILED",
                error_message=str(exc)[:500],
                completed_at=now_iso(),
            )
            self._append_ingest_log(
                level="error",
                event="local_ocr.job.failed",
                message="local video OCR job failed",
                job_id=job_id,
                video_id=job.video_id,
                error_code="LOCAL_VIDEO_OCR_FAILED",
                error_message=str(exc)[:500],
                duration_ms=int((time.time() - started_at) * 1000),
            )

    def local_video_ocr_summary(self, video_id: str) -> dict:
        scoped_video_id = validate_local_video_id(video_id)
        data_dir = self._local_ocr_data_dir()

        def _count_jsonl(path: Path) -> int:
            if not path.exists():
                return 0
            return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())

        frame_meta = frames_metadata_path(data_dir, scoped_video_id)
        ocr_meta = ocr_output_path(data_dir, scoped_video_id)
        index_meta = ocr_index_metadata_path(data_dir, scoped_video_id)
        index_file = ocr_index_path(data_dir, scoped_video_id)
        return {
            "video_id": scoped_video_id,
            "frames_metadata_path": str(frame_meta),
            "ocr_metadata_path": str(ocr_meta),
            "ocr_index_path": str(index_file),
            "ocr_index_metadata_path": str(index_meta),
            "frame_count": _count_jsonl(frame_meta),
            "ocr_count": _count_jsonl(ocr_meta),
            "vector_count": _count_jsonl(index_meta),
            "index_exists": index_file.exists(),
        }

    def search_multimodal(
        self,
        *,
        query: str,
        k: int = 5,
        language: Optional[str] = None,
        retrieval_mode: str = "hybrid",
        retrieval_profile: Optional[str] = None,
        video_id: Optional[str] = None,
        source_mode: str = "both",
    ) -> dict:
        scoped_source = str(source_mode or "both").strip().lower()
        if scoped_source not in {"both", "transcript", "ocr"}:
            raise ValueError("source_mode must be one of: both, transcript, ocr")

        top_k = max(1, min(int(k), 12))
        candidate_k = max(30, top_k * 8)
        transcript_results: List[dict] = []
        ocr_results: List[dict] = []
        retrieval_details = {}

        if scoped_source in {"both", "transcript"}:
            try:
                retrieval = self.retrieve(
                    query,
                    k=candidate_k,
                    language=language,
                    retrieval_mode=retrieval_mode,
                    retrieval_profile=retrieval_profile,
                    video_id=video_id,
                )
                transcript_results = retrieval["results"]
                retrieval_details = retrieval["details"]
            except KeyError:
                if scoped_source == "transcript":
                    raise
                transcript_results = []

        if scoped_source in {"both", "ocr"}:
            retriever = OCREvidenceRetriever(
                data_dir=self._local_ocr_data_dir(),
                processor=self.engine.library.processor,
            )
            ocr_results = retriever.search(
                query,
                video_id=video_id,
                top_k=candidate_k,
                language=language,
            )

        evidence = merge_evidence(
            transcript_results=transcript_results,
            ocr_results=ocr_results,
            top_k=top_k,
        )
        return {
            "query": query,
            "k": top_k,
            "source_mode": scoped_source,
            "retrieval_mode": retrieval_mode,
            "video_id_filter": video_id,
            "result_count": len(evidence),
            "results": evidence,
            "evidence": evidence,
            "details": {
                "transcript_candidates": len(transcript_results),
                "ocr_candidates": len(ocr_results),
                "transcript_retrieval": retrieval_details,
            },
        }
