"""Local pyannote.audio adapter. Runs offline from a downloaded pipeline folder."""

import os
from pathlib import Path

from .base import DiarizationResult, number_speakers
from .wav import SAMPLE_RATE, read_wav


class PyannoteEngine:
    def __init__(self, *, pipeline_folder, cpu_threads, device="cpu"):
        self.pipeline_folder = pipeline_folder
        self.cpu_threads = cpu_threads
        self.device = device

    def diarize(self, path, num_speakers=None):
        folder = Path(self.pipeline_folder or "")
        if not self.pipeline_folder or not (folder / "config.yaml").is_file():
            raise ValueError("Set YT_RAG_SPEAKER_PYANNOTE_FOLDER to a downloaded pyannote pipeline.")
        # pyannote reports audio length and speaker counts to its maker unless told
        # not to. Set both before the import, which reads them.
        os.environ["PYANNOTE_METRICS_ENABLED"] = "0"
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            import torch
            from pyannote.audio import Pipeline
        except ImportError as exc:
            raise RuntimeError("Install pyannote.audio to separate speakers.") from exc

        torch.set_num_threads(self.cpu_threads)
        samples = read_wav(path, SAMPLE_RATE)
        pipeline = Pipeline.from_pretrained(folder)
        pipeline.to(torch.device(self.device))
        audio = {"waveform": torch.from_numpy(samples)[None], "sample_rate": SAMPLE_RATE}
        try:
            output = pipeline(audio, num_speakers=num_speakers)
        except RuntimeError as exc:
            # Torch's oneDNN backend can fail on a few seconds of audio on the CPU.
            if self.device != "cpu" or "could not create a primitive" not in str(exc):
                raise
            with torch.backends.mkldnn.flags(enabled=False):
                output = pipeline(audio, num_speakers=num_speakers)
        # The exclusive version has one voice at a time, which is what a transcript needs.
        turns = output.exclusive_speaker_diarization.itertracks(yield_label=True)
        return DiarizationResult(
            number_speakers((turn.start, turn.end, label) for turn, _, label in turns),
            len(samples) / SAMPLE_RATE,
            "pyannote",
            folder.name,
        )
