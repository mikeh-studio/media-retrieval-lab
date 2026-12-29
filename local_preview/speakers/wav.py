"""Read the one audio format the speaker engines accept."""

import wave

import numpy as np


def read_wav(path, sample_rate):
    """Return a mono 16-bit WAV file as float32 samples between -1 and 1."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, sample_rate):
            raise ValueError(f"Speaker separation needs a {sample_rate} Hz mono 16-bit WAV file.")
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768
