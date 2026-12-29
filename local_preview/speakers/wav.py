"""Convert to and read the one audio format the speaker engines accept."""

import wave

import numpy as np

SAMPLE_RATE = 16000


def read_wav(path, sample_rate):
    """Return a mono 16-bit WAV file as float32 samples between -1 and 1."""
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, sample_rate):
            raise ValueError(f"Speaker separation needs a {sample_rate} Hz mono 16-bit WAV file.")
        pcm = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    return pcm.astype(np.float32) / 32768


def decode_wav(source, destination, sample_rate):
    """Write any supported audio or video file as mono 16-bit WAV."""
    try:
        import av
    except ImportError as exc:
        raise RuntimeError("Install requirements-audio.txt to read episode audio.") from exc

    with av.open(str(source)) as media, wave.open(str(destination), "wb") as output:
        if not media.streams.audio:
            raise ValueError("The file has no audio.")
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(sample_rate)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=sample_rate)
        for frame in media.decode(audio=0):
            for part in resampler.resample(frame):
                output.writeframes(part.to_ndarray().tobytes())
        for part in resampler.resample(None):
            output.writeframes(part.to_ndarray().tobytes())
