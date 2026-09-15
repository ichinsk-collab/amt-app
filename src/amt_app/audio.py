"""Audio loading."""

from __future__ import annotations

import io
from pathlib import Path

import librosa
import numpy as np

#: Analysis sample rate. 22.05 kHz keeps everything up to 11 kHz, which is
#: far above the highest f0 we care about, and halves pYIN's runtime
#: compared with 44.1 kHz.
DEFAULT_SR = 22050


class UnsupportedAudioError(ValueError):
    """Raised when the decoder cannot read the given container/codec."""


def load_audio(source: str | Path | bytes, sr: int = DEFAULT_SR) -> tuple[np.ndarray, int]:
    """Load audio as a mono float32 waveform resampled to ``sr``.

    ``source`` may be a path or raw bytes. Decoding goes through
    libsndfile (via soundfile), which handles WAV / FLAC / OGG / MP3 but
    **not** AAC (.m4a) -- librosa 1.0 removed the audioread fallback, so
    those files have to be transcoded (e.g. with ffmpeg) beforehand.
    """
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    try:
        y, sr_out = librosa.load(source, sr=sr, mono=True)
    except Exception as exc:  # soundfile raises its own error types
        raise UnsupportedAudioError(
            "Could not decode this file. Supported: WAV, FLAC, OGG, MP3. "
            "AAC/.m4a must be converted first."
        ) from exc
    if y.size == 0:
        raise UnsupportedAudioError("The decoded audio is empty.")
    return y, sr_out
