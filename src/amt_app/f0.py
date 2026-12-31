"""Fundamental-frequency (f0) estimation."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

#: Sounding range of a B-flat trumpet, with a little headroom:
#: written F#3--C6 sounds a major second lower, i.e. E3 (164.8 Hz) to
#: B-flat5 (932.3 Hz). Narrowing the search range is the single most
#: effective guard against octave errors, because pYIN can no longer
#: place a candidate on the (strong) second harmonic of a low note.
FMIN = 150.0
FMAX = 1100.0

#: 256 samples at 22.05 kHz = 11.6 ms per frame. At 512 (23.2 ms) a fast
#: 16th-note run loses notes above ~160 BPM because only ~3 frames fall
#: inside each note; halving the hop (~6 frames per note) recovers the
#: run up to at least 200 BPM on synthetic scales. The cost is twice as
#: many frames, which is acceptable for short monophonic clips.
HOP_LENGTH = 256


@dataclass
class F0Result:
    f0: np.ndarray  # Hz, NaN on unvoiced frames
    voiced_flag: np.ndarray  # bool
    voiced_prob: np.ndarray  # [0, 1]
    times: np.ndarray  # seconds, one entry per frame
    sr: int
    hop_length: int


def estimate_f0(
    y: np.ndarray,
    sr: int,
    *,
    fmin: float = FMIN,
    fmax: float = FMAX,
    hop_length: int = HOP_LENGTH,
) -> F0Result:
    """Estimate f0 with pYIN.

    pYIN runs the YIN difference function at every frame, but instead of
    committing to a single lag it keeps a distribution over candidate
    periods and decodes the most likely path with an HMM. That temporal
    smoothing is what makes it usable on brass, where individual frames
    are often ambiguous between f0 and its second harmonic.
    """
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=fmin,
        fmax=fmax,
        sr=sr,
        hop_length=hop_length,
    )
    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)
    return F0Result(
        f0=f0,
        voiced_flag=voiced_flag,
        voiced_prob=voiced_prob,
        times=times,
        sr=sr,
        hop_length=hop_length,
    )
