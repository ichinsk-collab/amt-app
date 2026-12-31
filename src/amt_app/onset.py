"""Onset detection (SuperFlux).

SuperFlux (Boeck & Widmer, "Maximum Filter Vibrato Suppression for Onset
Detection", DAFx 2013) is a spectral-flux onset detector with one change
that matters for brass: when it takes the positive spectral difference it
compares each frame against a *maximum-filtered* earlier frame. The
max-filter along the frequency axis swallows the slow pitch wobble of
vibrato, so vibrato stops producing spurious onsets, while the sharp
attack of a tongued repeat still survives.

This is a dependency-free reimplementation (librosa/numpy); madmom's
SuperFluxProcessor is unusable on Python 3.13.
"""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

#: STFT settings for the onset detector. A short hop gives sharp onset
#: localisation; these are independent of the pitch tracker's hop.
ONSET_SR = 22050
ONSET_N_FFT = 2048
ONSET_HOP = 256  # ~11.6 ms at 22.05 kHz
ONSET_N_MELS = 82

#: How many frames back to compare against. mu=1 is plain spectral flux;
#: a slightly larger lag makes the detector robust to vibrato period.
SUPERFLUX_LAG = 2
#: Width (in mel bins) of the frequency-direction maximum filter that
#: suppresses vibrato. Larger = more vibrato tolerance, but blurs onsets.
SUPERFLUX_MAX_SIZE = 3


#: RMS framing for energy-based silence detection.
RMS_FRAME = 1024
RMS_HOP = 256
#: A frame below this level (dB relative to the clip's peak) counts as
#: silence. -40 dB sits well below sustained playing but above room tone;
#: on synthetic clips any value in -30..-50 dB separates repeated notes
#: from a continuous (amplitude-steady) vibrato tone.
SILENCE_DB = -40.0


@dataclass
class OnsetResult:
    times: np.ndarray  # onset times, seconds
    strength: np.ndarray  # onset strength envelope, one value per frame
    strength_times: np.ndarray  # frame times for ``strength``


def silence_onsets(
    y: np.ndarray,
    sr: int,
    *,
    frame_length: int = RMS_FRAME,
    hop_length: int = RMS_HOP,
    silence_db: float = SILENCE_DB,
) -> np.ndarray:
    """Onset times at the *rising edges* of energy-based voiced regions.

    This is the primary note splitter: a note boundary exists wherever the
    signal dips into silence and comes back. It separates repeated same-
    pitch notes (which have a real rest between them) without being fooled
    by vibrato, whose amplitude stays roughly constant so its RMS never
    dips below ``silence_db``.
    """
    rms = librosa.feature.rms(y=y, frame_length=frame_length,
                              hop_length=hop_length)[0]
    db = librosa.amplitude_to_db(rms, ref=np.max)
    voiced = db > silence_db
    times = librosa.frames_to_time(np.arange(len(voiced)), sr=sr,
                                    hop_length=hop_length)
    onsets = [float(times[i]) for i in range(len(voiced))
              if voiced[i] and (i == 0 or not voiced[i - 1])]
    return np.asarray(onsets, dtype=float)


def superflux_strength(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int = ONSET_N_FFT,
    hop_length: int = ONSET_HOP,
    n_mels: int = ONSET_N_MELS,
    lag: int = SUPERFLUX_LAG,
    max_size: int = SUPERFLUX_MAX_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the SuperFlux onset strength envelope.

    Returns (strength, times). ``strength`` is the per-frame positive,
    max-filtered spectral flux; ``times`` are the corresponding frame
    times in seconds.
    """
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
        fmax=sr / 2,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    # librosa implements the SuperFlux trick directly: a frequency-domain
    # maximum filter of size ``max_size`` applied to the reference frame,
    # and a comparison lag of ``lag`` frames.
    strength = librosa.onset.onset_strength(
        S=log_mel, sr=sr, hop_length=hop_length,
        lag=lag, max_size=max_size,
    )
    times = librosa.times_like(strength, sr=sr, hop_length=hop_length)
    return strength, times


def detect_onsets(
    y: np.ndarray,
    sr: int,
    *,
    n_fft: int = ONSET_N_FFT,
    hop_length: int = ONSET_HOP,
    n_mels: int = ONSET_N_MELS,
    lag: int = SUPERFLUX_LAG,
    max_size: int = SUPERFLUX_MAX_SIZE,
) -> OnsetResult:
    """Detect onset times with SuperFlux.

    Peak-picking uses librosa's onset_detect on the SuperFlux envelope.
    The default peak thresholds are deliberately modest so soft brass
    attacks are not missed; the segmentation stage decides which onsets
    actually split a note.
    """
    strength, times = superflux_strength(
        y, sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels,
        lag=lag, max_size=max_size,
    )
    frames = librosa.onset.onset_detect(
        onset_envelope=strength, sr=sr, hop_length=hop_length,
        backtrack=False, units="frames",
    )
    onset_times = librosa.frames_to_time(frames, sr=sr, hop_length=hop_length)
    return OnsetResult(
        times=np.asarray(onset_times, dtype=float),
        strength=strength,
        strength_times=times,
    )
