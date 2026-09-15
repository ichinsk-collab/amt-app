"""Note representation and f0-contour -> note-event segmentation."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, asdict

import librosa
import numpy as np


@dataclass(frozen=True)
class Note:
    """A single monophonic note event.

    start, end are in seconds. pitch is a MIDI note number (60 = C4).
    confidence is the mean voicing probability over the note's frames.
    """

    start: float
    end: float
    pitch: int
    confidence: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def name(self) -> str:
        return str(librosa.midi_to_note(self.pitch))

    def to_dict(self) -> dict:
        d = asdict(self)
        d["name"] = self.name
        d["duration"] = self.duration
        return d


def _median_filter_int(x: np.ndarray, size: int) -> np.ndarray:
    """Median filter that tolerates NaN by operating on a masked copy.

    Short blips (single-frame octave errors, transient garbage at note
    onsets) are the dominant failure mode of frame-wise pitch tracking.
    A median filter removes runs shorter than size // 2 while leaving
    genuine note boundaries intact.
    """
    if size <= 1:
        return x
    pad = size // 2
    padded = np.pad(x, pad, mode="edge")
    # Sliding window view -> median along the window axis.
    windows = np.lib.stride_tricks.sliding_window_view(padded, size)
    with warnings.catch_warnings():
        # An all-NaN window is a genuinely unvoiced region, not an error.
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(windows, axis=-1)


def f0_to_notes(
    f0: np.ndarray,
    voiced_flag: np.ndarray,
    voiced_prob: np.ndarray,
    times: np.ndarray,
    *,
    median_filter_size: int = 7,
    min_duration: float = 0.05,
    merge_gap: float = 0.03,
    min_confidence: float = 0.3,
) -> list[Note]:
    """Convert a frame-wise f0 contour into discrete note events.

    The pipeline is deliberately simple and fully explainable:

      1. Hz -> fractional MIDI number:  p = 69 + 12 * log2(f / 440)
      2. Median-filter the fractional contour to suppress single-frame
         octave errors and onset transients.
      3. Round to the nearest semitone.
      4. Run-length encode: consecutive frames sharing a pitch form one note.
      5. Merge same-pitch notes separated by a gap shorter than merge_gap
         (these are almost always tonguing artefacts, not real rests).
      6. Drop notes shorter than min_duration, and notes whose mean
         voicing probability falls below min_confidence -- room tone,
         breath noise and the decay tail after the last note all produce
         a nominally "pitched" contour that pYIN itself reports as
         near-zero confidence.

    Vibrato is handled implicitly: a semitone is 100 cents wide, and
    trumpet vibrato rarely exceeds +/- 40 cents, so rounding absorbs it.
    """
    midi_float = np.full(f0.shape, np.nan, dtype=float)
    voiced = voiced_flag & np.isfinite(f0)
    midi_float[voiced] = librosa.hz_to_midi(f0[voiced])

    smoothed = _median_filter_int(midi_float, median_filter_size)
    pitches = np.where(np.isnan(smoothed), -1, np.round(smoothed)).astype(int)

    frame_period = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    raw: list[tuple[int, int, int]] = []  # (pitch, start_idx, end_idx_exclusive)
    current = -1
    start_idx = 0
    for i, p in enumerate(pitches):
        if p != current:
            if current >= 0:
                raw.append((current, start_idx, i))
            current = p
            start_idx = i
    if current >= 0:
        raw.append((current, start_idx, len(pitches)))

    merged: list[tuple[int, int, int]] = []
    for pitch, s, e in raw:
        if merged:
            p_prev, s_prev, e_prev = merged[-1]
            gap = (s - e_prev) * frame_period
            if p_prev == pitch and gap <= merge_gap:
                merged[-1] = (p_prev, s_prev, e)
                continue
        merged.append((pitch, s, e))

    notes: list[Note] = []
    for pitch, s, e in merged:
        start = float(times[s])
        end = float(times[min(e, len(times) - 1)])
        if end - start < min_duration:
            continue
        conf = float(np.nanmean(voiced_prob[s:e])) if e > s else 0.0
        if conf < min_confidence:
            continue
        notes.append(Note(start=start, end=end, pitch=int(pitch), confidence=conf))
    return notes
