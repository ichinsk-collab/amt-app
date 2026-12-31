"""Scoring: compare a predicted transcription against a reference.

Three metrics (requirements R1):

  1. onset F1 with a +/- 50 ms tolerance (mir_eval.onset).
  2. pitch-aware note F1 (mir_eval.transcription), onset tolerance 50 ms,
     no offset constraint -- we score note *placement*, offsets are scored
     via the exact-match rate below.
  3. quantised exact-match rate: fraction of reference notes whose
     (pitch, grid-onset-index, grid-length) all match a predicted note,
     once both are placed on the same grid. Only defined when the
     reference carries a BPM.

The quantised metric converts seconds to grid indices with

    k = round((t - t0) / (beat / q)),   t0 = start_beat * beat

using the *reference* grid, so a prediction is rewarded for landing on
the correct grid cell, not for matching the reference's exact seconds.
Results are deterministic for a given input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mir_eval
import numpy as np

from amt_app.notes import Note

from .schema import Reference

ONSET_TOLERANCE = 0.05  # seconds (R1: +/- 50 ms)


@dataclass
class Scores:
    onset_f1: float
    onset_precision: float
    onset_recall: float
    note_f1: float
    note_precision: float
    note_recall: float
    exact_match_rate: float | None  # None when reference has no BPM
    n_ref: int
    n_pred: int

    def to_dict(self) -> dict:
        return {
            "onset": {"f1": self.onset_f1, "precision": self.onset_precision,
                      "recall": self.onset_recall},
            "note": {"f1": self.note_f1, "precision": self.note_precision,
                     "recall": self.note_recall},
            "exact_match_rate": self.exact_match_rate,
            "n_ref": self.n_ref,
            "n_pred": self.n_pred,
        }

    def summary(self) -> str:
        em = "n/a" if self.exact_match_rate is None else f"{self.exact_match_rate:.3f}"
        return (
            f"onset F1={self.onset_f1:.3f} (P={self.onset_precision:.3f} "
            f"R={self.onset_recall:.3f})  "
            f"note F1={self.note_f1:.3f} (P={self.note_precision:.3f} "
            f"R={self.note_recall:.3f})  "
            f"exact={em}  ref={self.n_ref} pred={self.n_pred}"
        )


def _intervals_pitches(starts, ends, pitches):
    if len(starts) == 0:
        return np.zeros((0, 2)), np.zeros(0)
    intervals = np.column_stack([np.asarray(starts, float), np.asarray(ends, float)])
    freqs = 440.0 * 2.0 ** ((np.asarray(pitches, float) - 69) / 12.0)
    return intervals, freqs


def _grid_index(t: float, beat: float, q: int, t0: float) -> int:
    return round((t - t0) / (beat / q))


def _quantised_tuples(starts, durations, pitches, ref: Reference):
    beat = 60.0 / ref.bpm
    t0 = ref.start_beat * beat
    out = set()
    tuples = []
    for s, d, p in zip(starts, durations, pitches, strict=True):
        k0 = _grid_index(s, beat, ref.q, t0)
        k1 = _grid_index(s + d, beat, ref.q, t0)
        length = max(k1 - k0, 0)
        tuples.append((int(p), k0, length))
    out.update(tuples)
    return tuples, out


def score(pred: Sequence[Note], ref: Reference) -> Scores:
    """Score predicted notes against a reference."""
    p_starts = [n.start for n in pred]
    p_ends = [n.end for n in pred]
    p_pitch = [n.pitch for n in pred]

    r_starts = [n.start for n in ref.notes]
    r_ends = [n.end for n in ref.notes]
    r_pitch = [n.pitch for n in ref.notes]

    # 1. onset F1
    on_f, on_p, on_r = _onset_prf(r_starts, p_starts)

    # 2. pitch-aware note F1 (placement only; offset_ratio=None disables
    #    the offset constraint so this reflects onset + pitch).
    r_int, r_freq = _intervals_pitches(r_starts, r_ends, r_pitch)
    p_int, p_freq = _intervals_pitches(p_starts, p_ends, p_pitch)
    if len(r_int) == 0 and len(p_int) == 0:
        n_p = n_r = n_f = 1.0
    elif len(r_int) == 0 or len(p_int) == 0:
        n_p = n_r = n_f = 0.0
    else:
        n_p, n_r, n_f, _ = mir_eval.transcription.precision_recall_f1_overlap(
            r_int, r_freq, p_int, p_freq,
            onset_tolerance=ONSET_TOLERANCE, offset_ratio=None,
        )

    # 3. quantised exact-match rate (needs a reference grid)
    if ref.bpm is None:
        exact = None
    elif not ref.notes:
        exact = 1.0 if not pred else 0.0
    else:
        p_dur = [n.end - n.start for n in pred]
        r_dur = [n.duration for n in ref.notes]
        _, pred_set = _quantised_tuples(p_starts, p_dur, p_pitch, ref)
        ref_tuples, _ = _quantised_tuples(r_starts, r_dur, r_pitch, ref)
        matched = sum(1 for tup in ref_tuples if tup in pred_set)
        exact = matched / len(ref_tuples)

    return Scores(
        onset_f1=on_f, onset_precision=on_p, onset_recall=on_r,
        note_f1=n_f, note_precision=n_p, note_recall=n_r,
        exact_match_rate=exact,
        n_ref=len(ref.notes), n_pred=len(pred),
    )


def _onset_prf(ref_onsets, pred_onsets):
    r = np.asarray(ref_onsets, float)
    p = np.asarray(pred_onsets, float)
    if r.size == 0 and p.size == 0:
        return 1.0, 1.0, 1.0
    if r.size == 0 or p.size == 0:
        return 0.0, 0.0, 0.0
    f, pr, rc = mir_eval.onset.f_measure(r, p, window=ONSET_TOLERANCE)
    return f, pr, rc
