"""Rhythm quantisation: place note onsets/offsets on a tempo grid.

Given a user-supplied Meter and a list of (seconds-based) notes, estimate
the grid phase t0 from the onsets, snap each note to the grid, resolve
collisions, drop sub-16th notes, and return grid-indexed notes.

Grid definition:  g_k = t0 + k * (Delta / q),  Delta = 60 / bpm.
tick of grid step k = round(TICKS_PER_BEAT / q) * k  (q=4 -> 120 * k).

Method hooks are left for the fallbacks recorded in docs/decisions.md:
  * t0 estimation: "circular_mean" (C-1, default) | "trimmed" (C-3).
  * grid assignment: "nearest" (D-1, default). D-2 (Bayesian) would plug
    in as another branch of :func:`assign_grid`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import circmean

from .meter import Meter
from .notes import Note


@dataclass(frozen=True)
class QuantizedNote:
    """A note snapped to the grid.

    k_start / k_end are grid-step indices from the grid origin. pitch is a
    MIDI number. k_length = k_end - k_start (>= 1 after min-duration).
    """

    pitch: int
    k_start: int
    k_end: int
    confidence: float

    @property
    def k_length(self) -> int:
        return self.k_end - self.k_start


def estimate_t0(onsets: Sequence[float], meter: Meter, *,
                method: str = "circular_mean", trim: float = 0.2) -> float:
    """Estimate the grid phase t0 (seconds) from onset times.

    The per-onset residual r = onset mod (Delta/q) is a circular quantity
    with period Delta/q, so a plain mean breaks at the wrap-around. We map
    residuals to angles and take the circular mean (C-1). ``method="trimmed"``
    drops onsets whose residual is far (on the circle) from a first-pass
    circular mean before re-estimating (C-3), for robustness to outliers.
    """
    if len(onsets) == 0:
        return meter.start_beat * meter.beat_seconds
    step = meter.grid_seconds
    residuals = np.asarray(onsets, dtype=float) % step
    angles = residuals / step * (2 * np.pi)

    if method == "circular_mean":
        mean_angle = float(circmean(angles, high=2 * np.pi, low=0.0))
    elif method == "trimmed":
        first = float(circmean(angles, high=2 * np.pi, low=0.0))
        # Circular distance of each angle from the first-pass mean.
        diff = np.angle(np.exp(1j * (angles - first)))
        keep = np.abs(diff) <= (trim * 2 * np.pi)
        kept = angles[keep] if keep.any() else angles
        mean_angle = float(circmean(kept, high=2 * np.pi, low=0.0))
    else:  # pragma: no cover - guarded by callers
        raise ValueError(f"unknown t0 method: {method!r}")

    t0 = mean_angle / (2 * np.pi) * step
    return t0


def assign_grid(t: float, t0: float, meter: Meter, *, method: str = "nearest") -> int:
    """Snap a time (seconds) to a grid index k (D-1 nearest rounding)."""
    if method != "nearest":  # pragma: no cover - D-2 hook
        raise ValueError(f"unknown grid-assignment method: {method!r}")
    return round((t - t0) / meter.grid_seconds)


def quantize_notes(
    notes: Sequence[Note],
    meter: Meter,
    *,
    t0_method: str = "circular_mean",
    assign_method: str = "nearest",
) -> tuple[list[QuantizedNote], float]:
    """Quantise seconds-based notes onto the grid.

    Returns (quantised_notes, t0). Steps:
      1. Estimate t0 from the note onsets.
      2. Snap each note's start and end to grid indices.
      3. Resolve collisions (R3.4): notes landing on the same k_start are
         merged if same pitch, else the higher-confidence note wins.
      4. Drop notes shorter than one grid step (< 16th, R3.6).
    """
    if not notes:
        return [], meter.start_beat * meter.beat_seconds

    onsets = [n.start for n in notes]
    t0 = estimate_t0(onsets, meter, method=t0_method)

    snapped: list[QuantizedNote] = []
    for n in notes:
        k0 = assign_grid(n.start, t0, meter, method=assign_method)
        k1 = assign_grid(n.end, t0, meter, method=assign_method)
        snapped.append(QuantizedNote(pitch=n.pitch, k_start=k0, k_end=k1,
                                     confidence=n.confidence))

    resolved = _resolve_collisions(snapped)

    # Drop sub-grid-step notes (shorter than one 16th).
    out = [qn for qn in resolved if qn.k_length >= 1]
    return out, t0


def _resolve_collisions(notes: Sequence[QuantizedNote]) -> list[QuantizedNote]:
    """Guarantee one note per grid onset index (R3.4).

    Monophonic input should never have two notes at the same onset; a
    collision means quantisation error or an over-detected onset. Same
    pitch -> merge (take the widest span); different pitch -> keep the
    higher-confidence note.
    """
    by_start: dict[int, QuantizedNote] = {}
    for qn in sorted(notes, key=lambda x: (x.k_start, -x.confidence)):
        prev = by_start.get(qn.k_start)
        if prev is None:
            by_start[qn.k_start] = qn
            continue
        if prev.pitch == qn.pitch:
            by_start[qn.k_start] = QuantizedNote(
                pitch=prev.pitch,
                k_start=prev.k_start,
                k_end=max(prev.k_end, qn.k_end),
                confidence=max(prev.confidence, qn.confidence),
            )
        # different pitch: keep prev (already the higher-confidence one)
    return [by_start[k] for k in sorted(by_start)]
