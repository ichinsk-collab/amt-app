"""Reference-vs-app piano-roll comparison as PNG (confirmation tooling).

Draws the reference and the app's quantised output on the same grid so a
player can spot missing notes, impossible leaps and wrong note values.
Uses matplotlib (already a dependency); no new dependency, and it renders
straight to PNG so it can be viewed directly.

Run:  uv run python -m eval.render_roll four
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import soundfile as sf

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from amt_app.grid import quantize_notes
from amt_app.meter import Meter
from amt_app.notes import Note
from amt_app.pipeline import transcribe

from .run import _wav_bytes
from .schema import Reference

HERE = Path(__file__).resolve().parent


def _draw(ax, qnotes, meter, color, title, k_max):
    for qn in qnotes:
        ax.broken_barh([(qn.k_start, max(qn.k_length, 1))],
                       (qn.pitch - 0.4, 0.8), facecolors=color, edgecolors="black",
                       linewidth=0.3)
    # Beat lines (every q grid steps) and bar lines.
    num = meter.time_signature[0]
    steps_per_bar = num * meter.q * 4 // meter.time_signature[1]
    for k in range(0, k_max + 1, meter.q):
        ax.axvline(k, color="#ccc", lw=0.4, zorder=0)
    for k in range(0, k_max + 1, steps_per_bar):
        ax.axvline(k, color="#888", lw=0.8, zorder=0)
    ax.set_title(title, fontsize=10, loc="left")
    ax.set_ylabel("MIDI pitch")
    ax.grid(axis="y", color="#eee", lw=0.3)


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "example"
    ref_path = HERE / "data" / f"{name}.json"
    ref = Reference.load(ref_path)
    meter = Meter(bpm=ref.bpm, time_signature=ref.time_signature,
                  start_beat=ref.start_beat, q=ref.q)

    y, _sr = sf.read((ref_path.parent / ref.audio).resolve(), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    result = transcribe(_wav_bytes(y.astype("float32")), meter=meter)

    ref_q, _ = quantize_notes(
        [Note(n.start, n.end, n.pitch, 1.0) for n in ref.notes], meter)
    # Align both to the same origin (first ref onset -> its start_beat).
    shift = ref_q[0].k_start - round(meter.start_beat * meter.q)
    ref_q = [type(q)(q.pitch, q.k_start - shift, q.k_end - shift, q.confidence)
             for q in ref_q]
    app_shift = result.quantized[0].k_start - round(meter.start_beat * meter.q)
    app_q = [type(q)(q.pitch, q.k_start - app_shift, q.k_end - app_shift, q.confidence)
             for q in result.quantized]

    lo = min(min(q.pitch for q in ref_q), min(q.pitch for q in app_q)) - 2
    hi = max(max(q.pitch for q in ref_q), max(q.pitch for q in app_q)) + 2

    # Show only the first 8 bars so notes are legible.
    steps_per_bar = meter.time_signature[0] * meter.q * 4 // meter.time_signature[1]
    window = steps_per_bar * 8
    fig, axes = plt.subplots(2, 1, figsize=(16, 6), sharex=True)
    _draw(axes[0], [q for q in ref_q if q.k_start < window], meter, "#4ade80",
          f"{name} - reference (ground truth)", window)
    _draw(axes[1], [q for q in app_q if q.k_start < window], meter, "#6ea8fe",
          f"{name} - app output", window)
    for ax in axes:
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, window)
    axes[1].set_xlabel(f"grid step (q={meter.q}; {meter.q} steps = 1 beat; "
                       f"first 8 bars)")
    fig.tight_layout()
    out = HERE / "data" / f"{name}_compare.png"
    fig.savefig(out, dpi=130)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
