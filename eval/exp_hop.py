"""Experiment 1.1: pYIN hop=512 vs hop=256 on fast 16th-note runs.

Measures the highest BPM at which the pitch sequence of a 16th-note scale
is recovered correctly, and reports onset/note F1 at each BPM. This is a
throwaway measurement script (decisions.md A re-check); it adds no
dependency and is not wired into the pipeline.

Run:  uv run python -m eval.exp_hop
"""

from __future__ import annotations

import numpy as np

from amt_app.f0 import estimate_f0
from amt_app.notes import f0_to_notes

from . import synth
from .compare import score

BPMS = (120.0, 140.0, 160.0, 180.0, 200.0)
HOPS = (512, 256)


def _notes_with_hop(y: np.ndarray, hop: int, mf: int = 7):
    """Transcribe a waveform through pYIN at a given hop, then segment.

    Mirrors pipeline.transcribe() but lets us vary hop_length and the
    segmentation median-filter width, which the pipeline does not expose.
    """
    res = estimate_f0(y.astype("float32"), synth.SR, hop_length=hop)
    return f0_to_notes(res.f0, res.voiced_flag, res.voiced_prob, res.times,
                       median_filter_size=mf)


def main() -> int:
    print(f"{'bpm':>5} {'hop':>4} {'mf':>3} {'pitches_ok':>10} {'onF1':>6} "
          f"{'ntF1':>6} {'exact':>6} {'ref/pred':>9}")
    for bpm in BPMS:
        y, ref = synth.sixteenth_scale(bpm, n_notes=8)
        ref_pitches = [n.pitch for n in ref.notes]
        for hop in HOPS:
            for mf in (7, 5):
                notes = _notes_with_hop(y, hop, mf)
                pred_pitches = [n.pitch for n in notes]
                pitches_ok = pred_pitches == ref_pitches
                s = score(notes, ref)
                em = "n/a" if s.exact_match_rate is None else f"{s.exact_match_rate:.2f}"
                print(f"{int(bpm):>5} {hop:>4} {mf:>3} {pitches_ok!s:>10} "
                      f"{s.onset_f1:>6.2f} {s.note_f1:>6.2f} {em:>6} "
                      f"{s.n_ref}/{s.n_pred:>3}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
