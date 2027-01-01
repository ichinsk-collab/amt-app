"""Before/after comparison on a real recording (phase 5).

Isolates the contribution of each change by running the current code in
several configurations against the same reference:

  * baseline-like: hop=512, no silence splitting, no quantisation
  * +hop256:       hop=256, no silence splitting
  * +silence:      hop=256, silence splitting (current segmentation)
  * +quantise:     full current pipeline with the reference's meter

This is a throwaway measurement script; it adds no dependency.
Run:  uv run python -m eval.exp_realrec
"""

from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf

from amt_app.f0 import estimate_f0
from amt_app.meter import Meter
from amt_app.notes import f0_to_notes
from amt_app.onset import silence_onsets
from amt_app.pipeline import transcribe

from .compare import score
from .run import _wav_bytes
from .schema import Reference

HERE = Path(__file__).resolve().parent


def _notes(y, sr, *, hop, use_silence):
    res = estimate_f0(y, sr, hop_length=hop)
    split = silence_onsets(y, sr) if use_silence else None
    return f0_to_notes(res.f0, res.voiced_flag, res.voiced_prob, res.times,
                       split_times=split)


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "example"
    ref_path = HERE / "data" / f"{name}.json"
    ref = Reference.load(ref_path)
    y, sr = sf.read((ref_path.parent / ref.audio).resolve(), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype("float32")

    meter = Meter(bpm=ref.bpm, time_signature=ref.time_signature,
                  start_beat=ref.start_beat, q=ref.q)

    configs = [
        ("baseline-like (hop512,no-split)", {"hop": 512, "use_silence": False}),
        ("+hop256", {"hop": 256, "use_silence": False}),
        ("+silence (current seg)", {"hop": 256, "use_silence": True}),
    ]
    print(f"{'config':36s} {'onF1':>6} {'ntF1':>6} {'exact':>6} {'pred':>5}")
    for name, kw in configs:
        notes = _notes(y, sr, **kw)
        s = score(notes, ref)
        em = "n/a" if s.exact_match_rate is None else f"{s.exact_match_rate:.3f}"
        print(f"{name:36s} {s.onset_f1:>6.3f} {s.note_f1:>6.3f} {em:>6} {s.n_pred:>5}")

    # Full current pipeline with quantisation (exact uses app quantisation).
    r = transcribe(_wav_bytes(y), meter=meter)
    s = score(r.notes, ref)
    em = "n/a" if s.exact_match_rate is None else f"{s.exact_match_rate:.3f}"
    print(f"{'+quantise (full current)':36s} {s.onset_f1:>6.3f} {s.note_f1:>6.3f} "
          f"{em:>6} {s.n_pred:>5}")
    print(f"\nref notes={len(ref.notes)} bpm={ref.bpm} ts={ref.time_signature} "
          f"start_beat={ref.start_beat} t0={r.t0:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
