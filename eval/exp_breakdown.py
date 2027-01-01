"""Per-attribute error breakdown on a real recording (phase 5).

Tags each reference note with musical attributes (fast run, leap, high
register, low register, stepwise) and reports, per attribute, how many
reference notes were matched by the transcription. Matching uses
mir_eval's maximum matching (+/-50 ms onset tolerance), so a dropped or
inserted note does not misalign the rest.

Two matchings:
  * onset-only (match_note_onsets): was a note detected near the right time?
  * onset+pitch (match_notes, offset_ratio=None): was the right pitch there?

This isolates which conditions the pipeline struggles with, to decide
whether a t0/quantisation fallback (C-3 / D-2) or a different f0 estimator
would help. Throwaway measurement script; no new dependency.

Run:  uv run python -m eval.exp_breakdown
"""

from __future__ import annotations

import sys
from pathlib import Path

import mir_eval
import numpy as np
import soundfile as sf

from amt_app.pipeline import transcribe

from .run import _wav_bytes
from .schema import Reference

HERE = Path(__file__).resolve().parent

#: Attribute thresholds (set by Kiro; adjustable). "fast" is defined per
#: recording as <= one 16th note at its own BPM (plus a small margin).
LEAP_SEMITONES = 3
HIGH_MIDI = 81   # A5 and above
LOW_MIDI = 60    # C4 and below


def _intervals_pitches(starts, ends, pitches):
    intervals = np.column_stack([np.asarray(starts, float), np.asarray(ends, float)])
    freqs = 440.0 * 2.0 ** ((np.asarray(pitches, float) - 69) / 12.0)
    return intervals, freqs


def _tag(ref) -> dict[int, set[str]]:
    """Map reference-note index -> set of attribute tags."""
    tags: dict[int, set[str]] = {}
    notes = ref.notes
    fast_max = 60.0 / ref.bpm / 4.0 + 0.005  # ~one 16th at this BPM
    for i, n in enumerate(notes):
        s: set[str] = set()
        if n.duration <= fast_max:
            s.add("fast")
        if n.pitch >= HIGH_MIDI:
            s.add("high")
        if n.pitch <= LOW_MIDI:
            s.add("low")
        if i > 0:
            d = abs(n.pitch - notes[i - 1].pitch)
            if d >= LEAP_SEMITONES:
                s.add("leap")
            elif 1 <= d <= 2:
                s.add("step")
        tags[i] = s
    return tags


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "example"
    ref_path = HERE / "data" / f"{name}.json"
    ref = Reference.load(ref_path)
    y, _sr = sf.read((ref_path.parent / ref.audio).resolve(), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    result = transcribe(_wav_bytes(y.astype("float32")))

    r_int, r_freq = _intervals_pitches(
        [n.start for n in ref.notes], [n.end for n in ref.notes],
        [n.pitch for n in ref.notes])
    p_int, p_freq = _intervals_pitches(
        [n.start for n in result.notes], [n.end for n in result.notes],
        [n.pitch for n in result.notes])

    onset_match = mir_eval.transcription.match_note_onsets(
        r_int, p_int, onset_tolerance=0.05)
    pitch_match = mir_eval.transcription.match_notes(
        r_int, r_freq, p_int, p_freq, onset_tolerance=0.05, offset_ratio=None)
    onset_hit = {i for i, _ in onset_match}
    pitch_hit = {i for i, _ in pitch_match}

    tags = _tag(ref)
    attrs = ["fast", "leap", "step", "high", "low"]
    counts = {a: [0, 0, 0] for a in attrs}  # [total, onset_hit, pitch_hit]
    all_c = [len(ref.notes), len(onset_hit), len(pitch_hit)]
    for i in range(len(ref.notes)):
        for a in tags[i]:
            counts[a][0] += 1
            if i in onset_hit:
                counts[a][1] += 1
            if i in pitch_hit:
                counts[a][2] += 1

    def rate(h, t):
        return f"{h}/{t} ({h / t:.2f})" if t else "0/0 (n/a)"

    print(f"=== {name} ===  ref notes={len(ref.notes)} pred notes={len(result.notes)}")
    print(f"{'attribute':10s} {'n':>4}  {'onset-hit':>14}  {'pitch-hit':>14}")
    print(f"{'ALL':10s} {all_c[0]:>4}  {rate(all_c[1], all_c[0]):>14}  "
          f"{rate(all_c[2], all_c[0]):>14}")
    for a in attrs:
        t, oh, ph = counts[a]
        print(f"{a:10s} {t:>4}  {rate(oh, t):>14}  {rate(ph, t):>14}")
    fast_max = 60.0 / ref.bpm / 4.0 + 0.005
    print(f"\nthresholds: fast<= {fast_max * 1000:.0f}ms (one 16th at {ref.bpm:g} BPM), "
          f"leap>= {LEAP_SEMITONES} semitones, high>= MIDI {HIGH_MIDI}, low<= MIDI {LOW_MIDI}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
