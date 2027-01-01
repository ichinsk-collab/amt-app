"""Tests for the evaluation harness itself.

These guard the scorer and the synthetic generators, so later pipeline
changes are measured against a scorer whose behaviour is pinned.
"""

from __future__ import annotations

from eval import synth
from eval.compare import score
from eval.schema import Reference, RefNote


def test_perfect_prediction_scores_one():
    _, ref = synth.sixteenth_scale(120.0)
    # Prediction identical to the reference -> all metrics 1.0.
    from amt_app.notes import Note

    pred = [Note(n.start, n.end, n.pitch, 0.9) for n in ref.notes]
    s = score(pred, ref)
    assert s.onset_f1 == 1.0
    assert s.note_f1 == 1.0
    assert s.exact_match_rate == 1.0


def test_exact_match_uses_grid_not_seconds():
    """A prediction off by a few ms still lands on the right grid cell."""
    from amt_app.notes import Note

    ref = Reference(
        audio="", bpm=120.0, q=4, start_beat=0.0,
        notes=[RefNote(69, 0.0, 0.125), RefNote(71, 0.125, 0.125)],
    )
    # Shift both onsets by +10 ms (< half a 16th grid step at 120 BPM).
    pred = [Note(0.010, 0.135, 69, 0.9), Note(0.135, 0.260, 71, 0.9)]
    s = score(pred, ref)
    assert s.exact_match_rate == 1.0


def test_missing_notes_lower_the_rate():
    from amt_app.notes import Note

    ref = Reference(
        audio="", bpm=120.0, q=4, start_beat=0.0,
        notes=[RefNote(69, 0.0, 0.5), RefNote(69, 0.5, 0.5)],
    )
    pred = [Note(0.0, 0.5, 69, 0.9)]  # only one of two notes
    s = score(pred, ref)
    assert s.exact_match_rate == 0.5


def test_exact_match_is_none_without_bpm():
    from amt_app.notes import Note

    ref = Reference(audio="", bpm=None, notes=[RefNote(69, 0.0, 0.5)])
    s = score([Note(0.0, 0.5, 69, 0.9)], ref)
    assert s.exact_match_rate is None


def test_repeated_quarters_generator_has_four_notes():
    _, ref = synth.repeated_quarters(120.0, n=4, gap=0.05)
    assert len(ref.notes) == 4
    assert {n.pitch for n in ref.notes} == {69}


def test_run_references_skips_missing_audio(tmp_path):
    """The data runner must not crash when a reference's audio is absent."""
    import json

    from eval.run import run_references

    (tmp_path / "r.json").write_text(json.dumps({
        "audio": "does_not_exist.wav", "bpm": 120.0,
        "time_signature": [4, 4], "q": 4,
        "notes": [{"pitch": 60, "start": 0.0, "duration": 0.5}],
    }), encoding="utf-8")
    out = run_references(tmp_path)
    assert out == {"references": {}}
