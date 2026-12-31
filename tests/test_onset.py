"""Tests for note segmentation with energy-based silence splitting (phase 2, B).

These pin the acceptance behaviour A2 (repeated same-pitch notes split on
the silence between them) and A5 (a sustained / vibrato note is not split).
All signals are synthetic so the expected counts are exact.
"""

from __future__ import annotations

from amt_app.onset import detect_onsets, silence_onsets
from amt_app.pipeline import transcribe
from eval import synth
from eval.run import _wav_bytes


def test_repeated_quarters_split_into_four(a2_gap=0.05):
    y, _ = synth.repeated_quarters(120.0, n=4, gap=a2_gap)
    result = transcribe(_wav_bytes(y))
    pitches = [n.pitch for n in result.notes]
    assert len(result.notes) == 4, f"expected 4 notes, got {pitches}"
    assert set(pitches) == {69}


def test_vibrato_long_tone_stays_one_note():
    y, _ = synth.long_tone(80.0, vibrato=True)
    result = transcribe(_wav_bytes(y))
    assert len(result.notes) == 1


def test_plain_long_tone_stays_one_note():
    y, _ = synth.long_tone(80.0, vibrato=False)
    result = transcribe(_wav_bytes(y))
    assert len(result.notes) == 1


def test_sixteenth_scale_not_over_split():
    y, ref = synth.sixteenth_scale(120.0, n_notes=8)
    result = transcribe(_wav_bytes(y))
    # A contiguous scale has no internal silence, so note count is driven
    # by pitch changes, not by silence splitting.
    assert len(result.notes) == len(ref.notes)


def test_silence_onsets_find_four_rising_edges():
    y, _ = synth.repeated_quarters(120.0, n=4, gap=0.05)
    onsets = silence_onsets(y, synth.SR)
    assert len(onsets) == 4


def test_vibrato_has_single_voiced_region():
    y, _ = synth.long_tone(80.0, vibrato=True)
    onsets = silence_onsets(y, synth.SR)
    assert len(onsets) == 1


def test_superflux_strength_is_finite():
    y, _ = synth.sixteenth_scale(120.0)
    res = detect_onsets(y, synth.SR)
    assert res.strength.ndim == 1
    assert (res.strength >= 0).all()
