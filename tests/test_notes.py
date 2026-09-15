"""Unit tests for the segmentation stage.

The audio is synthesised, so the expected output is known exactly and the
tests stay deterministic and fast (no real recording, no pYIN in the loop
for the pure-segmentation cases).
"""

from __future__ import annotations

import librosa
import numpy as np
import pytest

from amt_app.f0 import estimate_f0
from amt_app.midi import notes_to_midi_bytes
from amt_app.notes import f0_to_notes
from amt_app.pipeline import transcribe

SR = 22050
HOP = 512


def _frames(pitches_per_frame: list[float], prob: float = 0.9):
    """Build (f0, voiced_flag, voiced_prob, times) from MIDI numbers.

    NaN entries represent unvoiced frames.
    """
    midi = np.array(pitches_per_frame, dtype=float)
    f0 = np.where(np.isnan(midi), np.nan, librosa.midi_to_hz(np.nan_to_num(midi)))
    voiced = ~np.isnan(midi)
    probs = np.where(voiced, prob, 0.0)
    times = np.arange(len(midi)) * HOP / SR
    return f0, voiced, probs, times


def test_constant_pitch_becomes_one_note():
    f0, v, p, t = _frames([69.0] * 50)
    notes = f0_to_notes(f0, v, p, t)
    assert len(notes) == 1
    assert notes[0].pitch == 69
    assert notes[0].name == "A4"


def test_two_pitches_split_into_two_notes():
    f0, v, p, t = _frames([69.0] * 40 + [71.0] * 40)
    notes = f0_to_notes(f0, v, p, t)
    assert [n.pitch for n in notes] == [69, 71]


def test_single_frame_blip_is_removed_by_median_filter():
    seq = [69.0] * 40
    seq[20] = 81.0  # one-frame octave error
    f0, v, p, t = _frames(seq)
    notes = f0_to_notes(f0, v, p, t)
    assert [n.pitch for n in notes] == [69]


def test_vibrato_within_a_semitone_stays_one_note():
    n = 60
    seq = 69.0 + 0.4 * np.sin(np.linspace(0, 6 * np.pi, n))  # +/- 40 cents
    f0, v, p, t = _frames(list(seq))
    notes = f0_to_notes(f0, v, p, t)
    assert [nt.pitch for nt in notes] == [69]


def test_low_confidence_notes_are_dropped():
    f0, v, p, t = _frames([69.0] * 50, prob=0.05)
    assert f0_to_notes(f0, v, p, t) == []


def test_short_notes_are_dropped():
    # 2 frames = 46 ms, below the 50 ms floor.
    f0, v, p, t = _frames([np.nan] * 10 + [69.0] * 2 + [np.nan] * 10)
    assert f0_to_notes(f0, v, p, t) == []


def test_end_to_end_on_a_synthetic_sine_sweep(tmp_path):
    """A 440 Hz tone followed by 880 Hz must come back as A4 then A5."""
    import soundfile as sf

    t = np.linspace(0, 1.0, SR, endpoint=False)
    tone = np.concatenate(
        [
            0.5 * np.sin(2 * np.pi * 440 * t),
            0.5 * np.sin(2 * np.pi * 880 * t),
        ]
    ).astype(np.float32)
    path = tmp_path / "sine.wav"
    sf.write(path, tone, SR)

    result = transcribe(path, fmin=150, fmax=1100)
    pitches = [n.pitch for n in result.notes]
    assert pitches == [69, 81]
    assert result.notes[0].start == pytest.approx(0.0, abs=0.1)
    assert result.notes[1].end == pytest.approx(2.0, abs=0.1)


def test_midi_bytes_have_a_valid_header():
    f0, v, p, t = _frames([69.0] * 50)
    data = notes_to_midi_bytes(f0_to_notes(f0, v, p, t))
    assert data[:4] == b"MThd"


def test_estimate_f0_shapes_agree():
    y = 0.5 * np.sin(2 * np.pi * 440 * np.linspace(0, 1, SR, endpoint=False))
    res = estimate_f0(y.astype(np.float32), SR)
    assert res.f0.shape == res.voiced_flag.shape == res.times.shape
