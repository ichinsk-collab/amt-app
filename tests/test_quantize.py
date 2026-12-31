"""Tests for rhythm quantisation (phase 3, C + D) and quantised MIDI.

Acceptance conditions covered:
  A1  16th-note scale (80/100/120/140 BPM) quantises to an exact match.
  A3  +/-20 ms jitter and an arbitrary phase offset do not change the
      (relative) grid assignment. Absolute grid index can shift by a whole
      step because t0 is only identifiable modulo one grid step (R3.3); the
      relative pattern is what must stay invariant.
  A4  Output MIDI carries the input tempo and time signature.
  A6  No Meter -> no quantised output (legacy behaviour preserved).
"""

from __future__ import annotations

import io

import mido
import numpy as np
import pytest

from amt_app.grid import quantize_notes
from amt_app.meter import Meter, MeterError
from amt_app.midi import quantized_notes_to_midi_bytes
from amt_app.notes import Note
from amt_app.pipeline import transcribe
from eval import synth
from eval.run import _wav_bytes


def _ref_grid_tuples(ref, q=4):
    beat = 60.0 / ref.bpm
    step = beat / q
    out = []
    for n in ref.notes:
        k0 = round(n.start / step)
        k1 = round((n.start + n.duration) / step)
        out.append((n.pitch, k0, max(k1 - k0, 0)))
    return out


@pytest.mark.parametrize("bpm", [80.0, 100.0, 120.0, 140.0])
def test_a1_sixteenth_scale_exact_match(bpm):
    y, ref = synth.sixteenth_scale(bpm)
    result = transcribe(_wav_bytes(y), meter=Meter(bpm=bpm, q=4))
    got = [(qn.pitch, qn.k_start, qn.k_length) for qn in result.quantized]
    assert got == _ref_grid_tuples(ref)


def test_a3_jitter_and_offset_leave_relative_grid_unchanged():
    m = Meter(bpm=120.0, q=4)
    step = m.grid_seconds
    base = [i * step for i in range(8)]
    clean = [Note(s, s + step * 0.9, 60 + i, 0.9) for i, s in enumerate(base)]
    qc, _ = quantize_notes(clean, m)
    rel_clean = [(q.pitch, q.k_start - qc[0].k_start, q.k_length) for q in qc]

    rng = np.random.default_rng(0)
    for _ in range(50):
        offset = rng.uniform(0, step)
        jit = rng.uniform(-0.020, 0.020, size=8)
        notes = [
            Note(base[i] + offset + jit[i], base[i] + offset + jit[i] + step * 0.9,
                 60 + i, 0.9)
            for i in range(8)
        ]
        qn, _ = quantize_notes(notes, m)
        rel = [(q.pitch, q.k_start - qn[0].k_start, q.k_length) for q in qn]
        assert rel == rel_clean


def test_a4_midi_carries_tempo_and_time_signature():
    y, _ = synth.sixteenth_scale(120.0)
    m = Meter(bpm=132.0, time_signature=(3, 4), q=4)
    result = transcribe(_wav_bytes(y), meter=m)
    data = quantized_notes_to_midi_bytes(result.quantized, m)
    mid = mido.MidiFile(file=io.BytesIO(data))
    tempos = [msg.tempo for tr in mid.tracks for msg in tr if msg.type == "set_tempo"]
    tsigs = [(msg.numerator, msg.denominator)
             for tr in mid.tracks for msg in tr if msg.type == "time_signature"]
    assert len(tempos) == 1
    assert round(mido.tempo2bpm(tempos[0])) == 132
    assert tsigs == [(3, 4)]


def test_a6_no_meter_means_no_quantised_output():
    y, _ = synth.sixteenth_scale(120.0)
    result = transcribe(_wav_bytes(y))  # no meter
    assert result.quantized is None
    assert result.meter is None
    assert result.notes  # seconds-based notes still produced


def test_meter_validation_rejects_bad_input():
    with pytest.raises(MeterError):
        Meter(bpm=0.0)
    with pytest.raises(MeterError):
        Meter(bpm=120.0, time_signature=(4, 3))  # denominator not a power of two
    with pytest.raises(MeterError):
        Meter(bpm=-10.0)


def test_collision_same_pitch_merges():
    m = Meter(bpm=120.0, q=4)
    # Two notes rounding to the same k_start, same pitch -> one note.
    notes = [Note(0.0, 0.12, 69, 0.8), Note(0.02, 0.25, 69, 0.9)]
    qn, _ = quantize_notes(notes, m)
    starts = [q.k_start for q in qn]
    assert len(set(starts)) == len(starts)  # unique grid onsets


def test_sub_grid_note_is_dropped():
    m = Meter(bpm=120.0, q=4)
    # A note far shorter than one 16th (k_length would be 0).
    notes = [Note(0.0, 0.01, 69, 0.9)]
    qn, _ = quantize_notes(notes, m)
    assert qn == []
