"""Tests for the MusicXML confirmation tool (eval/musicxml.py).

These guard against the two bugs found during manual review:
  * pitch not wrapped in <pitch> (verovio drew every note as E),
  * key signature hard-coded to 0 / wrong accidental spelling.
"""

from __future__ import annotations

import re

from amt_app.grid import QuantizedNote
from amt_app.meter import Meter
from eval.musicxml import _spell, quantized_to_musicxml

M = Meter(bpm=120.0, time_signature=(4, 4), start_beat=0.0, q=4)


def test_pitch_is_wrapped_in_pitch_tag():
    xml = quantized_to_musicxml([QuantizedNote(60, 0, 4, 0.9)], M)
    assert "<pitch><step>C</step><octave>4</octave></pitch>" in xml


def test_midi_to_name_mapping():
    # (midi, fifths) -> (step, alter, octave)
    assert _spell(60, 0) == ("C", 0, 4)
    assert _spell(69, 0) == ("A", 0, 4)
    assert _spell(72, 0) == ("C", 0, 5)
    # Black key spelled sharp in a sharp/neutral key, flat in a flat key.
    assert _spell(70, 0) == ("A", 1, 4)   # A#4
    assert _spell(70, -3) == ("B", -1, 4)  # Bb4 in Eb major


def test_key_signature_is_emitted():
    xml = quantized_to_musicxml([QuantizedNote(63, 0, 4, 0.9)], M, fifths=-3)
    assert "<fifths>-3</fifths>" in xml


def test_flat_key_spells_black_keys_as_flats():
    # Eb, Bb, Ab present; should be flats, no sharps.
    notes = [QuantizedNote(p, i * 4, 4, 0.9)
             for i, p in enumerate([63, 70, 68])]  # Eb4, Bb4, Ab4
    xml = quantized_to_musicxml(notes, M, fifths=-3)
    assert "<alter>1</alter>" not in xml
    assert xml.count("<alter>-1</alter>") == 3


def test_measure_durations_sum_to_a_full_bar():
    # One whole-bar note (4 quarter = 16 grid steps) -> one measure,
    # durations summing to 16.
    xml = quantized_to_musicxml([QuantizedNote(60, 0, 16, 0.9)], M)
    durs = [int(d) for d in re.findall(r"<duration>(\d+)</duration>", xml)]
    assert sum(durs) == 16


def test_rest_fills_gap():
    # Note at k=0 len 4, then note at k=8 len 4 -> a rest of 4 between them.
    notes = [QuantizedNote(60, 0, 4, 0.9), QuantizedNote(62, 8, 12, 0.9)]
    xml = quantized_to_musicxml(notes, M)
    assert "<rest/>" in xml


def test_accidental_printed_for_out_of_key_note():
    # In Eb major (fifths=-3), a natural E (MIDI 64) is out of key and must
    # carry a printed <accidental>natural</accidental>, or the sign vanishes.
    xml = quantized_to_musicxml([QuantizedNote(64, 0, 4, 0.9)], M, fifths=-3)
    assert "<accidental>natural</accidental>" in xml


def test_no_redundant_accidental_for_in_key_note():
    # Bb (MIDI 70) is in Eb major; it must NOT print a redundant accidental.
    xml = quantized_to_musicxml([QuantizedNote(70, 0, 4, 0.9)], M, fifths=-3)
    assert "<accidental>" not in xml
    # but the sounding alter is still present
    assert "<alter>-1</alter>" in xml
