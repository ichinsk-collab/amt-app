"""Minimal MusicXML export for quantised notes (confirmation/demo tooling).

This lives in eval/ on purpose: it is a throwaway helper to eyeball the
transcription as a staff, not part of the app. It converts a list of
QuantizedNote (grid indices) plus a Meter into MusicXML, filling rests so
every measure is complete, then verovio renders it to SVG.

Only the subset of MusicXML needed for a single monophonic part is
emitted. Durations are whole numbers of grid steps; note/rest values that
are not a single power-of-two figure are split and tied.
"""

from __future__ import annotations

from collections.abc import Sequence
from xml.sax.saxutils import escape

from amt_app.grid import QuantizedNote
from amt_app.meter import Meter

# MusicXML "divisions" = grid steps per quarter note. With q=4 one quarter
# note is 4 grid steps, so divisions = q.

# Black-key spelling. For each pitch class 0..11, (step, alter) when the key
# signature favours sharps vs flats. White keys are identical either way.
_SHARP_SPELL = [
    ("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0),
    ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0),
]
_FLAT_SPELL = [
    ("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0),
    ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0),
]

# Power-of-two note figures in grid steps (q=4): 16th=1, 8th=2, quarter=4, ...
_TYPE_BY_STEPS = {
    1: "16th", 2: "eighth", 4: "quarter", 8: "half", 16: "whole",
}


#: Which step/alter pairs the key signature already implies, so we do not
#: print a redundant accidental on them. Keyed by fifths count.
_KEY_ALTERS = {
    # flats: Bb, Eb, Ab, Db, Gb, Cb, Fb  (order of flats: B E A D G C F)
    -1: {("B", -1)},
    -2: {("B", -1), ("E", -1)},
    -3: {("B", -1), ("E", -1), ("A", -1)},
    -4: {("B", -1), ("E", -1), ("A", -1), ("D", -1)},
    # sharps: F#, C#, G#, D#, A#, E#, B#  (order of sharps: F C G D A E B)
    1: {("F", 1)},
    2: {("F", 1), ("C", 1)},
    3: {("F", 1), ("C", 1), ("G", 1)},
    4: {("F", 1), ("C", 1), ("G", 1), ("D", 1)},
    0: set(),
}

_ACCID_NAME = {-2: "flat-flat", -1: "flat", 0: "natural", 1: "sharp", 2: "double-sharp"}


def _spell(midi: int, fifths: int) -> tuple[str, int, int]:
    """Return (step, alter, octave) for a MIDI number, spelled to match the
    key signature. Flat keys (fifths < 0) spell black keys as flats; sharp
    or neutral keys spell them as sharps."""
    pc = midi % 12
    step, alter = (_FLAT_SPELL if fifths < 0 else _SHARP_SPELL)[pc]
    octave = midi // 12 - 1
    return step, alter, octave


def _pitch_xml(midi: int, fifths: int) -> str:
    step, alter, octave = _spell(midi, fifths)
    alter_xml = f"<alter>{alter}</alter>" if alter else ""
    # <alter> sets the sounding pitch; the *printed* accidental needs a
    # separate <accidental> element, otherwise verovio leaves the accidental
    # placeholder empty and the sign is not drawn. Only print an accidental
    # when the key signature does not already imply this step/alter: a note
    # that is altered but covered by the key prints nothing; a natural that
    # cancels a key accidental prints a natural sign.
    key_alters = _KEY_ALTERS.get(fifths, set())
    key_alter_for_step = {s: a for (s, a) in key_alters}
    implied = key_alter_for_step.get(step, 0)
    accidental = ""
    if alter != implied:
        accidental = f"<accidental>{_ACCID_NAME[alter]}</accidental>"
    pitch = f"<pitch><step>{step}</step>{alter_xml}<octave>{octave}</octave></pitch>"
    return pitch, accidental


def _decompose(steps: int) -> list[int]:
    """Greedy split of a length (in grid steps) into power-of-two figures."""
    figures = sorted(_TYPE_BY_STEPS, reverse=True)
    out: list[int] = []
    remaining = steps
    for f in figures:
        while remaining >= f:
            out.append(f)
            remaining -= f
    return out or [1]


def _note_xml(midi: int | None, steps: int, fifths: int, *,
              tie_from=False, tie_to=False) -> str:
    """One note (midi given) or rest (midi None), possibly split+tied."""
    chunks = _decompose(steps)
    parts = []
    for idx, figure in enumerate(chunks):
        first, last = idx == 0, idx == len(chunks) - 1
        ties = ""
        notations = []
        if midi is not None:
            if tie_from or not first:
                ties += '<tie type="stop"/>'
                notations.append('<tied type="stop"/>')
            if tie_to or not last:
                ties += '<tie type="start"/>'
                notations.append('<tied type="start"/>')
        if midi is None:
            body, accidental = "<rest/>", ""
        else:
            body, accidental = _pitch_xml(midi, fifths)
        note_type = _TYPE_BY_STEPS.get(figure, "16th")
        notat_xml = (f"<notations>{''.join(notations)}</notations>"
                     if notations else "")
        # MusicXML element order: pitch/rest, duration, tie, type,
        # accidental, notations.
        parts.append(
            f"<note>{body}<duration>{figure}</duration>{ties}"
            f"<type>{note_type}</type>{accidental}{notat_xml}</note>"
        )
    return "".join(parts)


def quantized_to_musicxml(notes: Sequence[QuantizedNote], meter: Meter,
                          *, title: str = "", fifths: int = 0) -> str:
    """Build a single-part MusicXML string from quantised notes.

    Notes are placed by k_start; gaps become rests; each measure holds
    (numerator * q * 4 / denominator) grid steps. ``fifths`` is the key
    signature (circle-of-fifths count) and drives accidental spelling.
    """
    num, den = meter.time_signature
    q = meter.q
    steps_per_measure = num * q * 4 // den

    # Shift so the first event sits at grid 0 of bar 1 using start_beat.
    offset = round(meter.start_beat * q)
    events = sorted(notes, key=lambda n: n.k_start)

    # Build a flat timeline of (k, midi_or_None, length) with rests.
    timeline: list[tuple[int, int | None, int]] = []
    cursor = 0
    for n in events:
        k = n.k_start - (events[0].k_start - offset)
        if k > cursor:
            timeline.append((cursor, None, k - cursor))
        length = max(n.k_length, 1)
        timeline.append((k, n.pitch, length))
        cursor = k + length

    # Split events at measure boundaries, tying across.
    measures: list[list[str]] = [[]]
    pos = 0
    for _, midi, length in timeline:
        remaining = length
        while remaining > 0:
            room = steps_per_measure - (pos % steps_per_measure)
            take = min(room, remaining)
            tie_from = take < length and remaining < length
            tie_to = take < remaining
            measures[-1].append(
                _note_xml(midi, take, fifths, tie_from=tie_from, tie_to=tie_to))
            pos += take
            remaining -= take
            # On crossing a measure boundary, open the next measure.
            if pos % steps_per_measure == 0 and pos // steps_per_measure >= len(measures):
                measures.append([])
    # Drop a trailing empty measure.
    if measures and not measures[-1]:
        measures.pop()

    measure_xml = []
    for i, m in enumerate(measures, start=1):
        attr = ""
        if i == 1:
            attr = (f"<attributes><divisions>{q}</divisions>"
                    f"<key><fifths>{fifths}</fifths></key>"
                    f"<time><beats>{num}</beats><beat-type>{den}</beat-type></time>"
                    f"<clef><sign>G</sign><line>2</line></clef></attributes>")
        measure_xml.append(f'<measure number="{i}">{attr}{"".join(m)}</measure>')

    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 3.1 Partwise//EN" '
        '"http://www.musicxml.org/dtds/partwise.dtd">'
        '<score-partwise version="3.1">'
        f'<work><work-title>{escape(title)}</work-title></work>'
        '<part-list><score-part id="P1"><part-name>Trumpet</part-name></score-part></part-list>'
        f'<part id="P1">{"".join(measure_xml)}</part>'
        '</score-partwise>'
    )
