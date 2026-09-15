"""MIDI serialisation."""

from __future__ import annotations

from collections.abc import Sequence

import mido

from .notes import Note

TICKS_PER_BEAT = 480
DEFAULT_TEMPO_BPM = 120.0


def notes_to_midi(
    notes: Sequence[Note],
    *,
    bpm: float = DEFAULT_TEMPO_BPM,
    program: int = 56,  # General MIDI 57 "Trumpet" (0-indexed)
    velocity: int = 80,
) -> mido.MidiFile:
    """Render note events as a single-track MIDI file.

    Absolute seconds are converted to ticks with

        ticks = seconds * (TICKS_PER_BEAT * bpm / 60)

    Note-on and note-off events are collected as (tick, message) pairs,
    sorted, and then delta-encoded, because MIDI stores the time *since
    the previous event* rather than an absolute position.
    """
    mid = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm), time=0))
    track.append(mido.Message("program_change", program=program, time=0))

    ticks_per_second = TICKS_PER_BEAT * bpm / 60.0
    events: list[tuple[int, int, int]] = []  # (tick, note_on?, pitch)
    for n in notes:
        events.append((round(n.start * ticks_per_second), 1, n.pitch))
        events.append((round(n.end * ticks_per_second), 0, n.pitch))
    # note_off before note_on at an identical tick, so a repeated pitch
    # does not silence the note that has just started.
    events.sort(key=lambda e: (e[0], e[1]))

    prev = 0
    for tick, is_on, pitch in events:
        delta = tick - prev
        prev = tick
        track.append(
            mido.Message(
                "note_on" if is_on else "note_off",
                note=int(pitch),
                velocity=velocity if is_on else 0,
                time=delta,
            )
        )
    return mid


def notes_to_midi_bytes(notes: Sequence[Note], **kwargs) -> bytes:
    import io

    buf = io.BytesIO()
    notes_to_midi(notes, **kwargs).save(file=buf)
    return buf.getvalue()
