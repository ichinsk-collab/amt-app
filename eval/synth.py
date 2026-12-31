"""Synthetic test-signal generation with exact ground truth.

Each generator returns (waveform, Reference). Because the signal is
synthesised from the score, the ground truth is known exactly, which is
what lets the acceptance tests (A1-A5) stay deterministic.

The tone is a few harmonics with a short raised-cosine attack/release so
that onset detection has something to find and note edges are not step
discontinuities. Nothing here is tuned to a particular recording.
"""

from __future__ import annotations

import numpy as np

from .schema import Reference, RefNote

SR = 22050


def _midi_to_hz(p: float) -> float:
    return 440.0 * 2.0 ** ((p - 69) / 12.0)


def _tone(pitch: int, dur: float, sr: int, *, amp: float = 0.5,
          vibrato_cents: float = 0.0, vibrato_hz: float = 5.0) -> np.ndarray:
    """One note: fundamental + a couple of harmonics, with an envelope."""
    n = round(dur * sr)
    t = np.arange(n) / sr
    f0 = _midi_to_hz(pitch)
    if vibrato_cents > 0.0:
        # Frequency modulation in cents -> multiplicative factor on f0.
        depth = 2.0 ** (vibrato_cents / 1200.0) - 1.0
        f = f0 * (1.0 + depth * np.sin(2 * np.pi * vibrato_hz * t))
        phase = 2 * np.pi * np.cumsum(f) / sr
    else:
        phase = 2 * np.pi * f0 * t
    sig = (np.sin(phase)
           + 0.4 * np.sin(2 * phase)
           + 0.2 * np.sin(3 * phase))
    # Raised-cosine attack/release (~5 ms each), clipped to note length.
    edge = min(int(0.005 * sr), n // 2)
    env = np.ones(n)
    if edge > 0:
        ramp = 0.5 * (1 - np.cos(np.linspace(0, np.pi, edge)))
        env[:edge] = ramp
        env[-edge:] = ramp[::-1]
    return (amp * env * sig).astype(np.float32)


def _assemble(events: list[tuple[int | None, float]], sr: int,
              *, lead_silence: float = 0.0, **tone_kw) -> np.ndarray:
    """Concatenate (pitch|None=rest, duration_seconds) events into a signal."""
    parts = [np.zeros(round(lead_silence * sr), dtype=np.float32)]
    for pitch, dur in events:
        if pitch is None:
            parts.append(np.zeros(round(dur * sr), dtype=np.float32))
        else:
            parts.append(_tone(pitch, dur, sr, **tone_kw))
    return np.concatenate(parts)


def sixteenth_scale(bpm: float, sr: int = SR, *, root: int = 60,
                    n_notes: int = 8) -> tuple[np.ndarray, Reference]:
    """Ascending 16th-note scale at ``bpm`` (acceptance A1).

    Grid: q=4, so a 16th note is one grid step. Notes are back-to-back
    with no rests, starting at t0 = 0 (bar 1, beat 1).
    """
    step = (60.0 / bpm) / 4.0  # one 16th note, seconds
    pitches = [root + i for i in range(n_notes)]
    events = [(p, step) for p in pitches]
    y = _assemble(events, sr)
    notes = [RefNote(p, i * step, step) for i, p in enumerate(pitches)]
    ref = Reference(audio="", notes=notes, bpm=bpm, time_signature=(4, 4),
                    start_beat=0.0, q=4)
    return y, ref


def repeated_quarters(bpm: float = 120.0, sr: int = SR, *, pitch: int = 69,
                      n: int = 4, gap: float = 0.05) -> tuple[np.ndarray, Reference]:
    """``n`` same-pitch quarter notes separated by ``gap`` seconds of silence
    (acceptance A2). Sounding part is shortened by the gap so each note's
    grid onset stays on the beat.
    """
    beat = 60.0 / bpm
    sounding = beat - gap
    events: list[tuple[int | None, float]] = []
    notes: list[RefNote] = []
    for i in range(n):
        events.append((pitch, sounding))
        if i < n - 1:
            events.append((None, gap))
        notes.append(RefNote(pitch, i * beat, sounding))
    y = _assemble(events, sr)
    ref = Reference(audio="", notes=notes, bpm=bpm, time_signature=(4, 4),
                    start_beat=0.0, q=4)
    return y, ref


def long_tone(bpm: float = 80.0, sr: int = SR, *, pitch: int = 67,
              beats: float = 4.0, vibrato: bool = False) -> tuple[np.ndarray, Reference]:
    """A single sustained note, optionally with vibrato (acceptance A5)."""
    beat = 60.0 / bpm
    dur = beats * beat
    y = _assemble([(pitch, dur)], sr,
                  vibrato_cents=(40.0 if vibrato else 0.0))
    ref = Reference(audio="", notes=[RefNote(pitch, 0.0, dur)], bpm=bpm,
                    time_signature=(4, 4), start_beat=0.0, q=4)
    return y, ref
