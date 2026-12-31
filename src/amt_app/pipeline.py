"""End-to-end transcription pipeline: audio in, note events out."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from .audio import DEFAULT_SR, load_audio
from .f0 import FMAX, FMIN, HOP_LENGTH, estimate_f0
from .notes import Note, f0_to_notes
from .onset import silence_onsets


@dataclass
class TranscriptionResult:
    notes: list[Note]
    duration: float
    sr: int
    elapsed: float

    def to_dict(self) -> dict:
        return {
            "duration": round(self.duration, 3),
            "sample_rate": self.sr,
            "elapsed": round(self.elapsed, 3),
            "note_count": len(self.notes),
            "notes": [n.to_dict() for n in self.notes],
        }


def transcribe(
    source: str | Path | bytes,
    *,
    sr: int = DEFAULT_SR,
    fmin: float = FMIN,
    fmax: float = FMAX,
    hop_length: int = HOP_LENGTH,
    min_duration: float = 0.05,
    min_confidence: float = 0.3,
) -> TranscriptionResult:
    started = time.perf_counter()
    y, sr_out = load_audio(source, sr=sr)
    res = estimate_f0(y, sr_out, fmin=fmin, fmax=fmax, hop_length=hop_length)
    split_times = silence_onsets(y, sr_out)
    notes = f0_to_notes(
        res.f0,
        res.voiced_flag,
        res.voiced_prob,
        res.times,
        min_duration=min_duration,
        min_confidence=min_confidence,
        split_times=split_times,
    )
    return TranscriptionResult(
        notes=notes,
        duration=len(y) / sr_out,
        sr=sr_out,
        elapsed=time.perf_counter() - started,
    )


__all__ = ["Note", "TranscriptionResult", "transcribe"]
