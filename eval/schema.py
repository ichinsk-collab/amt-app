"""Ground-truth and prediction schema for evaluation.

A reference transcription is a list of notes plus the rhythmic context
needed to score quantisation (BPM, time signature, start position). The
on-disk form is JSON so references can be authored and version-controlled
by hand.

JSON layout (one reference file per audio clip)::

    {
      "audio": "scale_120bpm.wav",         # path relative to this file
      "bpm": 120.0,                          # quarter-note BPM, null if unquantised
      "time_signature": [4, 4],              # [numerator, denominator]
      "start_beat": 0.0,                     # onset of bar 1, in beats (anacrusis)
      "q": 4,                                # grid subdivisions per beat
      "notes": [
        {"pitch": 69, "start": 0.0, "duration": 0.25},   # seconds
        ...
      ]
    }

``start``/``duration`` are in seconds. The grid index and grid-length of
each note are derived from (bpm, q, start_beat) at scoring time, so the
reference stays readable in physical time.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RefNote:
    """A reference note event, in seconds."""

    pitch: int
    start: float
    duration: float

    @property
    def end(self) -> float:
        return self.start + self.duration


@dataclass(frozen=True)
class Reference:
    """A full ground-truth transcription for one audio clip."""

    audio: str
    notes: list[RefNote]
    bpm: float | None = None
    time_signature: tuple[int, int] = (4, 4)
    start_beat: float = 0.0
    q: int = 4
    #: Key signature as a circle-of-fifths count (sharps positive, flats
    #: negative). E.g. Eb major = -3, G major / E minor = +1, C major = 0.
    fifths: int = 0
    source_path: Path | None = field(default=None, compare=False)

    @classmethod
    def from_dict(cls, d: dict, source_path: Path | None = None) -> Reference:
        ts = d.get("time_signature", [4, 4])
        return cls(
            audio=d["audio"],
            notes=[RefNote(int(n["pitch"]), float(n["start"]), float(n["duration"]))
                   for n in d["notes"]],
            bpm=(float(d["bpm"]) if d.get("bpm") is not None else None),
            time_signature=(int(ts[0]), int(ts[1])),
            start_beat=float(d.get("start_beat", 0.0)),
            q=int(d.get("q", 4)),
            fifths=int(d.get("fifths", 0)),
            source_path=source_path,
        )

    @classmethod
    def load(cls, path: str | Path) -> Reference:
        path = Path(path)
        with path.open(encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh), source_path=path)

    def to_dict(self) -> dict:
        return {
            "audio": self.audio,
            "bpm": self.bpm,
            "time_signature": list(self.time_signature),
            "start_beat": self.start_beat,
            "q": self.q,
            "fifths": self.fifths,
            "notes": [
                {"pitch": n.pitch, "start": round(n.start, 6),
                 "duration": round(n.duration, 6)}
                for n in self.notes
            ],
        }
