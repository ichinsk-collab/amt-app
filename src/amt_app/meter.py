"""Rhythmic context: tempo, time signature, and bar start position.

These are user inputs (the app does not estimate tempo or metre). They are
validated here so the quantiser downstream can assume well-formed values.
"""

from __future__ import annotations

from dataclasses import dataclass

#: MIDI/notation time-signature denominators are powers of two.
_VALID_DENOMINATORS = frozenset({1, 2, 4, 8, 16, 32})


class MeterError(ValueError):
    """Raised for an invalid tempo or time signature."""


@dataclass(frozen=True)
class Meter:
    """Rhythmic context for quantisation.

    bpm: quarter-note beats per minute (> 0).
    time_signature: (numerator, denominator), denominator a power of two.
    start_beat: onset of bar 1 relative to the first grid origin, in beats
        (anacrusis). 0.0 means the first note is on beat 1 (default).
    q: grid subdivisions per beat. 4 -> 16th-note grid. Kept as a single
        value here; a per-beat subdivision map is a later (triplet) feature.
    """

    bpm: float
    time_signature: tuple[int, int] = (4, 4)
    start_beat: float = 0.0
    q: int = 4

    def __post_init__(self) -> None:
        if not (self.bpm > 0.0):
            raise MeterError(f"bpm must be positive, got {self.bpm!r}")
        num, den = self.time_signature
        if num <= 0:
            raise MeterError(f"time-signature numerator must be positive, got {num!r}")
        if den not in _VALID_DENOMINATORS:
            raise MeterError(
                f"time-signature denominator must be a power of two "
                f"(1/2/4/8/16/32), got {den!r}"
            )
        if self.q <= 0:
            raise MeterError(f"q (subdivisions per beat) must be positive, got {self.q!r}")

    @property
    def beat_seconds(self) -> float:
        """Length of one quarter-note beat, in seconds (Delta = 60 / bpm)."""
        return 60.0 / self.bpm

    @property
    def grid_seconds(self) -> float:
        """Length of one grid step, in seconds (Delta / q)."""
        return self.beat_seconds / self.q

    @classmethod
    def parse_time_signature(cls, text: str) -> tuple[int, int]:
        """Parse a "N/D" string into (numerator, denominator)."""
        parts = text.split("/")
        if len(parts) != 2:
            raise MeterError(f"time signature must look like '4/4', got {text!r}")
        try:
            num, den = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise MeterError(f"time signature must be integers, got {text!r}") from exc
        return num, den
