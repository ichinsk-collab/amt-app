"""Command-line entry point: transcribe an audio file to MIDI."""

from __future__ import annotations

import argparse
from pathlib import Path

from .f0 import FMAX, FMIN, HOP_LENGTH
from .meter import Meter, MeterError
from .midi import notes_to_midi, quantized_notes_to_midi
from .pipeline import transcribe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="amt-app",
        description="Monophonic automatic music transcription (audio -> MIDI).",
    )
    parser.add_argument("input", type=Path, help="input audio file (wav/flac/ogg/mp3)")
    parser.add_argument("-o", "--output", type=Path, help="output .mid path")
    parser.add_argument("--fmin", type=float, default=FMIN)
    parser.add_argument("--fmax", type=float, default=FMAX)
    parser.add_argument("--hop-length", type=int, default=HOP_LENGTH)
    parser.add_argument("--min-duration", type=float, default=0.05)
    parser.add_argument("--min-confidence", type=float, default=0.3)
    # Rhythm quantisation inputs. Without --bpm the output is unquantised
    # (legacy behaviour).
    parser.add_argument("--bpm", type=float, default=None,
                        help="quarter-note BPM; enables rhythm quantisation")
    parser.add_argument("--time-signature", default="4/4",
                        help="time signature, e.g. 4/4 (used only with --bpm)")
    parser.add_argument("--start-beat", type=float, default=0.0,
                        help="onset of bar 1 in beats (anacrusis; used with --bpm)")
    parser.add_argument("--subdivisions", type=int, default=4,
                        help="grid subdivisions per beat (4 = 16th-note grid)")
    args = parser.parse_args(argv)

    meter: Meter | None = None
    if args.bpm is not None:
        try:
            num, den = Meter.parse_time_signature(args.time_signature)
            meter = Meter(bpm=args.bpm, time_signature=(num, den),
                          start_beat=args.start_beat, q=args.subdivisions)
        except MeterError as exc:
            parser.error(str(exc))

    result = transcribe(
        args.input,
        fmin=args.fmin,
        fmax=args.fmax,
        hop_length=args.hop_length,
        min_duration=args.min_duration,
        min_confidence=args.min_confidence,
        meter=meter,
    )

    print(f"{args.input}  ({result.duration:.2f} s, analysed in {result.elapsed:.2f} s)")
    print(f"{len(result.notes)} notes")
    print(f"{'start':>7} {'end':>7} {'dur':>6}  {'pitch':>5} {'name':<5} conf")
    for n in result.notes:
        print(
            f"{n.start:7.3f} {n.end:7.3f} {n.duration:6.3f}  "
            f"{n.pitch:5d} {n.name:<5} {n.confidence:.2f}"
        )

    out = args.output or args.input.with_suffix(".mid")
    out.parent.mkdir(parents=True, exist_ok=True)
    if meter is not None and result.quantized is not None:
        quantized_notes_to_midi(result.quantized, meter).save(out)
        print(f"\nquantised at {meter.bpm:g} BPM {meter.time_signature[0]}/"
              f"{meter.time_signature[1]} (t0={result.t0:.3f}s)")
    else:
        notes_to_midi(result.notes).save(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
