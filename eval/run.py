"""Evaluation runner: transcribe, score, and record results.

Two entry points:

  * ``run_synthetic()`` scores the built-in synthetic clips (A1-A5) by
    transcribing them through the real pipeline. Deterministic.
  * ``run_references(dir)`` scores every ``*.json`` reference under a
    directory against its audio file.

Both return a JSON-serialisable dict; the CLI prints a human summary and
can write the dict to a file (e.g. eval/baseline.json, requirements R1.4).
"""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from amt_app.meter import Meter
from amt_app.pipeline import transcribe

from . import synth
from .compare import score
from .schema import Reference

HERE = Path(__file__).resolve().parent


def _wav_bytes(y: np.ndarray, sr: int = synth.SR) -> bytes:
    """Encode a mono waveform as in-memory WAV bytes for the pipeline,
    which accepts a path or raw bytes (not a bare array)."""
    buf = io.BytesIO()
    sf.write(buf, y, sr, format="WAV", subtype="FLOAT")
    return buf.getvalue()


def _synthetic_cases():
    """(name, waveform, Reference) for the acceptance-condition clips."""
    cases = []
    for bpm in (80.0, 100.0, 120.0, 140.0):
        y, ref = synth.sixteenth_scale(bpm)
        cases.append((f"sixteenth_scale_{int(bpm)}bpm", y, ref))
    y, ref = synth.repeated_quarters(120.0, n=4, gap=0.05)
    cases.append(("repeated_quarters_120bpm", y, ref))
    y, ref = synth.long_tone(80.0, vibrato=False)
    cases.append(("long_tone", y, ref))
    y, ref = synth.long_tone(80.0, vibrato=True)
    cases.append(("long_tone_vibrato", y, ref))
    return cases


def run_synthetic() -> dict:
    results = {}
    for name, y, ref in _synthetic_cases():
        result = transcribe(_wav_bytes(y.astype("float32")))
        scores = score(result.notes, ref)
        results[name] = scores.to_dict()
    return {"synthetic": results}


def run_references(data_dir: str | Path) -> dict:
    data_dir = Path(data_dir)
    results = {}
    for ref_path in sorted(data_dir.glob("*.json")):
        ref = Reference.load(ref_path)
        audio_path = (ref_path.parent / ref.audio).resolve()
        if not audio_path.exists():
            print(f"  skip {ref_path.name}: audio not found ({ref.audio})")
            continue
        y, _sr = sf.read(audio_path, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        # Quantise when the reference carries a BPM, so the exact-match rate
        # is computed on the app's own quantisation, not just the scorer's.
        meter = (
            Meter(bpm=ref.bpm, time_signature=ref.time_signature,
                  start_beat=ref.start_beat, q=ref.q)
            if ref.bpm is not None else None
        )
        result = transcribe(_wav_bytes(y), meter=meter)
        scores = score(result.notes, ref)
        results[ref_path.stem] = scores.to_dict()
    return {"references": results}


def _print_summary(payload: dict) -> None:
    for group, items in payload.items():
        print(f"[{group}]")
        for name, d in items.items():
            on = d["onset"]
            nt = d["note"]
            em = "n/a" if d["exact_match_rate"] is None else f"{d['exact_match_rate']:.3f}"
            print(f"  {name:28s} onset_F1={on['f1']:.3f} note_F1={nt['f1']:.3f} "
                  f"exact={em} (ref={d['n_ref']} pred={d['n_pred']})")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="amt-eval", description="Score transcription.")
    parser.add_argument("--data", type=Path, default=None,
                        help="directory of *.json references (with audio)")
    parser.add_argument("--synthetic", action="store_true",
                        help="score the built-in synthetic clips")
    parser.add_argument("-o", "--output", type=Path, default=None,
                        help="write the full results as JSON to this path")
    args = parser.parse_args(argv)

    payload: dict = {}
    if args.synthetic or args.data is None:
        payload.update(run_synthetic())
    if args.data is not None:
        payload.update(run_references(args.data))

    _print_summary(payload)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"\nwrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
