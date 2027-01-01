"""Render a recording's transcription (and its reference) as staff SVG.

Confirmation/demo tooling: eyeball how close the transcription is and spot
musically impossible spots. Writes SVG files next to eval/data.

Run:  uv run python -m eval.render_score four
"""

from __future__ import annotations

import sys
from pathlib import Path

import soundfile as sf
import verovio

from amt_app.grid import QuantizedNote, quantize_notes
from amt_app.meter import Meter

from .musicxml import quantized_to_musicxml
from .run import _wav_bytes
from .schema import Reference

HERE = Path(__file__).resolve().parent


def _ref_to_quantized(ref: Reference, meter: Meter) -> list[QuantizedNote]:
    from amt_app.notes import Note

    notes = [Note(n.start, n.end, n.pitch, 1.0) for n in ref.notes]
    qn, _ = quantize_notes(notes, meter)
    return qn


def _svg(xml: str, out: Path) -> None:
    tk = verovio.toolkit()
    tk.setOptions({
        "pageWidth": 2200, "scale": 40, "adjustPageHeight": True,
        # Embed the music-font glyphs in the SVG. Without this, verovio emits
        # empty <g class="accid"/> placeholders that reference an external
        # font, so accidentals vanish in browsers and in cairosvg.
        "svgTextEmbedFont": True,
    })
    tk.loadData(xml)
    svg = tk.renderToSVG(1)
    out.write_text(svg, encoding="utf-8")
    # Also write a PNG: verovio SVG uses SMuFL font glyphs that some browsers
    # fail to resolve (accidentals go missing), so a rasterised PNG is the
    # reliable artifact to view.
    try:
        import cairosvg
    except ImportError:
        print("  (png skipped: cairosvg not installed)")
        return
    cairosvg.svg2png(bytestring=svg.encode("utf-8"),
                     write_to=str(out.with_suffix(".png")), output_width=2200)


def main() -> int:
    name = sys.argv[1] if len(sys.argv) > 1 else "example"
    ref_path = HERE / "data" / f"{name}.json"
    ref = Reference.load(ref_path)
    meter = Meter(bpm=ref.bpm, time_signature=ref.time_signature,
                  start_beat=ref.start_beat, q=ref.q)

    y, _sr = sf.read((ref_path.parent / ref.audio).resolve(), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)

    from amt_app.pipeline import transcribe
    result = transcribe(_wav_bytes(y.astype("float32")), meter=meter)

    pred_xml = quantized_to_musicxml(result.quantized, meter, title=f"{name} (app)",
                                     fifths=ref.fifths)
    ref_xml = quantized_to_musicxml(_ref_to_quantized(ref, meter), meter,
                                    title=f"{name} (reference)", fifths=ref.fifths)

    out_pred = HERE / "data" / f"{name}_app.svg"
    out_ref = HERE / "data" / f"{name}_ref.svg"
    _svg(pred_xml, out_pred)
    _svg(ref_xml, out_ref)
    print(f"wrote {out_pred.name} and {out_ref.name}")
    print(f"ref notes={len(ref.notes)} app quantised notes={len(result.quantized)} "
          f"t0={result.t0:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
