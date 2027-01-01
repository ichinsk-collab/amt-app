"""HTTP API.

Run with:  uv run uvicorn amt_app.api:app --reload
"""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .audio import UnsupportedAudioError
from .meter import Meter, MeterError
from .midi import notes_to_midi_bytes, quantized_notes_to_midi_bytes
from .pipeline import transcribe

#: Uploads are read fully into memory before decoding, so cap the size.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

WEB_DIR = Path(__file__).resolve().parents[2] / "web"

app = FastAPI(
    title="AMT app",
    description="Monophonic automatic music transcription: audio in, notes and MIDI out.",
    version="0.1.0",
)


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/api/transcribe")
async def api_transcribe(
    file: UploadFile = File(...),
    min_duration: float = 0.05,
    min_confidence: float = 0.3,
    bpm: float | None = None,
    time_signature: str = "4/4",
    start_beat: float = 0.0,
    subdivisions: int = 4,
) -> dict:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit 20 MB).")

    # Build the Meter only when a BPM is supplied; otherwise stay unquantised.
    meter: Meter | None = None
    if bpm is not None:
        try:
            num, den = Meter.parse_time_signature(time_signature)
            meter = Meter(bpm=bpm, time_signature=(num, den),
                          start_beat=start_beat, q=subdivisions)
        except MeterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    try:
        result = transcribe(
            raw, min_duration=min_duration, min_confidence=min_confidence, meter=meter
        )
    except UnsupportedAudioError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    payload = result.to_dict()
    payload["filename"] = file.filename
    if meter is not None and result.quantized is not None:
        midi = quantized_notes_to_midi_bytes(result.quantized, meter)
    else:
        midi = notes_to_midi_bytes(result.notes)
    payload["midi_base64"] = base64.b64encode(midi).decode()
    return payload


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
