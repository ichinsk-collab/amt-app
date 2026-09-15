"""HTTP API.

Run with:  uv run uvicorn amt_app.api:app --reload
"""

from __future__ import annotations

import base64
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .audio import UnsupportedAudioError
from .midi import notes_to_midi_bytes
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
) -> dict:
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File too large (limit 20 MB).")
    try:
        result = transcribe(
            raw, min_duration=min_duration, min_confidence=min_confidence
        )
    except UnsupportedAudioError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    payload = result.to_dict()
    payload["filename"] = file.filename
    payload["midi_base64"] = base64.b64encode(notes_to_midi_bytes(result.notes)).decode()
    return payload


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")
