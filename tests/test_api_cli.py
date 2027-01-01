"""Tests for the CLI and API meter inputs (phase 4, R4)."""

from __future__ import annotations

import io

import mido
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from amt_app.api import app
from amt_app.cli import main as cli_main
from eval import synth

client = TestClient(app)


def _wav_file(bpm=120.0):
    y, _ = synth.sixteenth_scale(bpm)
    buf = io.BytesIO()
    sf.write(buf, y, synth.SR, format="WAV", subtype="FLOAT")
    buf.seek(0)
    return buf


def test_api_without_bpm_is_unquantised():
    r = client.post("/api/transcribe", files={"file": ("s.wav", _wav_file(), "audio/wav")})
    assert r.status_code == 200
    body = r.json()
    assert "quantized" not in body
    assert body["note_count"] > 0


def test_api_with_bpm_returns_quantised_and_valid_midi():
    r = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", _wav_file(), "audio/wav")},
        params={"bpm": 120.0, "time_signature": "4/4"},
    )
    assert r.status_code == 200
    body = r.json()
    assert "quantized" in body
    assert body["quantized"]["bpm"] == 120.0
    import base64

    data = base64.b64decode(body["midi_base64"])
    assert data[:4] == b"MThd"
    mid = mido.MidiFile(file=io.BytesIO(data))
    tsigs = [(m.numerator, m.denominator)
             for tr in mid.tracks for m in tr if m.type == "time_signature"]
    assert tsigs == [(4, 4)]


def test_api_invalid_time_signature_returns_400():
    r = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", _wav_file(), "audio/wav")},
        params={"bpm": 120.0, "time_signature": "4/3"},  # denom not power of two
    )
    assert r.status_code == 400


def test_api_invalid_bpm_returns_400():
    r = client.post(
        "/api/transcribe",
        files={"file": ("s.wav", _wav_file(), "audio/wav")},
        params={"bpm": 0.0},
    )
    assert r.status_code == 400


def test_cli_with_bpm_writes_midi_with_tempo(tmp_path):
    y, _ = synth.sixteenth_scale(120.0)
    src = tmp_path / "in.wav"
    sf.write(src, y, synth.SR, subtype="FLOAT")
    out = tmp_path / "out.mid"
    rc = cli_main([str(src), "-o", str(out), "--bpm", "120", "--time-signature", "4/4"])
    assert rc == 0
    mid = mido.MidiFile(out)
    tempos = [m.tempo for tr in mid.tracks for m in tr if m.type == "set_tempo"]
    assert round(mido.tempo2bpm(tempos[0])) == 120


def test_cli_invalid_time_signature_exits(tmp_path):
    y, _ = synth.sixteenth_scale(120.0)
    src = tmp_path / "in.wav"
    sf.write(src, y, synth.SR, subtype="FLOAT")
    with pytest.raises(SystemExit):
        cli_main([str(src), "--bpm", "120", "--time-signature", "4/3"])
