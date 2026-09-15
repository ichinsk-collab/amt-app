"""Monophonic automatic music transcription."""

from .notes import Note
from .pipeline import TranscriptionResult, transcribe

__version__ = "0.1.0"
__all__ = ["Note", "TranscriptionResult", "transcribe"]


def main() -> int:
    from .cli import main as _main

    return _main()
