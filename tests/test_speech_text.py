"""Tests for backend/voice.py: cleaning text before it is read aloud, and joining WAV pieces.

No real call to Groq happens here: we only test the plain Python helpers.
"""

import io
import wave

import pytest

# Skip this file if the `groq` library is not installed
voice = pytest.importorskip("voice")


def make_wav(n_frames: int) -> bytes:
    """Build a short silent WAV file in memory."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(24000)
        w.writeframes(b"\x00\x00" * n_frames)
    return buffer.getvalue()


def count_frames(wav_bytes: bytes) -> int:
    with wave.open(io.BytesIO(wav_bytes)) as r:
        return r.getnframes()


def test_markdown_symbols_are_removed():
    assert voice.clean_for_speech("**RAG** is #1") == "RAG is 1"


def test_citations_are_removed():
    text = "LSTM has 3 gates [Session_01_Presentation.pptx p.14]."
    assert voice.clean_for_speech(text) == "LSTM has 3 gates ."


def test_links_are_removed():
    assert "http" not in voice.clean_for_speech("Read more at https://example.com")


def test_join_wavs_keeps_all_the_audio():
    joined = voice.join_wavs([make_wav(100), make_wav(50)])
    assert count_frames(joined) == 150
