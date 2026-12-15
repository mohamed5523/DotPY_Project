"""Voice tests: text cleaning, Arabic/English voice choice and WAV joining (Groq is mocked)."""
import io
import wave
from unittest.mock import MagicMock

import voice


def make_wav(n_frames: int) -> bytes:
    """A WAV like Orpheus sends it: streamed, so the header says 'unknown length' (0xFFFFFFFF)."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
        w.writeframes(b"\x00\x00" * n_frames)
    data = buf.getvalue()
    return data[:4] + b"\xff" * 4 + data[8:40] + b"\xff" * 4 + data[44:]

def frames(wav_bytes: bytes) -> int:
    with wave.open(io.BytesIO(wav_bytes)) as r:
        return r.getnframes()


def test_clean_for_speech_drops_citations_urls_and_markdown():
    text = "**LSTM** has 3 gates [Session_01_Presentation.pptx p.14]. GRU has 2【Session_01_Task.pdf p.1】. See (https://x.com/a)."
    assert voice.clean_for_speech(text) == "LSTM has 3 gates . GRU has 2. See ."

def test_join_wavs_keeps_all_audio():
    assert frames(voice.join_wavs([make_wav(100), make_wav(50)])) == 150

def test_speak_splits_long_text_and_picks_arabic_voice(monkeypatch):
    fake = MagicMock()
    fake.audio.speech.create.return_value.read.return_value = make_wav(10)
    monkeypatch.setattr(voice, "client", lambda: fake)

    audio = voice.speak("الـ RAG بيجيب المعلومة من الملفات الأول وبعدين يجاوب. " * 8)   # ~430 chars

    calls = fake.audio.speech.create.call_args_list
    assert len(calls) == 3                                       # 3 pieces of <= 200 chars
    assert all(len(c.kwargs["input"]) <= 200 for c in calls)
    assert calls[0].kwargs["model"] == "canopylabs/orpheus-arabic-saudi"
    assert frames(audio) == 30
