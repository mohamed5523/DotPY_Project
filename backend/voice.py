"""
Speech with Groq:  ASR = Whisper (speech -> text),  TTS = Orpheus (text -> speech).
Arabic replies are spoken with the Arabic Orpheus voice, English with the English one.
"""
import io
import re
import textwrap
import wave
from functools import lru_cache

from groq import Groq

from config import ASR_MODEL, TTS_VOICES

TTS_CHAR_LIMIT = 200   # Orpheus accepts at most 200 characters per request


@lru_cache
def client() -> Groq:
    return Groq()   # reads GROQ_API_KEY from the environment


def transcribe(audio: bytes) -> str:
    """Speech -> text. Whisper detects the language (Arabic or English) by itself."""
    return client().audio.transcriptions.create(file=("question.wav", audio), model=ASR_MODEL).text.strip()


def clean_for_speech(text: str) -> str:
    """Remove citations ([..] or gpt-oss style 【..】), URLs and markdown symbols: speak only the words."""
    text = re.sub(r"\[[^\]]*\]|【[^】]*】|\(?https?://[^\s)]+\)?", "", text)
    text = re.sub(r"[*#`_>|]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def speak(text: str) -> bytes:
    """Text -> one WAV. Long text is split into <=200-char pieces, then the pieces are joined."""
    text = clean_for_speech(text)
    model, voice = TTS_VOICES["ar" if re.search(r"[؀-ۿ]", text) else "en"]
    pieces = [client().audio.speech.create(model=model, voice=voice, input=chunk, response_format="wav").read()
              for chunk in textwrap.wrap(text, TTS_CHAR_LIMIT)]
    return join_wavs(pieces)


def join_wavs(pieces: list[bytes]) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as writer:
        for i, piece in enumerate(pieces):
            with wave.open(io.BytesIO(piece)) as reader:
                if i == 0:   # Orpheus streams its WAV, so the header has no real length: reset it
                    writer.setparams(reader.getparams()._replace(nframes=0))
                writer.writeframes(reader.readframes(reader.getnframes()))
    return out.getvalue()
