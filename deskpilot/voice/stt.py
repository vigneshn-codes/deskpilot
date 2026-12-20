"""Speech-to-text: Groq Whisper (fast, free tier) or local Whisper on Apple Silicon."""

from __future__ import annotations

import os
import tempfile
from typing import Any, Optional, Protocol

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_DEFAULT_MODEL = "whisper-large-v3-turbo"
LOCAL_DEFAULT_MODEL = "mlx-community/whisper-large-v3-turbo"
# Whisper sometimes "hears" these in near-silence; treat them as nothing said.
HALLUCINATIONS = {"", "you", "thank you", "thank you.", "thanks for watching!", "thanks for watching.", "bye.", "."}


class Transcriber(Protocol):
    name: str

    def transcribe(self, wav: bytes) -> str: ...


def clean_transcript(text: str) -> str:
    text = (text or "").strip()
    return "" if text.lower() in HALLUCINATIONS else text


class GroqWhisper:
    name = "groq"

    def __init__(self, model: Optional[str] = None, language: Optional[str] = None,
                 api_key: Optional[str] = None, client: Any = None):
        self.model = model or GROQ_DEFAULT_MODEL
        self.language = language or None
        if client is None:
            import openai

            key = api_key or os.environ.get("GROQ_API_KEY")
            if not key:
                raise ValueError("Voice input uses Groq Whisper: set GROQ_API_KEY in .env "
                                 "(or DESKPILOT_STT=local for offline Whisper)")
            client = openai.OpenAI(api_key=key, base_url=GROQ_BASE_URL + "/", max_retries=2, timeout=60)
        self.client = client

    def transcribe(self, wav: bytes) -> str:
        import openai

        kwargs: dict[str, Any] = dict(model=self.model, file=("speech.wav", wav, "audio/wav"), temperature=0)
        if self.language:
            kwargs["language"] = self.language
        try:
            resp = self.client.audio.transcriptions.create(**kwargs)
        except openai.APIStatusError as exc:
            raise RuntimeError(f"Groq transcription failed (HTTP {exc.status_code}): {exc}") from exc
        except openai.APIConnectionError as exc:
            raise RuntimeError(f"Cannot reach Groq for transcription: {exc}") from exc
        return clean_transcript(getattr(resp, "text", resp if isinstance(resp, str) else ""))


class LocalWhisper:
    """Offline Whisper via mlx-whisper (Apple Silicon). Downloads the model on first use."""

    name = "local"

    def __init__(self, model: Optional[str] = None, language: Optional[str] = None):
        try:
            import mlx_whisper  # noqa: F401
        except ImportError as exc:
            raise ValueError("Local speech-to-text needs mlx-whisper: pip install -e '.[voice-local]'") from exc
        self.model = model or LOCAL_DEFAULT_MODEL
        self.language = language or None

    def transcribe(self, wav: bytes) -> str:
        import mlx_whisper

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            f.write(wav)
            path = f.name
        try:
            kwargs: dict[str, Any] = {"path_or_hf_repo": self.model}
            if self.language:
                kwargs["language"] = self.language
            return clean_transcript(mlx_whisper.transcribe(path, **kwargs).get("text", ""))
        finally:
            os.unlink(path)


def create_transcriber(kind: str = "groq", model: Optional[str] = None, language: Optional[str] = None) -> Transcriber:
    kind = (kind or "groq").lower()
    if kind == "groq":
        return GroqWhisper(model=model, language=language)
    if kind == "local":
        return LocalWhisper(model=model, language=language)
    raise ValueError(f"unknown speech-to-text engine: {kind} (use 'groq' or 'local')")
