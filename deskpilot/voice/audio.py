"""Push-to-talk microphone capture.

Recording starts as soon as we prompt you and stops when you press Enter.
If you type something before pressing Enter, the typed text is used instead
of the audio, so voice mode never locks you out of the keyboard.
"""

from __future__ import annotations

import array
import io
import math
import wave
from dataclasses import dataclass
from typing import Callable, Optional

SAMPLE_RATE = 16_000  # what Whisper models expect; keeps uploads small
SILENCE_RMS = 120  # int16 RMS below this is effectively silence
MIC_BLOCKED_RMS = 1  # macOS feeds pure zeros when microphone access is denied


@dataclass
class Capture:
    typed: str = ""
    wav: Optional[bytes] = None
    seconds: float = 0.0
    rms: float = 0.0


def pcm_to_wav(pcm: bytes, sample_rate: int = SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm)
    return buf.getvalue()


def rms_int16(pcm: bytes) -> float:
    if len(pcm) < 2:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if not samples:
        return 0.0
    return math.sqrt(sum(s * s for s in samples) / len(samples))


class PushToTalkRecorder:
    def __init__(self, sample_rate: int = SAMPLE_RATE, max_seconds: int = 60,
                 input_fn: Callable[[str], str] = input):
        self.sample_rate = sample_rate
        self.max_seconds = max_seconds
        self.input_fn = input_fn

    def capture(self, prompt: str) -> Capture:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as exc:  # OSError: PortAudio missing (non-Mac)
            raise RuntimeError("Voice input needs the 'sounddevice' package with PortAudio. On macOS run: "
                               "pip install sounddevice") from exc

        chunks: list[bytes] = []
        limit = self.sample_rate * 2 * self.max_seconds

        def on_audio(indata, frames, time_info, status):  # runs on PortAudio's thread
            if sum(len(c) for c in chunks) < limit:
                chunks.append(bytes(indata))

        try:
            with sd.RawInputStream(samplerate=self.sample_rate, channels=1, dtype="int16", callback=on_audio):
                typed = self.input_fn(prompt)
        except sd.PortAudioError as exc:
            raise RuntimeError(f"Could not open the microphone: {exc}") from exc

        pcm = b"".join(chunks)
        if typed.strip():
            return Capture(typed=typed.strip())
        return Capture(wav=pcm_to_wav(pcm, self.sample_rate), seconds=len(pcm) / (2 * self.sample_rate),
                       rms=rms_int16(pcm))
