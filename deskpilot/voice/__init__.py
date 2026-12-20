"""Voice mode: speak tasks and answers, hear progress and questions."""

from __future__ import annotations

import re
from typing import Callable, Optional

from .audio import MIC_BLOCKED_RMS, SILENCE_RMS, Capture, PushToTalkRecorder
from .stt import Transcriber, create_transcriber
from .tts import Speaker, first_sentence, speakable

__all__ = ["VoiceIO", "VoiceApprover", "parse_yes_no", "is_stop_command", "Speaker", "PushToTalkRecorder",
           "create_transcriber", "first_sentence", "speakable"]

LISTEN_PROMPT = "  🎤 Listening... speak, then press Enter (or type instead and press Enter): "

_NO = ["no", "nope", "nah", "don't", "dont", "do not", "stop", "cancel", "deny", "denied", "never",
       "wait", "hold on", "not", "negative", "abort", "illa", "venda", "nahi", "mat"]
_YES = ["yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go ahead", "proceed", "approve", "approved",
        "confirm", "confirmed", "do it", "correct", "affirmative", "please do", "haan", "ha", "aamaa", "sari"]
_STOP = ["stop", "exit", "quit", "goodbye", "good bye", "bye", "that's all", "thats all", "nothing",
         "no more", "i'm done", "im done", "we're done", "close deskpilot"]


def _norm(text: str) -> str:
    return " " + re.sub(r"[^a-z' ]+", " ", (text or "").lower()).strip() + " "


def _has(norm: str, phrases: list[str]) -> bool:
    return any(f" {p} " in norm for p in phrases)


def parse_yes_no(text: str) -> Optional[bool]:
    """True / False / None (unclear). A 'no' anywhere wins: "yes, no wait" is a no."""
    n = _norm(text)
    if _has(n, _NO):
        return False
    if _has(n, _YES):
        return True
    return None


def is_stop_command(text: str) -> bool:
    n = _norm(text)
    return len(n.split()) <= 5 and _has(n, _STOP)


class VoiceIO:
    """Microphone -> text, with clear errors for blocked mics and silence."""

    def __init__(self, recorder: PushToTalkRecorder, transcriber: Transcriber,
                 echo: Callable[[str], None] = print, focus=None):
        self.recorder = recorder
        self.transcriber = transcriber
        self.echo = echo
        self.focus = focus  # FocusManager: terminal to the front while listening

    def listen(self, prompt: str = LISTEN_PROMPT, attempts: int = 2) -> str:
        for _ in range(max(1, attempts)):
            if self.focus is not None:
                with self.focus.terminal_in_front():
                    cap: Capture = self.recorder.capture(prompt)
            else:
                cap = self.recorder.capture(prompt)
            if cap.typed:
                return cap.typed
            if cap.seconds > 0.3 and cap.rms < MIC_BLOCKED_RMS:
                raise RuntimeError(
                    "The microphone is sending silence - macOS has probably blocked it. Open System Settings > "
                    "Privacy & Security > Microphone, enable your terminal app, then restart the terminal.")
            if cap.seconds < 0.3 or cap.rms < SILENCE_RMS:
                self.echo("  (didn't hear anything - try again, a bit louder)")
                continue
            text = self.transcriber.transcribe(cap.wav or b"")
            if text:
                self.echo(f'  🗣  You said: "{text}"')
                return text
            self.echo("  (couldn't make that out - try again)")
        return ""


class VoiceApprover:
    """Answers DeskPilot's questions and approvals by voice (typing always works too)."""

    def __init__(self, io: VoiceIO, speaker: Speaker, echo: Callable[[str], None] = print):
        self.io = io
        self.speaker = speaker
        self.echo = echo

    def confirm(self, prompt: str) -> bool:
        self.echo(f"\n  ⚠️  Approval needed: {prompt}")
        self.speaker.say(f"Approval needed. {prompt}. Say yes or no.", wait=True)
        for _ in range(2):
            answer = self.io.listen("  🎤 Say yes or no, then press Enter (or type y/n): ")
            verdict = parse_yes_no(answer) if answer.strip().lower() not in ("y", "n") else answer.strip().lower() == "y"
            if verdict is None:
                self.speaker.say("Sorry, I didn't catch a yes or a no.", wait=True)
                continue
            msg = "Okay, approved." if verdict else "Okay, I won't do that."
            self.echo(f"  {'✅' if verdict else '🚫'} {msg}")
            self.speaker.say(msg)
            return verdict
        self.echo("  🚫 No clear answer - treating it as a no.")
        self.speaker.say("No clear answer, so I won't do it.")
        return False

    def ask(self, question: str) -> str:
        self.echo(f"\n  ❓ DeskPilot asks: {question}")
        self.speaker.say(question, wait=True)
        return self.io.listen() or "(no answer)"
