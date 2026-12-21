"""Text-to-speech with the built-in macOS `say` command (free, offline, no key)."""

from __future__ import annotations

import re
import shutil
import subprocess  # nosec B404 - only runs the fixed `say` binary with an argument list
import sys
from typing import Optional


def speakable(text: str, max_chars: Optional[int] = None) -> str:
    """Strip markdown, code and URLs so speech sounds natural."""
    t = re.sub(r"```.*?```", " ", text or "", flags=re.S)
    t = re.sub(r"`([^`]*)`", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)  # [label](url) -> label
    t = re.sub(r"https?://\S+", "a link", t)
    t = re.sub(r"[*_#>|]+", " ", t)
    t = re.sub(r"^\s*[-•]\s+", "", t, flags=re.M)
    t = re.sub(r"\s+", " ", t).strip()
    if max_chars and len(t) > max_chars:
        cut = t[:max_chars]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        t = cut[: end + 1] if end > max_chars // 3 else cut.rsplit(" ", 1)[0] + "..."
    return t


def first_sentence(text: str, max_chars: int = 160) -> str:
    t = speakable(text)
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    return speakable(m.group(1) if m else t, max_chars)


class Speaker:
    """Speaks text; a new utterance interrupts the previous one (like a real assistant)."""

    def __init__(self, voice: Optional[str] = None, rate: int = 200, enabled: bool = True):
        self.voice = voice
        self.rate = rate
        self.available = sys.platform == "darwin" and shutil.which("say") is not None
        self.enabled = enabled and self.available
        self._proc: Optional[subprocess.Popen] = None

    def command(self, text: str) -> list[str]:
        cmd = ["say", "-r", str(self.rate)]
        if self.voice:
            cmd += ["-v", self.voice]
        return cmd + ["--", text]

    def say(self, text: str, wait: bool = False) -> None:
        text = speakable(text)
        if not self.enabled or not text:
            return
        self.stop()
        # No shell; text comes after "--" so it can never be parsed as a `say` option.
        self._proc = subprocess.Popen(self.command(text), stdout=subprocess.DEVNULL,  # nosec B603
                                      stderr=subprocess.DEVNULL)
        if wait:
            self._proc.wait()

    def wait(self) -> None:
        if self._proc is not None:
            self._proc.wait()

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
        self._proc = None
