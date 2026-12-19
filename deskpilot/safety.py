"""Human-in-the-loop safety layer.

Three independent guards protect the user:

1. ``ask_user`` tool - the model is instructed to request approval before any
   irreversible step (sending, buying, deleting, posting...).
2. ``SafetyPolicy`` - a deterministic check that does not trust the model:
   dangerous hotkeys (quit app, move to Trash, empty Trash, log out) and
   dangerous typed shell commands always need a human "yes".
3. Fail-safe - slam the mouse into any screen corner to abort instantly
   (pyautogui FAILSAFE), or press Ctrl+C in the terminal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol

from .actions import Action, Kind


class ConfirmMode(str, Enum):
    ALWAYS = "always"  # confirm every screen-changing action
    RISKY = "risky"  # confirm only risky actions (default)
    NEVER = "never"  # fully autonomous - for sandboxes / VMs only


RISKY_HOTKEYS: dict[frozenset[str], str] = {
    frozenset({"command", "q"}): "quits the frontmost app",
    frozenset({"command", "option", "esc"}): "opens Force Quit",
    frozenset({"command", "backspace"}): "moves the selection to the Trash",
    frozenset({"command", "delete"}): "moves the selection to the Trash",
    frozenset({"command", "option", "backspace"}): "deletes the selection immediately",
    frozenset({"command", "shift", "backspace"}): "empties the Trash",
    frozenset({"command", "option", "shift", "backspace"}): "empties the Trash without asking",
    frozenset({"command", "shift", "q"}): "logs out of macOS",
    frozenset({"command", "option", "shift", "q"}): "logs out of macOS without asking",
    frozenset({"ctrl", "command", "q"}): "locks the screen",
    frozenset({"ctrl", "option", "command", "eject"}): "shuts down the Mac",
}

_DANGEROUS_TEXT = [
    (re.compile(r"\brm\s+-[a-z]*[rf]", re.I), "deletes files (rm -r/-f)"),
    (re.compile(r"\bsudo\b"), "runs a command as administrator (sudo)"),
    (re.compile(r"\bmkfs|diskutil\s+(erase|zero|partition)", re.I), "erases a disk"),
    (re.compile(r"\b(shutdown|reboot|halt)\b", re.I), "shuts down or restarts the Mac"),
    (re.compile(r"curl[^|\n]*\|\s*(ba|z)?sh\b", re.I), "pipes a download straight into a shell"),
    (re.compile(r"\bgit\s+push\b[^\n]*(--force|-f\b)", re.I), "force-pushes git history"),
    (re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"), "is a fork bomb"),
]


@dataclass
class Verdict:
    needs_confirmation: bool
    reason: Optional[str] = None


def _changes_screen(a: Action) -> bool:
    return a.kind not in (Kind.SCREENSHOT, Kind.ZOOM, Kind.CURSOR_POSITION, Kind.WAIT, Kind.ASK_USER)


class SafetyPolicy:
    def __init__(self, mode: ConfirmMode = ConfirmMode.RISKY):
        self.mode = mode

    def check(self, a: Action) -> Verdict:
        if self.mode == ConfirmMode.NEVER or not _changes_screen(a):
            return Verdict(False)
        if self.mode == ConfirmMode.ALWAYS:
            return Verdict(True, "confirm-every-action mode is on")
        reason = risky_reason(a)
        return Verdict(reason is not None, reason)


def risky_reason(a: Action) -> Optional[str]:
    if a.kind == Kind.KEY:
        combo = frozenset(a.keys)
        if combo in RISKY_HOTKEYS:
            return f"{'+'.join(a.keys)} {RISKY_HOTKEYS[combo]}"
    if a.kind == Kind.TYPE and a.text:
        for pattern, why in _DANGEROUS_TEXT:
            if pattern.search(a.text):
                return f"the typed text {why}"
    return None


class Approver(Protocol):
    """How the agent talks to the human. The CLI implements it in the terminal."""

    def confirm(self, prompt: str) -> bool: ...

    def ask(self, question: str) -> str: ...


class AutoApprover:
    """Scripted approver for tests and fully sandboxed runs."""

    def __init__(self, approve: bool = True, answer: str = "Proceed."):
        self.approve = approve
        self.answer = answer
        self.prompts: list[str] = []

    def confirm(self, prompt: str) -> bool:
        self.prompts.append(prompt)
        return self.approve

    def ask(self, question: str) -> str:
        self.prompts.append(question)
        return self.answer
