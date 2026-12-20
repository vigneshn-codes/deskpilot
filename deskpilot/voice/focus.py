"""Bring the terminal to the front while listening, then hand focus back.

Push-to-talk uses the Enter key, which only reaches DeskPilot when its terminal
window has keyboard focus - but the agent spends its time in other apps. So
before listening we activate the terminal DeskPilot was started from, and
afterwards re-activate whatever app the agent was working in.
"""

from __future__ import annotations

import sys
import time
from contextlib import contextmanager
from typing import Any, Iterator, Optional

_ACTIVATE_IGNORING_OTHER_APPS = 1 << 1


class FocusManager:
    def __init__(self) -> None:
        self._ws: Any = None
        self.terminal: Any = None
        if sys.platform != "darwin":
            return
        try:
            from AppKit import NSWorkspace  # type: ignore  # pyobjc-framework-Cocoa (pulled in by Quartz)

            self._ws = NSWorkspace.sharedWorkspace()
            self.terminal = self._ws.frontmostApplication()  # DeskPilot was just launched from it
        except Exception:
            self._ws = None

    @property
    def enabled(self) -> bool:
        return self._ws is not None and self.terminal is not None

    def frontmost(self) -> Optional[Any]:
        return self._ws.frontmostApplication() if self.enabled else None

    @contextmanager
    def terminal_in_front(self) -> Iterator[None]:
        if not self.enabled:
            yield
            return
        previous = self.frontmost()
        moved = previous is not None and previous.processIdentifier() != self.terminal.processIdentifier()
        if moved:
            self.terminal.activateWithOptions_(_ACTIVATE_IGNORING_OTHER_APPS)
            time.sleep(0.3)
        try:
            yield
        finally:
            if moved:
                previous.activateWithOptions_(_ACTIVATE_IGNORING_OTHER_APPS)
                time.sleep(0.3)
