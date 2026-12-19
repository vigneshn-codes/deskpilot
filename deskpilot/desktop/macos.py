"""Real macOS desktop backend (pyautogui for input, mss for fast capture)."""

from __future__ import annotations

import sys
import time

from PIL import Image

from .base import Desktop
from .scaling import DEFAULT_MAX_HEIGHT, DEFAULT_MAX_WIDTH, ScreenGeometry

# Characters pyautogui can type directly. Anything else (emoji, accents, CJK)
# goes through the clipboard, which is far more reliable on macOS.
_ASCII_TYPABLE = set(chr(c) for c in range(32, 127)) | {"\n", "\t"}


class MacDesktop(Desktop):
    def __init__(self, max_width: int = DEFAULT_MAX_WIDTH,
                 max_height: int = DEFAULT_MAX_HEIGHT,
                 scroll_multiplier: int = 3, type_interval: float = 0.008):
        if sys.platform != "darwin":
            raise RuntimeError(
                "MacDesktop only runs on macOS. Use --dry-run elsewhere, or "
                "contribute a backend for your OS (see CONTRIBUTING.md).")
        import mss
        import pyautogui

        self._pg = pyautogui
        # Moving the mouse into any screen corner raises FailSafeException:
        # the built-in emergency stop. Never turn this off.
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.05
        self._sct = mss.mss()
        mon = self._sct.monitors[1]  # primary display
        shot = self._sct.grab(mon)
        logical = pyautogui.size()
        self.geometry = ScreenGeometry.build(
            physical=(shot.width, shot.height),
            logical=(logical.width, logical.height),
            max_width=max_width, max_height=max_height)
        self._monitor = mon
        self.scroll_multiplier = scroll_multiplier
        self.type_interval = type_interval

    # capture
    def capture_physical(self) -> Image.Image:
        shot = self._sct.grab(self._monitor)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")

    # mouse
    def move(self, x, y):
        self._pg.moveTo(x, y, duration=0.15)

    def click(self, x, y, button, clicks):
        self._pg.click(x=x, y=y, button=button, clicks=clicks, interval=0.08)

    def mouse_down(self, button="left"):
        self._pg.mouseDown(button=button)

    def mouse_up(self, button="left"):
        self._pg.mouseUp(button=button)

    def scroll(self, dx, dy):
        # pyautogui: positive = up / right. Ours: positive dy = down.
        if dy:
            self._pg.scroll(-dy * self.scroll_multiplier)
        if dx:
            self._pg.hscroll(dx * self.scroll_multiplier)

    def cursor(self):
        p = self._pg.position()
        return int(p.x), int(p.y)

    # keyboard
    def key_down(self, key):
        self._pg.keyDown(key)

    def key_up(self, key):
        self._pg.keyUp(key)

    def hotkey(self, keys):
        self._pg.hotkey(*keys, interval=0.03)

    def is_valid_key(self, key):
        return key in self._pg.KEYBOARD_KEYS

    def type_text(self, text):
        if all(ch in _ASCII_TYPABLE for ch in text):
            self._pg.write(text, interval=self.type_interval)
            return
        self._paste(text)

    def _paste(self, text: str) -> None:
        import pyperclip

        try:
            previous = pyperclip.paste()
        except Exception:
            previous = None
        pyperclip.copy(text)
        time.sleep(0.05)
        self._pg.hotkey("command", "v", interval=0.03)
        time.sleep(0.15)
        if previous is not None:
            pyperclip.copy(previous)  # restore the user's clipboard
