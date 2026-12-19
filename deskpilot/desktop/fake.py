"""In-memory desktop used by tests and ``--dry-run`` on non-Mac machines.

It draws a simple synthetic screen and records every primitive call, so the
whole agent loop can be exercised without touching a real mouse.
"""

from __future__ import annotations

from PIL import Image, ImageDraw

from .base import Desktop
from .scaling import ScreenGeometry

VALID_KEYS = {
    "command", "ctrl", "option", "shift", "fn", "enter", "tab", "space",
    "backspace", "delete", "esc", "capslock", "up", "down", "left", "right",
    "pageup", "pagedown", "home", "end", "insert", "volumeup", "volumedown",
    "volumemute", *[f"f{i}" for i in range(1, 25)],
    *list("abcdefghijklmnopqrstuvwxyz0123456789`-=[]\\;',./+"),
}


class FakeDesktop(Desktop):
    def __init__(self, physical=(2880, 1800), logical=(1440, 900), max_width=1280, max_height=800):
        self.geometry = ScreenGeometry.build(physical, logical, max_width, max_height)
        self.calls: list[tuple] = []
        self._cursor = (0, 0)
        self.typed = ""

    def capture_physical(self):
        g = self.geometry
        img = Image.new("RGB", (g.physical_w, g.physical_h), (236, 239, 244))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, g.physical_w, 50], fill=(40, 44, 52))
        draw.text((20, 15), "DeskPilot fake desktop", fill=(255, 255, 255))
        draw.text((20, 80), f"typed: {self.typed[-80:]}", fill=(0, 0, 0))
        return img

    def move(self, x, y):
        self._cursor = (x, y)
        self.calls.append(("move", x, y))

    def click(self, x, y, button, clicks):
        self._cursor = (x, y)
        self.calls.append(("click", x, y, button, clicks))

    def mouse_down(self, button="left"):
        self.calls.append(("mouse_down", button))

    def mouse_up(self, button="left"):
        self.calls.append(("mouse_up", button))

    def scroll(self, dx, dy):
        self.calls.append(("scroll", dx, dy))

    def cursor(self):
        return self._cursor

    def key_down(self, key):
        self.calls.append(("key_down", key))

    def key_up(self, key):
        self.calls.append(("key_up", key))

    def hotkey(self, keys):
        self.calls.append(("hotkey", tuple(keys)))

    def type_text(self, text):
        self.typed += text
        self.calls.append(("type", text))

    def is_valid_key(self, key):
        return key in VALID_KEYS
