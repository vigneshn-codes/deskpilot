"""Provider-neutral action model.

Every provider (Claude, OpenAI) translates its own tool-call format into these
``Action`` objects. The agent loop, the safety layer, the recorder and the
desktop backend only ever see ``Action`` - which is what keeps providers
swappable.

All coordinates on an ``Action`` are in *model space*: the pixel grid of the
(possibly downscaled) screenshot the model was shown. The desktop backend maps
them to real screen points.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Optional


class Kind(str, Enum):
    SCREENSHOT = "screenshot"
    ZOOM = "zoom"
    CLICK = "click"  # button + clicks (1/2/3) + optional modifiers
    MOUSE_MOVE = "mouse_move"
    MOUSE_DOWN = "mouse_down"
    MOUSE_UP = "mouse_up"
    DRAG = "drag"
    SCROLL = "scroll"
    TYPE = "type"
    KEY = "key"  # a key combo, e.g. ["command", "s"]
    HOLD_KEY = "hold_key"
    WAIT = "wait"
    CURSOR_POSITION = "cursor_position"
    ASK_USER = "ask_user"  # agent wants a human answer / approval


@dataclass
class Action:
    kind: Kind
    x: Optional[int] = None
    y: Optional[int] = None
    button: str = "left"  # left | right | middle
    clicks: int = 1
    modifiers: list[str] = field(default_factory=list)  # normalized key names
    keys: list[str] = field(default_factory=list)  # normalized key names for KEY/HOLD_KEY
    text: Optional[str] = None
    repeat: int = 1
    scroll_dx: int = 0  # wheel "clicks"; +right / -left
    scroll_dy: int = 0  # wheel "clicks"; +down / -up
    path: list[tuple[int, int]] = field(default_factory=list)  # for DRAG
    duration: float = 0.0  # seconds, for WAIT / HOLD_KEY
    region: Optional[tuple[int, int, int, int]] = None  # for ZOOM (x0, y0, x1, y1)

    def describe(self) -> str:
        """Short human-readable summary, used in logs, prompts and reports."""
        k = self.kind
        mods = "+".join(self.modifiers)
        mods = f"{mods}+" if mods else ""
        if k == Kind.CLICK:
            name = {1: "click", 2: "double-click", 3: "triple-click"}.get(self.clicks, f"{self.clicks}x-click")
            btn = "" if self.button == "left" else f"{self.button} "
            return f"{mods}{btn}{name} at ({self.x}, {self.y})"
        if k == Kind.TYPE:
            preview = (self.text or "")
            preview = preview if len(preview) <= 60 else preview[:57] + "..."
            return f"type {preview!r}"
        if k == Kind.KEY:
            rep = f" x{self.repeat}" if self.repeat > 1 else ""
            return f"press {'+'.join(self.keys)}{rep}"
        if k == Kind.HOLD_KEY:
            return f"hold {'+'.join(self.keys)} for {self.duration:g}s"
        if k == Kind.SCROLL:
            parts = []
            if self.scroll_dy:
                parts.append(f"{'down' if self.scroll_dy > 0 else 'up'} {abs(self.scroll_dy)}")
            if self.scroll_dx:
                parts.append(f"{'right' if self.scroll_dx > 0 else 'left'} {abs(self.scroll_dx)}")
            where = f" at ({self.x}, {self.y})" if self.x is not None else ""
            return f"{mods}scroll {' '.join(parts) or '0'}{where}"
        if k == Kind.DRAG:
            pts = " -> ".join(f"({x}, {y})" for x, y in self.path)
            return f"{mods}drag {pts}"
        if k == Kind.MOUSE_MOVE:
            return f"move mouse to ({self.x}, {self.y})"
        if k == Kind.WAIT:
            return f"wait {self.duration:g}s"
        if k == Kind.ZOOM:
            return f"zoom into {self.region}"
        if k == Kind.ASK_USER:
            return f"ask user: {self.text}"
        return k.value.replace("_", " ")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return {key: v for key, v in d.items() if v not in (None, [], 0, 0.0, "") or key == "kind"}


@dataclass
class ActionResult:
    """What happened when an action ran. Fed back to the model."""

    ok: bool = True
    text: Optional[str] = None  # e.g. cursor position, user's answer, error message
    image_png: Optional[bytes] = None  # screenshot / zoom image (model space)

    @classmethod
    def error(cls, message: str) -> "ActionResult":
        return cls(ok=False, text=message)
