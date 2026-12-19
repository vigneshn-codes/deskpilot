"""Desktop backend interface + the shared executor that runs ``Action``s."""

from __future__ import annotations

import io
import time
from abc import ABC, abstractmethod

from PIL import Image

from ..actions import Action, ActionResult, Kind
from .scaling import ScreenGeometry, fit_size


def png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class Desktop(ABC):
    """Low-level primitives. Coordinates here are *logical screen points*."""

    geometry: ScreenGeometry

    # -- capture ---------------------------------------------------------
    @abstractmethod
    def capture_physical(self) -> Image.Image:
        """Full-resolution screenshot of the primary display."""

    # -- mouse -----------------------------------------------------------
    @abstractmethod
    def move(self, x: int, y: int) -> None: ...

    @abstractmethod
    def click(self, x: int, y: int, button: str, clicks: int) -> None: ...

    @abstractmethod
    def mouse_down(self, button: str = "left") -> None: ...

    @abstractmethod
    def mouse_up(self, button: str = "left") -> None: ...

    @abstractmethod
    def scroll(self, dx: int, dy: int) -> None:
        """dx/dy in wheel clicks; +dy scrolls down, +dx scrolls right."""

    @abstractmethod
    def cursor(self) -> tuple[int, int]: ...

    # -- keyboard --------------------------------------------------------
    @abstractmethod
    def key_down(self, key: str) -> None: ...

    @abstractmethod
    def key_up(self, key: str) -> None: ...

    @abstractmethod
    def hotkey(self, keys: list[str]) -> None: ...

    @abstractmethod
    def type_text(self, text: str) -> None: ...

    @abstractmethod
    def is_valid_key(self, key: str) -> bool: ...

    # -- helpers built on the primitives ---------------------------------
    def screenshot(self) -> Image.Image:
        """Screenshot resized to model space."""
        img = self.capture_physical().convert("RGB")
        g = self.geometry
        return img.resize((g.model_w, g.model_h), Image.LANCZOS)


class Executor:
    """Runs provider-neutral actions on a ``Desktop``.

    Handles model->screen coordinate mapping, modifiers, validation and
    error reporting so that providers stay thin.
    """

    def __init__(self, desktop: Desktop, *, settle_seconds: float = 0.6,
                 drag_seconds: float = 0.4, dry_run: bool = False):
        self.d = desktop
        self.settle = settle_seconds
        self.drag_seconds = drag_seconds
        self.dry_run = dry_run

    @property
    def geometry(self) -> ScreenGeometry:
        return self.d.geometry

    def screenshot_png(self) -> bytes:
        return png_bytes(self.d.screenshot())

    def _point(self, a: Action) -> tuple[int, int]:
        if a.x is None or a.y is None:
            raise ValueError(f"{a.kind.value} needs a coordinate")
        g = self.geometry
        if not g.in_bounds(a.x, a.y):
            raise ValueError(
                f"coordinate ({a.x}, {a.y}) is outside the screenshot "
                f"({g.model_w}x{g.model_h})")
        return g.model_to_logical(a.x, a.y)

    def _check_keys(self, keys: list[str]) -> None:
        bad = [k for k in keys if not self.d.is_valid_key(k)]
        if bad:
            raise ValueError(f"unknown key(s): {', '.join(bad)}")

    def _with_modifiers(self, mods: list[str], fn) -> None:
        self._check_keys(mods)
        held: list[str] = []
        try:
            for m in mods:
                self.d.key_down(m)
                held.append(m)
            fn()
        finally:
            for m in reversed(held):
                self.d.key_up(m)

    def run(self, a: Action) -> ActionResult:
        try:
            return self._run(a)
        except Exception as exc:  # report errors to the model instead of crashing
            if type(exc).__name__ == "FailSafeException":
                raise  # the user slammed the mouse into a corner: stop everything
            return ActionResult.error(f"{a.kind.value} failed: {exc}")

    def _run(self, a: Action) -> ActionResult:
        k = a.kind
        d = self.d

        if k == Kind.SCREENSHOT:
            return ActionResult(image_png=self.screenshot_png())

        if k == Kind.ZOOM:
            if not a.region:
                raise ValueError("zoom needs a region [x0, y0, x1, y1]")
            box = self.geometry.model_to_physical_box(a.region)
            crop = d.capture_physical().convert("RGB").crop(box)
            w, h = fit_size(crop.width, crop.height)
            return ActionResult(image_png=png_bytes(crop.resize((w, h), Image.LANCZOS)))

        if k == Kind.CURSOR_POSITION:
            lx, ly = d.cursor()
            mx, my = self.geometry.logical_to_model(lx, ly)
            return ActionResult(text=f"X={mx},Y={my}")

        if k == Kind.WAIT:
            time.sleep(min(max(a.duration, 0.0), 60.0))
            return ActionResult(text="OK")

        if k == Kind.ASK_USER:
            raise ValueError("ask_user must be handled by the agent loop")

        # Everything below changes the screen.
        if self.dry_run:
            return ActionResult(text=f"OK (dry run: {a.describe()} not executed)")

        if k == Kind.CLICK:
            if a.x is not None:
                pt = self._point(a)
            else:
                pt = d.cursor()
            self._with_modifiers(a.modifiers, lambda: d.click(pt[0], pt[1], a.button, a.clicks))
        elif k == Kind.MOUSE_MOVE:
            x, y = self._point(a)
            d.move(x, y)
        elif k == Kind.MOUSE_DOWN:
            d.mouse_down(a.button)
        elif k == Kind.MOUSE_UP:
            d.mouse_up(a.button)
        elif k == Kind.DRAG:
            if len(a.path) < 2:
                raise ValueError("drag needs at least a start and an end point")
            g = self.geometry
            pts = []
            for x, y in a.path:
                if not g.in_bounds(x, y):
                    raise ValueError(f"drag point ({x}, {y}) is outside the screenshot")
                pts.append(g.model_to_logical(x, y))

            def _drag():
                d.move(*pts[0])
                d.mouse_down("left")
                try:
                    step = self.drag_seconds / max(len(pts) - 1, 1)
                    for p in pts[1:]:
                        time.sleep(step)
                        d.move(*p)
                finally:
                    d.mouse_up("left")
            self._with_modifiers(a.modifiers, _drag)
        elif k == Kind.SCROLL:
            if a.x is not None:
                d.move(*self._point(a))
            self._with_modifiers(a.modifiers, lambda: d.scroll(a.scroll_dx, a.scroll_dy))
        elif k == Kind.TYPE:
            if not a.text:
                raise ValueError("type needs text")
            d.type_text(a.text)
        elif k == Kind.KEY:
            if not a.keys:
                raise ValueError("key needs at least one key")
            self._check_keys(a.keys)
            for _ in range(max(1, min(a.repeat, 100))):
                d.hotkey(a.keys)
        elif k == Kind.HOLD_KEY:
            self._check_keys(a.keys)
            for key in a.keys:
                d.key_down(key)
            try:
                time.sleep(min(max(a.duration, 0.0), 30.0))
            finally:
                for key in reversed(a.keys):
                    d.key_up(key)
        else:
            raise ValueError(f"unsupported action {k.value}")

        time.sleep(self.settle)
        return ActionResult(text="OK")
