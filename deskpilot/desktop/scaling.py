"""Coordinate spaces.

There are three pixel grids on a Mac, and mixing them up is the #1 reason
computer-use agents click in the wrong place:

* physical pixels  - what the screen-capture API returns (2x on Retina)
* logical points   - what mouse/keyboard automation (pyautogui) uses
* model pixels     - the downscaled screenshot we actually send to the LLM

``ScreenGeometry`` converts between them. Models always reason in model pixels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Claude computer-use docs: desktop tasks are most accurate around 1280x720 -
# 1280x800; very large screenshots cost more and hurt click precision.
DEFAULT_MAX_WIDTH = 1280
DEFAULT_MAX_HEIGHT = 800
# Hard API image limits (long edge / total pixels) for current models.
MAX_LONG_EDGE = 2576
MAX_TOTAL_PIXELS = 3_750_000


def fit_size(width: int, height: int, max_width: int = DEFAULT_MAX_WIDTH,
             max_height: int = DEFAULT_MAX_HEIGHT) -> tuple[int, int]:
    """Largest size <= (max_width, max_height) with the same aspect ratio."""
    if width <= 0 or height <= 0:
        raise ValueError("screen size must be positive")
    scale = min(1.0, max_width / width, max_height / height,
                MAX_LONG_EDGE / max(width, height),
                math.sqrt(MAX_TOTAL_PIXELS / (width * height)))
    return max(1, round(width * scale)), max(1, round(height * scale))


@dataclass(frozen=True)
class ScreenGeometry:
    physical_w: int
    physical_h: int
    logical_w: int
    logical_h: int
    model_w: int
    model_h: int

    @classmethod
    def build(cls, physical: tuple[int, int], logical: tuple[int, int],
              max_width: int = DEFAULT_MAX_WIDTH,
              max_height: int = DEFAULT_MAX_HEIGHT) -> "ScreenGeometry":
        mw, mh = fit_size(logical[0], logical[1], max_width, max_height)
        return cls(physical[0], physical[1], logical[0], logical[1], mw, mh)

    def clamp_model(self, x: int, y: int) -> tuple[int, int]:
        return (min(max(int(x), 0), self.model_w - 1), min(max(int(y), 0), self.model_h - 1))

    def in_bounds(self, x: int, y: int) -> bool:
        return 0 <= x < self.model_w and 0 <= y < self.model_h

    def model_to_logical(self, x: float, y: float) -> tuple[int, int]:
        lx = round(x * self.logical_w / self.model_w)
        ly = round(y * self.logical_h / self.model_h)
        return min(max(lx, 0), self.logical_w - 1), min(max(ly, 0), self.logical_h - 1)

    def logical_to_model(self, x: float, y: float) -> tuple[int, int]:
        mx = round(x * self.model_w / self.logical_w)
        my = round(y * self.model_h / self.logical_h)
        return min(max(mx, 0), self.model_w - 1), min(max(my, 0), self.model_h - 1)

    def model_to_physical_box(self, box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = box
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        sx = self.physical_w / self.model_w
        sy = self.physical_h / self.model_h
        px0 = min(max(round(x0 * sx), 0), self.physical_w - 1)
        py0 = min(max(round(y0 * sy), 0), self.physical_h - 1)
        px1 = min(max(round(x1 * sx), px0 + 1), self.physical_w)
        py1 = min(max(round(y1 * sy), py0 + 1), self.physical_h)
        return px0, py0, px1, py1
