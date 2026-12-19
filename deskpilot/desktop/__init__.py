from .base import Desktop, Executor, png_bytes
from .scaling import ScreenGeometry, fit_size

__all__ = ["Desktop", "Executor", "ScreenGeometry", "fit_size", "png_bytes", "create_desktop"]


def create_desktop(kind: str = "auto", **kwargs) -> Desktop:
    """Return the desktop backend: "mac", "fake", or "auto" (mac on macOS)."""
    import sys

    if kind == "auto":
        kind = "mac" if sys.platform == "darwin" else "fake"
    if kind == "mac":
        from .macos import MacDesktop

        return MacDesktop(**kwargs)
    if kind == "fake":
        from .fake import FakeDesktop

        return FakeDesktop(max_width=kwargs.get("max_width", 1280),
                           max_height=kwargs.get("max_height", 800))
    raise ValueError(f"unknown desktop backend: {kind}")
