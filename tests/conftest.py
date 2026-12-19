import io

import pytest
from PIL import Image

from deskpilot.desktop import Executor
from deskpilot.desktop.fake import FakeDesktop


def tiny_png(color=(200, 200, 200)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), color).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture
def desktop():
    return FakeDesktop()


@pytest.fixture
def executor(desktop):
    return Executor(desktop, settle_seconds=0, drag_seconds=0)
