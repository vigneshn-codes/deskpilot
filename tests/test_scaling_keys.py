import pytest

from deskpilot.desktop.keys import normalize_key, parse_combo, parse_key_list, parse_modifiers
from deskpilot.desktop.scaling import ScreenGeometry, fit_size


def test_fit_size_keeps_aspect_and_limits():
    assert fit_size(1440, 900) == (1280, 800)
    assert fit_size(1512, 982) == (1232, 800)
    assert fit_size(1024, 768) == (1024, 768)  # never upscale


def test_retina_mapping_model_to_logical():
    g = ScreenGeometry.build(physical=(2880, 1800), logical=(1440, 900))
    assert (g.model_w, g.model_h) == (1280, 800)
    assert g.model_to_logical(640, 400) == (720, 450)
    assert g.model_to_logical(1279, 799) == (1439, 899)
    assert g.logical_to_model(720, 450) == (640, 400)


def test_zoom_box_maps_to_physical_pixels():
    g = ScreenGeometry.build(physical=(2880, 1800), logical=(1440, 900))
    assert g.model_to_physical_box((0, 0, 640, 400)) == (0, 0, 1440, 900)
    # reversed corners are normalized
    assert g.model_to_physical_box((640, 400, 0, 0)) == (0, 0, 1440, 900)


@pytest.mark.parametrize("raw,expected", [
    ("Return", ["enter"]),
    ("ctrl+s", ["ctrl", "s"]),
    ("super+space", ["command", "space"]),
    ("cmd+shift+T", ["command", "shift", "t"]),
    ("alt+Tab", ["option", "tab"]),
    ("Page_Down", ["pagedown"]),
    ("cmd++", ["command", "+"]),
    ("F5", ["f5"]),
])
def test_parse_combo(raw, expected):
    assert parse_combo(raw) == expected


def test_openai_key_lists():
    assert parse_key_list(["CTRL", "A"]) == ["ctrl", "a"]
    assert parse_key_list(["ENTER"]) == ["enter"]
    assert parse_key_list(["CMD", "SPACE"]) == ["command", "space"]
    assert parse_key_list(["ArrowDown"]) == ["down"]
    assert parse_key_list(["cmd+c"]) == ["command", "c"]


def test_modifiers():
    assert parse_modifiers("ctrl+shift") == ["ctrl", "shift"]
    assert parse_modifiers(None) == []
    with pytest.raises(ValueError):
        parse_modifiers("a")


def test_normalize_key_space():
    assert normalize_key(" ") == "space"
