"""Normalize key names from different providers into pyautogui key names.

Claude sends xdotool-style combos ("ctrl+s", "Return", "super+space").
OpenAI sends lists of names (["CTRL", "A"], ["ENTER"], ["CMD", "SPACE"]).
Both end up as lowercase pyautogui names: ["command", "space"].
"""

from __future__ import annotations

_ALIASES: dict[str, str] = {
    # modifiers
    "cmd": "command",
    "command": "command",
    "super": "command",
    "meta": "command",
    "win": "command",
    "windows": "command",
    "super_l": "command",
    "super_r": "command",
    "ctrl": "ctrl",
    "control": "ctrl",
    "control_l": "ctrl",
    "control_r": "ctrl",
    "alt": "option",
    "option": "option",
    "opt": "option",
    "alt_l": "option",
    "alt_r": "option",
    "shift": "shift",
    "shift_l": "shift",
    "shift_r": "shift",
    "fn": "fn",
    # editing / whitespace
    "return": "enter",
    "enter": "enter",
    "kp_enter": "enter",
    "tab": "tab",
    "iso_left_tab": "tab",
    "space": "space",
    " ": "space",
    "spacebar": "space",
    "backspace": "backspace",
    "back_space": "backspace",
    "delete": "delete",
    "del": "delete",
    "escape": "esc",
    "esc": "esc",
    "capslock": "capslock",
    "caps_lock": "capslock",
    # navigation
    "up": "up",
    "down": "down",
    "left": "left",
    "right": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "page_up": "pageup",
    "pageup": "pageup",
    "prior": "pageup",
    "page_down": "pagedown",
    "pagedown": "pagedown",
    "next": "pagedown",
    "home": "home",
    "end": "end",
    "insert": "insert",
    # punctuation names xdotool uses
    "minus": "-",
    "plus": "+",
    "equal": "=",
    "comma": ",",
    "period": ".",
    "slash": "/",
    "backslash": "\\",
    "semicolon": ";",
    "apostrophe": "'",
    "grave": "`",
    "bracketleft": "[",
    "bracketright": "]",
    # media
    "volumeup": "volumeup",
    "volumedown": "volumedown",
    "volumemute": "volumemute",
    "xf86audioraisevolume": "volumeup",
    "xf86audiolowervolume": "volumedown",
    "xf86audiomute": "volumemute",
}

MODIFIERS = {"command", "ctrl", "option", "shift", "fn"}


def normalize_key(name: str) -> str:
    if name == " ":
        return "space"
    raw = name.strip()
    if not raw:
        raise ValueError("empty key name")
    low = raw.lower()
    if low in _ALIASES:
        return _ALIASES[low]
    # F1..F24
    if low.startswith("f") and low[1:].isdigit() and 1 <= int(low[1:]) <= 24:
        return low
    if len(raw) == 1:
        return low
    # Fall back to the lowercase name; pyautogui ignores unknown keys, so the
    # agent loop validates against KEYBOARD_KEYS before executing.
    return low


def parse_combo(combo: str) -> list[str]:
    """Parse an xdotool-style combo like "ctrl+shift+t" or "Return".

    A literal "+" key is written as "plus" or as a trailing "+" ("ctrl++").
    """
    combo = combo.strip()
    if combo == "+":
        return ["+"]
    if combo.endswith("++"):
        head = combo[:-2]
        return [normalize_key(p) for p in head.split("+") if p] + ["+"]
    return [normalize_key(p) for p in combo.split("+") if p.strip()]


def parse_key_list(keys: list[str]) -> list[str]:
    """Parse an OpenAI-style key list like ["CTRL", "A"]."""
    out: list[str] = []
    for k in keys:
        # some models send "ctrl+a" as a single list item
        if "+" in k and len(k) > 1:
            out.extend(parse_combo(k))
        else:
            out.append(normalize_key(k))
    return out


def parse_modifiers(text: str | None) -> list[str]:
    """Modifier string held during a click/scroll, e.g. "shift" or "ctrl+shift"."""
    if not text:
        return []
    mods = parse_combo(text)
    bad = [m for m in mods if m not in MODIFIERS]
    if bad:
        raise ValueError(f"not a modifier key: {', '.join(bad)}")
    return mods
