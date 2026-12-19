"""`deskpilot doctor`: check macOS permissions and setup before a first run."""

from __future__ import annotations

import importlib
import platform
import sys
from dataclasses import dataclass

from .config import Settings


@dataclass
class Check:
    name: str
    ok: bool
    detail: str


def _screen_recording_ok() -> tuple[bool, str]:
    try:
        import Quartz  # type: ignore

        if Quartz.CGPreflightScreenCaptureAccess():
            return True, "granted"
        Quartz.CGRequestScreenCaptureAccess()  # shows the system prompt once
        return False, ("not granted - System Settings > Privacy & Security > Screen Recording: "
                       "enable your terminal app, then restart it")
    except Exception as exc:  # pragma: no cover - macOS only
        return False, f"could not check ({exc})"


def _accessibility_ok() -> tuple[bool, str]:
    try:
        from ApplicationServices import AXIsProcessTrusted  # type: ignore

        if AXIsProcessTrusted():
            return True, "granted"
        return False, ("not granted - System Settings > Privacy & Security > Accessibility: "
                       "enable your terminal app, then restart it")
    except Exception as exc:  # pragma: no cover - macOS only
        return False, f"could not check ({exc})"


def run_checks(settings: Settings) -> list[Check]:
    checks: list[Check] = []
    is_mac = sys.platform == "darwin"
    checks.append(Check("macOS", is_mac, platform.platform() if is_mac else
                        f"running on {sys.platform}; only --dry-run works here"))
    checks.append(Check("Python >= 3.10", sys.version_info >= (3, 10), platform.python_version()))
    for mod in ("anthropic", "openai", "mss", "PIL", "pyautogui", "pyperclip", "rich"):
        try:
            importlib.import_module(mod)
            checks.append(Check(f"package {mod}", True, "installed"))
        except ImportError:
            checks.append(Check(f"package {mod}", False, "missing - run: pip install -e ."))
        except Exception as exc:  # e.g. pyautogui without a display on Linux
            checks.append(Check(f"package {mod}", is_mac is False and mod == "pyautogui",
                                f"installed but could not load here ({exc.__class__.__name__})"))
    checks.append(Check("Provider", True, settings.provider))
    key = settings.api_key_env()
    if key:
        checks.append(Check(f"{key}", settings.has_api_key(),
                            "set" if settings.has_api_key() else f"not set - add {key}=... to .env"))
    if settings.provider == "ollama":
        from .providers.chat_provider import PRESETS, check_ollama

        model = settings.model or PRESETS["ollama"]["model"]
        ok, detail = check_ollama(settings.ollama_host, model)
        checks.append(Check("Ollama", ok, detail))
    if is_mac:
        ok, detail = _screen_recording_ok()
        checks.append(Check("Screen Recording permission", ok, detail))
        ok, detail = _accessibility_ok()
        checks.append(Check("Accessibility permission", ok, detail))
        try:
            from .desktop.macos import MacDesktop

            g = MacDesktop(*settings.screen_limits()).geometry
            checks.append(Check("Display", True,
                                f"{g.physical_w}x{g.physical_h} px, {g.logical_w}x{g.logical_h} pt, "
                                f"model sees {g.model_w}x{g.model_h}"))
        except Exception as exc:  # pragma: no cover - macOS only
            checks.append(Check("Display", False, str(exc)))
    return checks
