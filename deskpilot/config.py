"""Settings from environment variables / .env, overridable by CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    value = _env(name)
    return int(value) if value is not None else default


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: _env("DESKPILOT_PROVIDER", "anthropic"))
    model: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_MODEL"))
    claude_tool_version: str = field(default_factory=lambda: _env("DESKPILOT_CLAUDE_TOOL", "computer_toolset_20260801"))
    openai_reasoning_effort: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_OPENAI_REASONING"))
    max_steps: int = field(default_factory=lambda: _env_int("DESKPILOT_MAX_STEPS", 40))
    confirm: str = field(default_factory=lambda: _env("DESKPILOT_CONFIRM", "risky"))
    max_width: int = field(default_factory=lambda: _env_int("DESKPILOT_MAX_WIDTH", 1280))
    max_height: int = field(default_factory=lambda: _env_int("DESKPILOT_MAX_HEIGHT", 800))
    keep_images: int = field(default_factory=lambda: _env_int("DESKPILOT_KEEP_IMAGES", 3))
    scroll_multiplier: int = field(default_factory=lambda: _env_int("DESKPILOT_SCROLL_MULTIPLIER", 3))
    runs_dir: str = field(default_factory=lambda: _env("DESKPILOT_RUNS_DIR", "runs"))
    record: bool = field(default_factory=lambda: _env("DESKPILOT_RECORD", "true").lower() != "false")
    instructions: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_INSTRUCTIONS"))

    def api_key_env(self) -> str:
        return "OPENAI_API_KEY" if self.provider == "openai" else "ANTHROPIC_API_KEY"

    def has_api_key(self) -> bool:
        return bool(_env(self.api_key_env()))


def load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)
