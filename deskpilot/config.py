"""Settings from environment variables / .env, overridable by CLI flags."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

LOCAL_PROVIDERS = {"ollama"}
CHAT_PROVIDERS = {"ollama", "gemini", "groq", "nvidia", "mistral", "cerebras", "sambanova", "openrouter"}
KEY_ENVS = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY", "gemini": "GEMINI_API_KEY",
            "groq": "GROQ_API_KEY", "nvidia": "NVIDIA_API_KEY", "mistral": "MISTRAL_API_KEY",
            "cerebras": "CEREBRAS_API_KEY", "sambanova": "SAMBANOVA_API_KEY",
            "openrouter": "OPENROUTER_API_KEY"}


def _env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: Optional[int]) -> Optional[int]:
    value = _env(name)
    return int(value) if value is not None else default


@dataclass
class Settings:
    provider: str = field(default_factory=lambda: _env("DESKPILOT_PROVIDER", "anthropic").lower())
    model: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_MODEL"))
    claude_tool_version: str = field(default_factory=lambda: _env("DESKPILOT_CLAUDE_TOOL", "computer_toolset_20260801"))
    openai_reasoning_effort: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_OPENAI_REASONING"))
    max_steps: int = field(default_factory=lambda: _env_int("DESKPILOT_MAX_STEPS", 40))
    confirm: str = field(default_factory=lambda: _env("DESKPILOT_CONFIRM", "risky"))
    # None = pick a default per provider (smaller for local models = faster steps)
    max_width: Optional[int] = field(default_factory=lambda: _env_int("DESKPILOT_MAX_WIDTH", None))
    max_height: Optional[int] = field(default_factory=lambda: _env_int("DESKPILOT_MAX_HEIGHT", None))
    keep_images: Optional[int] = field(default_factory=lambda: _env_int("DESKPILOT_KEEP_IMAGES", None))
    scroll_multiplier: int = field(default_factory=lambda: _env_int("DESKPILOT_SCROLL_MULTIPLIER", 3))
    runs_dir: str = field(default_factory=lambda: _env("DESKPILOT_RUNS_DIR", "runs"))
    record: bool = field(default_factory=lambda: _env("DESKPILOT_RECORD", "true").lower() != "false")
    instructions: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_INSTRUCTIONS"))
    # Ollama / OpenAI-compatible vision models
    ollama_host: str = field(default_factory=lambda: _env("OLLAMA_HOST", "http://localhost:11434"))
    base_url: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_BASE_URL"))
    coords: str = field(default_factory=lambda: _env("DESKPILOT_COORDS", "norm1000"))
    num_ctx: int = field(default_factory=lambda: _env_int("DESKPILOT_NUM_CTX", 16384))
    think: bool = field(default_factory=lambda: _env("DESKPILOT_THINK", "false").lower() == "true")
    tool_mode: str = field(default_factory=lambda: _env("DESKPILOT_TOOL_MODE", "auto").lower())
    timeout: Optional[int] = field(default_factory=lambda: _env_int("DESKPILOT_TIMEOUT", None))  # seconds per model call
    max_retries: int = field(default_factory=lambda: _env_int("DESKPILOT_MAX_RETRIES", 2))
    reasoning: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_REASONING"))  # none|low|medium|high|off
    # Voice mode
    stt: str = field(default_factory=lambda: _env("DESKPILOT_STT", "groq").lower())  # groq | local
    stt_model: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_STT_MODEL"))
    stt_language: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_STT_LANGUAGE"))  # e.g. en, ta, hi
    tts_voice: Optional[str] = field(default_factory=lambda: _env("DESKPILOT_TTS_VOICE"))  # `say -v '?'` lists voices
    tts_rate: int = field(default_factory=lambda: _env_int("DESKPILOT_TTS_RATE", 200))
    speak_progress: bool = field(default_factory=lambda: _env("DESKPILOT_SPEAK_PROGRESS", "true").lower() != "false")

    def api_key_env(self) -> Optional[str]:
        return KEY_ENVS.get(self.provider)

    def has_api_key(self) -> bool:
        env = self.api_key_env()
        return env is None or bool(_env(env))

    @property
    def is_chat(self) -> bool:
        return self.provider in CHAT_PROVIDERS

    def screen_limits(self) -> tuple[int, int]:
        if self.provider in LOCAL_PROVIDERS:
            dw, dh = 1024, 640  # fewer image tokens -> much faster local inference
        else:
            dw, dh = 1280, 800
        return self.max_width or dw, self.max_height or dh

    def images_to_keep(self) -> int:
        if self.keep_images:
            return self.keep_images
        return 1 if self.is_chat else 3


def load_dotenv_if_present() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)
