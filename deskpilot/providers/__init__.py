from .base import PendingCall, Provider, Turn

__all__ = ["PendingCall", "Provider", "Turn", "create_provider", "PROVIDERS"]

# anthropic / openai: native computer-use tools (most accurate)
# everything else: a vision model + function tools (free tiers and local models)
CHAT_PROVIDERS = ("ollama", "gemini", "groq", "nvidia", "mistral", "cerebras", "sambanova", "openrouter")
PROVIDERS = ("anthropic", "openai", *CHAT_PROVIDERS)


def create_provider(name: str, *, geometry, model=None, **kwargs) -> Provider:
    name = name.lower()
    if name in ("anthropic", "claude"):
        from .anthropic_provider import DEFAULT_MODEL, AnthropicProvider

        allowed = {k: v for k, v in kwargs.items() if k in ("tool_version", "keep_images", "api_key", "client")}
        return AnthropicProvider(geometry, model=model or DEFAULT_MODEL, **allowed)
    if name == "openai":
        from .openai_provider import DEFAULT_MODEL, OpenAIProvider

        allowed = {k: v for k, v in kwargs.items() if k in ("reasoning_effort", "api_key", "client")}
        return OpenAIProvider(model=model or DEFAULT_MODEL, **allowed)
    if name in CHAT_PROVIDERS:
        from .chat_provider import ChatToolProvider

        allowed = {k: v for k, v in kwargs.items() if k in (
            "base_url", "api_key", "coords", "keep_images", "num_ctx", "think", "temperature", "timeout", "max_retries", "reasoning",
            "tool_mode", "client", "http_post")}
        return ChatToolProvider(geometry, preset=name, model=model, **allowed)
    raise ValueError(f"unknown provider: {name} (choose from {', '.join(PROVIDERS)})")
