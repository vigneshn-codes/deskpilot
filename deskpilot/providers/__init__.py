from .base import PendingCall, Provider, Turn

__all__ = ["PendingCall", "Provider", "Turn", "create_provider"]


def create_provider(name: str, *, geometry, model=None, **kwargs) -> Provider:
    name = name.lower()
    if name in ("anthropic", "claude"):
        from .anthropic_provider import DEFAULT_MODEL, AnthropicProvider

        return AnthropicProvider(geometry, model=model or DEFAULT_MODEL, **kwargs)
    if name == "openai":
        from .openai_provider import DEFAULT_MODEL, OpenAIProvider

        kwargs.pop("tool_version", None)
        kwargs.pop("keep_images", None)
        return OpenAIProvider(model=model or DEFAULT_MODEL, **kwargs)
    raise ValueError(f"unknown provider: {name} (use 'anthropic' or 'openai')")
