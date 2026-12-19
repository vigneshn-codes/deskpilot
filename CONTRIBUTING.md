# Contributing to DeskPilot

Thanks for helping! Bug reports, new providers, OS backends and docs are all welcome.

## Setup

```bash
git clone https://github.com/vigneshn-codes/deskpilot.git && cd deskpilot
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest && ruff check .
```

Tests don't need an API key or a Mac. They use `FakeDesktop` and mocked HTTP transports.

## Adding a model provider

1. Create `deskpilot/providers/<name>_provider.py` with a class implementing `Provider`
   (`start`, `next_turn`, `submit`).
2. Translate the provider's tool calls into `deskpilot.actions.Action` objects. Return a `PendingCall` with
   `parse_error` set for anything you can't parse; don't raise.
3. Register it in `deskpilot/providers/__init__.py:create_provider`.
4. Add a round-trip test in `tests/test_providers_sdk.py` using the provider's real SDK with a mocked transport.

## Adding an OS backend (Windows / Linux)

Implement `deskpilot.desktop.base.Desktop` (capture plus mouse and keyboard primitives in logical points), register it
in `deskpilot/desktop/__init__.py:create_desktop`, and adjust the system prompt for that OS's shortcuts.

## Pull requests

- Keep PRs focused and add tests.
- Run `pytest` and `ruff check .` before pushing.
- Never weaken a safety guard without discussing it in an issue first.
