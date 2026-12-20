from deskpilot import cli


def test_shorthand_task_routes_to_run(monkeypatch):
    seen = {}

    def fake_run(args, settings):
        seen["task"] = args.task
        seen["provider"] = args.provider
        return 0

    monkeypatch.setattr(cli, "cmd_run", fake_run)
    assert cli.main(["Open Notes", "--provider", "openai"]) == 0
    assert seen == {"task": "Open Notes", "provider": "openai"}


def test_missing_api_key_is_friendly(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    assert cli.main(["run", "do something", "--dry-run"]) == 2


def test_dry_run_end_to_end_with_fake_desktop(monkeypatch, tmp_path):
    """Full CLI path on a non-Mac machine: fake desktop, scripted model."""
    from deskpilot.actions import Action, Kind
    from deskpilot.providers.base import PendingCall, Provider, Turn

    class P(Provider):
        name, model = "scripted", "m"

        def __init__(self):
            self.turns = [Turn(calls=[PendingCall("1", Action(Kind.CLICK, x=5, y=5), group="1")]),
                          Turn(text="finished")]

        def start(self, *a):
            pass

        def next_turn(self):
            return self.turns.pop(0)

        def submit(self, *a):
            pass

    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("DESKPILOT_RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    monkeypatch.setattr(cli, "create_provider", lambda *a, **k: P())
    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert cli.main(["run", "click something", "--dry-run"]) == 0
    assert list(tmp_path.glob("*/report.html"))


def test_doctor_accepts_provider_and_model(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    monkeypatch.setattr(cli, "cmd_doctor", lambda s, voice=False: seen.update(provider=s.provider, model=s.model) or 0)
    assert cli.main(["doctor", "--provider", "ollama", "--model", "qwen3-vl:8b"]) == 0
    assert seen == {"provider": "ollama", "model": "qwen3-vl:8b"}
