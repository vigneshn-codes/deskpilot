from deskpilot.actions import Action, ActionResult, Kind
from deskpilot.agent import Agent
from deskpilot.providers.base import PendingCall, Provider, Turn
from deskpilot.recorder import Recorder
from deskpilot.safety import AutoApprover, ConfirmMode, SafetyPolicy


class ScriptedProvider(Provider):
    name = "scripted"
    model = "test-model"

    def __init__(self, turns):
        self.turns = list(turns)
        self.submitted = []
        self.started = None

    def start(self, task, system_prompt, screenshot_png):
        self.started = (task, system_prompt, len(screenshot_png))

    def next_turn(self):
        return self.turns.pop(0)

    def submit(self, results, screenshot_png):
        self.submitted.append(([(c.call_id, r) for c, r in results], screenshot_png is not None))


def call(cid, action, group=None):
    return PendingCall(cid, action, group=group or cid)


def test_full_loop_executes_and_finishes(executor, desktop, tmp_path):
    provider = ScriptedProvider([
        Turn(text="Opening Notes", calls=[call("1", Action(Kind.KEY, keys=["command", "space"])),
                                          call("2", Action(Kind.TYPE, text="Notes"))],
             input_tokens=10, output_tokens=2),
        Turn(text="Done: Notes is open.", input_tokens=5, output_tokens=3),
    ])
    agent = Agent(provider, executor, AutoApprover(), recorder=Recorder(tmp_path))
    result = agent.run("open notes")
    assert result.success and result.answer == "Done: Notes is open."
    assert (result.input_tokens, result.output_tokens, result.steps) == (15, 5, 2)
    assert ("hotkey", ("command", "space")) in desktop.calls and desktop.typed == "Notes"
    assert "macOS" in provider.started[1] and "1280x800" in provider.started[1]
    report = open(result.report_path).read()
    assert "open notes" in report and "press command+space" in report and "Completed" in report


def test_risky_action_declined_is_not_executed(executor, desktop):
    provider = ScriptedProvider([
        Turn(calls=[call("1", Action(Kind.KEY, keys=["command", "q"]))]),
        Turn(text="ok, stopped"),
    ])
    approver = AutoApprover(approve=False)
    result = Agent(provider, executor, approver, SafetyPolicy(ConfirmMode.RISKY)).run("quit")
    assert result.success
    assert desktop.calls == []
    (cid, res), = provider.submitted[0][0]
    assert not res.ok and "declined" in res.text
    assert "quits the frontmost app" in approver.prompts[0]


def test_ask_user_answer_is_returned_to_model(executor):
    provider = ScriptedProvider([
        Turn(calls=[call("1", Action(Kind.ASK_USER, text="Send the email?"))]),
        Turn(text="Sent."),
    ])
    approver = AutoApprover(answer="Yes, send it")
    Agent(provider, executor, approver).run("email")
    (cid, res), = provider.submitted[0][0]
    assert res.text == "The human answered: Yes, send it"
    assert approver.prompts == ["Send the email?"]


def test_batch_stops_after_first_failure(executor, desktop):
    provider = ScriptedProvider([
        Turn(calls=[call("c1", Action(Kind.CLICK, x=99999, y=1), group="c1"),
                    call("c1", Action(Kind.TYPE, text="should not type"), group="c1")]),
        Turn(text="retrying later"),
    ])
    Agent(provider, executor, AutoApprover()).run("t")
    results = [r for _, r in provider.submitted[0][0]]
    assert not results[0].ok and not results[1].ok and "skipped" in results[1].text
    assert desktop.typed == ""


def test_unparseable_call_reported(executor):
    provider = ScriptedProvider([
        Turn(calls=[PendingCall("x", None, parse_error="bad args")]),
        Turn(text="done"),
    ])
    Agent(provider, executor, AutoApprover()).run("t")
    (_, res), = provider.submitted[0][0]
    assert not res.ok and "bad args" in res.text


def test_step_limit(executor):
    turns = [Turn(calls=[call(str(i), Action(Kind.WAIT, duration=0))]) for i in range(5)]
    result = Agent(ScriptedProvider(turns), executor, AutoApprover(), max_steps=3).run("t")
    assert not result.success and "step limit" in result.reason and result.steps == 3


def test_declined_safety_check_aborts(executor):
    pc = PendingCall("c", Action(Kind.SCREENSHOT), group="c",
                     safety_checks=[{"id": "s", "code": "x", "message": "suspicious page"}])
    result = Agent(ScriptedProvider([Turn(calls=[pc])]), executor, AutoApprover(approve=False)).run("t")
    assert not result.success and "safety check" in result.reason


def test_keyboard_interrupt_is_clean_stop(executor):
    class Boom(ScriptedProvider):
        def next_turn(self):
            raise KeyboardInterrupt

    result = Agent(Boom([]), executor, AutoApprover()).run("t")
    assert not result.success and "Ctrl+C" in result.reason


def test_action_result_error_helper():
    assert ActionResult.error("x").ok is False


def test_provider_runtime_error_becomes_clean_stop(executor, tmp_path):
    class Down(ScriptedProvider):
        def next_turn(self):
            raise RuntimeError("Cannot reach Ollama at http://localhost:11434. Is it running?")

    result = Agent(Down([]), executor, AutoApprover(), recorder=Recorder(tmp_path)).run("t")
    assert not result.success and result.reason.startswith("Cannot reach Ollama")
    assert result.report_path and "Cannot reach Ollama" in open(result.report_path).read()
