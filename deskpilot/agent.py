"""The observe -> think -> act loop."""

from __future__ import annotations

import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, Optional

from .actions import ActionResult, Kind
from .desktop import Executor
from .prompts import build_system_prompt
from .providers import PendingCall, Provider
from .recorder import Recorder
from .safety import Approver, SafetyPolicy


@dataclass
class RunResult:
    success: bool
    answer: str = ""
    reason: str = ""
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    report_path: Optional[str] = None


class Aborted(Exception):
    """Raised when the human stops the run."""


# Callback hooks the CLI uses for live output; all optional.
@dataclass
class Hooks:
    on_model_text: Callable[[int, str], None] = lambda step, text: None
    on_action: Callable[[int, str, ActionResult], None] = lambda step, desc, res: None
    # returns a context manager shown while the model is thinking (CLI: live spinner + timer)
    waiting: Callable[[int], Any] = lambda step: nullcontext()


class Agent:
    def __init__(self, provider: Provider, executor: Executor, approver: Approver,
                 policy: Optional[SafetyPolicy] = None, recorder: Optional[Recorder] = None,
                 max_steps: int = 40, extra_instructions: Optional[str] = None,
                 hooks: Optional[Hooks] = None):
        self.provider = provider
        self.executor = executor
        self.approver = approver
        self.policy = policy or SafetyPolicy()
        self.recorder = recorder or Recorder(enabled=False)
        self.max_steps = max_steps
        self.extra = extra_instructions
        self.hooks = hooks or Hooks()

    def run(self, task: str) -> RunResult:
        g = self.executor.geometry
        self.recorder.start(task, {"provider": self.provider.name,
                                   "model": getattr(self.provider, "model", ""),
                                   "screen": f"{g.model_w}x{g.model_h}"})
        result = RunResult(success=False)
        try:
            self._loop(task, result)
        except Aborted as exc:
            result.reason = f"stopped by user: {exc}"
        except KeyboardInterrupt:
            result.reason = "stopped by user (Ctrl+C)"
        except Exception as exc:
            if type(exc).__name__ == "FailSafeException":
                result.reason = "stopped by fail-safe (mouse moved to a screen corner)"
            elif isinstance(exc, RuntimeError):
                result.reason = str(exc)  # our own friendly errors (provider, Ollama, rate limits...)
            else:
                result.reason = f"unexpected error: {type(exc).__name__}: {exc}"
                if os.environ.get("DESKPILOT_DEBUG"):
                    raise
        report = self.recorder.finish(success=result.success, reason=result.reason, answer=result.answer,
                                      steps=result.steps, input_tokens=result.input_tokens,
                                      output_tokens=result.output_tokens)
        result.report_path = str(report) if report else None
        return result

    def _snap(self) -> bytes:
        png = self.executor.screenshot_png()
        name = self.recorder.screenshot(png)
        if name:
            self.recorder.log("screen", file=name)
        return png

    def _loop(self, task: str, result: RunResult) -> None:
        g = self.executor.geometry
        system = build_system_prompt(g.model_w, g.model_h, self.extra)
        self.provider.start(task, system, self._snap())

        for step in range(1, self.max_steps + 1):
            result.steps = step
            with self.hooks.waiting(step):
                turn = self.provider.next_turn()
            result.input_tokens += turn.input_tokens
            result.output_tokens += turn.output_tokens
            if turn.text:
                self.hooks.on_model_text(step, turn.text)
                self.recorder.log("model", step=step, text=turn.text)
            if turn.done:
                result.success = True
                result.answer = turn.text
                return

            results: list[tuple[PendingCall, ActionResult]] = []
            failed_groups: set[str] = set()
            for call in turn.calls:
                res = self._handle(step, call, failed_groups)
                if not res.ok and call.group:
                    failed_groups.add(call.call_id)
                results.append((call, res))

            self.provider.submit(results, self._snap())

        result.reason = f"reached the step limit ({self.max_steps}); raise it with --max-steps"

    def _ask(self, kind: str, prompt: str) -> str | bool:
        if kind == "confirm":
            answer: str | bool = self.approver.confirm(prompt)
        else:
            answer = self.approver.ask(prompt)
        self.recorder.log("human", prompt=prompt, answer=answer)
        return answer

    def _handle(self, step: int, call: PendingCall, failed_groups: set[str]) -> ActionResult:
        if call.action is None:
            res = ActionResult.error(f"Could not understand that action: {call.parse_error}")
            self._report(step, "(invalid action)", res)
            return res
        a = call.action
        desc = a.describe()

        # OpenAI batches several actions per call: once one fails, skip the rest
        # so the model re-plans from a fresh screenshot.
        if call.call_id in failed_groups and a.kind != Kind.ASK_USER:
            res = ActionResult.error(f"skipped '{desc}' because an earlier action in the same batch failed")
            self._report(step, desc, res)
            return res

        if call.safety_checks:
            msgs = "; ".join(str(c.get("message") or c.get("code")) for c in call.safety_checks)
            if not self._ask("confirm", f"The provider flagged a safety check: {msgs}\nAllow '{desc}'?"):
                raise Aborted("declined a provider safety check")
            acknowledge = getattr(self.provider, "acknowledge", None)
            if acknowledge:
                acknowledge(call.call_id, call.safety_checks)

        if a.kind == Kind.ASK_USER:
            answer = str(self._ask("ask", a.text or "The agent needs your input."))
            res = ActionResult(text=f"The human answered: {answer}")
            self._report(step, desc, res)
            return res

        verdict = self.policy.check(a)
        if verdict.needs_confirmation:
            if not self._ask("confirm", f"Allow: {desc}?  ({verdict.reason})"):
                res = ActionResult.error(
                    f"The human declined '{desc}'. Do not retry it. Use ask_user if you need another way forward.")
                self._report(step, desc, res)
                return res

        res = self.executor.run(a)
        self._report(step, desc, res)
        return res

    def _report(self, step: int, desc: str, res: ActionResult) -> None:
        self.hooks.on_action(step, desc, res)
        self.recorder.log("action", step=step, description=desc, ok=res.ok,
                          result=None if res.text in (None, "OK") else res.text)
