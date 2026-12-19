"""OpenAI computer use (Responses API, built-in ``computer`` tool).

The model returns ``computer_call`` items with an ordered ``actions`` array.
We run them all, then answer with one ``computer_call_output`` screenshot.
"""

from __future__ import annotations

import base64
import json
from typing import Any, Optional

from ..actions import Action, Kind
from ..desktop.keys import MODIFIERS, normalize_key, parse_key_list
from .base import ASK_USER_DESCRIPTION, ASK_USER_SCHEMA, PendingCall, Provider, Turn

DEFAULT_MODEL = "gpt-6.2-sol"
PIXELS_PER_WHEEL_CLICK = 100
_BUTTONS = {"left": "left", "right": "right", "wheel": "middle", "middle": "middle"}


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _mods(keys: Optional[list[str]]) -> list[str]:
    if not keys:
        return []
    out = []
    for k in keys:
        n = normalize_key(k)
        if n not in MODIFIERS:
            raise ValueError(f"not a modifier key: {k}")
        out.append(n)
    return out


def _wheel(pixels: int) -> int:
    if not pixels:
        return 0
    clicks = round(abs(pixels) / PIXELS_PER_WHEEL_CLICK) or 1
    return clicks if pixels > 0 else -clicks


def parse_action(a: Any) -> Action:
    """Translate one OpenAI computer action into an ``Action``."""
    t = _get(a, "type")
    if t == "click":
        button = _get(a, "button", "left")
        if button not in _BUTTONS:
            raise ValueError(f"unsupported mouse button: {button}")
        return Action(Kind.CLICK, x=int(_get(a, "x")), y=int(_get(a, "y")),
                      button=_BUTTONS[button], modifiers=_mods(_get(a, "keys")))
    if t == "double_click":
        return Action(Kind.CLICK, x=int(_get(a, "x")), y=int(_get(a, "y")), clicks=2,
                      modifiers=_mods(_get(a, "keys")))
    if t == "move":
        return Action(Kind.MOUSE_MOVE, x=int(_get(a, "x")), y=int(_get(a, "y")))
    if t == "drag":
        path = [(int(_get(p, "x")), int(_get(p, "y"))) for p in (_get(a, "path") or [])]
        return Action(Kind.DRAG, path=path, modifiers=_mods(_get(a, "keys")))
    if t == "scroll":
        return Action(Kind.SCROLL, x=int(_get(a, "x")), y=int(_get(a, "y")),
                      scroll_dx=_wheel(int(_get(a, "scroll_x", 0) or 0)),
                      scroll_dy=_wheel(int(_get(a, "scroll_y", 0) or 0)),
                      modifiers=_mods(_get(a, "keys")))
    if t == "type":
        text = _get(a, "text")
        if not isinstance(text, str):
            raise ValueError("type needs text")
        return Action(Kind.TYPE, text=text)
    if t == "keypress":
        return Action(Kind.KEY, keys=parse_key_list(list(_get(a, "keys") or [])))
    if t == "wait":
        return Action(Kind.WAIT, duration=2.0)
    if t == "screenshot":
        return Action(Kind.SCREENSHOT)
    raise ValueError(f"unsupported computer action: {t}")


def _data_url(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode()


class OpenAIProvider(Provider):
    name = "openai"

    def __init__(self, model: str = DEFAULT_MODEL, api_key: Optional[str] = None,
                 client: Any = None, reasoning_effort: Optional[str] = None):
        if client is None:
            import openai

            client = openai.OpenAI(api_key=api_key) if api_key else openai.OpenAI()
        self.client = client
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.instructions = ""
        self.previous_response_id: Optional[str] = None
        self.pending_input: list[dict[str, Any]] = []
        self.acknowledged: dict[str, list[dict[str, Any]]] = {}

    def tools(self) -> list[dict[str, Any]]:
        return [
            {"type": "computer"},
            {"type": "function", "name": "ask_user", "description": ASK_USER_DESCRIPTION,
             "parameters": ASK_USER_SCHEMA, "strict": True},
        ]

    def start(self, task, system_prompt, screenshot_png):
        self.instructions = system_prompt
        self.previous_response_id = None
        self.pending_input = [{"role": "user", "content": [
            {"type": "input_text", "text": f"Task: {task}\n\nHere is the current screen. Use the computer tool for UI interaction."},
            {"type": "input_image", "image_url": _data_url(screenshot_png), "detail": "original"},
        ]}]

    def acknowledge(self, call_id: str, checks: list[dict[str, Any]]) -> None:
        """Record that the human approved this call's pending safety checks."""
        self.acknowledged[call_id] = checks

    def next_turn(self) -> Turn:
        kwargs: dict[str, Any] = dict(model=self.model, tools=self.tools(), input=self.pending_input,
                                      instructions=self.instructions, truncation="auto")
        if self.previous_response_id:
            kwargs["previous_response_id"] = self.previous_response_id
        if self.reasoning_effort:
            kwargs["reasoning"] = {"effort": self.reasoning_effort}
        resp = self.client.responses.create(**kwargs)
        self.previous_response_id = resp.id
        self.pending_input = []

        turn = Turn()
        usage = getattr(resp, "usage", None)
        if usage is not None:
            turn.input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            turn.output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

        texts: list[str] = []
        for item in resp.output or []:
            t = _get(item, "type")
            if t == "message":
                for part in _get(item, "content") or []:
                    if _get(part, "type") == "output_text":
                        texts.append(_get(part, "text", ""))
            elif t == "computer_call":
                turn.calls.extend(self._parse_computer_call(item))
            elif t == "function_call":
                turn.calls.append(self._parse_function_call(item))
        turn.text = "\n".join(x for x in texts if x).strip()
        return turn

    def _parse_computer_call(self, item: Any) -> list[PendingCall]:
        call_id = _get(item, "call_id")
        checks = [
            {"id": _get(c, "id"), "code": _get(c, "code"), "message": _get(c, "message")}
            for c in (_get(item, "pending_safety_checks") or [])
        ]
        raw = _get(item, "actions")
        if raw is None:
            single = _get(item, "action")
            raw = [single] if single is not None else []
        if not raw:  # nothing to do but look at the screen
            raw = [{"type": "screenshot"}]
        calls = []
        for i, a in enumerate(raw):
            try:
                calls.append(PendingCall(call_id, parse_action(a), group=call_id,
                                         safety_checks=checks if i == 0 else []))
            except (ValueError, TypeError) as exc:
                calls.append(PendingCall(call_id, None, parse_error=str(exc), group=call_id,
                                         safety_checks=checks if i == 0 else []))
        return calls

    def _parse_function_call(self, item: Any) -> PendingCall:
        call_id = _get(item, "call_id")
        name = _get(item, "name")
        try:
            args = json.loads(_get(item, "arguments") or "{}")
            if name != "ask_user":
                raise ValueError(f"unknown function: {name}")
            return PendingCall(call_id, Action(Kind.ASK_USER, text=str(args.get("question", ""))), group="function")
        except (ValueError, TypeError) as exc:
            return PendingCall(call_id, None, parse_error=str(exc), group="function")

    def submit(self, results, screenshot_png):
        notes: list[str] = []
        done_groups: set[str] = set()
        for call, res in results:
            if call.group == "function":
                self.pending_input.append({"type": "function_call_output", "call_id": call.call_id,
                                           "output": res.text or ("OK" if res.ok else "error")})
                continue
            if not res.ok and res.text:
                notes.append(res.text)
            elif res.text and res.text != "OK":
                notes.append(res.text)
            if call.call_id in done_groups:
                continue
            done_groups.add(call.call_id)
        for call_id in done_groups:
            if screenshot_png is None:
                raise ValueError("OpenAI computer calls must be answered with a screenshot")
            out: dict[str, Any] = {"type": "computer_call_output", "call_id": call_id,
                                   "output": {"type": "computer_screenshot",
                                              "image_url": _data_url(screenshot_png),
                                              "detail": "original"}}
            if call_id in self.acknowledged:
                out["acknowledged_safety_checks"] = self.acknowledged.pop(call_id)
            self.pending_input.append(out)
        if notes:
            self.pending_input.append({"role": "user", "content": [
                {"type": "input_text", "text": "Notes from the last actions:\n- " + "\n- ".join(notes)}]})
