"""Claude computer use (Anthropic Messages API).

Supports the current client toolset (``computer_toolset_20260801``, no beta
header, one ``tool_use`` per member tool) and the earlier single-tool
versions (``computer_20251124`` / ``computer_20250124``, ``input.action``).
"""

from __future__ import annotations

import base64
from typing import Any, Optional

from ..actions import Action, Kind
from ..desktop.keys import parse_combo, parse_modifiers
from ..desktop.scaling import ScreenGeometry
from .base import ASK_USER_DESCRIPTION, ASK_USER_SCHEMA, PendingCall, Provider, Turn

TOOLSET = "computer_toolset_20260801"
LEGACY_BETAS = {
    "computer_20251124": "computer-use-2025-11-24",
    "computer_20250124": "computer-use-2025-01-24",
}
DEFAULT_MODEL = "claude-sonnet-5-5"
REMOVED_IMAGE_NOTE = "[older screenshot removed to save tokens]"

_CLICKS = {
    "left_click": ("left", 1),
    "right_click": ("right", 1),
    "middle_click": ("middle", 1),
    "double_click": ("left", 2),
    "triple_click": ("left", 3),
}


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump(exclude_none=True)
    return dict(vars(obj))


def _xy(value: Any, name: str) -> tuple[int, int]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{name} must be [x, y]")
    return int(value[0]), int(value[1])


def parse_action(name: str, params: dict[str, Any]) -> Action:
    """Translate one Claude computer action into an ``Action``."""
    if name in _CLICKS:
        button, clicks = _CLICKS[name]
        x = y = None
        if params.get("coordinate") is not None:
            x, y = _xy(params["coordinate"], "coordinate")
        return Action(Kind.CLICK, x=x, y=y, button=button, clicks=clicks,
                      modifiers=parse_modifiers(params.get("text")))
    if name == "screenshot":
        return Action(Kind.SCREENSHOT)
    if name == "zoom":
        region = params.get("region")
        if not isinstance(region, (list, tuple)) or len(region) != 4:
            raise ValueError("zoom region must be [x0, y0, x1, y1]")
        return Action(Kind.ZOOM, region=tuple(int(v) for v in region))  # type: ignore[arg-type]
    if name == "mouse_move":
        x, y = _xy(params.get("coordinate"), "coordinate")
        return Action(Kind.MOUSE_MOVE, x=x, y=y)
    if name == "left_click_drag":
        start = _xy(params.get("start_coordinate"), "start_coordinate")
        end = _xy(params.get("coordinate"), "coordinate")
        return Action(Kind.DRAG, path=[start, end], modifiers=parse_modifiers(params.get("text")))
    if name == "left_mouse_down":
        return Action(Kind.MOUSE_DOWN)
    if name == "left_mouse_up":
        return Action(Kind.MOUSE_UP)
    if name == "cursor_position":
        return Action(Kind.CURSOR_POSITION)
    if name == "scroll":
        direction = params.get("scroll_direction")
        amount = int(params.get("scroll_amount") or 3)
        dx = dy = 0
        if direction == "down":
            dy = amount
        elif direction == "up":
            dy = -amount
        elif direction == "right":
            dx = amount
        elif direction == "left":
            dx = -amount
        else:
            raise ValueError(f"bad scroll_direction: {direction!r}")
        x = y = None
        if params.get("coordinate") is not None:
            x, y = _xy(params["coordinate"], "coordinate")
        return Action(Kind.SCROLL, x=x, y=y, scroll_dx=dx, scroll_dy=dy,
                      modifiers=parse_modifiers(params.get("text")))
    if name == "type":
        text = params.get("text")
        if not isinstance(text, str):
            raise ValueError("type needs text")
        return Action(Kind.TYPE, text=text)
    if name == "key":
        return Action(Kind.KEY, keys=parse_combo(str(params.get("text", ""))),
                      repeat=int(params.get("repeat") or 1))
    if name == "hold_key":
        return Action(Kind.HOLD_KEY, keys=parse_combo(str(params.get("text", ""))),
                      duration=float(params.get("duration") or 1))
    if name == "wait":
        return Action(Kind.WAIT, duration=float(params.get("duration") or 1))
    raise ValueError(f"unsupported computer action: {name}")


def _image_block(png: bytes) -> dict[str, Any]:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(png).decode()}}


class AnthropicProvider(Provider):
    name = "anthropic"

    def __init__(self, geometry: ScreenGeometry, model: str = DEFAULT_MODEL,
                 tool_version: str = TOOLSET, max_tokens: int = 4096,
                 keep_images: int = 3, api_key: Optional[str] = None, client: Any = None):
        if tool_version != TOOLSET and tool_version not in LEGACY_BETAS:
            raise ValueError(f"unknown Claude computer tool version: {tool_version}")
        if client is None:
            import anthropic

            client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        self.client = client
        self.geometry = geometry
        self.model = model
        self.tool_version = tool_version
        self.max_tokens = max_tokens
        self.keep_images = max(1, keep_images)
        self.messages: list[dict[str, Any]] = []
        self.system: list[dict[str, Any]] = []

    # -- request building --------------------------------------------------
    @property
    def is_toolset(self) -> bool:
        return self.tool_version == TOOLSET

    def tools(self) -> list[dict[str, Any]]:
        if self.is_toolset:
            computer: dict[str, Any] = {"type": TOOLSET}
        else:
            computer = {"type": self.tool_version, "name": "computer",
                        "display_width_px": self.geometry.model_w,
                        "display_height_px": self.geometry.model_h}
        ask = {"name": "ask_user", "description": ASK_USER_DESCRIPTION,
               "input_schema": ASK_USER_SCHEMA, "cache_control": {"type": "ephemeral"}}
        return [computer, ask]

    def start(self, task, system_prompt, screenshot_png):
        self.system = [{"type": "text", "text": system_prompt, "cache_control": {"type": "ephemeral"}}]
        self.messages = [{"role": "user", "content": [
            {"type": "text", "text": f"Task: {task}\n\nHere is the current screen."},
            _image_block(screenshot_png),
        ]}]

    def _create(self):
        kwargs = dict(model=self.model, max_tokens=self.max_tokens, system=self.system,
                      tools=self.tools(), messages=self.messages)
        if self.is_toolset:
            return self.client.messages.create(**kwargs)
        return self.client.beta.messages.create(betas=[LEGACY_BETAS[self.tool_version]], **kwargs)

    # -- turn handling -----------------------------------------------------
    def next_turn(self) -> Turn:
        self._prune_images()
        resp = self._create()
        content = list(resp.content)
        self.messages.append({"role": "assistant", "content": content})

        turn = Turn()
        usage = getattr(resp, "usage", None)
        if usage is not None:
            turn.input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
            turn.output_tokens = int(getattr(usage, "output_tokens", 0) or 0)

        texts: list[str] = []
        for block in content:
            btype = getattr(block, "type", None)
            if btype == "text":
                texts.append(block.text)
            elif btype == "tool_use":
                turn.calls.append(self._parse_tool_use(block))
        turn.text = "\n".join(t for t in texts if t).strip()
        return turn

    def _parse_tool_use(self, block: Any) -> PendingCall:
        call_id = block.id
        name = block.name
        params = _as_dict(getattr(block, "input", None))
        toolset = getattr(block, "toolset_name", None)
        group = toolset or name
        try:
            if name == "ask_user" and not toolset:
                return PendingCall(call_id, Action(Kind.ASK_USER, text=str(params.get("question", ""))), group=group)
            if toolset == "computer":
                return PendingCall(call_id, parse_action(name, params), group=group)
            if name == "computer":
                params = dict(params)
                action_name = params.pop("action", None)
                if not action_name:
                    raise ValueError("computer call without an action")
                return PendingCall(call_id, parse_action(str(action_name), params), group=group)
            raise ValueError(f"unknown tool: {name}")
        except (ValueError, TypeError) as exc:
            return PendingCall(call_id, None, parse_error=str(exc), group=group)

    def submit(self, results, screenshot_png):
        blocks: list[dict[str, Any]] = []
        for i, (call, res) in enumerate(results):
            content: list[dict[str, Any]] = []
            if res.text or not res.ok:
                content.append({"type": "text", "text": res.text or "error"})
            if res.image_png:
                content.append(_image_block(res.image_png))
            is_last = i == len(results) - 1
            if is_last and screenshot_png and not res.image_png:
                if not content:
                    content.append({"type": "text", "text": "OK. Screen after your actions:"})
                content.append(_image_block(screenshot_png))
            if not content:
                content.append({"type": "text", "text": "OK"})
            block: dict[str, Any] = {"type": "tool_result", "tool_use_id": call.call_id, "content": content}
            if call.group == "computer" and self.is_toolset:
                block["toolset_name"] = "computer"
            if not res.ok:
                block["is_error"] = True
            blocks.append(block)
        self.messages.append({"role": "user", "content": blocks})

    def _prune_images(self) -> None:
        """Keep only the newest ``keep_images`` screenshots in the history."""
        seen = 0

        def prune(items: list[dict[str, Any]]) -> None:
            nonlocal seen
            for j in range(len(items) - 1, -1, -1):
                item = items[j]
                if item.get("type") == "tool_result" and isinstance(item.get("content"), list):
                    prune(item["content"])
                elif item.get("type") == "image":
                    seen += 1
                    if seen > self.keep_images:
                        items[j] = {"type": "text", "text": REMOVED_IMAGE_NOTE}

        for msg in reversed(self.messages):
            if msg["role"] == "user" and isinstance(msg["content"], list):
                prune(msg["content"])
