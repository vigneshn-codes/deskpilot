"""Vision + function-calling provider for models WITHOUT a native computer-use tool.

Works with:
* Ollama (local, free, private) via its native ``/api/chat`` endpoint
* Any OpenAI-compatible Chat Completions endpoint - e.g. Google Gemini's free
  tier or OpenRouter - via the ``openai`` SDK with a custom ``base_url``.

The model gets plain function tools (click, type_text, press_keys, scroll, ...)
plus the latest screenshot as an image. Small local models are less precise
than dedicated computer-use models, so this provider is built to be forgiving:
it accepts numbers as strings, recovers tool calls written as JSON text, and
keeps only the newest screenshot(s) in context so each step stays fast.
"""

from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from typing import Any, Optional

from ..actions import Action, Kind
from ..desktop.keys import parse_combo, parse_modifiers
from ..desktop.scaling import ScreenGeometry
from .base import ASK_USER_DESCRIPTION, PendingCall, Provider, Turn

GRID = 1000  # "norm1000": coordinates on a 0-1000 grid, the convention Gemini/Gemma/Qwen-VL use
REMOVED_IMAGE_NOTE = "[older screenshot removed to save tokens]"

PRESETS: dict[str, dict[str, Any]] = {
    "ollama": {"backend": "ollama", "model": "gemma4:e4b", "base_url": "http://localhost:11434",
               "key_env": None},
    "gemini": {"backend": "openai", "model": "gemini-3.8-flash",
               "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
               "key_env": "GEMINI_API_KEY"},
    "openrouter": {"backend": "openai", "model": "google/gemma-4-31b-it:free",
                   "base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    # Free-tier providers with OpenAI-compatible APIs. Defaults are vision-capable
    # models; text-only models (e.g. llama-3.1-8b-instant) cannot see the screen.
    # reasoning "none": Groq's Qwen 3.8 skips its thinking step -> much faster turns
    "groq": {"backend": "openai", "model": "qwen/qwen3.8-27b",
             "base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY", "reasoning": "none"},
    "nvidia": {"backend": "openai", "model": "meta/llama-4-maverick-17b-128e-instruct",
               "base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY"},
    "mistral": {"backend": "openai", "model": "mistral-small-latest",
                "base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY"},
    "cerebras": {"backend": "openai", "model": "qwen-3.8-27b",
                 "base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY"},
    "sambanova": {"backend": "openai", "model": "Llama-4-Maverick-17B-128E-Instruct",
                  "base_url": "https://api.sambanova.ai/v1", "key_env": "SAMBANOVA_API_KEY"},
}

# How tool calls are exchanged with the model:
#   native - the API's function calling (best when the model supports it well)
#   json   - no tools parameter; the model answers with one JSON object we parse ourselves
#   auto   - start native, switch to json for the rest of the run if native calling breaks
TOOL_MODES = ("auto", "native", "json")


def safe_http_url(url: str) -> str:
    """Only allow http(s) URLs for model endpoints (blocks file://, ftp:// and other urllib schemes)."""
    from urllib.parse import urlparse

    parsed = urlparse(url or "")
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"endpoint must be an http:// or https:// URL, got {url!r}")
    return url.rstrip("/")


class ToolCallFormatError(RuntimeError):
    """The server could not parse the model's tool call (e.g. Ollama HTTP 500 on bad JSON)."""


def _coord_doc(mode: str, w: int, h: int) -> str:
    if mode == "pixels":
        return f"Pixel coordinate in the screenshot ({w}x{h}); (0,0) is the top-left corner."
    return (f"Position on a 0-{GRID} grid over the screenshot: x=0 is the left edge, x={GRID} the right edge, "
            f"y=0 the top edge, y={GRID} the bottom edge.")


def build_tools(coords: str, w: int, h: int) -> list[dict[str, Any]]:
    cx = {"type": "integer", "description": _coord_doc(coords, w, h)}
    cy = {"type": "integer", "description": "Vertical position, same scale as x."}

    def fn(name: str, desc: str, props: dict[str, Any], required: list[str]) -> dict[str, Any]:
        return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
            "type": "object", "properties": props, "required": required}}}

    return [
        fn("click", "Click at a position on the screen.", {
            "x": cx, "y": cy,
            "button": {"type": "string", "enum": ["left", "right", "middle"], "description": "Default left."},
            "clicks": {"type": "integer", "description": "1 = single, 2 = double, 3 = triple click. Default 1."},
            "modifiers": {"type": "string", "description": "Keys held while clicking, e.g. 'cmd' or 'shift'. Optional."},
        }, ["x", "y"]),
        fn("type_text", "Type text into the focused field. Click the field first if it is not focused.", {
            "text": {"type": "string"}}, ["text"]),
        fn("press_keys", "Press a key or shortcut, e.g. 'enter', 'esc', 'tab', 'cmd+space', 'cmd+t', 'cmd+shift+4'.", {
            "keys": {"type": "string"},
            "repeat": {"type": "integer", "description": "How many times to press. Default 1."}}, ["keys"]),
        fn("scroll", "Scroll with the mouse over a position.", {
            "x": cx, "y": cy,
            "direction": {"type": "string", "enum": ["up", "down", "left", "right"]},
            "amount": {"type": "integer", "description": "Scroll steps, default 5."}}, ["x", "y", "direction"]),
        fn("drag", "Drag with the left mouse button from one position to another.", {
            "from_x": cx, "from_y": cy, "to_x": cx, "to_y": cy}, ["from_x", "from_y", "to_x", "to_y"]),
        fn("move_mouse", "Move the mouse pointer (e.g. to reveal a hover menu).", {"x": cx, "y": cy}, ["x", "y"]),
        fn("wait", "Wait for the screen to finish loading.", {
            "seconds": {"type": "number", "description": "1-10 seconds, default 2."}}, []),
        fn("ask_user", ASK_USER_DESCRIPTION, {"question": {"type": "string"}}, ["question"]),
        fn("finish", "Call this when the task is complete (or impossible) with a short summary for the user.", {
            "summary": {"type": "string"}}, ["summary"]),
    ]


TOOL_GUIDE = """
## Tools and coordinates
- You control the computer ONLY by calling tools. Call exactly one tool per reply.
- After every action you receive a new screenshot. Look at it before choosing the next action.
- {coord_rule}
- Aim for the CENTER of the button, field or icon you want.
- When the task is done, call finish with a short summary. Do not stop without calling finish.
"""

NUDGE = ("Do not describe the action - perform it by calling one of the tools now. "
         "If the task is already complete, call finish with a summary.")

JSON_GUIDE = """
## How to act (IMPORTANT)
- Reply with exactly ONE JSON object and nothing else - no prose, no code fences:
  {{"name": "<tool>", "arguments": {{...}}}}
- Every argument must have a quoted name, e.g. {{"name": "click", "arguments": {{"x": 500, "y": 300}}}}
- After every action you receive a new screenshot. Look at it before choosing the next action.
- {coord_rule}
- Aim for the CENTER of the button, field or icon you want.
- When the task is done reply {{"name": "finish", "arguments": {{"summary": "..."}}}}

Available tools:
{tool_list}
"""

JSON_NUDGE = ('Your last reply was not a valid action. Reply with exactly one JSON object like '
              '{"name": "click", "arguments": {"x": 500, "y": 300}} and nothing else.')

_TOOL_ERROR_HINTS = ("invalid character", "error parsing tool call", "unmarshal", "tool call",
                     "tool_call", "function call", "does not support tools", "tools is not supported",
                     "tool use", "tool_choice", "failed to parse")


def _looks_like_tool_error(message: str) -> bool:
    low = message.lower()
    return any(h in low for h in _TOOL_ERROR_HINTS)


def tool_list_text(tools: list[dict[str, Any]]) -> str:
    lines = []
    for t in tools:
        f = t["function"]
        props = f["parameters"]["properties"]
        req = set(f["parameters"].get("required", []))
        args = ", ".join(f"{k}{'' if k in req else '?'}" for k in props)
        lines.append(f"- {f['name']}({args}): {f['description']}")
    return "\n".join(lines)


class ChatToolProvider(Provider):
    """Screenshot + function tools over Ollama or an OpenAI-compatible API."""

    def __init__(self, geometry: ScreenGeometry, *, preset: str = "ollama", model: Optional[str] = None,
                 base_url: Optional[str] = None, api_key: Optional[str] = None, coords: str = "norm1000",
                 keep_images: int = 1, num_ctx: int = 16384, think: bool = False, temperature: float = 0.1,
                 timeout: Optional[float] = None, max_retries: int = 2, reasoning: Optional[str] = None, max_nudges: int = 1, tool_mode: str = "auto",
                 client: Any = None, http_post: Any = None):
        if preset not in PRESETS:
            raise ValueError(f"unknown preset {preset!r}; choose from {', '.join(PRESETS)}")
        if coords not in ("norm1000", "pixels"):
            raise ValueError("coords must be 'norm1000' or 'pixels'")
        if tool_mode not in TOOL_MODES:
            raise ValueError(f"tool_mode must be one of {', '.join(TOOL_MODES)}")
        cfg = PRESETS[preset]
        self.name = preset
        self.backend = cfg["backend"]
        self.model = model or cfg["model"]
        self.base_url = safe_http_url(base_url or cfg["base_url"])
        self.geometry = geometry
        self.coords = coords
        self.keep_images = max(1, keep_images)
        self.num_ctx = num_ctx
        self.think = think
        self.temperature = temperature
        # Local models can be slow on the first step (loading into memory); cloud models should answer
        # within ~2 minutes - anything longer is usually a stuck queue on a free endpoint.
        self.timeout = float(timeout) if timeout else (300.0 if cfg["backend"] == "ollama" else 120.0)
        self.max_nudges = max(0, max_nudges)
        self.tool_mode = tool_mode
        # the mode actually in use right now ("auto" starts native and may fall back to json)
        self.active_mode = "json" if tool_mode == "json" else "native"
        self.key_env = cfg["key_env"]
        # reasoning_effort for OpenAI-compatible APIs. Preset default applies only to the preset's own
        # model; "off" sends nothing.
        if reasoning is None and model in (None, cfg["model"]):
            reasoning = cfg.get("reasoning")
        self.reasoning = None if reasoning in (None, "", "off") else reasoning
        self._http_post = http_post or self._urllib_post
        self.client = client
        if self.backend == "openai" and client is None:
            import os

            import openai

            key = api_key or (os.environ.get(cfg["key_env"]) if cfg["key_env"] else None)
            if not key:
                raise ValueError(f"{cfg['key_env']} is not set")
            # max_retries: the SDK backs off and retries 429s / timeouts (common on free tiers)
            self.client = openai.OpenAI(api_key=key, base_url=self.base_url + "/", max_retries=max_retries,
                                        timeout=self.timeout)
        self.tools = build_tools(coords, geometry.model_w, geometry.model_h)
        # History in a neutral (OpenAI chat) shape; images stored separately as raw PNG bytes.
        self.messages: list[dict[str, Any]] = []
        self._call_seq = 0
        self._finished_summary: Optional[str] = None

    # ------------------------------------------------------------------ setup
    def start(self, task, system_prompt, screenshot_png):
        g = self.geometry
        rule = ("Coordinates are on a 0-1000 grid: (0,0) top-left, (1000,1000) bottom-right, (500,500) the center "
                "of the screen." if self.coords == "norm1000"
                else f"Coordinates are pixels of the {g.model_w}x{g.model_h} screenshot.")
        self._base_system = system_prompt
        self._coord_rule = rule
        self.messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Task: {task}\n\nHere is the current screen.", "image": screenshot_png},
        ]
        self._finished_summary = None

    # ------------------------------------------------------------- coordinate
    def _to_model(self, x: Any, y: Any) -> tuple[int, int]:
        fx, fy = float(x), float(y)
        g = self.geometry
        if self.coords == "norm1000":
            fx, fy = fx * g.model_w / GRID, fy * g.model_h / GRID
        return g.clamp_model(round(fx), round(fy))

    # ---------------------------------------------------------------- parsing
    def parse_call(self, name: str, args: dict[str, Any]) -> Action:
        name = (name or "").strip()
        if name == "click":
            x, y = self._to_model(args["x"], args["y"])
            button = str(args.get("button") or "left").lower()
            if button not in ("left", "right", "middle"):
                button = "left"
            clicks = int(args.get("clicks") or 1)
            return Action(Kind.CLICK, x=x, y=y, button=button, clicks=min(max(clicks, 1), 3),
                          modifiers=parse_modifiers(args.get("modifiers") or None))
        if name == "type_text":
            text = args.get("text")
            if not isinstance(text, str) or not text:
                raise ValueError("type_text needs non-empty text")
            return Action(Kind.TYPE, text=text)
        if name == "press_keys":
            return Action(Kind.KEY, keys=parse_combo(str(args.get("keys", ""))),
                          repeat=int(args.get("repeat") or 1))
        if name == "scroll":
            x, y = self._to_model(args["x"], args["y"])
            amount = int(args.get("amount") or 5)
            direction = str(args.get("direction", "down")).lower()
            dx = {"left": -amount, "right": amount}.get(direction, 0)
            dy = {"up": -amount, "down": amount}.get(direction, 0)
            if not dx and not dy:
                raise ValueError(f"bad scroll direction: {direction}")
            return Action(Kind.SCROLL, x=x, y=y, scroll_dx=dx, scroll_dy=dy)
        if name == "drag":
            return Action(Kind.DRAG, path=[self._to_model(args["from_x"], args["from_y"]),
                                           self._to_model(args["to_x"], args["to_y"])])
        if name == "move_mouse":
            x, y = self._to_model(args["x"], args["y"])
            return Action(Kind.MOUSE_MOVE, x=x, y=y)
        if name == "wait":
            return Action(Kind.WAIT, duration=min(max(float(args.get("seconds") or 2), 0.5), 10.0))
        if name == "ask_user":
            return Action(Kind.ASK_USER, text=str(args.get("question", "")))
        raise ValueError(f"unknown tool: {name}")

    # ------------------------------------------------------------------ turns
    def next_turn(self) -> Turn:
        self._prune_images()
        tin = tout = 0
        nudges = format_errors = 0
        while True:
            try:
                text, raw_calls, i, o = self._chat_once()
            except ToolCallFormatError as exc:
                # The model produced a tool call the server could not parse (e.g. gemma writing
                # {500, 300} instead of {"x": 500, "y": 300}). Switch to JSON mode / retry.
                format_errors += 1
                if format_errors > 2:
                    raise RuntimeError(f"{self.model} keeps producing malformed tool calls ({exc}). "
                                       f"Try another model, e.g. --model qwen3-vl:8b") from exc
                if self.tool_mode == "auto" and self.active_mode == "native":
                    self.active_mode = "json"
                continue
            tin, tout = tin + i, tout + o
            if not raw_calls and text:
                recovered = recover_tool_calls(text)
                if recovered:
                    raw_calls, text = recovered, ""
            if raw_calls or nudges >= self.max_nudges:
                break
            # Small models sometimes describe the next step instead of doing it. Nudge once.
            nudges += 1
            self.messages.append({"role": "assistant", "content": text or ""})
            self.messages.append({"role": "user", "content": JSON_NUDGE if self.active_mode == "json" else NUDGE})

        turn = Turn(input_tokens=tin, output_tokens=tout)
        assistant: dict[str, Any] = {"role": "assistant", "content": text or ""}
        stored_calls = []
        summary: Optional[str] = None
        for call in raw_calls:
            name, args = call[0], call[1]
            self._call_seq += 1
            cid = (call[2] if len(call) > 2 and call[2] else None) or f"call_{self._call_seq}"
            stored_calls.append({"id": cid, "name": name, "arguments": args})
            if name == "finish":
                summary = str(args.get("summary") or text or "Done.")
                continue
            try:
                turn.calls.append(PendingCall(cid, self.parse_call(name, args), group=name))
            except (KeyError, ValueError, TypeError) as exc:
                missing = f"missing argument {exc}" if isinstance(exc, KeyError) else str(exc)
                turn.calls.append(PendingCall(cid, None, parse_error=f"{name}: {missing}", group=name))
        if stored_calls:
            assistant["tool_calls"] = stored_calls
        self.messages.append(assistant)

        if summary is not None and not turn.calls:
            turn.text = summary
        elif summary is not None:
            # finish mixed with actions: run the actions, ignore finish this round
            self.messages[-1]["tool_calls"] = [c for c in stored_calls if c["name"] != "finish"]
            turn.text = text
        else:
            turn.text = text
        return turn

    def submit(self, results, screenshot_png):
        notes = []
        for call, res in results:
            content = res.text or ("OK" if res.ok else "error")
            if not res.ok:
                content = f"ERROR: {content}"
            self.messages.append({"role": "tool", "tool_call_id": call.call_id, "name": call.group or "",
                                  "content": content})
            if not res.ok:
                notes.append(content)
        prompt = "Here is the screen after your action. What is the next single action?"
        if notes:
            prompt = "The last action had a problem: " + " | ".join(notes) + "\n" + prompt
        self.messages.append({"role": "user", "content": prompt, "image": screenshot_png})

    def _prune_images(self) -> None:
        seen = 0
        for msg in reversed(self.messages):
            if msg.get("image") is not None:
                seen += 1
                if seen > self.keep_images:
                    msg["image"] = None
                    msg["content"] = f"{msg['content']}\n{REMOVED_IMAGE_NOTE}"

    # --------------------------------------------------------------- backends
    def _chat_once(self):
        if self.backend == "ollama":
            return self._chat_ollama()
        return self._chat_openai()

    def system_text(self) -> str:
        if self.active_mode == "json":
            return self._base_system + JSON_GUIDE.format(coord_rule=self._coord_rule,
                                                         tool_list=tool_list_text(self.tools))
        return self._base_system + TOOL_GUIDE.format(coord_rule=self._coord_rule)

    def wire_messages(self) -> list[dict[str, Any]]:
        """History for the current tool mode (neutral shape; backends add their own format)."""
        out: list[dict[str, Any]] = []
        for m in self.messages:
            m = dict(m)
            if m["role"] == "system":
                m["content"] = self.system_text()
            elif self.active_mode == "json":
                if m["role"] == "assistant" and m.get("tool_calls"):
                    m = {"role": "assistant", "content": "\n".join(
                        json.dumps({"name": c["name"], "arguments": c["arguments"]}) for c in m["tool_calls"])}
                elif m["role"] == "tool":
                    m = {"role": "user", "content": f"Result of {m.get('name') or 'action'}: {m['content']}"}
                if out and m["role"] == "user" and out[-1]["role"] == "user":
                    prev = out[-1]
                    prev["content"] = f"{prev['content']}\n{m['content']}"
                    if m.get("image") is not None:
                        prev["image"] = m["image"]
                    continue
            out.append(m)
        return out

    def ollama_payload(self) -> dict[str, Any]:
        msgs = []
        for m in self.wire_messages():
            out: dict[str, Any] = {"role": m["role"], "content": m.get("content") or ""}
            if m.get("image") is not None:
                out["images"] = [base64.b64encode(m["image"]).decode()]
            if m.get("tool_calls"):
                out["tool_calls"] = [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                     for c in m["tool_calls"]]
            if m["role"] == "tool":
                out["tool_name"] = m.get("name", "")
            msgs.append(out)
        payload: dict[str, Any] = {"model": self.model, "messages": msgs, "stream": False,
                                   "think": self.think, "keep_alive": "30m",
                                   "options": {"num_ctx": self.num_ctx, "temperature": self.temperature}}
        if self.active_mode == "native":
            payload["tools"] = self.tools
        return payload

    def _chat_ollama(self):
        data = self._http_post(f"{self.base_url}/api/chat", self.ollama_payload())
        msg = data.get("message") or {}
        calls = []
        for c in msg.get("tool_calls") or []:
            f = c.get("function") or {}
            args = f.get("arguments") or {}
            if isinstance(args, str):
                args = _loads_lenient(args) or {}
            calls.append((f.get("name", ""), args))
        return (msg.get("content") or "").strip(), calls, int(data.get("prompt_eval_count") or 0), \
            int(data.get("eval_count") or 0)

    def openai_messages(self) -> list[dict[str, Any]]:
        msgs = []
        for m in self.wire_messages():
            role = m["role"]
            if role == "tool":
                msgs.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
            elif role == "assistant":
                out: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
                if m.get("tool_calls"):
                    out["tool_calls"] = [{"id": c["id"], "type": "function", "function": {
                        "name": c["name"], "arguments": json.dumps(c["arguments"])}} for c in m["tool_calls"]]
                msgs.append(out)
            elif m.get("image") is not None:
                url = _jpeg_data_url(m["image"])  # JPEG keeps requests small for free-tier size limits
                msgs.append({"role": role, "content": [{"type": "text", "text": m["content"]},
                                                       {"type": "image_url", "image_url": {"url": url}}]})
            else:
                msgs.append({"role": role, "content": m["content"]})
        return msgs

    def _chat_openai(self):
        import openai

        kwargs: dict[str, Any] = dict(model=self.model, messages=self.openai_messages(),
                                      temperature=self.temperature)
        if self.active_mode == "native":
            kwargs["tools"] = self.tools
        if self.reasoning:
            kwargs["extra_body"] = {"reasoning_effort": self.reasoning}
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except openai.APIStatusError as exc:
            detail = _error_text(exc)
            if exc.status_code in (400, 422, 500) and _looks_like_tool_error(detail):
                raise ToolCallFormatError(detail) from exc
            raise RuntimeError(self._friendly_api_error(exc.status_code, detail)) from exc
        except openai.APITimeoutError as exc:
            raise RuntimeError(
                f"{self.name} did not answer within {self.timeout:.0f}s (tried {self.client.max_retries + 1} times). "
                f"'{self.model}' may be overloaded or queued on the free tier. Try a faster vision model with "
                f"--model, another --provider, or raise DESKPILOT_TIMEOUT.") from exc
        except openai.APIConnectionError as exc:
            raise RuntimeError(f"Cannot reach {self.name} at {self.base_url}: {exc}") from exc
        msg = resp.choices[0].message
        calls = []
        for c in msg.tool_calls or []:
            calls.append((c.function.name, _loads_lenient(c.function.arguments or "{}") or {}, c.id))
        usage = getattr(resp, "usage", None)
        text = re.sub(r"<think>.*?</think>", "", msg.content or "", flags=re.S).strip()
        return text, calls, int(getattr(usage, "prompt_tokens", 0) or 0), \
            int(getattr(usage, "completion_tokens", 0) or 0)

    def _friendly_api_error(self, status: int, detail: str) -> str:
        if status in (401, 403):
            return f"{self.name} rejected the API key ({status}). Check {self.key_env} in your .env. {detail}"
        if status == 404:
            return (f"{self.name} has no model '{self.model}' ({detail}). Pick a vision model your account "
                    f"can use and pass it with --model.")
        if status == 429:
            return (f"{self.name} rate limit reached even after retries ({detail}). Free tiers cap requests "
                    f"per minute/day - wait a bit, or switch with --provider.")
        return f"{self.name} returned HTTP {status}: {detail}"

    def _urllib_post(self, url: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:  # nosec B310 - http(s) only, see safe_http_url
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as exc:
            body = exc.read().decode(errors="replace")[:500]
            if exc.code == 404 and "not found" in body.lower():
                raise RuntimeError(f"Ollama model '{self.model}' is not installed. Run: ollama pull {self.model}") from exc
            if exc.code == 500 and _looks_like_tool_error(body):
                raise ToolCallFormatError(body) from exc
            raise RuntimeError(f"Ollama returned HTTP {exc.code}: {body}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Cannot reach Ollama at {self.base_url}. Is it running? Start the Ollama app "
                               f"or run: ollama serve  ({exc.reason})") from exc


# ---------------------------------------------------------------- helpers
def _loads_lenient(text: str) -> Optional[dict[str, Any]]:
    """json.loads, plus a repair pass for unquoted keys and single quotes ({x: 5, 'y': 6})."""
    if not isinstance(text, str):
        return None
    attempts = [text]
    fixed = re.sub(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', text)
    attempts.append(fixed)
    attempts.append(fixed.replace("'", '"'))
    for cand in attempts:
        try:
            val = json.loads(cand)
            return val if isinstance(val, dict) else None
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _jpeg_data_url(png: bytes, quality: int = 85) -> str:
    import io

    from PIL import Image

    img = Image.open(io.BytesIO(png)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _error_text(exc: Any) -> str:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", body)
        if isinstance(err, dict):
            return str(err.get("message") or err)
        return str(err)
    return str(getattr(exc, "message", "") or exc)


_TOOL_NAMES = {"click", "type_text", "press_keys", "scroll", "drag", "move_mouse", "wait", "ask_user", "finish"}


def recover_tool_calls(text: str) -> list[tuple[str, dict[str, Any]]]:
    """Small models sometimes write the tool call as JSON text instead of calling it.

    Accepts {"name": ..., "arguments": {...}} / {"tool": ..., "parameters": {...}},
    optionally inside a ```json fence. Returns [] if nothing usable is found.
    """
    candidates = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if not candidates:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            candidates = [text[start:end + 1]]
    out = []
    for cand in candidates:
        obj = _loads_lenient(cand)
        if not obj:
            continue
        name = obj.get("name") or obj.get("tool") or obj.get("function")
        args = obj.get("arguments") or obj.get("parameters") or obj.get("args") or {}
        if isinstance(args, str):
            args = _loads_lenient(args) or {}
        if isinstance(name, str) and name in _TOOL_NAMES and isinstance(args, dict):
            out.append((name, args))
    return out[:1]


def check_ollama(base_url: str = "http://localhost:11434", model: str = "gemma4:e4b",
                 timeout: float = 5.0) -> tuple[bool, str]:
    """Used by `deskpilot doctor`: is Ollama running and is the model pulled?"""
    try:
        base_url = safe_http_url(base_url)
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=timeout) as r:  # nosec B310 - scheme checked
            tags = json.loads(r.read().decode())
    except Exception as exc:
        return False, f"not reachable at {base_url} ({exc}) - open the Ollama app or run: ollama serve"
    names = {m.get("name") for m in tags.get("models", [])} | {m.get("model") for m in tags.get("models", [])}
    if model in names or f"{model}:latest" in names:
        return True, f"running, {model} installed"
    return False, f"running, but {model} is not installed - run: ollama pull {model}"


__all__ = ["ChatToolProvider", "PRESETS", "build_tools", "check_ollama", "recover_tool_calls"]
