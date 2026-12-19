"""Ollama + OpenAI-compatible (Gemini/OpenRouter) provider tests.

A real HTTP server on localhost mimics Ollama's /api/chat and /api/tags, so the
exact JSON DeskPilot sends over the wire is checked end to end.
"""

import base64
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx2 as httpx
import openai
import pytest

from deskpilot import cli
from deskpilot.actions import ActionResult, Kind
from deskpilot.desktop.scaling import ScreenGeometry
from deskpilot.providers.chat_provider import ChatToolProvider, check_ollama, recover_tool_calls

from .conftest import tiny_png

GEOM = ScreenGeometry.build((2880, 1800), (1440, 900), max_width=1024, max_height=640)


class FakeOllama:
    """Serves scripted /api/chat replies and records every request."""

    def __init__(self, replies, models=("gemma4:e4b",)):
        self.replies = list(replies)
        self.requests = []
        self.models = models
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    self._send(200, {"models": [{"name": m, "model": m} for m in outer.models]})
                else:
                    self._send(404, {"error": "not found"})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(body)
                if body.get("model") not in outer.models:
                    self._send(404, {"error": f"model '{body.get('model')}' not found"})
                    return
                self._send(200, outer.replies.pop(0))

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()


def reply(content="", tool_calls=None):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in tool_calls]
    return {"model": "gemma4:e4b", "message": msg, "done": True, "prompt_eval_count": 800, "eval_count": 20}


@pytest.fixture
def fake_ollama():
    servers = []

    def make(replies, **kw):
        s = FakeOllama(replies, **kw)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def test_ollama_wire_format_and_coordinate_mapping(fake_ollama):
    srv = fake_ollama([
        reply(tool_calls=[("click", {"x": 500, "y": 500})]),
        reply(tool_calls=[("finish", {"summary": "Opened it."})]),
    ])
    p = ChatToolProvider(GEOM, preset="ollama", base_url=srv.url)
    p.start("open notes", "SYSTEM", tiny_png())
    turn = p.next_turn()
    a = turn.calls[0].action
    assert a.kind == Kind.CLICK and (a.x, a.y) == (512, 320)  # centre of the 1024x640 screenshot
    assert turn.input_tokens == 800

    req = srv.requests[0]
    assert req["model"] == "gemma4:e4b" and req["stream"] is False and req["think"] is False
    assert req["options"]["num_ctx"] == 16384 and req["keep_alive"] == "30m"
    assert {t["function"]["name"] for t in req["tools"]} >= {"click", "type_text", "press_keys", "finish"}
    assert req["messages"][0]["role"] == "system" and "0-1000 grid" in req["messages"][0]["content"]
    assert base64.b64decode(req["messages"][1]["images"][0]) == tiny_png()

    p.submit([(turn.calls[0], ActionResult(text="OK"))], tiny_png((10, 10, 10)))
    turn2 = p.next_turn()
    assert turn2.done and turn2.text == "Opened it."
    msgs = srv.requests[1]["messages"]
    assert msgs[2]["tool_calls"][0]["function"] == {"name": "click", "arguments": {"x": 500, "y": 500}}
    assert msgs[3] == {"role": "tool", "content": "OK", "tool_name": "click"}
    # only the newest screenshot is sent (keep_images=1) -> fast local steps
    assert [("images" in m) for m in msgs] == [False, False, False, False, True]
    assert "older screenshot removed" in msgs[1]["content"]


def test_ollama_recovers_json_text_and_nudges(fake_ollama):
    srv = fake_ollama([
        reply("I will now press cmd+space to open Spotlight."),  # describes instead of acting
        reply('```json\n{"name": "press_keys", "arguments": {"keys": "cmd+space"}}\n```'),  # JSON as text
    ])
    p = ChatToolProvider(GEOM, preset="ollama", base_url=srv.url)
    p.start("t", "S", tiny_png())
    turn = p.next_turn()
    assert len(srv.requests) == 2  # one nudge
    assert "perform it by calling one of the tools" in srv.requests[1]["messages"][-1]["content"]
    assert turn.calls[0].action.keys == ["command", "space"]


def test_ollama_string_numbers_and_bad_args(fake_ollama):
    srv = fake_ollama([reply(tool_calls=[("scroll", {"x": "250", "y": "750", "direction": "down"}),
                                         ("click", {"y": 10})])])
    p = ChatToolProvider(GEOM, preset="ollama", base_url=srv.url)
    p.start("t", "S", tiny_png())
    turn = p.next_turn()
    s = turn.calls[0].action
    assert s.kind == Kind.SCROLL and (s.x, s.y, s.scroll_dy) == (256, 480, 5)
    assert turn.calls[1].action is None and "missing argument 'x'" in turn.calls[1].parse_error


def test_ollama_missing_model_and_unreachable(fake_ollama):
    srv = fake_ollama([], models=("llama3:8b",))
    p = ChatToolProvider(GEOM, preset="ollama", base_url=srv.url)
    p.start("t", "S", tiny_png())
    with pytest.raises(RuntimeError, match="ollama pull gemma4:e4b"):
        p.next_turn()
    ok, detail = check_ollama(srv.url, "gemma4:e4b")
    assert not ok and "ollama pull gemma4:e4b" in detail
    assert check_ollama(srv.url, "llama3:8b")[0]
    ok, detail = check_ollama("http://127.0.0.1:9", "gemma4:e4b", timeout=1)
    assert not ok and "not reachable" in detail


def test_recover_tool_calls_variants():
    assert recover_tool_calls('{"tool": "click", "parameters": {"x": 1, "y": 2}}') == [("click", {"x": 1, "y": 2})]
    assert recover_tool_calls("sure! {\"name\": \"finish\", \"arguments\": \"{\\\"summary\\\": \\\"ok\\\"}\"}") == \
        [("finish", {"summary": "ok"})]
    assert recover_tool_calls("no json here") == []
    assert recover_tool_calls('{"name": "rm_rf", "arguments": {}}') == []


def test_pixel_coordinate_mode(fake_ollama):
    srv = fake_ollama([reply(tool_calls=[("click", {"x": 100, "y": 50})])])
    p = ChatToolProvider(GEOM, preset="ollama", base_url=srv.url, coords="pixels")
    p.start("t", "S", tiny_png())
    a = p.next_turn().calls[0].action
    assert (a.x, a.y) == (100, 50)


def test_gemini_openai_compatible_roundtrip():
    seen = []

    def handler(request):
        seen.append(json.loads(request.content))
        if len(seen) == 1:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "type_text", "arguments": '{"text": "hi"}'}}]}
        else:
            msg = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c2", "type": "function", "function": {"name": "finish", "arguments": '{"summary": "typed"}'}}]}
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "created": 1, "model": "gemini-3.8-flash",
                                         "choices": [{"index": 0, "finish_reason": "tool_calls", "message": msg}],
                                         "usage": {"prompt_tokens": 500, "completion_tokens": 9, "total_tokens": 509}})

    client = openai.OpenAI(api_key="k", base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    p = ChatToolProvider(GEOM, preset="gemini", client=client)
    p.start("t", "S", tiny_png())
    turn = p.next_turn()
    assert turn.calls[0].action.text == "hi" and turn.input_tokens == 500
    first = seen[0]
    assert first["model"] == "gemini-3.8-flash"
    assert first["messages"][1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")
    p.submit([(turn.calls[0], ActionResult(text="OK"))], tiny_png())
    assert p.next_turn().text == "typed"
    second = seen[1]["messages"]
    assert second[2]["tool_calls"][0]["function"]["arguments"] == '{"text": "hi"}'
    assert second[3] == {"role": "tool", "tool_call_id": "c1", "content": "OK"}


def test_gemini_requires_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        ChatToolProvider(GEOM, preset="gemini")


def test_cli_end_to_end_with_fake_ollama(fake_ollama, monkeypatch, tmp_path):
    """`deskpilot --provider ollama` through the real CLI, agent loop and fake desktop."""
    srv = fake_ollama([
        reply(tool_calls=[("press_keys", {"keys": "cmd+space"})]),
        reply(tool_calls=[("type_text", {"text": "Notes"})]),
        reply(tool_calls=[("finish", {"summary": "Notes is open."})]),
    ])
    for var in ("DESKPILOT_MAX_WIDTH", "DESKPILOT_MAX_HEIGHT", "DESKPILOT_KEEP_IMAGES", "DESKPILOT_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OLLAMA_HOST", srv.url)
    monkeypatch.setenv("DESKPILOT_RUNS_DIR", str(tmp_path))
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda: None)
    monkeypatch.setattr(cli.sys, "platform", "linux")
    assert cli.main(["run", "open notes", "--provider", "ollama", "--dry-run"]) == 0
    assert len(srv.requests) == 3
    report = next(tmp_path.glob("*/report.html")).read_text()
    assert "Notes is open." in report and "press command+space" in report
