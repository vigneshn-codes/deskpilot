"""Run both providers through the *real* SDKs with a mocked HTTP layer.

This verifies the exact JSON we send and that we parse real response shapes.
"""

import json

import anthropic
import httpx2 as httpx
import openai

from deskpilot.actions import ActionResult, Kind
from deskpilot.desktop.scaling import ScreenGeometry
from deskpilot.providers.anthropic_provider import REMOVED_IMAGE_NOTE, AnthropicProvider
from deskpilot.providers.openai_provider import OpenAIProvider

from .conftest import tiny_png

GEOM = ScreenGeometry.build((2880, 1800), (1440, 900))


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append({"url": str(request.url), "headers": dict(request.headers),
                              "body": json.loads(request.content)})
        return httpx.Response(200, json=self.responses.pop(0))


def claude_msg(content, stop="tool_use"):
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5",
            "content": content, "stop_reason": stop, "stop_sequence": None,
            "usage": {"input_tokens": 1000, "output_tokens": 50}}


def test_anthropic_toolset_roundtrip():
    rec = Recorder([
        claude_msg([
            {"type": "text", "text": "Opening Spotlight."},
            {"type": "tool_use", "id": "toolu_1", "name": "key", "toolset_name": "computer",
             "caller": {"type": "direct"}, "input": {"text": "cmd+space"}},
            {"type": "tool_use", "id": "toolu_2", "name": "left_click", "toolset_name": "computer",
             "caller": {"type": "direct"}, "input": {"coordinate": [100, 200], "text": "shift"}},
            {"type": "tool_use", "id": "toolu_3", "name": "ask_user",
             "caller": {"type": "direct"}, "input": {"question": "Send it?"}},
        ]),
        claude_msg([{"type": "text", "text": "All done."}], stop="end_turn"),
    ])
    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    p = AnthropicProvider(GEOM, client=client)
    p.start("open notes", "SYSTEM", tiny_png())

    turn = p.next_turn()
    assert turn.text == "Opening Spotlight."
    assert turn.input_tokens == 1000
    kinds = [c.action.kind for c in turn.calls]
    assert kinds == [Kind.KEY, Kind.CLICK, Kind.ASK_USER]
    assert turn.calls[0].action.keys == ["command", "space"]
    assert turn.calls[1].action.modifiers == ["shift"] and turn.calls[1].action.x == 100

    body = rec.requests[0]["body"]
    assert body["tools"][0] == {"type": "computer_toolset_20260801"}
    assert body["tools"][1]["name"] == "ask_user"
    assert "anthropic-beta" not in rec.requests[0]["headers"]
    assert body["messages"][0]["content"][1]["type"] == "image"

    p.submit([(turn.calls[0], ActionResult(text="OK")), (turn.calls[1], ActionResult(text="OK")),
              (turn.calls[2], ActionResult(text="The human answered: yes"))], tiny_png())
    turn2 = p.next_turn()
    assert turn2.done and turn2.text == "All done."

    sent = rec.requests[1]["body"]["messages"]
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"][1]["toolset_name"] == "computer"
    results = sent[2]["content"]
    assert [r["tool_use_id"] for r in results] == ["toolu_1", "toolu_2", "toolu_3"]
    assert results[0]["toolset_name"] == "computer"
    assert "toolset_name" not in results[2]  # ask_user is a plain custom tool
    assert results[2]["content"][-1]["type"] == "image"  # fresh screenshot rides on the last result


def test_anthropic_legacy_tool_uses_beta_header_and_action_field():
    rec = Recorder([claude_msg([
        {"type": "tool_use", "id": "toolu_1", "name": "computer",
         "input": {"action": "scroll", "coordinate": [10, 10], "scroll_direction": "up", "scroll_amount": 4}},
    ])])
    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    p = AnthropicProvider(GEOM, client=client, tool_version="computer_20251124")
    p.start("t", "S", tiny_png())
    turn = p.next_turn()
    a = turn.calls[0].action
    assert a.kind == Kind.SCROLL and a.scroll_dy == -4 and (a.x, a.y) == (10, 10)
    req = rec.requests[0]
    assert "computer-use-2025-11-24" in req["headers"]["anthropic-beta"]
    assert req["body"]["tools"][0] == {"type": "computer_20251124", "name": "computer",
                                       "display_width_px": 1280, "display_height_px": 800}


def test_anthropic_bad_action_becomes_error_not_crash():
    rec = Recorder([claude_msg([
        {"type": "tool_use", "id": "toolu_1", "name": "computer", "input": {"action": "teleport"}},
    ])])
    client = anthropic.Anthropic(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    p = AnthropicProvider(GEOM, client=client, tool_version="computer_20251124")
    p.start("t", "S", tiny_png())
    call = p.next_turn().calls[0]
    assert call.action is None and "teleport" in call.parse_error


def test_anthropic_prunes_old_screenshots():
    p = AnthropicProvider(GEOM, client=object(), keep_images=2)
    p.start("t", "S", tiny_png())
    for i in range(4):
        p.messages.append({"role": "assistant", "content": []})
        p.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"t{i}", "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "x"}}]}]})
    p._prune_images()
    images = json.dumps(p.messages).count('"type": "image"')
    assert images == 2
    assert json.dumps(p.messages).count(REMOVED_IMAGE_NOTE) == 3


def oai_response(output, rid="resp_1"):
    return {"id": rid, "object": "response", "created_at": 1, "model": "gpt-6.2-sol", "status": "completed",
            "output": output, "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
            "usage": {"input_tokens": 900, "output_tokens": 40, "total_tokens": 940,
                      "input_tokens_details": {"cached_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 0}}}


def test_openai_batched_actions_roundtrip():
    rec = Recorder([
        oai_response([
            {"type": "computer_call", "id": "cu_1", "call_id": "call_1", "status": "completed",
             "pending_safety_checks": [],
             "actions": [{"type": "click", "button": "left", "x": 405, "y": 157},
                         {"type": "type", "text": "penguin"},
                         {"type": "keypress", "keys": ["ENTER"]},
                         {"type": "scroll", "x": 10, "y": 10, "scroll_x": 0, "scroll_y": 300}]},
        ]),
        oai_response([{"type": "message", "id": "m1", "role": "assistant", "status": "completed",
                       "content": [{"type": "output_text", "text": "Searched.", "annotations": []}]}], rid="resp_2"),
    ])
    client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    p = OpenAIProvider(client=client)
    p.start("search penguin", "SYSTEM", tiny_png())
    turn = p.next_turn()
    acts = [c.action for c in turn.calls]
    assert [a.kind for a in acts] == [Kind.CLICK, Kind.TYPE, Kind.KEY, Kind.SCROLL]
    assert acts[2].keys == ["enter"] and acts[3].scroll_dy == 3
    first = rec.requests[0]["body"]
    assert first["tools"][0] == {"type": "computer"}
    assert first["instructions"] == "SYSTEM"
    assert first["input"][0]["content"][1]["type"] == "input_image"

    p.submit([(c, ActionResult(text="OK")) for c in turn.calls], tiny_png())
    turn2 = p.next_turn()
    assert turn2.done and turn2.text == "Searched."
    second = rec.requests[1]["body"]
    assert second["previous_response_id"] == "resp_1"
    outs = [i for i in second["input"] if i.get("type") == "computer_call_output"]
    assert len(outs) == 1 and outs[0]["call_id"] == "call_1"
    assert outs[0]["output"]["type"] == "computer_screenshot"
    assert outs[0]["output"]["image_url"].startswith("data:image/png;base64,")


def test_openai_ask_user_function_and_safety_ack():
    rec = Recorder([
        oai_response([
            {"type": "function_call", "id": "fc_1", "call_id": "call_f", "name": "ask_user",
             "arguments": json.dumps({"question": "Which account?"}), "status": "completed"},
            {"type": "computer_call", "id": "cu_2", "call_id": "call_2", "status": "completed",
             "pending_safety_checks": [{"id": "sc_1", "code": "malicious_instructions", "message": "Odd page"}],
             "actions": [{"type": "screenshot"}]},
        ]),
        oai_response([], rid="resp_2"),
    ])
    client = openai.OpenAI(api_key="test", http_client=httpx.Client(transport=httpx.MockTransport(rec)))
    p = OpenAIProvider(client=client)
    p.start("t", "S", tiny_png())
    turn = p.next_turn()
    assert turn.calls[0].action.kind == Kind.ASK_USER and turn.calls[0].action.text == "Which account?"
    assert turn.calls[1].safety_checks[0]["id"] == "sc_1"
    p.acknowledge("call_2", turn.calls[1].safety_checks)
    p.submit([(turn.calls[0], ActionResult(text="Work account")),
              (turn.calls[1], ActionResult(image_png=tiny_png()))], tiny_png())
    p.next_turn()
    items = rec.requests[1]["body"]["input"]
    fco = next(i for i in items if i["type"] == "function_call_output")
    assert fco == {"type": "function_call_output", "call_id": "call_f", "output": "Work account"}
    cco = next(i for i in items if i["type"] == "computer_call_output")
    assert cco["acknowledged_safety_checks"][0]["id"] == "sc_1"
