"""Records every run to disk and renders a shareable HTML replay."""

from __future__ import annotations

import html
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

# API keys / tokens must never end up in run logs, even if a user pastes or dictates one.
_SECRET_PATTERNS = [
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
    re.compile(r"nvapi-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{20,}"),
    re.compile(r"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"xox[abpr]-[A-Za-z0-9-]{10,}"),
    re.compile(r"(?i)\b(api[_-]?key|token|secret|password)\s*[:=]\s*\S+"),
]


def redact(value):
    if isinstance(value, str):
        for pat in _SECRET_PATTERNS:
            value = pat.sub("[redacted]", value)
        return value
    if isinstance(value, dict):
        return {k: redact(v) for k, v in value.items()}
    if isinstance(value, list):
        return [redact(v) for v in value]
    return value


class Recorder:
    def __init__(self, root: str | Path = "runs", enabled: bool = True):
        self.enabled = enabled
        self.root = Path(root)
        self.dir: Optional[Path] = None
        self.events: list[dict[str, Any]] = []
        self._shot = 0

    def start(self, task: str, meta: dict[str, Any]) -> None:
        if not self.enabled:
            return
        self.events = []
        self._shot = 0
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        self.dir = self.root / stamp
        # Screenshots show your whole screen: keep run folders private to your user account.
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.dir / "shots").mkdir(parents=True, exist_ok=True, mode=0o700)
        for d in (self.root, self.dir, self.dir / "shots"):
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass
        self.log("start", task=task, **meta)

    def screenshot(self, png: bytes) -> Optional[str]:
        if not self.enabled or self.dir is None:
            return None
        self._shot += 1
        name = f"shots/{self._shot:04d}.png"
        (self.dir / name).write_bytes(png)
        return name

    def log(self, kind: str, **data: Any) -> None:
        if not self.enabled or self.dir is None:
            return
        event = {"t": round(time.time(), 3), "kind": kind, **redact(data)}
        self.events.append(event)
        with open(self.dir / "events.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")

    def finish(self, **summary: Any) -> Optional[Path]:
        if not self.enabled or self.dir is None:
            return None
        self.log("finish", **summary)
        path = self.dir / "report.html"
        path.write_text(render_report(self.events), encoding="utf-8")
        return path


def render_report(events: list[dict[str, Any]]) -> str:
    e = html.escape
    start = next((ev for ev in events if ev["kind"] == "start"), {})
    finish = next((ev for ev in reversed(events) if ev["kind"] == "finish"), {})
    rows: list[str] = []
    for ev in events:
        k = ev["kind"]
        if k == "model":
            if ev.get("text"):
                rows.append(f'<div class="ev model"><b>Model</b><p>{e(ev["text"])}</p></div>')
        elif k == "action":
            status = "ok" if ev.get("ok", True) else "err"
            detail = f'<span class="res">{e(str(ev.get("result") or ""))}</span>' if ev.get("result") else ""
            rows.append(f'<div class="ev action {status}"><b>Step {ev.get("step")}</b> '
                        f'<code>{e(ev.get("description", ""))}</code>{detail}</div>')
        elif k == "human":
            rows.append(f'<div class="ev human"><b>Human</b><p>{e(ev.get("prompt", ""))}</p>'
                        f'<p>&rarr; {e(str(ev.get("answer", "")))}</p></div>')
        elif k == "screen" and ev.get("file"):
            rows.append(f'<div class="ev screen"><img loading="lazy" src="{e(ev["file"])}" alt="screenshot"></div>')
    ok = finish.get("success")
    badge = "Completed" if ok else e(str(finish.get("reason") or "Stopped"))
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DeskPilot run - {e(start.get('task', ''))}</title>
<style>
body{{font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;max-width:980px;margin:32px auto;padding:0 16px;color:#1d1d1f;background:#fafafa}}
h1{{font-size:22px;margin:0 0 4px}} .meta{{color:#666;font-size:13px;margin-bottom:20px}}
.badge{{display:inline-block;padding:2px 10px;border-radius:99px;background:{'#d1fadf' if ok else '#fee4e2'};color:{'#05603a' if ok else '#912018'};font-size:13px}}
.ev{{background:#fff;border:1px solid #e5e5e5;border-radius:10px;padding:10px 14px;margin:10px 0}}
.ev p{{margin:4px 0;white-space:pre-wrap}} .model{{border-left:4px solid #7a5af8}} .human{{border-left:4px solid #f79009}}
.action.err{{border-left:4px solid #d92d20}} .action.ok{{border-left:4px solid #12b76a}}
code{{background:#f2f4f7;padding:1px 6px;border-radius:5px}} .res{{color:#666;margin-left:8px;font-size:13px}}
.screen img{{width:100%;border-radius:6px;border:1px solid #ddd}}
.answer{{background:#f4f3ff;border-radius:10px;padding:12px 16px;white-space:pre-wrap}}
</style></head><body>
<h1>{e(start.get('task', 'DeskPilot run'))}</h1>
<div class="meta">{e(str(start.get('provider', '')))} &middot; {e(str(start.get('model', '')))} &middot;
{finish.get('steps', 0)} steps &middot; {finish.get('input_tokens', 0):,} in / {finish.get('output_tokens', 0):,} out tokens &middot;
<span class="badge">{badge}</span></div>
{f'<div class="answer">{e(finish["answer"])}</div>' if finish.get('answer') else ''}
{''.join(rows)}
</body></html>"""
