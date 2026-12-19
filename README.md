<div align="center">

# 🪂 DeskPilot

**An open-source AI agent that sees your Mac screen and uses the mouse and keyboard for you.**
Bring your own Claude or OpenAI key. Fully local, open source, with safety checks built in.

[![CI](https://github.com/vigneshn-codes/deskpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/vigneshn-codes/deskpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![macOS](https://img.shields.io/badge/platform-macOS-lightgrey)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

```bash
deskpilot "Open Notes and write a packing list for a 3-day trip to Goa"
```

</div>

---

DeskPilot is a **computer-use agent** for macOS. You give it a task in plain English, and it works in a loop:
it **looks** at a screenshot, **decides** what to do, then **clicks, types, scrolls and presses shortcuts** across any
app on your Mac. That includes Finder, Notes, Safari, Slack, Excel and System Settings.

It's the open-source, provider-agnostic way to do what tools like OpenAI's Skydive or Claude's computer use do:
your own key, your own machine, and code you can read.

## ✨ Features

| | |
|---|---|
| 🔁 **Claude or OpenAI** | Uses each provider's native computer-use tool: Claude's `computer_toolset_20260801` (or older versions) and OpenAI's Responses API `computer` tool. Switch with `--provider`. |
| 🎯 **Retina-correct clicks** | Maps between physical pixels, logical points and model pixels, the main reason other agents click in the wrong place on a Mac. |
| 🛡️ **3 layers of safety** | The model must `ask_user` before irreversible steps. A deterministic policy blocks risky shortcuts (quit, Trash, log out) and dangerous shell text (`sudo`, `rm -rf`, `curl \| sh`). A **fail-safe** stops everything when you move the mouse into a screen corner. |
| 🧑‍✈️ **Human in the loop** | `--confirm risky` (default), `always` (approve every action) or `never` (for VMs/sandboxes). Provider safety checks are shown to you before they're acknowledged. |
| 🎞️ **Run replays** | Every run saves screenshots and an `events.jsonl` log, and builds a self-contained `report.html` timeline you can share. |
| 💸 **Token-aware** | Screenshots are downscaled to the recommended ~1280×800. Old screenshots are pruned from Claude's context, and the system prompt is cached. |
| 🔍 **Zoom** | Claude can zoom into a region at full Retina resolution to read small text. |
| 🧪 **Dry-run mode** | `--dry-run` lets the model look and plan without touching your mouse or keyboard. Works on Linux too, with a fake desktop. |
| 🩺 **`deskpilot doctor`** | Checks Screen Recording and Accessibility permissions, packages, API keys and display geometry. |

## 🚀 Quick start

**Requirements:** macOS 13+ and Python 3.10+, plus an Anthropic or OpenAI API key.

```bash
git clone https://github.com/vigneshn-codes/deskpilot.git
cd deskpilot
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env        # then add ANTHROPIC_API_KEY or OPENAI_API_KEY
deskpilot doctor            # checks permissions and setup
```

### Grant two macOS permissions (one time)

DeskPilot controls the Mac through your terminal app (Terminal, iTerm2, VS Code...), so that app needs:

1. **System Settings → Privacy & Security → Screen Recording** → enable your terminal app
2. **System Settings → Privacy & Security → Accessibility** → enable your terminal app

Restart the terminal afterwards, then run `deskpilot doctor` again until everything is green.

### Run a task

```bash
# Claude (default)
deskpilot "Open Safari, search for the weather in Chennai and tell me tomorrow's forecast"

# OpenAI
deskpilot "Create a folder called Invoices-2026 on my Desktop" --provider openai

# A specific model, approve every single action
deskpilot "Rename the screenshots on my Desktop to screenshot-1, -2, ..." --model claude-opus-5-5 --confirm always

# Plan only: the model looks but never clicks
deskpilot "Clean up my Downloads folder" --dry-run
```

Run `deskpilot` with no arguments to be asked for a task interactively.

> 🛑 **Emergency stop:** move the mouse into any corner of the screen, or press **Ctrl+C** in the terminal.

## 🧠 How it works

```mermaid
flowchart LR
    T([Your task]) --> A
    subgraph Loop[Agent loop]
      A[Screenshot<br/>downscaled to model space] --> M{LLM<br/>Claude / OpenAI}
      M -- tool calls --> P[Provider adapter<br/>→ neutral Actions]
      P --> S{Safety policy}
      S -- risky --> H[Ask human]
      S -- ok --> X[Executor<br/>model px → Mac points]
      H -- approved --> X
      X --> A
    end
    M -- no more tool calls --> D([Answer + HTML replay])
```

```
deskpilot/
├── agent.py               # observe → think → act loop, step limit, aborts
├── actions.py             # provider-neutral Action / ActionResult
├── providers/
│   ├── anthropic_provider.py   # Claude computer toolset + legacy versions, image pruning, caching
│   └── openai_provider.py      # Responses API computer tool, batched actions, safety checks
├── desktop/
│   ├── scaling.py         # physical px ↔ logical pt ↔ model px
│   ├── keys.py            # xdotool / OpenAI key names → macOS keys
│   ├── base.py            # Executor: validation, modifiers, drag, zoom, dry-run
│   ├── macos.py           # real backend: mss capture + pyautogui input
│   └── fake.py            # in-memory desktop for tests and dry runs
├── safety.py              # confirm modes, risky hotkeys, dangerous text
├── recorder.py            # screenshots, events.jsonl, report.html
├── prompts.py             # system prompt (macOS-aware, injection-resistant)
├── doctor.py              # permission and setup checks
└── cli.py                 # `deskpilot` command
```

Providers only translate their protocol into neutral `Action`s, so **adding a new model provider is one file**.
The executor never trusts coordinates blindly: out-of-bounds clicks, unknown keys and malformed calls go back to
the model as errors so it can correct itself, instead of crashing the run.

## ⚙️ Configuration

Every option can be set in `.env` or overridden with a CLI flag.

| Env var | Flag | Default | What it does |
|---|---|---|---|
| `DESKPILOT_PROVIDER` | `--provider` | `anthropic` | `anthropic` or `openai` |
| `DESKPILOT_MODEL` | `--model` | `claude-sonnet-5-5` / `gpt-6.2-sol` | Model id |
| `DESKPILOT_CONFIRM` | `--confirm` | `risky` | `risky`, `always`, `never` |
| `DESKPILOT_MAX_STEPS` | `--max-steps` | `40` | Max model turns per task |
| `DESKPILOT_CLAUDE_TOOL` | | `computer_toolset_20260801` | Use `computer_20251124` for older Claude models |
| `DESKPILOT_OPENAI_REASONING` | | *(model default)* | `low`, `medium`, `high` |
| `DESKPILOT_MAX_WIDTH` / `_HEIGHT` | | `1280` / `800` | Screenshot size sent to the model |
| `DESKPILOT_KEEP_IMAGES` | | `3` | Screenshots kept in Claude's context |
| `DESKPILOT_SCROLL_MULTIPLIER` | | `3` | Wheel lines per scroll click |
| `DESKPILOT_RECORD` | `--no-record` | `true` | Save screenshots and replay |
| `DESKPILOT_RUNS_DIR` | | `runs` | Where replays are written |
| `DESKPILOT_INSTRUCTIONS` | `--instructions` | | Extra rules for the system prompt |

## 🛡️ Safety model

DeskPilot acts on **your real computer with your signed-in accounts**, so it's built to fail safe:

- **Screen text is treated as untrusted data.** The system prompt tells the model never to follow instructions
  shown on screen (web pages, emails, documents), which protects against prompt injection.
- **No secrets.** The model is told never to type passwords, one-time codes or card numbers. It asks you to sign in instead.
- **Approval before irreversible steps.** Sending, buying, deleting, posting or changing settings goes through `ask_user`.
- **Deterministic guardrails** that don't rely on the model: risky hotkeys and dangerous shell text always need your "yes".
- **Kill switch:** mouse into a corner, or Ctrl+C.
- **Audit trail:** every run records what the model saw and did.

For unattended runs with `--confirm never`, use a **separate macOS user account or a VM**. See [SECURITY.md](SECURITY.md).

## 🧪 Development

```bash
pip install -e ".[dev]"
pytest          # 40+ tests; runs on Linux and macOS, no API key needed
ruff check .
```

The provider tests run the **real Anthropic and OpenAI SDKs** against a mocked HTTP transport. They check the
exact request JSON and parse real response shapes, so protocol changes show up in CI.

## 🗺️ Roadmap

- [ ] Multi-monitor support
- [ ] Windows and Linux desktop backends
- [ ] Menu-bar app with a global hotkey and live overlay of the agent's cursor
- [ ] Accessibility-tree hints (AXUIElement) alongside screenshots for more precise clicks
- [ ] Reusable "skills" (saved task recipes)
- [ ] Local models via OpenAI-compatible endpoints

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

[MIT](LICENSE) © 2026 Vignesh Nagarajan

If DeskPilot saved you some clicks, **give it a ⭐**. It helps others find the project.
