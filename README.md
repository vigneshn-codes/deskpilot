<div align="center">

# 🪂 DeskPilot

**An open-source AI agent that sees your Mac screen and uses the mouse and keyboard for you, and that you can talk to.**
10 AI providers (Claude, OpenAI, free tiers, or 100% local with Ollama) · voice control · human-in-the-loop safety.

[![CI](https://github.com/vigneshn-codes/deskpilot/actions/workflows/ci.yml/badge.svg)](https://github.com/vigneshn-codes/deskpilot/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![macOS](https://img.shields.io/badge/platform-macOS-lightgrey)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

```bash
deskpilot "Open Notes and write a packing list for a 3-day trip to Goa"
deskpilot --voice --loop          # or just talk to it
```

</div>

---

DeskPilot is a **computer-use agent** for macOS. You give it a task in plain English, and it works in a loop:
it **looks** at a screenshot, **decides** what to do, then **clicks, types, scrolls and presses shortcuts** across any
app on your Mac. That includes Finder, Notes, Safari, Slack, Excel and System Settings.

It's an open-source, provider-agnostic take on what tools like OpenAI's Skydive or Claude's computer use do:
your choice of model (including free and fully local ones), your own machine, and code you can read.

### Choosing a provider

| You want... | Use | Cost |
|---|---|---|
| The most accurate clicks | `anthropic` or `openai` (native computer-use tools) | Paid API |
| Free, with a quick setup | `groq` or `gemini` (free API key, request caps) | Free tier |
| Nothing leaving your Mac | `ollama` with `gemma4:e4b` | Free, local |

## ✨ Features

| | |
|---|---|
| 🔁 **10 providers** | **Claude** and **OpenAI** through their native computer-use tools (most accurate), **Ollama** (free, local, private), and free-tier clouds: **Gemini, Groq, NVIDIA NIM, Mistral, Cerebras, SambaNova, OpenRouter**. Switch with `--provider`. |
| 🎤 **Voice mode** | `deskpilot --voice`: say your task, hear progress and answers, approve risky steps by saying "yes" or "no". Groq Whisper (free) or offline Whisper for speech-to-text, macOS `say` for speech. |
| 🏠 **Runs 100% locally** | `--provider ollama` with `gemma4:e4b` needs no API key and no internet: screenshots never leave your Mac. |
| 🎯 **Retina-correct clicks** | Maps between physical pixels, logical points and model pixels, the main reason other agents click in the wrong place on a Mac. |
| 🛡️ **3 layers of safety** | The model must `ask_user` before irreversible steps. A deterministic policy blocks risky shortcuts (quit, Trash, log out) and dangerous shell text (`sudo`, `rm -rf`, `curl \| sh`). A **fail-safe** stops everything when you move the mouse into a screen corner. |
| 🧑‍✈️ **Human in the loop** | `--confirm risky` (default), `always` (approve every action) or `never` (for VMs/sandboxes). Provider safety checks are shown to you before they're acknowledged. |
| 🎞️ **Run replays** | Every run saves screenshots and an `events.jsonl` log, and builds a self-contained `report.html` timeline you can share. |
| 💸 **Token-aware** | Screenshots are downscaled to the recommended ~1280×800. Old screenshots are pruned from Claude's context, and the system prompt is cached. |
| 🔍 **Zoom** | Claude can zoom into a region at full Retina resolution to read small text. |
| 🧪 **Dry-run mode** | `--dry-run` lets the model look and plan without touching your mouse or keyboard. Works on Linux too, with a fake desktop. |
| 🧰 **Robust with small models** | Recovers tool calls written as text, repairs broken JSON (`{x: 500}`), nudges models that describe instead of act, and falls back to a JSON mode when a model's native tool calling breaks. |
| ⏱️ **Never looks frozen** | A live timer shows how long the model has been thinking. Cloud calls time out with a clear message, and rate limits retry automatically. |
| 🩺 **`deskpilot doctor`** | Checks Screen Recording and Accessibility permissions, packages, API keys, Ollama, display geometry, and (with `--voice`) microphone and speech. |
| 🔐 **Private by default** | API keys stay in your gitignored `.env`; run logs redact anything that looks like a key or password and are readable only by your user account. |

## 🚀 Quick start

**Requirements:** macOS 13+ and Python 3.10+, plus **one** of: an Anthropic or OpenAI API key, a free key from
Groq, Gemini or another free tier below, or [Ollama](https://ollama.com) for a fully local, free setup.

```bash
git clone https://github.com/vigneshn-codes/deskpilot.git
cd deskpilot
python3 -m venv .venv && source .venv/bin/activate
pip install -e .

cp .env.example .env        # then add ONE key, e.g. GROQ_API_KEY=..., and set DESKPILOT_PROVIDER=groq
deskpilot doctor            # checks permissions and setup
```

**Updating:** `git pull && pip install -e .` (re-run `pip install` so new dependencies are installed).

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

### 🎤 Voice mode: talk to your Mac

```bash
pip install -e .                 # once after updating: adds microphone support
deskpilot listen                 # mic test: say something, press Enter, it repeats what it heard
deskpilot --voice                # say a task, press Enter; DeskPilot talks back
deskpilot --voice --loop         # assistant mode: keeps asking "What next?" until you say "stop"
```

How it works: **push-to-talk with Enter.** DeskPilot starts listening when it prompts you, and you press **Enter**
when you're done speaking. You can also just type and press Enter. While listening, DeskPilot brings its terminal
to the front and switches back to the app it was working in afterwards.

- **Speech-to-text:** Groq Whisper (`whisper-large-v3-turbo`) with your free `GROQ_API_KEY`. For fully offline speech,
  run `pip install -e '.[voice-local]'` and set `DESKPILOT_STT=local` (mlx-whisper on Apple Silicon).
- **Speaking back:** the built-in macOS `say` command, free and offline. It speaks short progress updates,
  every question, and the final answer. Use `--no-speak` to keep it quiet.
- **Approvals by voice:** risky actions need a clear spoken "yes". Anything with "no", "stop", "wait" or "cancel"
  is a no, and an unclear answer counts as a no.
- **Other languages:** set `DESKPILOT_STT_LANGUAGE=ta` (Tamil), `hi` (Hindi), and so on. Pick a matching voice with
  `DESKPILOT_TTS_VOICE` (`say -v '?'` lists them).
- **First run:** macOS asks to allow **Microphone** access for your terminal app. If DeskPilot says the microphone
  is sending silence, enable it in System Settings → Privacy & Security → Microphone and restart the terminal.
- With Groq speech-to-text, recordings go to Groq. Use `DESKPILOT_STT=local` to keep audio on your Mac.

### 🆓 Free and local with Ollama (no API key)

```bash
ollama pull gemma4:e4b                      # ~6.6 GB, fits a 16 GB Mac
deskpilot "Open Notes and type hello world" --provider ollama
```

Or set `DESKPILOT_PROVIDER=ollama` in `.env`. Pick a model that fits your Mac's memory:

| Mac memory | Fast | More accurate |
|---|---|---|
| 8 GB | `qwen3-vl:4b` | - |
| 16 GB | `gemma4:e4b` *(default)* | `qwen3-vl:8b`, `gemma4:12b` |
| 24 GB+ | `gemma4:26b` (MoE, 4B active) | `gemma4:26b` |

```bash
deskpilot "..." --provider ollama --model qwen3-vl:8b
```

To keep each step fast, local models get a smaller screenshot (1024×640), only the newest screenshot stays in context,
and the model is kept loaded in memory between steps. Local models are less precise than Claude or OpenAI computer use,
so they work best on simple tasks with large buttons. Keep tasks short and specific.

### 🆓 Free cloud APIs (free key, no card)

Each free tier caps **requests**, and every DeskPilot step is one request, so a task with 10 steps uses 10 requests.
DeskPilot needs a model that can **see images and call tools**. Text-only models (e.g. Groq's `llama-3.1-8b-instant`)
can't read the screen, so each provider below defaults to a vision model.

| `--provider` | Key in `.env` | Default vision model | Get a key |
|---|---|---|---|
| `gemini` | `GEMINI_API_KEY` | `gemini-3.8-flash` | [aistudio.google.com](https://aistudio.google.com/apikey) |
| `groq` | `GROQ_API_KEY` | `qwen/qwen3.8-27b` | [console.groq.com](https://console.groq.com/keys) |
| `nvidia` | `NVIDIA_API_KEY` | `meta/llama-4-maverick-17b-128e-instruct` | [build.nvidia.com](https://build.nvidia.com) |
| `mistral` | `MISTRAL_API_KEY` | `mistral-small-latest` | [console.mistral.ai](https://console.mistral.ai/api-keys) |
| `cerebras` | `CEREBRAS_API_KEY` | `qwen-3.8-27b` | [cloud.cerebras.ai](https://cloud.cerebras.ai) |
| `sambanova` | `SAMBANOVA_API_KEY` | `Llama-4-Maverick-17B-128E-Instruct` | [cloud.sambanova.ai](https://cloud.sambanova.ai/apis) |
| `openrouter` | `OPENROUTER_API_KEY` | `google/gemma-4-31b-it:free` | [openrouter.ai](https://openrouter.ai/keys) |

```bash
deskpilot "Open Notes and type hello" --provider groq
deskpilot "..." --provider nvidia --model mistralai/mistral-small-4-119b-2603   # any vision model your key can use
```

Model catalogs and limits change often. If a default model is retired, pass another vision model with `--model`.
Rate-limited requests (HTTP 429) are retried automatically with backoff.

#### When a model's tool calling is flaky

Some models (especially small local ones) sometimes write broken tool calls, e.g. `{500, 300}` instead of
`{"x": 500, "y": 300}`. With the default `DESKPILOT_TOOL_MODE=auto`, DeskPilot notices and switches that run to
**JSON mode**: the model replies with one JSON object, and DeskPilot parses it itself, repairing unquoted keys.
Set `DESKPILOT_TOOL_MODE=json` to always use JSON mode, or `native` to never switch.

> Free tiers may use your prompts and screenshots to improve the provider's products. Close anything private first.

### Everyday use

```bash
deskpilot                       # asks "What should DeskPilot do?" and waits for your task
deskpilot "<your task>"         # or pass the task directly
```

Good tasks are specific, with a clear end state:

```bash
deskpilot "Open Calendar and tell me what's on my schedule tomorrow"
deskpilot "In Finder, create a folder named Invoices-2026 on the Desktop"
deskpilot "Open Safari, go to github.com/trending and tell me the top 3 Python repos"
deskpilot "Open System Settings and turn on Dark Mode"
```

Set your usual provider once in `.env` (`DESKPILOT_PROVIDER=groq`) so you don't need `--provider` every time.

> 🛑 **Emergency stop:** move the mouse into any corner of the screen, or press **Ctrl+C** in the terminal.

## 🧠 How it works

```mermaid
flowchart LR
    V([🎤 Voice, optional]) -. Whisper .-> T
    T([Your task]) --> A
    subgraph Loop[Agent loop]
      A[Screenshot<br/>downscaled to model space] --> M{LLM<br/>any of 10 providers}
      M -- tool calls --> P[Provider adapter<br/>→ neutral Actions]
      P --> S{Safety policy}
      S -- risky --> H[Ask human]
      S -- ok --> X[Executor<br/>model px → Mac points]
      H -- approved --> X
      X --> A
    end
    M -- no more tool calls --> D([Answer + HTML replay<br/>spoken in voice mode])
```

```
deskpilot/
├── agent.py               # observe → think → act loop, step limit, aborts
├── actions.py             # provider-neutral Action / ActionResult
├── providers/
│   ├── anthropic_provider.py   # Claude computer toolset + legacy versions, image pruning, caching
│   ├── openai_provider.py      # Responses API computer tool, batched actions, safety checks
│   └── chat_provider.py        # Ollama + 7 free-tier clouds: vision + tools, JSON fallback, retries
├── voice/                 # push-to-talk mic, Groq/local Whisper, macOS say, voice approvals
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
| `DESKPILOT_PROVIDER` | `--provider` | `anthropic` | `anthropic`, `openai`, `ollama`, `gemini`, `groq`, `nvidia`, `mistral`, `cerebras`, `sambanova`, `openrouter` |
| `DESKPILOT_MODEL` | `--model` | per provider | e.g. `claude-sonnet-5-5`, `gpt-6.2-sol`, `gemma4:e4b`, `gemini-3.8-flash` |
| `OLLAMA_HOST` | | `http://localhost:11434` | Where Ollama runs |
| `DESKPILOT_COORDS` | | `norm1000` | Coordinate style for non-native providers (Ollama and free tiers): `norm1000` (0-1000 grid) or `pixels` |
| `DESKPILOT_NUM_CTX` | | `16384` | Ollama context window |
| `DESKPILOT_TIMEOUT` | | `120` (`300` for Ollama) | Seconds to wait for one model answer |
| `DESKPILOT_MAX_RETRIES` | | `2` | Retries for rate limits / timeouts on cloud APIs |
| `DESKPILOT_REASONING` | | `none` for Groq's default model | `reasoning_effort` for cloud models: `none`, `low`, `medium`, `high`, or `off` (don't send) |
| `DESKPILOT_TOOL_MODE` | | `auto` | `auto`, `native` or `json`: how tool calls are exchanged with non-native models |
| `DESKPILOT_THINK` | | `false` | Let Ollama models "think" first (slower, sometimes smarter) |
| `DESKPILOT_BASE_URL` | | | Override the endpoint of a free-tier provider (http/https only) |
| `DESKPILOT_CONFIRM` | `--confirm` | `risky` | `risky`, `always`, `never` |
| `DESKPILOT_MAX_STEPS` | `--max-steps` | `40` | Max model turns per task |
| `DESKPILOT_CLAUDE_TOOL` | | `computer_toolset_20260801` | Use `computer_20251124` for older Claude models |
| `DESKPILOT_OPENAI_REASONING` | | *(model default)* | `low`, `medium`, `high` |
| `DESKPILOT_MAX_WIDTH` / `_HEIGHT` | | `1280`×`800` (`1024`×`640` for Ollama) | Screenshot size sent to the model |
| `DESKPILOT_KEEP_IMAGES` | | `3` (`1` for Ollama and free tiers) | Screenshots kept in context |
| `DESKPILOT_SCROLL_MULTIPLIER` | | `3` | Wheel lines per scroll click |
| `DESKPILOT_STT` | | `groq` | Speech-to-text for `--voice`: `groq` or `local` |
| `DESKPILOT_STT_MODEL` | | `whisper-large-v3-turbo` | e.g. `whisper-large-v3` for better multilingual accuracy |
| `DESKPILOT_STT_LANGUAGE` | | auto | `en`, `ta`, `hi`, ... |
| `DESKPILOT_TTS_VOICE` / `_RATE` | | system / `200` | macOS voice and words per minute |
| `DESKPILOT_SPEAK_PROGRESS` | | `true` | Speak the model's progress updates in voice mode |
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
- **Audit trail:** every run records what the model saw and did, in `runs/` folders only your user account can read.
  Anything that looks like an API key, token or password is redacted from logs and replays.
- **Keys stay local.** Keys live only in `.env`, which is gitignored, and are sent only to the provider you chose.
  Model endpoints must be `http://` or `https://` URLs.
- **Free tiers and Groq speech-to-text** send screenshots or audio to that provider. Use `ollama` and
  `DESKPILOT_STT=local` when nothing may leave your Mac.

For unattended runs with `--confirm never`, use a **separate macOS user account or a VM**. See [SECURITY.md](SECURITY.md).

## 🧪 Development

```bash
pip install -e ".[dev]"
pytest          # 100+ tests; runs on Linux and macOS, no API key, microphone or GPU needed
ruff check .
```

The provider tests run the **real Anthropic and OpenAI SDKs** against a mocked HTTP transport, and the Ollama tests
run against a local HTTP server that speaks Ollama's API. They check the exact request JSON and parse real response
shapes, so protocol changes show up in CI. Voice tests use fake microphones and speakers.

## 🗺️ Roadmap

- [x] Claude and OpenAI native computer use
- [ ] Multi-monitor support
- [ ] Windows and Linux desktop backends
- [x] Voice mode (push-to-talk, spoken answers and approvals)
- [ ] Wake word ("Hey DeskPilot") and real-time, interruptible voice conversation
- [ ] Menu-bar app with a global hotkey and live overlay of the agent's cursor
- [ ] Accessibility-tree hints (AXUIElement) alongside screenshots for more precise clicks
- [ ] Reusable "skills" (saved task recipes)
- [x] Local models (Ollama) and free-tier cloud providers

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

[MIT](LICENSE) © 2026 Vignesh Nagarajan

If DeskPilot saved you some clicks, **give it a ⭐**. It helps others find the project.
