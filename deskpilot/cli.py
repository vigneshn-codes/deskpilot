"""Command-line interface.

    deskpilot "Open Notes and write a shopping list"
    deskpilot run "..." --provider openai --confirm always
    deskpilot doctor
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from contextlib import contextmanager

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, Prompt
from rich.table import Table

from . import __version__
from .actions import ActionResult
from .agent import Agent, Hooks
from .config import Settings, load_dotenv_if_present
from .desktop import Executor, create_desktop
from .providers import PROVIDERS, create_provider
from .recorder import Recorder
from .safety import ConfirmMode, SafetyPolicy

console = Console()
SUBCOMMANDS = {"run", "doctor", "listen"}


class TerminalApprover:
    def confirm(self, prompt: str) -> bool:
        console.print()
        return Confirm.ask(f"[bold yellow]Approval needed[/] {prompt}", default=False)

    def ask(self, question: str) -> str:
        console.print()
        console.print(Panel(question, title="DeskPilot asks", border_style="yellow"))
        return Prompt.ask("[bold]Your answer[/]")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="deskpilot", description="Open-source AI agent that operates your Mac.")
    p.add_argument("--version", action="version", version=f"deskpilot {__version__}")
    sub = p.add_subparsers(dest="command")

    r = sub.add_parser("run", help="run a task (default command)")
    r.add_argument("task", nargs="?", help="what you want done, in plain English")
    r.add_argument("--provider", choices=list(PROVIDERS),
                   help="anthropic (default) | openai | ollama (local) | gemini | groq | nvidia | mistral | "
                        "cerebras | sambanova | openrouter")
    r.add_argument("--model", help="model id, e.g. claude-opus-5-5, gpt-6.2-sol, gemma4:e4b")
    r.add_argument("--max-steps", type=int, help="maximum model turns (default 40)")
    r.add_argument("--confirm", choices=[m.value for m in ConfirmMode],
                   help="risky (default): approve risky actions; always: approve every action; "
                        "never: fully autonomous (sandbox/VM only)")
    r.add_argument("--dry-run", action="store_true",
                   help="let the model plan and look, but never touch mouse or keyboard")
    r.add_argument("--no-record", action="store_true", help="do not save screenshots / HTML replay")
    r.add_argument("--instructions", help="extra instructions appended to the system prompt")
    r.add_argument("--countdown", type=int, default=3, help="seconds before the agent takes control")
    r.add_argument("--voice", action="store_true",
                   help="speak your task and answers; DeskPilot talks back (push-to-talk with Enter)")
    r.add_argument("--no-speak", action="store_true", help="with --voice: listen, but don't talk back")
    r.add_argument("--loop", action="store_true",
                   help="keep asking for the next task until you say or type 'stop'")

    d = sub.add_parser("doctor", help="check permissions, packages and API keys")
    d.add_argument("--provider", choices=list(PROVIDERS), help="provider to check (default: from .env)")
    d.add_argument("--model", help="model to check, e.g. gemma4:e4b")
    d.add_argument("--voice", action="store_true", help="also check microphone, speech-to-text and speech")

    sub.add_parser("listen", help="test the microphone: record once, show and speak back what was heard")
    return p


def cmd_doctor(settings: Settings, voice: bool = False) -> int:
    from .doctor import run_checks

    table = Table(title="DeskPilot doctor", show_lines=False)
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Details", overflow="fold")
    all_ok = True
    for c in run_checks(settings, voice=voice):
        all_ok &= c.ok
        table.add_row(c.name, "[green]OK[/]" if c.ok else "[red]FIX[/]", c.detail)
    console.print(table)
    console.print("[green]Ready to fly.[/]" if all_ok else "[yellow]Fix the items above, then run doctor again.[/]")
    return 0 if all_ok else 1


def _setup_voice(settings: Settings, speak: bool):
    """Build microphone + speech-to-text + text-to-speech. Raises ValueError/RuntimeError with a clear message."""
    from .voice import PushToTalkRecorder, Speaker, VoiceApprover, VoiceIO, create_transcriber
    from .voice.focus import FocusManager

    def echo(msg: str) -> None:
        console.print(msg, highlight=False)

    transcriber = create_transcriber(settings.stt, settings.stt_model, settings.stt_language)
    speaker = Speaker(voice=settings.tts_voice, rate=settings.tts_rate, enabled=speak)
    io = VoiceIO(PushToTalkRecorder(input_fn=lambda prompt: console.input(f"[bold cyan]{prompt}[/]")),
                 transcriber, echo=echo, focus=FocusManager())
    return io, speaker, VoiceApprover(io, speaker, echo=echo)


def cmd_listen(settings: Settings) -> int:
    """Microphone + speech-to-text check: record once, print and speak back what was heard."""
    try:
        io, speaker, _ = _setup_voice(settings, speak=True)
        console.print(f"[dim]Speech-to-text: {io.transcriber.name} · {getattr(io.transcriber, 'model', '')}[/]")
        text = io.listen()
    except (ValueError, RuntimeError) as exc:
        console.print(f"[red]{exc}[/]")
        return 2
    except KeyboardInterrupt:
        return 130
    if not text:
        console.print("[yellow]Nothing recognised. Check the microphone input level in System Settings > Sound.[/]")
        return 1
    speaker.say(f"I heard: {text}", wait=True)
    return 0


def cmd_run(args: argparse.Namespace, settings: Settings) -> int:
    if args.provider:
        settings.provider = args.provider
    if args.model:
        settings.model = args.model
    if args.max_steps:
        settings.max_steps = args.max_steps
    if args.confirm:
        settings.confirm = args.confirm
    if args.no_record:
        settings.record = False
    if args.instructions:
        settings.instructions = args.instructions

    if not settings.has_api_key():
        console.print(f"[red]{settings.api_key_env()} is not set.[/] Copy .env.example to .env and add your key.")
        return 2

    voice = speaker = voice_approver = None
    if args.voice:
        try:
            voice, speaker, voice_approver = _setup_voice(settings, speak=not args.no_speak)
        except (ValueError, RuntimeError) as exc:
            console.print(f"[red]{exc}[/]")
            return 2

    desktop_kind = "fake" if args.dry_run and sys.platform != "darwin" else "auto"
    max_w, max_h = settings.screen_limits()
    desktop_kwargs = dict(max_width=max_w, max_height=max_h)
    if desktop_kind != "fake" and sys.platform == "darwin":
        desktop_kwargs["scroll_multiplier"] = settings.scroll_multiplier
    try:
        desktop = create_desktop(desktop_kind, **desktop_kwargs)
    except RuntimeError as exc:
        console.print(f"[red]{exc}[/]")
        return 2
    if desktop_kind == "auto" and sys.platform != "darwin":
        console.print("[red]DeskPilot controls macOS only. Use --dry-run to try it on this machine.[/]")
        return 2

    executor = Executor(desktop, dry_run=args.dry_run)
    g = executor.geometry
    provider_kwargs: dict = {"keep_images": settings.images_to_keep()}
    if settings.provider == "anthropic":
        provider_kwargs["tool_version"] = settings.claude_tool_version
    elif settings.provider == "openai" and settings.openai_reasoning_effort:
        provider_kwargs["reasoning_effort"] = settings.openai_reasoning_effort
    elif settings.is_chat:
        provider_kwargs.update(coords=settings.coords, num_ctx=settings.num_ctx, think=settings.think,
                               tool_mode=settings.tool_mode, timeout=settings.timeout,
                               max_retries=settings.max_retries, reasoning=settings.reasoning)
        base = settings.ollama_host if settings.provider == "ollama" else settings.base_url
        if base:
            provider_kwargs["base_url"] = base
    try:
        provider = create_provider(settings.provider, geometry=g, model=settings.model, **provider_kwargs)
    except ValueError as exc:
        console.print(f"[red]{exc}[/]")
        return 2
    if settings.provider == "ollama":
        from .providers.chat_provider import check_ollama

        ok, detail = check_ollama(provider.base_url, provider.model)
        if not ok:
            console.print(f"[red]Ollama: {detail}[/]")
            return 2

    def on_model_text(step: int, text: str) -> None:
        console.print(f"\n[magenta]Model[/] {text}")
        if speaker is not None and settings.speak_progress:
            from .voice import first_sentence

            speaker.say(first_sentence(text))

    hooks = Hooks(on_model_text=on_model_text, on_action=_print_action, waiting=_waiting_spinner)
    approver = voice_approver if voice is not None else TerminalApprover()
    agent = Agent(provider, executor, approver, SafetyPolicy(ConfirmMode(settings.confirm)),
                  Recorder(settings.runs_dir, enabled=settings.record), max_steps=settings.max_steps,
                  extra_instructions=settings.instructions, hooks=hooks)

    task = args.task
    code = runs = 0
    try:
        while True:
            if not task:
                task = _next_task(voice, speaker, first=runs == 0)
            if not task or not task.strip():
                console.print("[red]No task given.[/]")
                return 2
            if args.loop and _is_stop(task):
                if speaker:
                    speaker.say("Okay, goodbye.", wait=True)
                return code
            code = _run_once(agent, task, provider, g, settings, args, speaker)
            runs += 1
            if not args.loop:
                return code
            task = None
    except KeyboardInterrupt:
        console.print("\n[dim]Stopped.[/]")
        return 130
    finally:
        if speaker is not None:
            speaker.wait()


def _is_stop(task: str) -> bool:
    from .voice import is_stop_command

    return is_stop_command(task)


def _next_task(voice, speaker, first: bool) -> str:
    question = "What should I do?" if first else "What next? Say stop when you're done."
    if voice is None:
        return Prompt.ask(f"[bold]{question}[/]")
    console.print(f"\n[bold]{question}[/]")
    speaker.say(question)
    return voice.listen()


def _run_once(agent: Agent, task: str, provider, g, settings: Settings, args, speaker) -> int:
    mode = "[cyan]DRY RUN[/] - nothing will be clicked or typed" if args.dry_run else f"confirm: {settings.confirm}"
    voice_tag = " · 🎤 voice" if args.voice else ""
    console.print(Panel.fit(
        f"[bold]{task}[/]\n{provider.name} · {getattr(provider, 'model', '')} · screen {g.model_w}x{g.model_h} · "
        f"{mode}{voice_tag}\n[dim]Emergency stop: move the mouse into any screen corner, or press Ctrl+C.[/]",
        title=f"DeskPilot {__version__}", border_style="cyan"))
    if speaker is not None:
        speaker.say(f"On it: {task}")
    if not args.dry_run:
        for i in range(args.countdown, 0, -1):
            console.print(f"[dim]Taking control in {i}...[/]", end="\r")
            time.sleep(1)
        console.print(" " * 30, end="\r")

    result = agent.run(task)
    style = "green" if result.success else "red"
    body = result.answer or result.reason or "(no answer)"
    console.print()
    console.print(Panel(body, title="Done" if result.success else "Stopped", border_style=style))
    console.print(f"[dim]{result.steps} steps · {result.input_tokens:,} input / {result.output_tokens:,} output tokens[/]")
    if result.report_path:
        console.print(f"[dim]Replay: {result.report_path}[/]")
    if speaker is not None:
        from .voice import speakable

        spoken = speakable(body, 400) if result.success else f"I had to stop. {speakable(body, 200)}"
        speaker.say(spoken, wait=not args.loop)
    return 0 if result.success else 1


@contextmanager
def _waiting_spinner(step: int):
    """Live 'waiting for model' line with an elapsed-time counter, so a slow model never looks frozen."""
    start = time.monotonic()
    with console.status(f"[cyan]Step {step}: waiting for the model...[/]", spinner="dots") as status:
        stop = threading.Event()

        def tick():
            while not stop.wait(1.0):
                secs = int(time.monotonic() - start)
                hint = "  [dim](large or free-tier models can be slow; Ctrl+C to stop)[/]" if secs >= 20 else ""
                status.update(f"[cyan]Step {step}: waiting for the model... {secs}s[/]{hint}")

        t = threading.Thread(target=tick, daemon=True)
        t.start()
        try:
            yield
        finally:
            stop.set()
            secs = time.monotonic() - start
            if secs >= 5:
                console.print(f"  [dim]model answered in {secs:.0f}s[/]")


def _print_action(step: int, desc: str, res: ActionResult) -> None:
    mark = "[green]✓[/]" if res.ok else "[red]✗[/]"
    extra = ""
    if res.text and res.text != "OK":
        extra = f" [dim]{res.text}[/]"
    console.print(f"  {mark} [dim]{step:>2}[/] {desc}{extra}")


def main(argv: list[str] | None = None) -> int:
    load_dotenv_if_present()
    argv = list(sys.argv[1:] if argv is None else argv)
    # `deskpilot "task"` is shorthand for `deskpilot run "task"`
    if not argv or (argv[0] not in SUBCOMMANDS and not argv[0].startswith("-")):
        argv = ["run", *argv]
    elif argv[0].startswith("-") and argv[0] not in ("-h", "--help", "--version"):
        argv = ["run", *argv]
    args = build_parser().parse_args(argv)
    settings = Settings()
    if args.command == "doctor":
        if args.provider:
            settings.provider = args.provider
        if args.model:
            settings.model = args.model
        return cmd_doctor(settings, voice=args.voice)
    if args.command == "listen":
        return cmd_listen(settings)
    return cmd_run(args, settings)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
