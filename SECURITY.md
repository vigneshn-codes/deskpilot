# Security

DeskPilot gives a language model control of your mouse and keyboard. Please read this before you use it.

## What can go wrong

- **Prompt injection.** A web page, email or document on screen can contain text written to manipulate the
  model. DeskPilot's system prompt tells the model to treat screen text as data, but no model is immune.
- **Mistakes.** The model can misread the screen and click the wrong thing.
- **Data exposure.** Screenshots of your screen are sent to the provider you choose (Anthropic or OpenAI) under
  that provider's data policies. Close windows with sensitive content before a run.

## Built-in protections

1. `ask_user` approval before irreversible or outward-facing steps (sending, buying, deleting, posting, settings).
2. A deterministic `SafetyPolicy` that always asks before risky shortcuts (quit app, Trash, empty Trash, log out,
   lock) and before typing dangerous shell text (`sudo`, `rm -rf`, `curl | sh`, force-push, disk erase).
3. Provider safety checks (OpenAI `pending_safety_checks`) are shown to you and only acknowledged if you approve.
4. The fail-safe: move the mouse into any screen corner to stop immediately. Ctrl+C also stops the run.
5. Run recordings (`runs/<timestamp>/`) for auditing.

## Recommendations

- Keep the default `--confirm risky`, or use `--confirm always` for anything important.
- Use `--confirm never` only in a separate macOS user account or a VM with no access to important data.
- Never put passwords in the task text. Sign in yourself when DeskPilot asks.
- Keep `.env` out of version control (it's in `.gitignore`).

## Reporting a vulnerability

Please open a private security advisory on GitHub (Security → Advisories → Report a vulnerability) rather than a
public issue.
