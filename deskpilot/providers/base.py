"""Provider interface: turns an LLM's computer-use protocol into ``Action``s."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from ..actions import Action, ActionResult


@dataclass
class PendingCall:
    """One action the model asked for, plus the id needed to answer it."""

    call_id: str
    action: Optional[Action]  # None if the call could not be parsed
    parse_error: Optional[str] = None
    group: Optional[str] = None  # OpenAI batches several actions per call
    safety_checks: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Turn:
    text: str = ""  # model's narration / final answer
    calls: list[PendingCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def done(self) -> bool:
        return not self.calls


ASK_USER_DESCRIPTION = (
    "Ask the human operator a question and wait for their typed answer. "
    "You MUST call this before any irreversible or outward-facing step - "
    "sending a message or email, submitting a form, purchasing, deleting, "
    "posting publicly, or changing account/security settings - and whenever "
    "the task is ambiguous. Never type passwords or payment details yourself: "
    "use this tool to ask the human to enter them."
)

ASK_USER_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "What you need to know or what you want approved."},
    },
    "required": ["question"],
    "additionalProperties": False,
}


class Provider(ABC):
    name: str = "base"

    @abstractmethod
    def start(self, task: str, system_prompt: str, screenshot_png: bytes) -> None:
        """Begin a new episode with the task and an initial screenshot."""

    @abstractmethod
    def next_turn(self) -> Turn:
        """Call the model and return what it wants to do next."""

    @abstractmethod
    def submit(self, results: list[tuple[PendingCall, ActionResult]], screenshot_png: Optional[bytes]) -> None:
        """Report results for every call of the last turn.

        ``screenshot_png`` is a fresh screenshot taken after all actions ran.
        """
