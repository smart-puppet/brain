from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum, auto
from typing import Any


class PipelineState(Enum):
  IDLE = auto()
  LISTENING = auto()
  THINKING = auto()
  SPEAKING = auto()
  INTERRUPT_CAPTURE = auto()


@dataclass(frozen=True)
class AudioChunk:
  """Mono PCM audio block."""

  samples: Any  # numpy.ndarray float32
  sample_rate: int
  timestamp: float = 0.0


@dataclass
class TranscriptSegment:
  text: str
  is_final: bool = False
  end_of_utterance: bool = False


@dataclass
class LlmMessage:
  role: str
  content: str


@dataclass
class TurnSnapshot:
  """Restorable conversation state for noise-only interrupts."""

  messages: list[LlmMessage]
  draft_user: str


@dataclass
class Conversation:
  messages: list[LlmMessage] = field(default_factory=list)
  draft_user: str = ""
  max_history_messages: int = 24
  history_trim_to: int | None = None

  def trim_history(
    self,
    max_messages: int | None = None,
    trim_to: int | None = None,
  ) -> None:
    limit = self.max_history_messages if max_messages is None else max_messages
    if limit <= 0 or len(self.messages) <= limit:
      return
    target = self.history_trim_to if trim_to is None else trim_to
    keep = target if (target is not None and 0 < target < limit) else limit
    trimmed = self.messages[-keep:]
    # Keep user/assistant alternation valid for chat templates like Gemma.
    while trimmed and trimmed[0].role != "user":
      trimmed = trimmed[1:]
    self.messages = trimmed

  def add_user(self, text: str) -> None:
    self.messages.append(LlmMessage(role="user", content=text))
    self.trim_history()

  def add_assistant(self, text: str) -> None:
    self.messages.append(LlmMessage(role="assistant", content=text))
    self.trim_history()

  def append_draft(self, text: str) -> None:
    self.draft_user += text

  def commit_draft(self) -> str:
    text = self.draft_user.strip()
    if text:
      self.add_user(text)
      self.draft_user = ""
    return text

  def prompt_messages(self) -> list[LlmMessage]:
    msgs = list(self.messages)
    draft = self.draft_user.strip()
    if draft:
      msgs.append(LlmMessage(role="user", content=draft))
    return msgs

  def snapshot(self) -> TurnSnapshot:
    return TurnSnapshot(
      messages=[replace(m) for m in self.messages],
      draft_user=self.draft_user,
    )

  def restore(self, snap: TurnSnapshot) -> None:
    self.messages = [replace(m) for m in snap.messages]
    self.draft_user = snap.draft_user
