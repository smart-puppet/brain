"""Decides what the eyes show from what the pipeline is doing.

It listens on the pipeline's event bus. Every handler runs on the audio or
the speech thread, so each one only picks a mood and hands it to the display
queue.
"""

from __future__ import annotations

from typing import Any

from puppet.core.types import PipelineState
from puppet.expression.displays import EyeDisplays
from puppet.expression.moods import ends_with_question, mood_for_child, mood_for_speech

SONG_MARK = "♪"
_MILD = ("surprised", "thinking", "happy")


class ExpressionDirector:
  def __init__(
    self,
    bus: Any,
    displays: EyeDisplays,
    *,
    language: str = "en",
    drowsy_after_s: float = 180.0,
    asleep_after_s: float = 600.0,
    linger_s: float = 2.5,
  ) -> None:
    self._eyes = displays
    self._language = language
    self._drowsy_after_s = float(drowsy_after_s)
    self._asleep_after_s = float(asleep_after_s)
    self._linger_s = float(linger_s)
    self._state = PipelineState.IDLE
    self._reply_mood: str | None = None  # the feeling of the reply being spoken
    self._answering = False  # the eyes already answer what the child said
    self._plain_phrases = 0
    self._last_phrase = ""
    self._speaking = False
    bus.on("state_changed", self._on_state)
    bus.on("vad_start", self._on_vad_start)
    bus.on("generation_started", self._on_generation_started)
    bus.on("tts_phrase", self._on_phrase)
    bus.on("playback_cancelled", self._on_cancelled)

  def _rest(self, first: str = "neutral", after: float = 0.0) -> list[tuple[float, str]]:
    """Back to neutral, then drowsy, then asleep while nobody talks to the puppet."""
    steps = [(after, first)] if after > 0 else []
    if first != "neutral":
      steps.append((after + 6.0, "neutral"))
    if self._drowsy_after_s > 0:
      steps.append((after + self._drowsy_after_s, "sleepy"))
    if self._asleep_after_s > 0:
      steps.append((after + self._asleep_after_s, "asleep"))
    return steps

  def _on_vad_start(self, **_: Any) -> None:
    if self._state == PipelineState.LISTENING and not self._speaking:
      # Somebody speaks (or the TV does): attentive now, and back to rest if nothing comes of it.
      self._eyes.mood("listening", then=self._rest(after=4.0))

  def _on_generation_started(self, draft: str = "", **_: Any) -> None:
    self._reply_mood = mood_for_child(draft, self._language)
    self._answering = self._reply_mood is not None
    self._plain_phrases = 0
    self._last_phrase = ""
    self._eyes.mood(self._reply_mood or "thinking")

  def _on_phrase(self, text: str = "", **_: Any) -> None:
    self._speaking = True
    self._last_phrase = text
    if text.startswith(SONG_MARK):
      mood = "happy"
      self._eyes.icon("note", 2.0)
    else:
      mood = mood_for_speech(text, self._language)
    if self._answering and mood in _MILD:
      mood = None  # an opening "Oh," does not wipe the look that answers the child
    self._answering = False
    if mood is not None:
      self._reply_mood, self._plain_phrases = mood, 0
    else:
      # A feeling lasts for the next sentence too, then the face relaxes.
      self._plain_phrases += 1
      if self._plain_phrases >= 2:
        self._reply_mood = None
    shown = self._reply_mood or "neutral"
    if shown != self._eyes.mood_now:
      self._eyes.mood(shown)

  def _on_cancelled(self, **_: Any) -> None:
    self._speaking = False
    self._eyes.mood("listening", then=self._rest(after=4.0))

  def _on_state(self, state: PipelineState, **_: Any) -> None:
    previous, self._state = self._state, state
    if state != PipelineState.LISTENING:
      return
    if not self._speaking:
      if previous == PipelineState.THINKING:
        self._eyes.mood("neutral", then=self._rest())  # nothing was said after all
      return
    # A reply has just ended: hold its feeling a moment; after a question, look expectant.
    self._speaking = False
    asked = ends_with_question(self._last_phrase)
    self._eyes.mood(
      self._eyes.mood_now or "neutral",
      then=self._rest("listening" if asked else "neutral", after=self._linger_s),
    )
