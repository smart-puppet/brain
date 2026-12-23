from __future__ import annotations

import logging
import queue
import re
import threading
import time
from typing import Callable, Sequence

from puppet.core.types import Conversation
from puppet.llm.base import LlmBackend
from puppet.orchestrator.tts_pipeline import PhrasePlayback
from puppet.stories import split_sentences

logger = logging.getLogger(__name__)


class GenerationWorker:
  """Background LLM token stream with phrase-level TTS playback."""

  def __init__(
    self,
    llm: LlmBackend,
    *,
    phrase_delimiters: str,
    min_phrase_chars: int,
    min_first_phrase_chars: int = 8,
    first_phrase_max_wait_ms: int = 0,
    phrase_playback: PhrasePlayback,
    phrase_filter: Callable[[str], bool] | None = None,
    phrase_clean: Callable[[str], str] | None = None,
    defer_tts: Callable[[], bool] | None = None,
  ) -> None:
    self._llm = llm
    self._phrase_delimiters = phrase_delimiters
    self._min_phrase_chars = min_phrase_chars
    self._min_first_phrase_chars = min_first_phrase_chars
    self._first_phrase_max_wait_s = max(0, first_phrase_max_wait_ms) / 1000.0
    self._phrase_playback = phrase_playback
    self._phrase_filter = phrase_filter
    self._scripted: str | Sequence[str] | None = None
    self._phrase_clean = phrase_clean
    self._defer_tts = defer_tts
    self._lock = threading.Lock()
    self._cancel = threading.Event()
    self._epoch = 0
    self._thread: threading.Thread | None = None
    self.suppressed_phrases = 0

  @property
  def epoch(self) -> int:
    return self._epoch

  @property
  def active(self) -> bool:
    thread = self._thread
    return thread is not None and thread.is_alive()

  def _phrase_ready(self, buffer: str, *, first: bool) -> bool:
    min_chars = self._min_first_phrase_chars if first else self._min_phrase_chars
    if len(buffer) < min_chars:
      return False
    return bool(re.search(f"[{re.escape(self._phrase_delimiters)}]\\s*$", buffer))

  def _first_phrase_ready(self, buffer: str, *, first_token_at: float | None) -> bool:
    if self._phrase_ready(buffer, first=True):
      return True
    if self._first_phrase_max_wait_s <= 0 or first_token_at is None:
      return False
    if len(buffer) < self._min_first_phrase_chars:
      return False
    return time.monotonic() - first_token_at >= self._first_phrase_max_wait_s

  def start(
    self,
    conversation: Conversation,
    *,
    on_token: Callable[[str], None] | None = None,
    on_done: Callable[[str, int], None] | None = None,
    scripted: str | Sequence[str] | None = None,
  ) -> int:
    """Generate and speak a reply.

    ``scripted`` is spoken as is, without the LLM: a text (split into
    sentences) or the phrases themselves.
    """
    with self._lock:
      self.stop()
      self._epoch += 1
      epoch = self._epoch
      self.suppressed_phrases = 0
      self._scripted = scripted
      self._cancel.clear()
      self._thread = threading.Thread(
        target=self._run,
        args=(conversation.snapshot(), epoch, on_token, on_done),
        daemon=True,
        name="puppet-generation",
      )
      self._thread.start()
      return epoch

  def stop(self) -> None:
    self._cancel.set()
    self._llm.cancel()
    self._phrase_playback.stop()
    thread = self._thread
    if thread and thread.is_alive() and thread is not threading.current_thread():
      thread.join(timeout=2.0)
    self._thread = None

  def _produce_tokens(
    self,
    conversation: Conversation,
    token_queue: queue.Queue[str | None],
    epoch: int,
  ) -> None:
    try:
      scripted = self._scripted
      if scripted is None:
        tokens = self._llm.stream_reply(conversation)
      else:
        phrases = split_sentences(scripted) if isinstance(scripted, str) else list(scripted)
        tokens = (phrase + " " for phrase in phrases)
      for token in tokens:
        if self._cancel.is_set() or epoch != self._epoch:
          break
        token_queue.put(token)
    except Exception:
      logger.exception("LLM generation failed")
    finally:
      token_queue.put(None)

  def _submit_phrase(self, text: str) -> None:
    if self._phrase_clean is not None:
      text = self._phrase_clean(text)
    if not (text or "").strip():
      return
    if self._defer_tts is not None and self._defer_tts():
      return
    # The filter guards against what an LLM may blurt out; a script is trusted.
    if (
      self._scripted is None
      and self._phrase_filter is not None
      and not self._phrase_filter(text)
    ):
      self.suppressed_phrases += 1
      logger.info("Suppressed TTS phrase (vision dump): %r", text[:80])
      return
    self._phrase_playback.submit(text)

  def _run(
    self,
    snap,
    epoch: int,
    on_token: Callable[[str], None] | None,
    on_done: Callable[[str, int], None] | None,
  ) -> None:
    conversation = Conversation()
    conversation.restore(snap)
    token_buffer = ""
    full_reply: list[str] = []
    first_phrase = True
    first_token_at: float | None = None
    token_queue: queue.Queue[str | None] = queue.Queue()
    producer = threading.Thread(
      target=self._produce_tokens,
      args=(conversation, token_queue, epoch),
      daemon=True,
      name="puppet-llm-producer",
    )
    producer.start()

    try:
      while True:
        if self._cancel.is_set() or epoch != self._epoch:
          return
        try:
          token = token_queue.get(timeout=0.05)
        except queue.Empty:
          if not producer.is_alive():
            break
          if first_phrase and token_buffer and self._first_phrase_ready(
            token_buffer,
            first_token_at=first_token_at,
          ):
            self._submit_phrase(token_buffer)
            token_buffer = ""
            first_phrase = False
          continue
        if token is None:
          break
        if first_token_at is None:
          first_token_at = time.monotonic()
        token_buffer += token
        full_reply.append(token)
        if on_token:
          on_token(token)
        if self._scripted is not None:
          # A script arrives as whole sentences: the voice reads each in one
          # breath instead of clause by clause (latency does not matter here).
          self._submit_phrase(token_buffer)
          token_buffer = ""
          first_phrase = False
          continue
        ready = (
          self._first_phrase_ready(token_buffer, first_token_at=first_token_at)
          if first_phrase
          else self._phrase_ready(token_buffer, first=False)
        )
        if not ready:
          continue
        self._submit_phrase(token_buffer)
        token_buffer = ""
        first_phrase = False

      if token_buffer and not self._cancel.is_set() and epoch == self._epoch:
        self._submit_phrase(token_buffer)
    finally:
      producer.join(timeout=2.0)
      if self._cancel.is_set() or epoch != self._epoch:
        self._phrase_playback.stop()
      elif self._defer_tts is None or not self._defer_tts():
        self._phrase_playback.wait_done()
      if not self._cancel.is_set() and epoch == self._epoch and on_done:
        on_done("".join(full_reply).strip(), epoch)
