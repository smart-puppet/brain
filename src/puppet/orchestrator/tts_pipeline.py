from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable, Iterator, Protocol

from puppet.tts.base import TtsBackend
from puppet.tts.types import TtsChunk

logger = logging.getLogger(__name__)

_SHUTDOWN = object()
_PHRASE_END = object()


class PhrasePlayback(Protocol):
  def submit(self, text: str) -> None: ...

  def wait_done(self) -> None: ...

  def stop(self) -> None: ...


class PhraseTtsPipeline:
  """Prefetch phrase synthesis while the previous phrase plays."""

  def __init__(
    self,
    tts: TtsBackend,
    *,
    play_chunk: Callable[[str, TtsChunk], None],
    on_phrase_begin: Callable[[str], None] | None = None,
    on_phrase_end: Callable[[str], None] | None = None,
    clip_source: Callable[[str], Iterator[TtsChunk] | None] | None = None,
  ) -> None:
    self._tts = tts
    # Returns the audio of a phrase that is a recording (a song), else None.
    self._clip_source = clip_source
    self._play_chunk = play_chunk
    self._on_phrase_begin = on_phrase_begin
    self._on_phrase_end = on_phrase_end
    self._phrase_queue: queue.Queue[str | object] = queue.Queue()
    self._audio_queue: queue.Queue[tuple[str, TtsChunk | object]] = queue.Queue()
    self._lock = threading.Lock()
    self._running = False
    self._stopped = False
    self._synth_thread: threading.Thread | None = None
    self._play_thread: threading.Thread | None = None
    self._inflight_cond = threading.Condition()
    self._phrases_in_flight = 0
    self._play_phrase: str | None = None
    self._paused = False

  def _ensure_running(self) -> None:
    with self._lock:
      if self._running:
        return
      self._stopped = False
      self._running = True
      self._synth_thread = threading.Thread(
        target=self._synth_loop,
        daemon=True,
        name="puppet-tts-synth",
      )
      self._play_thread = threading.Thread(
        target=self._play_loop,
        daemon=True,
        name="puppet-tts-play",
      )
      self._synth_thread.start()
      self._play_thread.start()

  def submit(self, text: str) -> None:
    text = text.strip()
    if not text:
      return
    self._ensure_running()
    with self._inflight_cond:
      self._phrases_in_flight += 1
    self._phrase_queue.put(text)

  def is_busy(self) -> bool:
    with self._inflight_cond:
      return self._phrases_in_flight > 0

  def wait_done(self, timeout: float | None = None) -> None:
    deadline = None if timeout is None else time.monotonic() + timeout
    with self._inflight_cond:
      while self._phrases_in_flight > 0:
        if deadline is None:
          self._inflight_cond.wait()
          continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          break
        self._inflight_cond.wait(timeout=remaining)

  def stop(self) -> None:
    with self._lock:
      self._paused = False
      if not self._running:
        return
      self._stopped = True
      self._phrase_queue.put(_SHUTDOWN)
      self._audio_queue.put((_SHUTDOWN, _SHUTDOWN))
    self._tts.stop()
    synth = self._synth_thread
    play = self._play_thread
    if synth and synth.is_alive() and synth is not threading.current_thread():
      synth.join(timeout=2.0)
    if play and play.is_alive() and play is not threading.current_thread():
      play.join(timeout=2.0)
    with self._lock:
      self._running = False
      self._stopped = False
      self._synth_thread = None
      self._play_thread = None
      self._phrase_queue = queue.Queue()
      self._audio_queue = queue.Queue()
      self._play_phrase = None
      self._paused = False
    with self._inflight_cond:
      self._phrases_in_flight = 0
      self._inflight_cond.notify_all()

  def pause(self) -> None:
    with self._lock:
      self._paused = True

  def resume(self) -> None:
    with self._lock:
      self._paused = False

  def _synth_loop(self) -> None:
    while True:
      item = self._phrase_queue.get()
      if item is _SHUTDOWN:
        break
      phrase = str(item)
      if self._stopped:
        self._mark_phrase_done()
        continue
      try:
        clip = self._clip_source(phrase) if self._clip_source is not None else None
        for chunk in clip if clip is not None else self._tts.synthesize_stream(phrase):
          if self._stopped:
            self._tts.stop()
            break
          self._audio_queue.put((phrase, chunk))
      except Exception:
        logger.exception("TTS synthesis failed for phrase: %r", phrase)
      self._audio_queue.put((phrase, _PHRASE_END))

  def _play_loop(self) -> None:
    while True:
      phrase, chunk = self._audio_queue.get()
      if phrase is _SHUTDOWN:
        break
      while True:
        with self._lock:
          paused = self._paused
          stopped = self._stopped
        if not paused or stopped:
          break
        time.sleep(0.01)
      # A playback error must not kill this thread: the phrase would never be
      # marked done and the pipeline would wait in SPEAKING until a restart.
      if chunk is _PHRASE_END:
        try:
          if not self._stopped and self._on_phrase_end is not None:
            self._on_phrase_end(phrase)
        except Exception:
          logger.exception("TTS phrase-end handling failed for phrase: %r", phrase)
        finally:
          self._mark_phrase_done()
        continue
      if self._stopped:
        continue
      try:
        if phrase != self._play_phrase:
          self._play_phrase = phrase
          if self._on_phrase_begin is not None:
            self._on_phrase_begin(phrase)
        self._play_chunk(phrase, chunk)
      except Exception:
        logger.exception("TTS playback failed for phrase: %r", phrase)

  def _mark_phrase_done(self) -> None:
    with self._inflight_cond:
      self._phrases_in_flight = max(0, self._phrases_in_flight - 1)
      self._inflight_cond.notify_all()
