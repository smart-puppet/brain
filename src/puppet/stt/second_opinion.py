"""Second ASR model consulted when Whisper is unsure of its own transcript.

Whisper small is robust (short answers, far-field, background speech) but on
children's 4-6 word questions it sometimes produces a fluent, wrong sentence
with a low token probability. A different model family (e.g. Cohere Transcribe
2.0 nano through transcribe.cpp) gets many of those right, so it is asked only
for the unsure ones.

The model runs in its own process on the CPU and is started on the utterance at
the same moment as Whisper (GPU), so its answer is normally ready by the time
Whisper reports low confidence and costs no extra turn latency.
"""

from __future__ import annotations

import json
import logging
import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


class PendingOpinion:
  """A second-opinion transcription running in the background."""

  def __init__(self) -> None:
    self.thread: threading.Thread | None = None
    self._text = ""

  def set(self, text: str) -> None:
    self._text = text

  def result(self, timeout_s: float) -> str:
    """The transcript, or "" if it is not ready within ``timeout_s``."""
    thread = self.thread
    if thread is None:
      return ""
    thread.join(max(0.0, timeout_s))
    return "" if thread.is_alive() else self._text


class SecondOpinion:
  """Whole-utterance transcription by a second model running in its own process."""

  def __init__(
    self,
    model_path: str,
    *,
    library: str | None = None,
    backend: str = "auto",
    below_logprob: float = -0.4,
    min_audio_s: float = 1.0,
    max_audio_s: float = 4.5,
    timeout_s: float = 2.0,
    start_timeout_s: float = 60.0,
    n_threads: int = 4,
    speculative: bool = True,
  ) -> None:
    path = Path(model_path)
    if not path.is_file():
      raise FileNotFoundError(f"Second-opinion STT model not found: {path}")
    lib = Path(library).resolve() if library else None
    if lib is not None and not lib.is_file():
      raise FileNotFoundError(f"libtranscribe not found: {lib}")
    self.below_logprob = float(below_logprob)
    self.min_audio_s = float(min_audio_s)
    # Long utterances are Whisper's strength, and a long CPU decode would overlap
    # the LLM and TTS start of the same turn.
    self.max_audio_s = float(max_audio_s)
    self._timeout_s = float(timeout_s)
    self._start_timeout_s = float(start_timeout_s)
    self.timeout_s = self._timeout_s
    # Start on every utterance next to Whisper instead of after it reports low confidence.
    self.speculative = bool(speculative)
    self._lock = threading.Lock()
    self._restarts_left = 3
    self._closed = False
    # Answers the worker still owes for requests that were abandoned as too slow.
    self._stale = 0
    self._stale_since = 0.0
    self._hung_after_s = 20.0
    # The worker owns the model: transcribe.cpp's ggml libraries share SONAMEs
    # with whisper.cpp's and must not be loaded into this process.
    self._cmd = [
      sys.executable,
      "-m",
      "puppet.stt.second_opinion_worker",
      str(path),
      backend,
      str(lib) if lib is not None else "",
      str(int(n_threads)),
    ]
    self._proc: subprocess.Popen | None = None
    error = self._start_worker()
    if error:
      raise RuntimeError(f"second-opinion worker failed to start: {error}")
    logger.info(
      "Loaded second-opinion STT: %s (own process, asked when Whisper logprob < %.2f)",
      path,
      self.below_logprob,
    )

  def _start_worker(self) -> str | None:
    """Spawn the worker and wait until its model is loaded. Returns an error or None."""
    proc = subprocess.Popen(self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    ready = self._read_reply(self._start_timeout_s, proc)
    if not ready or not ready.get("ready"):
      self._kill(proc)
      return str((ready or {}).get("error", "no answer from worker"))
    with self._lock:
      if self._closed:
        self._kill(proc)
        return "closed"
      self._proc = proc
    return None

  @staticmethod
  def _kill(proc: subprocess.Popen) -> None:
    try:
      if proc.stdin is not None:
        proc.stdin.close()
      proc.terminate()
      proc.wait(timeout=2.0)
    except Exception:  # noqa: BLE001
      proc.kill()

  def _read_reply(
    self, timeout_s: float, proc: subprocess.Popen | None = None
  ) -> dict[str, Any] | None:
    proc = proc or self._proc
    if proc is None or proc.stdout is None:
      return None
    ready, _, _ = select.select([proc.stdout], [], [], timeout_s)
    if not ready:
      return None
    line = proc.stdout.readline()
    if not line:
      return None
    try:
      return json.loads(line)
    except ValueError:
      return None

  def wanted(self, avg_logprob: float | None, audio_s: float) -> bool:
    return (
      self._proc is not None
      and avg_logprob is not None
      and avg_logprob < self.below_logprob
      and self.min_audio_s <= audio_s <= self.max_audio_s
    )

  def start(self, audio: np.ndarray, language: str) -> "PendingOpinion | None":
    """Begin transcribing in the background; collect with ``PendingOpinion.result``."""
    if self._proc is None or not self.min_audio_s <= audio.size / 16000 <= self.max_audio_s:
      return None
    pending = PendingOpinion()
    pcm = np.array(audio, dtype=np.float32)  # the caller's buffer may be reused
    thread = threading.Thread(
      target=lambda: pending.set(self.transcribe(pcm, language)),
      daemon=True,
      name="puppet-second-opinion",
    )
    pending.thread = thread
    thread.start()
    return pending

  def transcribe(self, audio: np.ndarray, language: str) -> str:
    """The second model's transcript, or "" when it has none in time."""
    started = time.monotonic()
    pcm = np.ascontiguousarray(audio, dtype=np.float32)
    with self._lock:
      proc = self._proc
      if proc is None or proc.poll() is not None or proc.stdin is None:
        self._retire("worker is not running")
        return ""
      if not self._drain_stale():
        return ""
      header = {"n": int(pcm.size), "language": None if language == "auto" else language}
      try:
        proc.stdin.write((json.dumps(header) + "\n").encode("utf-8") + pcm.tobytes())
        proc.stdin.flush()
      except OSError as exc:
        self._retire(f"worker pipe closed ({exc})")
        return ""
      reply = self._read_reply(self._timeout_s)
      if reply is None:
        if proc.poll() is not None:
          self._retire("worker exited")
          return ""
        # Slow, not broken: its late answer is discarded before the next request.
        self._stale += 1
        self._stale_since = time.monotonic()
        logger.info(
          "Second opinion not ready within %.1fs for %.1fs of audio — keeping Whisper's transcript",
          self._timeout_s,
          pcm.size / 16000,
        )
        return ""
      self._restarts_left = 3
    if "error" in reply:
      logger.warning("Second-opinion STT error: %s", reply["error"])
      return ""
    text = str(reply.get("text") or "").strip()
    logger.debug(
      "Second opinion on %.2fs audio in %.0f ms -> %r",
      pcm.size / 16000,
      (time.monotonic() - started) * 1000.0,
      text,
    )
    return text

  def _drain_stale(self) -> bool:
    """Discard answers to abandoned requests. False while the worker is still busy with one."""
    while self._stale > 0:
      if self._read_reply(0.0) is None:
        if time.monotonic() - self._stale_since > self._hung_after_s:
          self._stale = 0
          self._retire(f"worker stuck for {self._hung_after_s:.0f}s")
        return False
      self._stale -= 1
    return True

  def _retire(self, reason: str) -> None:
    """Drop a worker that can no longer be trusted and bring up a fresh one."""
    proc, self._proc = self._proc, None
    if proc is None:
      return
    self._kill(proc)
    if self._closed or self._restarts_left <= 0:
      logger.warning("Second-opinion STT switched off: %s", reason)
      return
    self._restarts_left -= 1
    logger.warning("Second-opinion STT restarting: %s", reason)

    def _respawn() -> None:
      error = self._start_worker()
      if error and error != "closed":
        logger.warning("Second-opinion STT restart failed: %s", error)

    threading.Thread(target=_respawn, daemon=True, name="puppet-second-opinion").start()

  def close(self) -> None:
    with self._lock:
      self._closed = True
      proc, self._proc = self._proc, None
    if proc is not None:
      self._kill(proc)


def create_second_opinion(stt_cfg: dict[str, Any]) -> SecondOpinion | None:
  """Build the optional second model; never let it take the main STT down."""
  cfg = stt_cfg.get("second_opinion") or {}
  if not isinstance(cfg, dict) or not cfg.get("enabled", False):
    return None
  try:
    return SecondOpinion(
      model_path=str(cfg["model_path"]),
      library=cfg.get("library"),
      backend=str(cfg.get("backend", "auto")),
      below_logprob=float(cfg.get("below_logprob", -0.4)),
      min_audio_s=float(cfg.get("min_audio_s", 1.0)),
      max_audio_s=float(cfg.get("max_audio_s", 4.5)),
      timeout_s=float(cfg.get("timeout_s", 2.0)),
      n_threads=int(cfg.get("n_threads", 4)),
      speculative=bool(cfg.get("speculative", True)),
    )
  except Exception as exc:  # noqa: BLE001
    logger.warning("Second-opinion STT disabled: %s", exc)
    return None
