"""The eye displays: an ESP32 with two round screens on USB (the wink project).

Nothing here may slow the voice down. Callers only put a command into a
queue; one background thread owns the serial port, sends, keeps the link
alive and comes back by itself when the board is unplugged and plugged in
again. Without the board, or without the ``wink`` package, every call is a
no-op.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from typing import Any, Callable, Optional, Sequence

logger = logging.getLogger(__name__)

_STAGE_ERRORS = {"voice": "voice", "ears": "voice", "brain": "brain", "sound": "mic"}
_LABELS = {
  "de": {"voice": "STIMME", "brain": "KOPF", "ears": "OHREN", "sound": "TON", "ready": "FERTIG"},
  "fr": {"voice": "VOIX", "brain": "TETE", "ears": "OREILLES", "sound": "SON", "ready": "PRET"},
  "en": {"voice": "VOICE", "brain": "BRAIN", "ears": "EARS", "sound": "SOUND", "ready": "READY"},
}


class EyeDisplays:
  """Queue in front of the eyes. ``scene`` is what they show; ``extra`` a one-off on top (icon, wink)."""

  def __init__(
    self,
    port: Optional[str] = None,
    *,
    language: str = "en",
    colors: Optional[dict[str, str]] = None,
    style: Optional[str] = None,
    watchdog_s: float = 15.0,
    keepalive_s: float = 3.0,
    retry_s: float = 10.0,
    link_factory: Optional[Callable[[], Any]] = None,
  ) -> None:
    self._port = port
    self._labels = _LABELS.get((language or "en")[:2].lower(), _LABELS["en"])
    self._colors = dict(colors or {})
    self._style = style
    self._watchdog_s = float(watchdog_s)
    self._keepalive_s = float(keepalive_s)
    self._retry_s = float(retry_s)
    self._link_factory = link_factory or self._wink_link
    self._link: Any = None
    self._connected = False
    self._queue: deque[tuple[str, Callable[[Any], None]]] = deque()
    self._later: list[tuple[float, Callable[[Any], None], str]] = []
    self._scene: Optional[Callable[[Any], None]] = None
    self._cond = threading.Condition()
    self._stop = False
    self._thread: Optional[threading.Thread] = None
    self._complained = False
    self.enabled = True
    self.stage = ""
    self.mood_now = ""

  # ------------------------------------------------------------------ what callers use (never blocks)

  def start(self) -> "EyeDisplays":
    if self._thread is None and self.enabled:
      self._thread = threading.Thread(target=self._run, name="eye-displays", daemon=True)
      self._thread.start()
    return self

  def mood(self, name: str, *, then: Sequence[tuple[float, str]] = ()) -> None:
    """Show a mood now; ``then``: (seconds from now, mood) changes that follow unless something else is shown first."""
    self.mood_now = name
    if self.enabled:
      logger.debug("Eyes: %s%s", name, "".join(f", {mood} in {delay:g} s" for delay, mood in then[:2]))
    self._put_scene(lambda eyes, name=name: (eyes.clear(), eyes.mood(name)), then)

  def loading(self, progress: float, stage: str) -> None:
    """The ring that fills while the brain starts; ``stage``: voice, brain, ears, sound."""
    self.stage = stage
    label = self._labels.get(stage, stage.upper())
    self._put_scene(lambda eyes: eyes.loading(progress, label), ())

  def ready(self) -> None:
    self.stage = ""
    self.mood_now = "neutral"
    if self.enabled:
      # Said again here: while the LLM loads, llama.cpp silences stderr and the line from the thread is lost.
      where = getattr(self._link, "port", None) if self._connected else None
      logger.info("Eye displays: %s", f"connected on {where}" if where else "not connected (yet)")
    self._put_scene(lambda eyes: eyes.ready(), ())

  def failed(self) -> None:
    """Starting failed: the error code of the stage that was loading."""
    problem = _STAGE_ERRORS.get(self.stage, "system")
    self._put_scene(lambda eyes: (eyes.watchdog(0), eyes.error(problem)), ())

  def icon(self, name: str, seconds: float = 2.0) -> None:
    self._put("extra", lambda eyes: eyes.icon(name, seconds))

  def gesture(self, name: str) -> None:
    """"nod", "shake", "roll", "blink" or "wink"."""
    self._put("extra", lambda eyes: getattr(eyes, name)())

  def close(self, *, asleep: bool = True) -> None:
    """Stop the thread; ``asleep`` leaves the eyes shut instead of "no link"."""
    thread = self._thread
    if thread is None:
      return
    if asleep and self._connected:
      self._put_scene(lambda eyes: (eyes.watchdog(0), eyes.clear(), eyes.mood("asleep")), ())
    with self._cond:
      self._stop = True
      self._cond.notify()
    thread.join(timeout=3.0)
    self._thread = None

  # ------------------------------------------------------------------ queue

  def _put_scene(self, scene: Callable[[Any], None], then: Sequence[tuple[float, str]]) -> None:
    now = time.monotonic()
    with self._cond:
      # Only the newest scene matters: older ones still waiting are dropped.
      self._queue = deque(item for item in self._queue if item[0] != "scene")
      self._queue.append(("scene", scene))
      self._scene = scene
      self._later = [
        (now + delay, lambda eyes, name=name: (eyes.clear(), eyes.mood(name)), name) for delay, name in then
      ]
      self._cond.notify()

  def _put(self, kind: str, command: Callable[[Any], None]) -> None:
    if not self.enabled:
      return
    with self._cond:
      if len(self._queue) < 16:
        self._queue.append((kind, command))
        self._cond.notify()

  def _next(self) -> Optional[Callable[[Any], None]]:
    """The next command to send; None when it is time for a keepalive (or to stop)."""
    deadline = time.monotonic() + self._keepalive_s
    with self._cond:
      while not self._stop:
        if self._queue:
          return self._queue.popleft()[1]
        now = time.monotonic()
        if self._later and self._later[0][0] <= now:
          _due, scene, name = self._later.pop(0)
          self._scene = scene
          self.mood_now = name
          return scene
        until = min([deadline] + [due for due, _scene, _name in self._later[:1]])
        if until <= now:
          return None
        self._cond.wait(until - now)
      return self._queue.popleft()[1] if self._queue else None  # the goodbye scene

  # ------------------------------------------------------------------ the thread that owns the port

  def _wink_link(self) -> Any:
    from wink import Wink  # the wink project's Python package

    # known_only: never send "hello" to another serial device (the motor controller) to see who answers.
    return Wink(self._port, connect=False, known_only=True, timeout=0.5)

  def _connect(self) -> bool:
    try:
      if self._link is None:
        self._link = self._link_factory()
      self._link.open()
      if self._style:
        self._link.style(self._style)
      for part, rgb in self._colors.items():
        self._link.color(part, rgb)
      if self._watchdog_s > 0:
        self._link.watchdog(self._watchdog_s)
      with self._cond:
        # What they should show by now; the same scene still waiting in the queue is not sent twice.
        scene = self._scene
        self._queue = deque(item for item in self._queue if item[0] != "scene")
      if scene is not None:
        scene(self._link)
    except ImportError:
      logger.info("Eye displays off: the wink package is not installed")
      self.enabled = False
      return False
    except Exception as exc:  # noqa: BLE001 - no board, no permission, wrong port: try again later
      if self._connected or not self._complained:
        logger.info("Eye displays not connected (%s); trying again every %.0f s", exc, self._retry_s)
        self._complained = True
      self._connected = False
      return False
    logger.info("Eye displays connected on %s (wink %s)", getattr(self._link, "port", "?"), getattr(self._link, "version", "?"))
    self._connected = True
    self._complained = False
    return True

  def _run(self) -> None:
    while True:
      if not self._connected:
        if not self._connect():
          if not self.enabled:
            return
          with self._cond:
            if self._stop:
              return
            self._cond.wait(self._retry_s)
            if self._stop:
              return
            self._queue.clear()  # stale by the time the board is back; the scene is sent on connect
          continue
      command = self._next()
      try:
        if command is not None:
          command(self._link)
        elif not self._stop:
          self._link.command("hello")
      except Exception as exc:  # noqa: BLE001 - unplugged, or the board restarted
        logger.info("Eye displays lost: %s", exc)
        self._connected = False
      if self._stop and not self._queue:
        try:
          self._link.close()
        except Exception:  # noqa: BLE001
          pass
        return


class _NoDisplays(EyeDisplays):
  """No eyes on this robot: every call does nothing."""

  def __init__(self) -> None:
    super().__init__()
    self.enabled = False

  def _put_scene(self, scene, then) -> None:
    pass


def create_eye_displays(config: dict[str, Any]) -> EyeDisplays:
  cfg = config.get("wink", {}) or {}
  if not bool(cfg.get("enabled", False)):
    return _NoDisplays()
  language = config.get("language", {}) or {}
  profile = (language.get("profiles", {}) or {}).get(str(language.get("active")), {}) or {}
  look = profile.get("eyes") if isinstance(profile.get("eyes"), dict) else {}
  port = str(cfg.get("port", "auto") or "auto")
  colors = {k: str(v) for k, v in {**(cfg.get("colors") or {}), **(look.get("colors") or {})}.items()}
  return EyeDisplays(
    None if port == "auto" else port,
    language=str(language.get("active") or "en"),
    colors=colors,
    style=look.get("style") or cfg.get("style"),
    watchdog_s=float(cfg.get("watchdog_s", 15.0)),
  ).start()
