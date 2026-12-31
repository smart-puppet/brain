"""Dancing: the chassis wiggles on the beat while the puppet sings.

Every figure turns left and right by the same amount, so the robot ends a
figure facing where it started, and it never rolls forward or back: dancing
needs no camera and no free floor. A full spin is a config switch, off by
default because it winds up a charging cable.
"""

from __future__ import annotations

import logging
import random
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Protocol

logger = logging.getLogger(__name__)

_LEFT, _RIGHT = "turn_left", "turn_right"

# (asks to dance right away, dance word, request word, talking about dancing, refusal)
_REQUEST = {
  "de": (
    r"^\W*(?:elmo\W+)?(?:tanz|tanze)\b(?!\w)|\btanz (?:mal|mit|für|doch|bitte)\b"
    # "Ich tanze mit dir!", and what the recogniser makes of "ich möchte, dass du
    # tanzt": "Ich möchte das getanzt!"
    r"|\btanz\w* (?:\w+ )?mit (?:mir|dir|uns)\b|\b(?:möchte|will|wünsche)\b.*\b(?:tanz\w*|getanzt)\b",
    r"\btanz(?:en|st|t)?\b",
    r"\b(kannst|willst|möchtest|magst|will|möchte|bitte|lass|los|komm|mit mir|für mich|elmo|du|wir)\b",
    r"\b(habe?|hat|hatte|haben|war|waren|gestern|getanzt|kindergarten|ballett|schule)\b",
    r"\b(nein|nee|nö|nicht|kein\w*|später|aufhören|hör auf)\b",
  ),
  "fr": (
    r"^\W*(?:elmo\W+)?danse\b|\bdanse (?:avec|pour|encore)\b",
    r"\bdanse[rs]?\b",
    r"\b(tu|peux|veux|toi|avec moi|pour moi|elmo|s'il te pla[iî]t|allez|on)\b",
    r"\b(j'ai|dansé|hier|école|était)\b",
    r"\b(non|pas|plus tard|arrête)\b",
  ),
  "en": (
    r"^\W*(?:elmo\W+)?dance\b|\bdance (?:with|for|again)\b",
    r"\bdanc(?:e|ing)\b",
    r"\b(you|can|could|please|with me|for me|let's|elmo|we)\b",
    r"\b(danced|yesterday|school|class|was|were)\b",
    r"\b(no|nope|not|don't|later|stop)\b",
  ),
}
_AGAIN = {
  "de": r"\b(noch ?mal|nochmal|weiter|mehr|noch ein(s|en|mal)?)\b",
  "fr": r"\b(encore|une autre)\b",
  "en": r"\b(again|more|another|one more)\b",
}
_WITH_SONG = {
  "de": ("Juhu! Jetzt wird getanzt und gesungen: {title}.", "Tanzen macht so viel Spaß! Tanzt du mit?"),
  "fr": ("Youpi ! On danse et on chante : {title}.", "Danser, c'est trop bien ! Tu danses avec moi ?"),
  "en": ("Yay! Time to dance and sing: {title}.", "Dancing is so much fun! Will you dance with me?"),
}
_NO_SONG = {
  "de": "Juhu! Ich tanze! Schau mal, links und rechts, links und rechts! Tanzt du mit?",
  "fr": "Youpi ! Je danse ! Regarde, à gauche, à droite, à gauche, à droite ! Tu danses avec moi ?",
  "en": "Yay! I am dancing! Look, left and right, left and right! Will you dance too?",
}
_BUTTON = {"de": "Tanz mit mir!", "fr": "Danse avec moi !", "en": "Dance with me!"}


def _lang(language: str) -> str:
  code = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
  return code if code in _REQUEST else "en"


def wants_dance(user_text: str, language: str, *, after_dance: bool = False) -> bool:
  """True when the child asks the puppet to dance (or for one more dance)."""
  lang = _lang(language)
  now, word, request, comment, refusal = _REQUEST[lang]
  text = (user_text or "").lower()
  if not text.strip() or len(text.split()) > 12:
    return False  # a request is short; a long sentence is talk the robot overhears
  if re.search(refusal, text):
    return False
  if re.search(now, text):
    return True
  if re.search(comment, text):
    return False
  if re.search(word, text) and re.search(request, text):
    return True
  return after_dance and bool(re.search(_AGAIN[lang], text))


# The puppet itself says it is dancing ("Elmo tanzt mit dir"): then it must.
_SAYS_IT_DANCES = {
  "de": r"\b(elmo|ich|wir|er)\b[^.!?]{0,40}\btanz(t|e|en)\b|\btanzen wir\b|\blass uns tanzen\b",
  "fr": r"\b(elmo|je|on|nous|il)\b[^.!?]{0,40}\bdans(e|er|ons)\b",
  "en": r"\b(elmo|i|we|he)\b[^.!?]{0,40}\bdanc(e|es|ing)\b|\blet's dance\b",
}
_NOT_DANCING = {
  "de": r"\b(nicht|kein\w*|nie|später|leider)\b[^.!?]{0,25}\btanz|\btanz\w*[^.!?]{0,25}\b(nicht|später)\b|\bgetanzt\b",
  "fr": r"\b(ne|pas|jamais|plus tard)\b[^.!?]{0,25}\bdans|\bdansé\b",
  "en": r"\b(not|can't|cannot|never|later)\b[^.!?]{0,25}\bdanc|\bdanced\b",
}


def says_it_dances(reply: str, language: str) -> bool:
  """True when the puppet's own reply claims it is dancing or about to."""
  lang = _lang(language)
  text = (reply or "").lower()
  return bool(re.search(_SAYS_IT_DANCES[lang], text)) and not re.search(_NOT_DANCING[lang], text)


def dance_lines(language: str, song_title: str | None) -> tuple[str, str]:
  """(what the puppet says before dancing, what it says after). Without a song: one line, ""."""
  lang = _lang(language)
  if song_title is None:
    return _NO_SONG[lang], ""
  intro, outro = _WITH_SONG[lang]
  return intro.format(title=song_title.rstrip(".!?")), outro


def button_request(language: str) -> str:
  """The request the HMI's Dance button stands for."""
  return _BUTTON[_lang(language)]


@dataclass(frozen=True)
class DanceMove:
  cmd: str  # turn_left / turn_right / "" (hold still)
  dur_ms: int
  slot_s: float  # time until the next move starts


def dance_moves(
  bpm: float,
  rng: random.Random,
  *,
  swing_ms: int = 220,
  shimmy_ms: int = 110,
  spin_ms: int = 0,
) -> Iterator[DanceMove]:
  """Endless dance, figure by figure; each figure ends facing where it began."""
  bpm = float(bpm) if bpm and bpm > 0 else 104.0
  while bpm > 132:  # quick tunes: one move every other beat
    bpm /= 2
  while bpm < 66:
    bpm *= 2
  beat = 60.0 / bpm
  # A move must be over before the next one starts.
  d = int(min(swing_ms, 0.42 * beat * 1000))
  s = int(min(shimmy_ms, 0.21 * beat * 1000))

  def sway(first: str) -> list[DanceMove]:
    other = _RIGHT if first == _LEFT else _LEFT
    return [DanceMove(first, d, beat), DanceMove(other, 2 * d, beat), DanceMove(first, 2 * d, beat), DanceMove(other, d, beat)]

  def shimmy(first: str) -> list[DanceMove]:
    other = _RIGHT if first == _LEFT else _LEFT
    half = beat / 2
    middle = [DanceMove(other if i % 2 == 0 else first, 2 * s, half) for i in range(6)]
    return [DanceMove(first, s, half), *middle, DanceMove(other, s, half)]

  def peek(first: str) -> list[DanceMove]:
    other = _RIGHT if first == _LEFT else _LEFT
    return [DanceMove(first, 2 * d, beat), DanceMove("", 0, beat), DanceMove(other, 2 * d, beat), DanceMove("", 0, beat)]

  def spin(first: str) -> list[DanceMove]:
    beats = max(1, int(-(-spin_ms / 1000.0 // beat)))  # whole beats the spin takes
    return [DanceMove(first, int(spin_ms), beats * beat), DanceMove("", 0, beat)]

  figures = [sway, shimmy, peek] + ([spin] if spin_ms > 0 else [])
  last = None
  yield from sway(rng.choice((_LEFT, _RIGHT)))
  while True:
    figure = rng.choice([f for f in figures if f is not last] or figures)
    last = figure
    yield from figure(rng.choice((_LEFT, _RIGHT)))


class _Drive(Protocol):
  def nudge(self, cmd: str, *, dur_ms: int, speed: int | None = None) -> dict[str, Any]: ...
  def idle(self) -> dict[str, Any]: ...


class Dancer:
  """Runs a dance on the chassis in its own thread."""

  def __init__(
    self,
    drive: _Drive,
    *,
    turn_speed: int = 120,
    swing_ms: int = 220,
    shimmy_ms: int = 110,
    spin_ms: int = 0,
    rng: random.Random | None = None,
  ) -> None:
    self._drive = drive
    self._turn_speed = int(turn_speed)
    self._swing_ms = int(swing_ms)
    self._shimmy_ms = int(shimmy_ms)
    self._spin_ms = int(spin_ms)
    self._rng = rng or random.Random()
    self._thread: threading.Thread | None = None
    self._stop = threading.Event()
    self._recentre = False

  @property
  def active(self) -> bool:
    thread = self._thread
    return thread is not None and thread.is_alive()

  def start(self, *, bpm: float, duration_s: float, delay_s: float = 0.0) -> None:
    self.stop()
    self._stop = threading.Event()
    self._recentre = False
    self._thread = threading.Thread(
      target=self._run,
      args=(float(bpm), max(0.0, float(duration_s)), max(0.0, float(delay_s)), self._stop),
      daemon=True,
      name="puppet-dance",
    )
    self._thread.start()

  def stop(self, *, recentre: bool = False) -> None:
    """End the dance. ``recentre``: finish by turning back to the starting direction."""
    thread = self._thread
    if thread is None:
      return
    self._recentre = recentre
    self._stop.set()
    if thread is not threading.current_thread():
      thread.join(timeout=2.0)
    self._thread = None

  def _run(self, bpm: float, duration_s: float, delay_s: float, stop: threading.Event) -> None:
    if stop.wait(delay_s):
      return
    logger.info("Dance: start (%.0f bpm, %.1f s)", bpm, duration_s)
    started = time.monotonic()
    next_at = started
    offset_ms = 0  # how far right of the start the chassis stands, in turn time
    moves = 0
    move_ends_at = started
    for move in dance_moves(
      bpm, self._rng, swing_ms=self._swing_ms, shimmy_ms=self._shimmy_ms, spin_ms=self._spin_ms
    ):
      # Leave time for this move to end before the music does.
      if next_at - started + move.dur_ms / 1000.0 > duration_s:
        break
      if stop.wait(max(0.0, next_at - time.monotonic())):
        break
      if move.cmd:
        result = self._drive.nudge(move.cmd, dur_ms=move.dur_ms, speed=self._turn_speed)
        if not result.get("ok"):
          logger.warning("Dance: drive refused (%s) — stopping", result.get("error"))
          return
        if move.dur_ms != self._spin_ms:  # a full spin ends where it began
          offset_ms += move.dur_ms if move.cmd == _RIGHT else -move.dur_ms
        moves += 1
        move_ends_at = time.monotonic() + move.dur_ms / 1000.0
      next_at += move.slot_s
    stopped_early = stop.is_set()
    if stopped_early and not self._recentre:
      self._drive.idle()
    elif offset_ms:
      # Mid-figure: let the last move finish, then turn back to face where it started.
      time.sleep(max(0.0, move_ends_at + 0.05 - time.monotonic()))
      self._drive.nudge(_LEFT if offset_ms > 0 else _RIGHT, dur_ms=abs(offset_ms), speed=self._turn_speed)
    logger.info("Dance: end after %.1f s, %d moves", time.monotonic() - started, moves)


def create_dancer(config: dict[str, Any], drive: _Drive | None) -> Dancer | None:
  cfg = config.get("dance") or {}
  play = config.get("play") or {}
  if drive is None or not cfg.get("enabled", False) or not play.get("allow_motion", False):
    return None
  return Dancer(
    drive,
    turn_speed=int(cfg.get("turn_speed", 120)),
    swing_ms=int(cfg.get("swing_ms", 220)),
    shimmy_ms=int(cfg.get("shimmy_ms", 110)),
    spin_ms=int(cfg.get("spin_ms", 5800)) if cfg.get("spin", False) else 0,
  )
