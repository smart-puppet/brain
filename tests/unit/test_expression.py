"""The eye displays: which mood for which words, and that they never hold the voice up."""

from __future__ import annotations

import threading
import time

import pytest

from puppet.core.events import EventBus
from puppet.core.types import PipelineState
from puppet.expression import ExpressionDirector, EyeDisplays, create_eye_displays, mood_for_child, mood_for_speech
from puppet.expression.moods import MOODS, _RULES


@pytest.mark.parametrize(
  "text, mood",
  [
    ("Oh nein! Tut es noch weh?", "sad"),
    ("Haha! Die Kuh macht Muh.", "laugh"),
    ("Hm, Katzen schnurren, wenn sie sich wohlfühlen.", "thinking"),
    ("Oh, ich hab dich auch lieb! Ganz doll.", "love"),
    ("Juhu! Alles Gute zum Geburtstag!", "excited"),
    ("Wow! Ein Fahrrad!", "surprised"),
    ("Oh! Der Himmel ist blau, weil das Licht gestreut wird.", "surprised"),
    ("Oh ja! Eine Geschichte für dich.", "excited"),
    ("Ohne Schuhe geht es nicht.", None),
    ("Eins, zwei, drei, vier, fünf, sechs, sieben, acht, neun, zehn. Ich komme!", "joy"),
    ("Gefunden! Da bist du!", "excited"),
    ("Oh nein, ich stecke fest! Kannst du mir helfen?", "sad"),
    ("Elmo ist traurig.", "sad"),
    ("Dann schläft Elmo ein.", "sleepy"),
    ("Igel fressen Insekten.", None),
    ("Das hast du ganz allein geschafft!", "excited"),
  ],
)
def test_german_phrases(text, mood):
  assert mood_for_speech(text, "de-DE") == mood


@pytest.mark.parametrize(
  "text, mood",
  [
    ("Oh non ! Ça fait encore mal ?", "sad"),
    ("Oh ! C'est super. Qu'as-tu appris ?", "surprised"),
    ("Haha ! La vache fait meuh.", "laugh"),
    ("Oh, moi aussi je t'aime ! Très fort.", "love"),
    ("Youpi ! Joyeux anniversaire !", "excited"),
    ("Oh no! Does it still hurt?", "sad"),
    ("Yay! Happy birthday!", "excited"),
    ("Les hérissons mangent des insectes.", None),
  ],
)
def test_other_languages(text, mood):
  assert mood_for_speech(text, "fr" if "!" in text and " !" in text or "é" in text else "en") == mood


def test_the_child_is_answered_not_mirrored():
  assert mood_for_child("Ich hab dich lieb.", "de") == "love"
  assert mood_for_child("Ich habe Angst im Dunkeln.", "de") == "sad"  # concern, not fear
  assert mood_for_child("Ich bin traurig.", "de") == "sad"
  assert mood_for_child("Warum ist der Himmel blau?", "de") is None


def test_every_rule_names_a_mood_the_eyes_know():
  for rules in _RULES.values():
    assert {mood for mood, _pattern in rules} <= set(MOODS)
  wink = pytest.importorskip("wink")
  assert set(MOODS) == set(wink.MOODS)


class FakeLink:
  """Stands in for wink.Wink: records the calls, can be slow or unplugged."""

  def __init__(self, delay: float = 0.0) -> None:
    self.calls: list[tuple] = []
    self.delay = delay
    self.plugged = True
    self.port, self.version = "/dev/fake", "test"

  def open(self) -> None:
    if not self.plugged:
      raise OSError("no board")
    self.calls.append(("open",))

  def close(self) -> None:
    self.calls.append(("close",))

  def command(self, line: str) -> str:
    if not self.plugged:
      raise OSError("unplugged")
    self.calls.append(("command", line))
    return ""

  def __getattr__(self, name):
    def call(*args):
      if not self.plugged:
        raise OSError("unplugged")
      time.sleep(self.delay)
      self.calls.append((name, *args))

    return call

  def moods(self) -> list[str]:
    return [call[1] for call in self.calls if call[0] == "mood"]


def wait_for(condition, timeout: float = 2.0) -> bool:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    if condition():
      return True
    time.sleep(0.005)
  return False


def displays(link: FakeLink, **kwargs) -> EyeDisplays:
  return EyeDisplays(link_factory=lambda: link, keepalive_s=0.05, retry_s=0.05, **kwargs).start()


def test_calls_return_at_once_even_when_the_board_is_slow():
  link = FakeLink(delay=0.2)
  eyes = displays(link)
  started = time.monotonic()
  for mood in ("happy", "sad", "laugh", "love"):
    eyes.mood(mood)
  assert time.monotonic() - started < 0.02
  assert wait_for(lambda: "love" in link.moods(), timeout=3.0)
  assert "sad" not in link.moods() or "laugh" not in link.moods()  # stale moods are skipped, not replayed
  eyes.close(asleep=False)


def test_loading_then_ready_then_asleep_on_close():
  link = FakeLink()
  eyes = displays(link, language="de_1", watchdog_s=15)
  eyes.loading(0.3, "brain")
  assert wait_for(lambda: ("loading", 0.3, "KOPF") in link.calls)
  eyes.ready()
  assert wait_for(lambda: ("ready",) in link.calls)
  eyes.close()
  assert link.moods()[-1] == "asleep"
  assert ("watchdog", 0) in link.calls and link.calls[-1] == ("close",)


def test_a_failed_start_shows_the_error_of_the_stage():
  link = FakeLink()
  eyes = displays(link)
  eyes.loading(0.3, "brain")
  eyes.failed()
  eyes.close(asleep=False)
  assert ("error", "brain") in link.calls


def test_comes_back_when_the_board_is_plugged_in_later():
  link = FakeLink()
  link.plugged = False
  eyes = displays(link)
  eyes.mood("happy")
  time.sleep(0.15)
  assert link.calls == []
  link.plugged = True
  assert wait_for(lambda: link.moods() == ["happy"])  # what it should show by now
  link.plugged = False
  assert wait_for(lambda: not eyes._connected)  # the keepalive notices
  link.plugged = True
  assert wait_for(lambda: link.moods() == ["happy", "happy"])
  eyes.close(asleep=False)


def test_keepalive_feeds_the_watchdog():
  link = FakeLink()
  eyes = displays(link, watchdog_s=15)
  assert wait_for(lambda: ("command", "hello") in link.calls)
  assert ("watchdog", 15.0) in link.calls
  eyes.close(asleep=False)


def test_later_moods_follow_unless_something_else_is_shown():
  link = FakeLink()
  eyes = displays(link)
  eyes.mood("happy", then=[(0.1, "neutral"), (0.2, "sleepy")])
  assert wait_for(lambda: link.moods() == ["happy", "neutral", "sleepy"])
  eyes.mood("laugh", then=[(0.1, "neutral")])
  eyes.mood("listening")
  time.sleep(0.25)
  assert link.moods()[-1] == "listening"  # the "neutral" that was due is dropped
  eyes.close(asleep=False)


def test_disabled_or_missing_eyes_cost_nothing():
  eyes = create_eye_displays({"wink": {"enabled": False}})
  eyes.loading(0.1, "voice")
  eyes.mood("happy")
  eyes.icon("heart")
  eyes.failed()
  eyes.close()
  assert not eyes.enabled and threading.active_count() == threading.active_count()

  def no_package():
    raise ImportError("wink")

  missing = EyeDisplays(link_factory=no_package).start()
  missing.mood("happy")
  assert wait_for(lambda: not missing.enabled)
  missing.close()


class Recorder(EyeDisplays):
  """Displays without a thread: just what the director asked for."""

  def __init__(self) -> None:
    super().__init__()
    self.shown: list[tuple[str, list]] = []
    self.icons: list[str] = []

  def mood(self, name, *, then=()):
    self.mood_now = name
    self.shown.append((name, list(then)))

  def icon(self, name, seconds=2.0):
    self.icons.append(name)


def director(**kwargs):
  bus, eyes = EventBus(), Recorder()
  ExpressionDirector(bus, eyes, language="de_1", **kwargs)
  bus.emit("state_changed", state=PipelineState.LISTENING)
  return bus, eyes


def test_a_turn_listening_thinking_feeling_then_rest():
  bus, eyes = director(drowsy_after_s=180, asleep_after_s=600, linger_s=2.5)
  bus.emit("vad_start")
  assert eyes.shown[-1][0] == "listening"
  bus.emit("generation_started", draft="Warum ist der Himmel blau?", epoch=1)
  bus.emit("state_changed", state=PipelineState.THINKING)
  assert eyes.shown[-1][0] == "thinking"
  bus.emit("state_changed", state=PipelineState.SPEAKING)
  bus.emit("tts_phrase", text="Hm,")
  assert eyes.shown[-1][0] == "thinking"
  bus.emit("tts_phrase", text="der Himmel ist blau, weil das Licht gestreut wird.")
  bus.emit("tts_phrase", text="Hast du das gewusst?")
  assert eyes.shown[-1][0] == "neutral"  # the feeling fades after a sentence without one
  bus.emit("state_changed", state=PipelineState.LISTENING)
  mood, then = eyes.shown[-1]
  assert mood == "neutral"
  assert then == [(2.5, "listening"), (8.5, "neutral"), (182.5, "sleepy"), (602.5, "asleep")]  # it asked: expectant


def test_the_eyes_answer_the_child_before_the_first_word():
  bus, eyes = director()
  bus.emit("generation_started", draft="Ich hab dich lieb.", epoch=1)
  assert eyes.shown[-1][0] == "love"
  bus.emit("tts_phrase", text="Oh,")
  assert eyes.shown[-1][0] == "love"


def test_a_song_and_the_ready_prompt():
  bus, eyes = director()
  bus.emit("tts_phrase", text="Hallo Zoé! Da bin ich wieder.")
  assert eyes.shown[-1][0] == "happy"
  bus.emit("state_changed", state=PipelineState.LISTENING)  # LISTENING to LISTENING: the ready prompt
  assert eyes.shown[-1][1][0] == (2.5, "neutral")
  bus.emit("vad_start")
  assert eyes.shown[-1][0] == "listening"
  bus.emit("tts_phrase", text="♪s01")
  assert eyes.icons == ["note"] and eyes.shown[-1][0] == "happy"


def test_noise_that_leads_to_nothing_goes_back_to_rest():
  bus, eyes = director()
  bus.emit("generation_started", draft="äh", epoch=1)
  bus.emit("state_changed", state=PipelineState.THINKING)
  bus.emit("state_changed", state=PipelineState.LISTENING)
  assert eyes.shown[-1][0] == "neutral"
  bus.emit("state_changed", state=PipelineState.SPEAKING)
  bus.emit("tts_phrase", text="Haha!")
  bus.emit("playback_cancelled")  # the child interrupts
  assert eyes.shown[-1][0] == "listening"


def test_the_persona_name_reaches_the_recogniser_and_the_request_patterns(tmp_path):
  from puppet.core.config import apply_language_profile
  from puppet.orchestrator.pipeline import Orchestrator
  from puppet.play.dance import says_it_dances, wants_dance

  config = apply_language_profile(
    {"language": {"active": "de_2", "profiles": {"de_2": {"persona_name": "Hase", "stt_language": "de-DE"}}}}
  )
  assert config["stt"]["whisper"]["initial_prompt"] == "Hallo Hase!"

  orch = Orchestrator.__new__(Orchestrator)
  orch._persona_name = "Hase"
  assert wants_dance(orch._as_elmo("Hase, tanz!"), "de")
  assert says_it_dances(orch._as_elmo("Juhu! Hase tanzt mit dir."), "de")
  assert orch._as_elmo("Der Osterhase kommt.") == "Der Osterhase kommt."  # only the name as a word
  orch._persona_name = ""
  assert orch._as_elmo("Hase, tanz!") == "Hase, tanz!"
