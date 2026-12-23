from __future__ import annotations

import pytest

from puppet.play.intents import blocked_line, motion_intent, seek_start_line

DE = [
  # Said to the robot (log of 23 Dec) and answered with chat instead of motion.
  ("Komm, mal zu mir!", "follow"), ("Elmo, komm mal her!", "follow"), ("Kannst du kommen, Elmo?", "follow"),
  ("Folge mir!", "follow"), ("Kannst du mir folgen?", "follow"), ("Du kannst kommen.", "follow"),
  ("Nein, nein, nein, geht zurück.", "back"),
  ("Komm mit!", "follow"), ("Elmo, komm mit mir!", "follow"), ("Lauf mir hinterher!", "follow"),
  ("Fahr zurück!", "back"), ("Geh ein Stück zurück.", "back"), ("Rückwärts!", "back"), ("Elmo, geh weg!", "back"),
  ("Kannst du zurück fahren?", "back"),
  ("Fahr vor!", "forward"), ("Geh nach vorne!", "forward"), ("Komm näher!", "forward"), ("Vorwärts, Elmo!", "forward"),
  ("Fahr ein Stück weiter.", "forward"),
  ("Wir spielen Verstecken!", "seek"), ("Elmo, such mich!", "seek"), ("Ich verstecke mich.", "seek"),
  ("Willst du Verstecken spielen?", "seek"), ("Finde mich!", "seek"),
]
NOT_DE = [
  # Heard by the robot the same day (television, chat): must not move it.
  "Komm, wir tanzen!", "Du kommst mit dem Kuchen mit dem Kuchen, wenn er sich singt.",
  "Jetzt muss ich alles wieder zurückbringen.",
  "Sie hat ein Machtest zurück und die einzige Punkte, die sie verloren hat,",
  "Ich bin da!", "Hallo Elmo, wie geht's dir?", "Elmo, kannst du singen?",
  "Ich gehe nach vorne.", "Mama kommt her.", "Gestern haben wir Verstecken gespielt.", "Papa fährt weg.",
  "Nicht zurück fahren!", "Ich komme mit.", "Wir gehen weiter.", "Zurück zu dir.", "",
]


@pytest.mark.parametrize("text,intent", DE)
def test_german_requests(text: str, intent: str) -> None:
  assert motion_intent(text, "de-DE") == intent


@pytest.mark.parametrize("text", NOT_DE)
def test_german_talk_is_not_a_request(text: str) -> None:
  assert motion_intent(text, "de-DE") is None


@pytest.mark.parametrize(
  "text,lang,intent",
  [
    ("Suis-moi !", "fr", "follow"), ("Viens ici, Elmo !", "fr", "follow"), ("Recule !", "fr", "back"),
    ("Avance un peu.", "fr", "forward"), ("On joue à cache-cache ?", "fr", "seek"), ("Cherche-moi !", "fr", "seek"),
    ("Je ne veux pas.", "fr", None), ("Papa vient ici.", "fr", None),
    ("Follow me!", "en", "follow"), ("Come here, Elmo!", "en", "follow"), ("Go back!", "en", "back"),
    ("Back up a bit.", "en", "back"), ("Move forward.", "en", "forward"), ("Come closer!", "en", "forward"),
    ("Let's play hide and seek!", "en", "seek"), ("Find me!", "en", "seek"),
    ("I went back home.", "en", None), ("Don't follow me!", "en", None),
  ],
)
def test_french_and_english(text: str, lang: str, intent: str | None) -> None:
  assert motion_intent(text, lang) == intent


def test_long_utterances_never_move_the_robot() -> None:
  assert motion_intent("Komm her!", "de") == "follow"
  assert motion_intent("Und dann hat er gesagt komm her und wir sind alle zusammen losgelaufen", "de") is None


def test_lines_exist_for_every_language() -> None:
  for lang in ("de", "fr", "en", "xx"):
    assert seek_start_line(lang) and blocked_line(lang)


# --- through the voice pipeline -------------------------------------------------

from puppet.core.types import PipelineState  # noqa: E402
from puppet.orchestrator.pipeline import Orchestrator  # noqa: E402
from test_orchestrator import (  # noqa: E402
  FakeLlm,
  FakeStt,
  FakeTts,
  PassthroughVad,
  _base_cfg,
  _wait_for_generation,
  _with_fake_playback,
)


class _Play:
  def __init__(self, *, allow_motion: bool = True, clear: bool = True) -> None:
    self.allow_motion = allow_motion
    self.mode = "idle"
    self.calls: list[str] = []
    self._clear = clear

  def set_mode(self, mode: str, *, announce: bool = True) -> str:
    self.mode = mode
    self.calls.append(f"mode:{mode}")
    return mode

  def path_ahead_clear(self) -> bool:
    return self._clear

  def forward_once(self) -> None:
    self.calls.append("forward")

  def backup_once(self) -> None:
    self.calls.append("back")


class _CountingLlm(FakeLlm):
  def __init__(self) -> None:
    super().__init__()
    self.asked = 0

  def stream_reply(self, conversation):
    self.asked += 1
    yield from super().stream_reply(conversation)


def _orch(play: _Play) -> tuple[Orchestrator, _CountingLlm, list[str]]:
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  llm = _CountingLlm()
  orch = _with_fake_playback(Orchestrator(cfg, stt=FakeStt(), llm=llm, tts=FakeTts(), vad=PassthroughVad()))
  orch._play = play  # type: ignore[assignment]
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  orch._set_state(PipelineState.LISTENING)
  return orch, llm, spoken


def _say(orch: Orchestrator, text: str) -> None:
  orch.conversation.draft_user = text
  orch._await_fresh_speech = False
  orch._start_generation()
  _wait_for_generation(orch)


def test_come_here_starts_following_without_asking_the_llm() -> None:
  play = _Play()
  orch, llm, spoken = _orch(play)
  _say(orch, "Elmo, komm mal her!")
  assert play.mode == "follow"
  assert llm.asked == 0
  assert spoken and all("<<" not in phrase for phrase in spoken)  # the tag is never spoken
  assert "folge" in " ".join(spoken).lower()


def test_back_and_forward_requests_move_once() -> None:
  play = _Play()
  orch, llm, spoken = _orch(play)
  _say(orch, "Geh ein Stück zurück!")
  assert play.calls == ["back"]
  orch._set_state(PipelineState.LISTENING)
  _say(orch, "Komm näher!")
  assert play.calls == ["back", "forward"]
  assert llm.asked == 0


def test_forward_is_refused_aloud_when_something_is_in_the_way() -> None:
  play = _Play(clear=False)
  orch, _llm, spoken = _orch(play)
  _say(orch, "Fahr vor!")
  assert play.calls == []
  assert any("im Weg" in phrase for phrase in spoken)


def test_hide_and_seek_request_starts_seeking() -> None:
  play = _Play()
  orch, llm, spoken = _orch(play)
  _say(orch, "Wir spielen Verstecken!")
  assert play.mode == "seek"
  assert llm.asked == 0
  assert any("Versteck" in phrase for phrase in spoken)


def test_with_motion_off_or_already_following_the_llm_answers() -> None:
  play = _Play(allow_motion=False)
  orch, llm, _spoken = _orch(play)
  _say(orch, "Komm her!")
  assert play.calls == [] and llm.asked == 1

  play = _Play()
  play.mode = "follow"
  orch, llm, _spoken = _orch(play)
  _say(orch, "Komm her!")
  assert llm.asked == 1
