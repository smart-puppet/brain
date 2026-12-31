from __future__ import annotations

import itertools
import random
import time
from pathlib import Path

import pytest

from puppet.core.types import PipelineState
from puppet.orchestrator.pipeline import Orchestrator
from puppet.play.dance import (
  Dancer,
  button_request,
  create_dancer,
  dance_lines,
  dance_moves,
  says_it_dances,
  wants_dance,
)
from puppet.songs import CLIP_MARK
from test_orchestrator import FakeLlm, FakeStt, PassthroughVad, _base_cfg, _wait_for_generation, _with_fake_playback
from test_songs import _ClipTts, _write_songs


class _Wheels:
  moving_until = 0.0
  front_deg = 60.0
  invert = False
  deadband_deg = 25.0
  max_turn_deg = 110.0

  def __init__(self) -> None:
    self.moves: list[tuple[str, int, int | None]] = []

  def nudge(self, cmd: str, *, dur_ms: int, speed: int | None = None) -> dict:
    self.moves.append((cmd, dur_ms, speed))
    return {"ok": True}

  def idle(self) -> dict:
    self.moves.append(("idle", 0, None))
    return {"ok": True}

  def offset_ms(self) -> int:
    return sum(d if c == "turn_right" else -d for c, d, _s in self.moves if c.startswith("turn"))


@pytest.mark.parametrize(
  "text,lang",
  [
    ("Elmo, tanz!", "de"), ("Tanz mal!", "de"), ("Kannst du tanzen?", "de"), ("Tanz mit mir!", "de"),
    ("Ich will tanzen.", "de"), ("Lass uns tanzen!", "de"), ("Dance, Elmo!", "en"), ("Can you dance?", "en"),
    ("Danse !", "fr"), ("Tu peux danser ?", "fr"),
    # said to the robot on 23 Dec, as the recogniser wrote them; nothing happened
    ("Ich möchte das getanzt!", "de"), ("Ja, ich tanze mit dir! Ich tanze auch mit dir!", "de"),
    ("Komm, wir tanzen!", "de"),
  ],
)
def test_asking_for_a_dance(text: str, lang: str) -> None:
  assert wants_dance(text, lang)


@pytest.mark.parametrize(
  "text,lang",
  [
    ("Ich tanze gern.", "de"), ("Wir haben getanzt.", "de"), ("Ich war beim Tanzen.", "de"),
    ("Nicht tanzen!", "de"), ("Hör auf zu tanzen!", "de"), ("Sing mir ein Lied!", "de"),
    ("I danced at school.", "en"), ("J'ai dansé hier.", "fr"), ("", "de"),
  ],
)
def test_talking_about_dancing_is_not_a_request(text: str, lang: str) -> None:
  assert not wants_dance(text, lang)


def test_one_more_only_right_after_a_dance() -> None:
  assert wants_dance("Nochmal!", "de", after_dance=True)
  assert not wants_dance("Nochmal!", "de")


@pytest.mark.parametrize("bpm", [92, 100, 126, 168])
def test_every_figure_ends_facing_the_start_and_fits_the_beat(bpm: int) -> None:
  moves = list(itertools.islice(dance_moves(bpm, random.Random(4)), 400))
  offset, since_centre = 0, 0
  for move in moves:
    assert move.cmd in ("turn_left", "turn_right", "")
    assert move.dur_ms / 1000.0 <= 0.85 * move.slot_s  # over before the next move starts
    assert 0.2 <= move.slot_s <= 1.0
    offset += move.dur_ms if move.cmd == "turn_right" else -move.dur_ms if move.cmd else 0
    assert abs(offset) <= 440  # never more than one full swing away from the start
    since_centre = 0 if offset == 0 else since_centre + 1
    assert since_centre <= 8  # back at the start within a figure
  assert all(m.cmd not in ("forward", "backward") for m in moves)


def test_spin_is_only_danced_when_switched_on() -> None:
  plain = list(itertools.islice(dance_moves(100, random.Random(1)), 300))
  assert max(m.dur_ms for m in plain) <= 440
  spinning = list(itertools.islice(dance_moves(100, random.Random(1), spin_ms=5800), 300))
  spins = [m for m in spinning if m.dur_ms == 5800]
  assert spins and all(m.slot_s >= 5.8 for m in spins)


def test_dancer_dances_for_the_length_of_the_music_and_ends_centred() -> None:
  wheels = _Wheels()
  dancer = Dancer(wheels, turn_speed=120, swing_ms=40, shimmy_ms=20, rng=random.Random(2))
  dancer.start(bpm=132, duration_s=1.6, delay_s=0.05)
  time.sleep(0.5)
  assert dancer.active
  time.sleep(1.5)
  assert not dancer.active
  assert len(wheels.moves) >= 4
  assert all(speed == 120 for cmd, _d, speed in wheels.moves if cmd.startswith("turn"))
  assert wheels.offset_ms() == 0


def test_stopping_a_dance_stops_the_wheels_or_turns_back() -> None:
  wheels = _Wheels()
  dancer = Dancer(wheels, swing_ms=40, shimmy_ms=20, rng=random.Random(2))
  dancer.start(bpm=600, duration_s=30.0)
  time.sleep(0.15)
  dancer.stop()
  assert not dancer.active
  assert wheels.moves[-1][0] == "idle" or wheels.offset_ms() == 0

  wheels = _Wheels()
  dancer = Dancer(wheels, swing_ms=40, shimmy_ms=20, rng=random.Random(2))
  dancer.start(bpm=600, duration_s=30.0)
  time.sleep(0.15)
  dancer.stop(recentre=True)
  assert wheels.offset_ms() == 0  # song over mid-figure: face the child again
  assert ("idle", 0, None) not in wheels.moves


def test_no_dancing_without_wheels_or_when_motion_is_off() -> None:
  on = {"dance": {"enabled": True}, "play": {"allow_motion": True}}
  assert create_dancer(on, _Wheels()) is not None
  assert create_dancer(on, None) is None
  assert create_dancer({"dance": {"enabled": True}, "play": {"allow_motion": False}}, _Wheels()) is None
  assert create_dancer({"dance": {"enabled": False}, "play": {"allow_motion": True}}, _Wheels()) is None


def test_lines_and_button_request() -> None:
  intro, outro = dance_lines("de-DE", "Kleiner Stern")
  assert "Kleiner Stern" in intro and outro
  line, nothing = dance_lines("fr-FR", None)
  assert "danse" in line and nothing == ""
  assert wants_dance(button_request("de-DE"), "de") and wants_dance(button_request("en"), "en")


def _dance_orch(tmp_path: Path, *, songs: bool = True, motion: bool = True) -> tuple[Orchestrator, _Wheels]:
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  cfg["llm"]["memory_namespace"] = "mia"
  cfg["dance"] = {"enabled": True, "swing_ms": 40, "shimmy_ms": 20, "start_delay_ms": 0, "seconds_without_song": 0.4}
  cfg["play"] = {"enabled": False, "allow_motion": motion}
  if songs:
    _write_songs(tmp_path / "songs", ids=("s01",))
    cfg["songs"] = {"enabled": True, "dir": str(tmp_path / "songs")}
  orch = _with_fake_playback(
    Orchestrator(cfg, stt=FakeStt(), llm=FakeLlm(), tts=_ClipTts(), vad=PassthroughVad())
  )
  wheels = _Wheels()
  orch._drive = wheels  # type: ignore[assignment]
  orch._set_state(PipelineState.LISTENING)
  return orch, wheels


def test_dance_request_sings_a_song_and_dances_while_it_plays(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path)
  spoken: list[str] = []
  dancing_at: dict[str, bool] = {}

  def _submit(phrase: str) -> None:
    spoken.append(phrase)
    orch._on_tts_phrase_begin(phrase)
    if phrase.startswith(CLIP_MARK):
      time.sleep(0.3)  # the recording plays
    dancing_at[phrase] = orch._dancer.active
    orch._on_tts_phrase_end(phrase)

  orch._tts_pipeline.submit = _submit  # type: ignore[method-assign]
  orch.conversation.draft_user = "Elmo, tanz!"
  orch._start_generation()
  _wait_for_generation(orch)

  assert spoken[0] == "Juhu!" and "getanzt und gesungen" in spoken[1]
  assert CLIP_MARK + "s01" in spoken
  assert dancing_at[CLIP_MARK + "s01"] is True  # dancing while the song plays
  assert dancing_at[spoken[0]] is False  # not during the announcement
  assert not orch._dancer.active  # and not after the song
  assert len([m for m in wheels.moves if m[0].startswith("turn")]) >= 2
  assert wheels.offset_ms() == 0
  assert orch._last_reply_was_dance is True
  assert (tmp_path / "songs" / "read_mia.json").is_file()  # the song counts as heard


def test_dance_without_songs_wiggles_for_a_few_seconds(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path, songs=False)
  orch.conversation.draft_user = "Kannst du tanzen?"
  orch._start_generation()
  _wait_for_generation(orch)
  time.sleep(0.6)
  assert not orch._dancer.active
  assert len([m for m in wheels.moves if m[0].startswith("turn")]) >= 2
  assert "tanze" in orch.conversation.messages[-1].content


def test_dance_request_with_motion_off_goes_to_the_llm(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path, songs=False, motion=False)
  orch.conversation.draft_user = "Elmo, tanz!"
  orch._start_generation()
  _wait_for_generation(orch)
  assert orch._dancer is None
  assert [m for m in wheels.moves if m[0].startswith("turn")] == []


def test_hmi_button_starts_a_dance_and_cancel_stops_it(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path, songs=False)
  orch._announce_play_event("dance")
  _wait_for_generation(orch)
  assert orch.conversation.messages[-2].content == "Tanz mit mir!"
  assert orch._dancer.active or wheels.moves
  orch._dancer.start(bpm=600, duration_s=30.0)
  orch._announce_play_event("stop_dance")
  assert not orch._dancer.active


def test_reply_that_claims_to_dance() -> None:
  # The LLM's answers on the robot while it stood still.
  for reply in (
    "Juhu! Elmo tanzt mit dir. Wir können ganz schön hüpfen und singen!",
    "Ooh, Mia! Das ist ein toller Tanz. Elmo tanzt mit dir ganz lieb.",
    "Oh, Mia! Elmo kennt Danzel nicht. Er mag aber gerne tanzen mit dir.",
  ):
    assert says_it_dances(reply, "de"), reply
  for reply in (
    "Elmo kann leider nicht tanzen.",
    "Gestern hat Elmo getanzt.",
    "Der Bär im Buch ist lustig.",
    "Elmo mag Rot.",
  ):
    assert not says_it_dances(reply, "de"), reply


class _DancingLlm(FakeLlm):
  def stream_reply(self, conversation):
    yield "Juhu! Elmo tanzt mit dir."


def test_when_the_reply_says_elmo_dances_he_does(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path)
  orch.llm = _DancingLlm()
  orch._worker._llm = orch.llm
  spoken: list[str] = []
  dancing_at: dict[str, bool] = {}

  def _submit(phrase: str) -> None:
    spoken.append(phrase)
    orch._on_tts_phrase_begin(phrase)
    if phrase.startswith(CLIP_MARK):
      time.sleep(0.3)
    dancing_at[phrase] = orch._dancer is not None and orch._dancer.active
    orch._on_tts_phrase_end(phrase)

  orch._tts_pipeline.submit = _submit  # type: ignore[method-assign]
  orch._tts_pipeline.wait_done = lambda timeout=None: None  # type: ignore[method-assign]
  orch.conversation.draft_user = "Kennst du Danzel?"  # the recogniser's "Kannst du tanzen?"
  orch._start_generation()
  _wait_for_generation(orch)
  deadline = time.monotonic() + 3.0  # the song is queued when the reply is finished
  while (CLIP_MARK + "s01") not in dancing_at and time.monotonic() < deadline:
    time.sleep(0.02)
  assert spoken[-1] == CLIP_MARK + "s01"
  assert dancing_at[CLIP_MARK + "s01"] is True
  assert not orch._dancer.active
  assert wheels.offset_ms() == 0
  assert (tmp_path / "songs" / "read_mia.json").is_file()


def test_elmo_dances_to_every_song_he_sings(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path)
  spoken: list[str] = []
  dancing_at: dict[str, bool] = {}

  def _submit(phrase: str) -> None:
    spoken.append(phrase)
    orch._on_tts_phrase_begin(phrase)
    if phrase.startswith(CLIP_MARK):
      time.sleep(0.3)
    dancing_at[phrase] = orch._dancer is not None and orch._dancer.active
    orch._on_tts_phrase_end(phrase)

  orch._tts_pipeline.submit = _submit  # type: ignore[method-assign]
  orch.conversation.draft_user = "Sing mir ein Lied!"  # a song, not a dance, was asked for
  orch._start_generation()
  _wait_for_generation(orch)
  assert "Ein Lied für dich." in spoken  # announced as a song
  assert dancing_at[CLIP_MARK + "s01"] is True
  assert not orch._dancer.active
  assert wheels.offset_ms() == 0


def test_no_dancing_to_a_song_while_following_or_when_switched_off(tmp_path: Path) -> None:
  orch, wheels = _dance_orch(tmp_path)
  song = orch._songs.next_song()

  class _Following:
    mode = "follow"
    allow_motion = True

  orch._play = _Following()  # type: ignore[assignment]
  assert orch._dances_to(song) is False
  orch._play = None
  assert orch._dances_to(song) is True
  orch._dance_with_songs = False
  assert orch._dances_to(song) is False
  orch._dance_turn = True  # asked to dance: still dances
  assert orch._dances_to(song) is True
