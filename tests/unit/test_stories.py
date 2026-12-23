from __future__ import annotations

import random
from pathlib import Path

import numpy as np

from puppet.core.types import PipelineState
from puppet.orchestrator.pipeline import Orchestrator
from puppet.stories import StoryLibrary, create_story_library, parse_stories, split_sentences
from test_orchestrator import (
  FakeLlm,
  FakeStt,
  FakeTts,
  PassthroughVad,
  _base_cfg,
  _wait_for_generation,
  _with_fake_playback,
)

SAMPLE = """
### 001 | 4 | Elmo und der Ball
Elmo hat einen roten Ball.
Der Ball rollt weg. Elmo lacht.

### 002 | 4 | Elmo und die Ente
Die Ente macht quak.

### 003 | 7 | Elmo baut eine Rakete
Elmo sammelt Kartons, Kleber und eine alte Taschenlampe.

### 004 | 7 | Das Rätsel im Park
Im Park liegt ein Zettel mit einem Rätsel.
"""


def _library(tmp_path: Path, *, age: int | None, child: str = "mia", seed: int = 1) -> StoryLibrary:
  (tmp_path / "stories.de.txt").write_text(SAMPLE, encoding="utf-8")
  return StoryLibrary(tmp_path, language="de-DE", child=child, age=age, rng=random.Random(seed))


def test_parse_stories_reads_headers_and_joins_lines() -> None:
  stories = parse_stories(SAMPLE)
  assert [s.id for s in stories] == ["001", "002", "003", "004"]
  assert stories[0].age == 4 and stories[0].title == "Elmo und der Ball"
  assert stories[0].text == "Elmo hat einen roten Ball. Der Ball rollt weg. Elmo lacht."


def test_each_child_gets_the_stories_written_for_the_nearest_age(tmp_path: Path) -> None:
  assert {_library(tmp_path, age=4).next_story().id for _ in range(20)} <= {"001", "002"}
  assert {_library(tmp_path, age=7).next_story().id for _ in range(20)} <= {"003", "004"}
  assert _library(tmp_path, age=5).band == 4
  assert _library(tmp_path, age=6).band == 7
  assert len(_library(tmp_path, age=None)) == 4


def test_no_story_is_told_twice_until_all_have_been_told(tmp_path: Path) -> None:
  library = _library(tmp_path, age=4)
  first = library.next_story()
  library.mark_read(first)
  second = _library(tmp_path, age=4, seed=5).next_story()  # a restart keeps the progress
  assert second.id != first.id
  library.mark_read(second)
  third = _library(tmp_path, age=4, seed=9).next_story()  # all told: a new round begins...
  assert third.id != second.id  # ...but never with the story just heard


def test_progress_is_kept_per_child(tmp_path: Path) -> None:
  mia = _library(tmp_path, age=4, child="mia")
  mia.mark_read(mia.next_story())
  assert (tmp_path / "read_mia.json").is_file()
  assert not (tmp_path / "read_ben.json").exists()
  assert len({_library(tmp_path, age=4, child="ben", seed=s).next_story().id for s in range(12)}) == 2


def test_wants_story_tells_a_request_from_a_comment(tmp_path: Path) -> None:
  library = _library(tmp_path, age=4)
  for text in (
    "Erzähl mir eine Geschichte!",
    "Kannst du mir eine Geschichte vorlesen?",
    "Kennst du ein Geschichte?",
    "Noch eine Geschichte, bitte!",
    "Ich will ein Märchen hören.",
  ):
    assert library.wants_story(text), text
  for text in ("Das war ein super schönes Geschichte.", "Die Geschichte hat mir gefallen.", "Was machst du gerade?"):
    assert not library.wants_story(text), text


def test_wants_story_in_french_and_english(tmp_path: Path) -> None:
  (tmp_path / "stories.fr.txt").write_text("### 001 | 4 | Elmo\nIl était une fois.\n", encoding="utf-8")
  (tmp_path / "stories.en.txt").write_text("### 001 | 4 | Elmo\nOnce upon a time.\n", encoding="utf-8")
  fr = StoryLibrary(tmp_path, language="fr-FR", age=4)
  en = StoryLibrary(tmp_path, language="en-US", age=4)
  assert fr.wants_story("Tu peux me raconter une histoire ?")
  assert not fr.wants_story("L\'histoire était super !")
  assert en.wants_story("Can you tell me a story?")
  assert not en.wants_story("I liked the story.")


def test_library_is_off_without_stories(tmp_path: Path) -> None:
  assert create_story_library({"stories": {"enabled": True, "dir": str(tmp_path)}}) is None
  assert create_story_library({"stories": {"enabled": False}}) is None


def _story_orch(tmp_path: Path) -> tuple[Orchestrator, FakeLlm]:
  (tmp_path / "stories.de.txt").write_text(SAMPLE, encoding="utf-8")
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  cfg["llm"]["memory_namespace"] = "mia"
  cfg["stories"] = {"enabled": True, "dir": str(tmp_path), "age": 4}

  class CountingLlm(FakeLlm):
    calls = 0

    def stream_reply(self, conversation):
      CountingLlm.calls += 1
      yield "Hello there."

  llm = CountingLlm()
  orch = _with_fake_playback(
    Orchestrator(cfg, stt=FakeStt(), llm=llm, tts=FakeTts(), vad=PassthroughVad())
  )
  orch._set_state(PipelineState.LISTENING)
  return orch, llm


def test_story_request_is_read_from_the_library_not_improvised(tmp_path: Path) -> None:
  orch, llm = _story_orch(tmp_path)
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  orch.conversation.draft_user = "Erzähl mir eine Geschichte!"

  orch._start_generation()
  _wait_for_generation(orch)

  text = " ".join(spoken)
  assert "Elmo erzählt dir eine Geschichte" in text
  assert ("Elmo hat einen roten Ball." in text) or ("Die Ente macht quak." in text)
  assert text.rstrip().endswith("Hat dir die Geschichte gefallen?")
  assert type(llm).calls == 0
  assert (tmp_path / "read_mia.json").is_file()  # told to the end
  # The history keeps a short note, not the whole text.
  assert orch.conversation.messages[-1].content.startswith("Elmo hat die Geschichte")
  assert orch.conversation.messages[-2].content == "Erzähl mir eine Geschichte!"


def test_other_questions_still_go_to_the_llm(tmp_path: Path) -> None:
  orch, llm = _story_orch(tmp_path)
  type(llm).calls = 0
  orch.conversation.draft_user = "Wie alt bist du?"
  orch._start_generation()
  _wait_for_generation(orch)
  assert type(llm).calls == 1
  assert not (tmp_path / "read_mia.json").exists()
  assert np.isfinite(orch._story_barge_in_hold_s)


def test_split_sentences_keeps_a_quote_with_its_speaker() -> None:
  assert split_sentences("Da kommt Bibo. „Danke, Bibo!“, ruft Elmo. Hui! „Eins.“ Mampf!") == [
    "Da kommt Bibo.",
    "„Danke, Bibo!“, ruft Elmo.",
    "Hui!",
    "„Eins.“",
    "Mampf!",
  ]
  assert split_sentences("« Merci, Big Bird ! » crie Elmo. « Un. » Miam ! Il rit.") == [
    "« Merci, Big Bird ! » crie Elmo.",
    "« Un. »",
    "Miam !",
    "Il rit.",
  ]
  assert split_sentences('"Thank you!" calls Elmo. "Who is it?" asks Oscar.') == [
    '"Thank you!" calls Elmo.',
    '"Who is it?" asks Oscar.',
  ]


def test_a_story_the_puppet_offered_is_accepted_with_yes(tmp_path: Path) -> None:
  library = _library(tmp_path, age=4)
  offer = "Juhu! Soll Elmo dir noch eine Geschichte erzählen?"
  assert library.wants_story("Ja!", previous_reply=offer)
  assert library.wants_story("Au ja, bitte!", previous_reply=offer)
  assert not library.wants_story("Nein.", previous_reply=offer)
  assert not library.wants_story("Ja!", previous_reply="Magst du Kekse?")
  # "Did you like the story?" is not an offer.
  assert not library.wants_story("Ja!", previous_reply="Hat dir die Geschichte gefallen?")


def test_one_more_right_after_a_story(tmp_path: Path) -> None:
  library = _library(tmp_path, age=4)
  assert library.wants_story("Noch eine!", after_story=True)
  assert library.wants_story("Nochmal!", after_story=True)
  assert not library.wants_story("Ja, die war schön.", after_story=True)
  assert not library.wants_story("Noch eine!", after_story=False)


def test_story_is_read_in_whole_sentences(tmp_path: Path) -> None:
  orch, _llm = _story_orch(tmp_path)
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  orch.conversation.draft_user = "Erzähl mir eine Geschichte!"
  orch._start_generation()
  _wait_for_generation(orch)
  assert "Sie heißt: Elmo und der Ball." in spoken or "Sie heißt: Elmo und die Ente." in spoken
  assert all(phrase.rstrip()[-1] in ".!?" for phrase in spoken)


def test_interrupted_story_counts_as_told_only_when_mostly_heard(tmp_path: Path) -> None:
  orch, _llm = _story_orch(tmp_path)
  story = orch._stories.next_story()
  full = orch._stories.spoken(story)

  orch._story_being_told = story
  orch._spoken_reply_corpus = full[: len(full) // 5]
  orch._story_interrupted()
  assert not (tmp_path / "read_mia.json").exists()

  orch._story_being_told = story
  orch._spoken_reply_corpus = full[: len(full) * 3 // 4]
  orch._story_interrupted()
  assert story.id in (tmp_path / "read_mia.json").read_text()
  assert orch._story_being_told is None


def _speaking_story_orch(tmp_path: Path):
  import time

  from test_orchestrator import FakePlayback, GatedVad

  (tmp_path / "stories.de.txt").write_text(SAMPLE, encoding="utf-8")
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  cfg["audio"]["respeaker"] = {
    "trust_aec": True,
    "aec_barge_in": True,
    "aec_barge_in_hold_ms": 100,
    "aec_barge_in_min_rms": 0.01,
  }
  cfg["puppet"]["barge_in_grace_ms"] = 0
  cfg["vad"] = {"enabled": True, "gate_stt": True}
  cfg["stories"] = {"enabled": True, "dir": str(tmp_path), "age": 4, "barge_in_hold_ms": 300}
  vad = GatedVad()
  vad._speech = True
  orch = _with_fake_playback(Orchestrator(cfg, stt=FakeStt(), llm=FakeLlm(), tts=FakeTts(), vad=vad))
  playback = FakePlayback(busy=True)
  orch._tts_pipeline = playback  # type: ignore[assignment]
  orch._worker._phrase_playback = playback
  orch._reply_in_progress = True
  orch._tts_playback_active = True
  orch._playback_started_at = time.monotonic() - 10.0
  orch._set_state(PipelineState.SPEAKING)
  return orch, playback, time


def test_a_short_remark_does_not_stop_a_story_but_talking_does(tmp_path: Path) -> None:
  orch, playback, time = _speaking_story_orch(tmp_path)
  orch._story_being_told = orch._stories.next_story()
  loud = np.full(320, 0.08, dtype=np.float32)
  quiet = np.full(320, 0.001, dtype=np.float32)

  # 150 ms of speech: enough for an ordinary reply (100 ms), not for a story (300 ms).
  start = time.monotonic()
  while time.monotonic() - start < 0.15:
    orch._handle_audio_chunk(loud, 16000)
    time.sleep(0.01)
  assert playback.stop_calls == 0

  # Talking on, with the short gaps speech has between syllables.
  start = time.monotonic()
  while time.monotonic() - start < 0.5 and playback.stop_calls == 0:
    orch._handle_audio_chunk(loud, 16000)
    time.sleep(0.01)
    orch._vad._speech = False
    orch._handle_audio_chunk(quiet, 16000)  # a 20 ms dip
    orch._vad._speech = True
  assert playback.stop_calls >= 1
  assert orch._story_being_told is None
