from __future__ import annotations

import json
import random
import wave
from pathlib import Path

import numpy as np

from puppet.core.types import PipelineState
from puppet.orchestrator.pipeline import Orchestrator
from puppet.songs import CLIP_MARK, SongLibrary, clip_chunks, create_song_library
from puppet.tts.types import TtsChunk
from test_orchestrator import (
  FakeLlm,
  FakeStt,
  FakeTts,
  PassthroughVad,
  _base_cfg,
  _wait_for_generation,
  _with_fake_playback,
)

RATE = 16000


def _write_songs(directory: Path, ids: tuple[str, ...] = ("s01", "s02"), seconds: float = 2.5) -> None:
  directory.mkdir(parents=True, exist_ok=True)
  songs = []
  for sid in ids:
    with wave.open(str(directory / f"{sid}.wav"), "wb") as wav:
      wav.setnchannels(1)
      wav.setsampwidth(2)
      wav.setframerate(RATE)
      wav.writeframes((np.full(int(seconds * RATE), 0.25) * 32767).astype(np.int16).tobytes())
    songs.append(
      {
        "id": sid,
        "title": f"Lied {sid}",
        "file": f"{sid}.wav",
        "seconds": seconds,
        "mouth": [[300, 800], [900, 1400], [1900, 2300]],
      }
    )
  (directory / "songs.de.json").write_text(json.dumps({"songs": songs}), encoding="utf-8")


def _library(tmp_path: Path, **kwargs) -> SongLibrary:
  _write_songs(tmp_path)
  return SongLibrary(tmp_path, language="de-DE", child="mia", rng=random.Random(1), **kwargs)


def test_asking_for_a_song() -> None:
  library = _library(Path(__import__("tempfile").mkdtemp()))
  for text in (
    "Sing mir ein Lied!",
    "Elmo, sing!",
    "Kannst du singen?",
    "Kannst du mir ein Lied vorsingen?",
    "Singst du mir was vor?",
    "Ich will ein Lied hören.",
    "Noch ein Lied, bitte!",
    # asked on the robot, 23 Dec
    "Elmo, kannst du mir bitte ein Lied vorsingen?",
    "Elmo, Mia möchte, dass du ihr noch ein Lied vorsingst.",
    "Hey, wo kannst du mir bitte ein neues Lied?",
    "Super, kannst du singen?",
  ):
    assert library.wants_song(text), text
  for text in (
    "Das Lied war schön.",
    "Ich singe gern im Kindergarten.",
    "Wir haben heute gesungen.",
    "Nein, nicht singen!",
    "Erzähl mir eine Geschichte!",
    # overheard on the robot, 23 Dec: it started a song
    "Und wenn es zästchen? Na mein Lied, was du den Spiegel kannst zuhause haben.",
    "Na mein Lied kannst du haben.",
    "Und dann haben wir alle zusammen im Garten gesessen und noch ein Lied gesungen und gelacht",
  ):
    assert not library.wants_song(text), text


def test_offered_song_and_one_more(tmp_path: Path) -> None:
  library = _library(tmp_path)
  assert library.wants_song("Ja!", previous_reply="Soll Elmo dir ein Lied singen?")
  assert not library.wants_song("Ja!", previous_reply="Hat dir das Lied gefallen?")
  assert library.wants_song("Noch eins!", after_song=True)
  assert not library.wants_song("Noch eins!", after_song=False)


def test_no_song_twice_until_all_are_sung(tmp_path: Path) -> None:
  library = _library(tmp_path)
  first = library.next_song()
  library.mark_sung(first)
  second = _library(tmp_path).next_song()  # a restart keeps the progress
  assert second.id != first.id
  assert (tmp_path / "read_mia.json").is_file()


def test_recording_is_cut_into_chunks_with_the_jaw_moves(tmp_path: Path) -> None:
  library = _library(tmp_path)
  song = library.next_song()
  chunks = list(clip_chunks(song, RATE))
  assert [c.samples.size for c in chunks] == [RATE, RATE, RATE // 2]
  assert all(c.continuous for c in chunks)
  # Jaw: open 0.3-0.8 s and 0.9-1.4 s (the second closes in the next chunk), open 1.9-2.3 s.
  opens = [[(e.sample_offset, e.open) for e in (c.mouth_timeline or [])] for c in chunks]
  assert opens[0] == [(4800, True), (12800, False), (14400, True)]
  assert opens[1] == [(6400, False), (14400, True)]
  assert opens[2] == [(4800, False)]


def test_recording_is_resampled_to_the_playback_rate(tmp_path: Path) -> None:
  library = _library(tmp_path)
  total = sum(c.samples.size for c in library.clip(CLIP_MARK + "s01", 22050))
  assert abs(total - int(2.5 * 22050)) <= 2
  assert library.clip("Hallo!", 22050) is None  # ordinary text is for the voice


def test_library_is_off_without_recordings(tmp_path: Path) -> None:
  assert create_song_library({"songs": {"enabled": True, "dir": str(tmp_path)}}) is None
  (tmp_path / "songs.de.json").write_text(
    json.dumps({"songs": [{"id": "s09", "title": "x", "file": "missing.wav"}]}), encoding="utf-8"
  )
  assert create_song_library({"songs": {"enabled": True, "dir": str(tmp_path)}}) is None


class _ClipTts(FakeTts):
  def sample_rate(self) -> int:
    return RATE


def _song_orch(tmp_path: Path) -> Orchestrator:
  _write_songs(tmp_path / "songs")
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  cfg["llm"]["memory_namespace"] = "mia"
  cfg["songs"] = {"enabled": True, "dir": str(tmp_path / "songs")}
  orch = _with_fake_playback(
    Orchestrator(cfg, stt=FakeStt(), llm=FakeLlm(), tts=_ClipTts(), vad=PassthroughVad())
  )
  orch._set_state(PipelineState.LISTENING)
  return orch


def test_song_request_announces_sings_and_remembers(tmp_path: Path) -> None:
  orch = _song_orch(tmp_path)
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  orch.conversation.draft_user = "Sing mir ein Lied!"

  orch._start_generation()
  _wait_for_generation(orch)

  assert spoken[:2] == ["Oh ja!", "Elmo singt dir ein Lied."]
  assert spoken[2].startswith("Es heißt: Lied s0")
  assert spoken[3] in (CLIP_MARK + "s01", CLIP_MARK + "s02")
  assert spoken[4] == "Hat dir das Lied gefallen?"
  assert json.loads((tmp_path / "songs" / "read_mia.json").read_text())["read"] == [spoken[3][1:]]
  assert orch.conversation.messages[-1].content.startswith("Elmo hat das Lied")
  # The recording is what the speaker gets for that phrase.
  chunks = list(orch._song_clip(spoken[3]))
  assert chunks and isinstance(chunks[0], TtsChunk) and chunks[0].continuous
  assert orch._song_clip("Hat dir das Lied gefallen?") is None


def test_singing_along_does_not_stop_the_song(tmp_path: Path) -> None:
  orch = _song_orch(tmp_path)
  assert orch._barge_in_allowed() is True
  orch._song_being_sung = orch._songs.next_song()
  assert orch._barge_in_allowed() is False
  orch._story_interrupted()  # a cancelled reply forgets the song without counting it
  assert orch._song_being_sung is None
  assert not (tmp_path / "songs" / "read_mia.json").exists()
