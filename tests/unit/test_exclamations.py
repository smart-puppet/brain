from __future__ import annotations

import json
import random
import wave
from pathlib import Path
from typing import Iterator

import numpy as np

from puppet.tts.exclamations import Exclamations, create_exclamations, jaw_events
from puppet.tts.types import TtsChunk

RATE = 22050


def _wav(path: Path, seconds: float, level: float = 0.3) -> None:
  with wave.open(str(path), "wb") as wav:
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(RATE)
    wav.writeframes((np.full(int(seconds * RATE), level) * 32767).astype(np.int16).tobytes())


def _library(tmp_path: Path, keys=("ooh", "oh", "ohja", "auja", "juhu", "haha")) -> Exclamations:
  folder = tmp_path / "de"
  folder.mkdir(parents=True, exist_ok=True)
  index = {}
  for key in keys:
    index[key] = [f"{key}_1.wav", f"{key}_2.wav"]
    _wav(folder / f"{key}_1.wav", 0.4)
    _wav(folder / f"{key}_2.wav", 0.6)
  (folder / "clips.json").write_text(json.dumps(index), encoding="utf-8")
  return Exclamations(tmp_path, language="de-DE", sample_rate=RATE, rng=random.Random(3))


def _voice(text: str) -> Iterator[TtsChunk]:
  yield TtsChunk(samples=np.zeros(1000 + len(text), dtype=np.float32))


def test_phrases_that_open_with_an_exclamation(tmp_path: Path) -> None:
  library = _library(tmp_path)
  assert library.split("Ooh,") == ("ooh", ",", "")
  assert library.split("Oooh, Mia!") == ("ooh", ",", "Mia!")
  assert library.split("Juhu!") == ("juhu", "!", "")
  assert library.split("Haha!") == ("haha", "!", "")
  assert library.split("Ha ha ha! Das kitzelt.") == ("haha", "!", "Das kitzelt.")
  assert library.split("Oh, toll!") == ("oh", ",", "toll!")
  assert library.split("Oh ja!") == ("ohja", "!", "")
  assert library.split("Au ja! Elmo singt.") == ("auja", "!", "Elmo singt.")


def test_ordinary_words_are_left_to_the_voice(tmp_path: Path) -> None:
  library = _library(tmp_path)
  for phrase in ("Ohne dich ist es langweilig.", "Ohren hat Elmo auch.", "Hahn und Henne.",
                 "Juhu ruft Elmo.", "Oh wie schön!", "Elmo sagt: Oh!", "Hallo!", ""):
    assert library.split(phrase) is None, phrase
    assert library.chunks(phrase, _voice) is None


def test_recording_first_then_the_voice_says_the_rest(tmp_path: Path) -> None:
  library = _library(tmp_path)
  chunks = list(library.chunks("Oh, toll!", _voice))
  assert len(chunks) == 2
  assert chunks[0].samples.size in (int(0.4 * RATE), int(0.6 * RATE))
  assert chunks[0].end == "clause"  # a comma: only a short pause before "toll!"
  assert chunks[1].samples.size == 1000 + len("toll!")  # the voice got only the rest
  alone = list(library.chunks("Juhu!", _voice))
  assert len(alone) == 1 and alone[0].end == "sentence"


def test_the_same_take_is_not_played_twice_in_a_row(tmp_path: Path) -> None:
  library = _library(tmp_path)
  sizes = [next(library.chunks("Ooh,", _voice)).samples.size for _ in range(6)]
  assert all(a != b for a, b in zip(sizes, sizes[1:]))


def test_jaw_opens_on_each_burst_of_a_laugh() -> None:
  burst = np.full(int(0.12 * RATE), 0.4, dtype=np.float32)
  gap = np.zeros(int(0.10 * RATE), dtype=np.float32)
  events = jaw_events(np.concatenate([burst, gap, burst, gap, burst]), RATE)
  assert [e.open for e in events] == [True, False, True, False, True, False]
  # A dip too short for the jaw keeps it open.
  short = np.zeros(int(0.03 * RATE), dtype=np.float32)
  events = jaw_events(np.concatenate([burst, short, burst]), RATE)
  assert [e.open for e in events] == [True, False]


def test_off_without_recordings_or_for_another_language(tmp_path: Path) -> None:
  cfg = {"tts": {"exclamations": {"enabled": True, "dir": str(tmp_path)}}, "stt": {"language": "de-DE"}}
  assert create_exclamations(cfg, RATE) is None
  _library(tmp_path)
  assert len(create_exclamations(cfg, RATE)) == 6
  cfg["stt"]["language"] = "fr-FR"
  assert create_exclamations(cfg, RATE) is None
  cfg["tts"]["exclamations"]["enabled"] = False
  assert create_exclamations(cfg, RATE) is None
