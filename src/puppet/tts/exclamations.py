"""Recorded exclamations for sounds the voice cannot synthesise ("Ooh", "Juhu!", "Haha!").

espeak's phonemes for a laugh or a drawn-out "ooh" do not describe the sound,
so the voice mangles exactly the words that open most replies. A reply phrase
that starts with one of them is played from a recording (several takes each,
picked at random) and only the rest of the phrase is synthesised. As the
recording needs no synthesis, the reply also starts a little sooner.

Recordings: ``<dir>/<lang>/clips.json`` = ``{"ooh": ["ooh_1.wav", ...], ...}``
next to the wavs (16-bit mono), made with elmo-audio/clips on the PC.
"""

from __future__ import annotations

import json
import logging
import random
import re
import wave
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np

from puppet.tts.types import MouthEvent, TtsChunk

logger = logging.getLogger(__name__)

# What the LLM writes -> which recording says it.
_SPELLINGS = {
  "de": {
    # Two-word ones first: "Oh ja!" is not "Oh" followed by something.
    "ohja": r"o+h*,? ja+",
    "auja": r"au ja+",
    "ohnein": r"o+h*,? nein",
    "okay": r"okay|ok",
    "ooh": r"o{2,}h*|oh{2,}|u{2,}h*",
    "oh": r"oh",
    "juhu": r"juhu+|juchhu+",
    "haha": r"ha(?:[ -]?ha)+",
    "wow": r"wow",
    "hui": r"hui+",
    "hurra": r"hurra+",
    "hm": r"hm+",
    "oje": r"oje+|oh je",
    "ups": r"ups",
  },
}
_SPELLINGS["fr"] = {"ooh": _SPELLINGS["de"]["ooh"], "oh": r"oh", "haha": _SPELLINGS["de"]["haha"]}
_SPELLINGS["en"] = dict(_SPELLINGS["fr"], wow=r"wow")


def _read_wav(path: Path, sample_rate: int) -> np.ndarray:
  with wave.open(str(path), "rb") as wav:
    rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
    raw = wav.readframes(wav.getnframes())
  if width != 2:
    raise ValueError(f"{path.name}: expected 16-bit PCM")
  samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
  if channels > 1:
    samples = samples.reshape(-1, channels).mean(axis=1)
  if rate != sample_rate and samples.size:
    n = int(round(samples.size * sample_rate / rate))
    samples = np.interp(
      np.linspace(0, samples.size - 1, n), np.arange(samples.size), samples
    ).astype(np.float32)
  return samples


def jaw_events(samples: np.ndarray, sample_rate: int) -> list[MouthEvent]:
  """Open the jaw on each burst of sound (the "ha"s of a laugh), close it in between."""
  frame = max(1, int(0.02 * sample_rate))
  n = samples.size // frame
  if n == 0:
    return []
  level = np.sqrt((samples[: n * frame].reshape(n, frame) ** 2).mean(axis=1))
  loud = level > max(1e-4, 0.25 * float(level.max()))
  events: list[MouthEvent] = []
  start = None
  for i, on in enumerate(list(loud) + [False]):
    if on and start is None:
      start = i
    elif not on and start is not None:
      if events and (start * frame - events[-1].sample_offset) < int(0.06 * sample_rate):
        events.pop()  # a dip shorter than the jaw can follow: stay open
      else:
        events.append(MouthEvent(start * frame, True))
      events.append(MouthEvent(i * frame, False))
      start = None
  return events


class Exclamations:
  """Recorded takes of exclamations in one language."""

  def __init__(
    self,
    directory: str | Path,
    *,
    language: str,
    sample_rate: int,
    rng: random.Random | None = None,
  ) -> None:
    lang = (language or "de").strip().lower().replace("_", "-").split("-", 1)[0]
    self._dir = Path(directory) / lang
    self._rng = rng or random.Random()
    self._rate = int(sample_rate)
    self._takes: dict[str, list[tuple[np.ndarray, list[MouthEvent]]]] = {}
    self._last: dict[str, int] = {}
    try:
      index = json.loads((self._dir / "clips.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
      index = {}
    for key, files in (index.items() if isinstance(index, dict) else []):
      takes = []
      for name in files or []:
        try:
          samples = _read_wav(self._dir / str(name), self._rate)
        except (OSError, ValueError, wave.Error) as exc:
          logger.warning("Exclamation %s skipped: %s", name, exc)
          continue
        takes.append((samples, jaw_events(samples, self._rate)))
      if takes:
        self._takes[str(key)] = takes
    spellings = _SPELLINGS.get(lang, {})
    known = [(key, pattern) for key, pattern in spellings.items() if key in self._takes]
    # "Ooh," / "Juhu!" / "Oh, toll!": the exclamation, a delimiter, then the rest.
    self._pattern = (
      re.compile(
        r"^\s*(?:" + "|".join(f"(?P<{key}>{pattern})" for key, pattern in known) + r")\s*(?P<end>[!,.…]+)\s*(?P<rest>.*)$",
        re.IGNORECASE | re.DOTALL,
      )
      if known
      else None
    )
    if self._takes:
      logger.info(
        "Recorded exclamations (%s): %s",
        lang,
        ", ".join(f"{key} x{len(takes)}" for key, takes in self._takes.items()),
      )

  def __len__(self) -> int:
    return len(self._takes)

  def split(self, phrase: str) -> tuple[str, str, str] | None:
    """(recording, what ended it, rest of the phrase) when the phrase opens with an exclamation."""
    match = self._pattern.match(phrase or "") if self._pattern is not None else None
    if match is None:
      return None
    key = next(k for k, v in match.groupdict().items() if v is not None and k not in ("end", "rest"))
    return key, match.group("end"), match.group("rest").strip()

  def _take(self, key: str) -> tuple[np.ndarray, list[MouthEvent]]:
    takes = self._takes[key]
    choices = [i for i in range(len(takes)) if i != self._last.get(key)] or [0]
    index = self._rng.choice(choices)
    self._last[key] = index
    return takes[index]

  def chunks(
    self, phrase: str, synthesize: Callable[[str], Iterator[TtsChunk]]
  ) -> Iterator[TtsChunk] | None:
    """Audio for a phrase that opens with an exclamation; None when the voice should say it all."""
    found = self.split(phrase)
    if found is None:
      return None
    key, end, rest = found

    def _play() -> Iterator[TtsChunk]:
      samples, events = self._take(key)
      yield TtsChunk(
        samples=samples,
        mouth_timeline=list(events) or None,
        end="clause" if end.startswith(",") else "sentence",
      )
      if rest:
        yield from synthesize(rest)

    return _play()


def create_exclamations(config: dict[str, Any], sample_rate: int) -> Exclamations | None:
  cfg = (config.get("tts") or {}).get("exclamations") or {}
  if not cfg.get("enabled", False):
    return None
  library = Exclamations(
    cfg.get("dir", "models/tts/clips"),
    language=str((config.get("stt") or {}).get("language", "de")),
    sample_rate=sample_rate,
  )
  return library if len(library) else None
