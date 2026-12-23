"""Songs the puppet sings: recordings in its singing voice, played when a child asks.

A language's songs are listed in ``<dir>/songs.<lang>.json``::

    {"songs": [{"id": "s01", "title": "...", "file": "s01.wav", "seconds": 24.7,
                "bpm": 100, "mouth": [[350, 890], ...]}]}

``mouth`` holds the times (ms) the jaw is open, one entry per sung syllable.
The recordings are made offline (elmo-audio/sing); the voice model cannot sing
live. Each child hears them in random order, none again until all were sung.
"""

from __future__ import annotations

import json
import logging
import random
import re
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np

from puppet.forget import child_key
from puppet.heard import HeardList
from puppet.stories import language_code, split_sentences
from puppet.tts.types import MouthEvent, TtsChunk

logger = logging.getLogger(__name__)

# A phrase "♪<id>" in a reply is played from the recording instead of spoken.
CLIP_MARK = "\u266a"
MAX_REQUEST_WORDS = 12
_CHUNK_S = 1.0

# (sung to the child, about a song, request words, talking about a past song)
_REQUEST = {
  "de": (
    r"\bsing\b|\b(du|mir|uns|elmo)\b.*\b(singst|singen|vorsingen)\b|\b(singst|singen|vorsingen)\b.*\b(du|mir|uns|elmo)\b",
    # "ein Lied", "noch ein neues Lied", "ein Lied singen": a song to be sung,
    # not "mein Lied" in somebody's conversation.
    r"\b(ein|eins|nächste[sn]?|anderes|neues)\s+(\w+\s+)?lied\w*\b|\blied\w*\s+(vor)?(singen|hören)\b",
    r"\b(sing\w*|vorsing\w*|noch|nochmal|möchte\w*|will|willst|kannst|kennst|bitte|hören|anderes)\b",
    r"\b(war|waren|gefallen|gefällt|mochte|mag|fand|gesungen)\b",
  ),
  "fr": (
    r"\bchante\b|\b(tu|moi|nous)\b.*\b(chantes|chanter)\b",
    r"\bchanson\w*\b",
    r"\b(chant\w*|encore|veux|voudrais|peux|connais|plaît|écouter|autre)\b",
    r"\b(était|plu|aimé|adoré|aime|adore|chanté)\b",
  ),
  "en": (
    r"\bsing\b",
    r"\bsongs?\b",
    r"\b(sing|another|want|can|could|know|please|hear|more)\b",
    r"\b(was|liked|loved|like|love|sang)\b",
  ),
}
_YES = {
  "de": r"\b(ja+|jo|au ja|oh ja|okay|ok|gerne?|bitte|klar|unbedingt|mach|los)\b",
  "fr": r"\b(oui+|ouais|d'accord|ok|okay|volontiers|vas-y|s'il te pla[iî]t)\b",
  "en": r"\b(yes|yeah|yep|ok|okay|please|sure|go on)\b",
}
_NO = {
  "de": r"\b(nein|nee|nö|nicht|kein\w*|später)\b",
  "fr": r"\b(non|pas|plus tard)\b",
  "en": r"\b(no|nope|not|don't|later)\b",
}
_MORE = {
  "de": r"\b(noch (eins|eines|ein|mal)|nochmal|weiter|mehr)\b",
  "fr": r"\b(encore|une autre)\b",
  "en": r"\b(another|one more|again|more)\b",
}
_INTRO = {
  "de": "Oh ja! Elmo singt dir ein Lied. Es heißt: {title}.",
  "fr": "Oh oui ! Elmo te chante une chanson. Elle s'appelle : {title}.",
  "en": "Oh yes! Here comes a song. It is called: {title}.",
}
_OUTRO = {
  "de": "Hat dir das Lied gefallen?",
  "fr": "Est-ce que la chanson t'a plu ?",
  "en": "Did you like the song?",
}
_SUMMARY = {
  "de": "Elmo hat das Lied „{title}“ gesungen.",
  "fr": "Elmo a chanté la chanson « {title} ».",
  "en": 'Elmo sang the song "{title}".',
}


@dataclass(frozen=True)
class Song:
  id: str
  title: str
  file: Path
  seconds: float
  mouth: tuple[tuple[int, int], ...] = ()
  bpm: float = 104.0


def load_songs(directory: Path, language: str) -> list[Song]:
  index = directory / f"songs.{language}.json"
  try:
    entries = json.loads(index.read_text(encoding="utf-8")).get("songs", [])
  except (OSError, ValueError, AttributeError):
    return []
  songs = []
  for entry in entries:
    path = directory / str(entry.get("file") or "")
    if not entry.get("id") or not path.is_file():
      logger.warning("Songs: skipping %r (no recording at %s)", entry.get("id"), path)
      continue
    mouth = tuple((int(a), int(b)) for a, b in entry.get("mouth") or [] if b > a)
    songs.append(
      Song(
        str(entry["id"]),
        str(entry.get("title") or entry["id"]),
        path,
        float(entry.get("seconds") or 0),
        mouth,
        float(entry.get("bpm") or 104.0),
      )
    )
  return songs


def read_clip(path: Path, sample_rate: int) -> np.ndarray:
  """Mono float32 samples of a 16-bit wav, at the playback rate."""
  with wave.open(str(path), "rb") as wav:
    rate, channels, width = wav.getframerate(), wav.getnchannels(), wav.getsampwidth()
    raw = wav.readframes(wav.getnframes())
  if width != 2:
    raise ValueError(f"{path.name}: expected 16-bit PCM, got {8 * width}-bit")
  samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
  if channels > 1:
    samples = samples.reshape(-1, channels).mean(axis=1)
  if rate != sample_rate and samples.size:
    n = int(round(samples.size * sample_rate / rate))
    samples = np.interp(
      np.linspace(0, samples.size - 1, n), np.arange(samples.size), samples
    ).astype(np.float32)
  return samples


def clip_chunks(song: Song, sample_rate: int) -> Iterator[TtsChunk]:
  """The recording as playback chunks, with the jaw movements of each chunk."""
  samples = read_clip(song.file, sample_rate)
  events = sorted(
    [(int(a * sample_rate / 1000), True) for a, _b in song.mouth]
    + [(int(b * sample_rate / 1000), False) for _a, b in song.mouth]
  )
  size = max(1, int(_CHUNK_S * sample_rate))
  for start in range(0, samples.size, size):
    end = min(samples.size, start + size)
    timeline = [MouthEvent(pos - start, is_open) for pos, is_open in events if start <= pos < end]
    yield TtsChunk(samples=samples[start:end], mouth_timeline=timeline or None, continuous=True)


class SongLibrary:
  """Songs of one language for one child."""

  def __init__(
    self,
    directory: str | Path,
    *,
    language: str,
    child: str = "child",
    rng: random.Random | None = None,
  ) -> None:
    self._dir = Path(directory)
    self.language = language_code(language)
    self._child = child_key(child)
    self._rng = rng or random.Random()
    self._songs = load_songs(self._dir, self.language)
    self._heard = HeardList(self._dir / f"read_{self._child}.json", what=f"Songs for {self._child}")
    if self._songs:
      logger.info("Songs: %d in %s for %s", len(self._songs), self.language, self._child)

  def __len__(self) -> int:
    return len(self._songs)

  def wants_song(self, user_text: str, *, previous_reply: str = "", after_song: bool = False) -> bool:
    """True when the child asks for a song, accepts one that was offered, or wants one more."""
    if not self._songs:
      return False
    lang = self.language if self.language in _REQUEST else "en"
    sing, song, request, comment = _REQUEST[lang]
    text = (user_text or "").lower()
    if len(text.split()) > MAX_REQUEST_WORDS:
      return False  # a request is short; a long sentence is talk the robot overhears
    if re.search(_NO[lang], text) or re.search(comment, text):
      return False
    if re.search(sing, text) or (re.search(song, text) and re.search(request, text)):
      return True
    if after_song:
      return bool(re.search(_MORE[lang], text))
    previous = previous_reply.lower()
    offered = (
      "?" in previous
      and (re.search(sing, previous) or re.search(song, previous))
      and not re.search(comment, previous)
    )
    return bool(offered and len(text.split()) <= 4 and re.search(_YES[lang], text))

  def next_song(self) -> Song | None:
    chosen = self._heard.choose([s.id for s in self._songs], self._rng)
    return next((s for s in self._songs if s.id == chosen), None)

  def mark_sung(self, song: Song) -> None:
    self._heard.add(song.id, [s.id for s in self._songs])

  def phrases(self, song: Song, *, intro: str | None = None, outro: str | None = None) -> list[str]:
    """What the puppet does: announce the song, sing it, ask how it was."""
    lang = self.language if self.language in _INTRO else "en"
    intro = intro or _INTRO[lang].format(title=song.title.rstrip(".!?"))
    return [*split_sentences(intro), CLIP_MARK + song.id, *split_sentences(outro or _OUTRO[lang])]

  def summary(self, song: Song) -> str:
    """What goes into the conversation history."""
    lang = self.language if self.language in _SUMMARY else "en"
    return _SUMMARY[lang].format(title=song.title)

  def clip(self, phrase: str, sample_rate: int) -> Iterator[TtsChunk] | None:
    """Playback chunks for a "♪<id>" phrase; None for anything the voice should speak."""
    if not phrase.startswith(CLIP_MARK):
      return None
    song = next((s for s in self._songs if s.id == phrase[len(CLIP_MARK) :].strip()), None)
    if song is None:
      logger.warning("Songs: no recording for %r", phrase)
      return iter(())
    return clip_chunks(song, sample_rate)


def create_song_library(config: dict[str, Any]) -> SongLibrary | None:
  cfg = config.get("songs") or {}
  if not cfg.get("enabled", False):
    return None
  library = SongLibrary(
    cfg.get("dir", "brain/songs"),
    language=str((config.get("stt") or {}).get("language", "de")),
    child=str(cfg.get("child") or (config.get("llm") or {}).get("memory_namespace") or "child"),
  )
  return library if len(library) else None
