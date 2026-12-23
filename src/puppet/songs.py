"""Songs the puppet sings: recordings in its singing voice, played when a child asks.

A language's songs are listed in ``<dir>/songs.<lang>.json``::

    {"songs": [{"id": "s01", "title": "...", "file": "s01.wav", "seconds": 24.7,
                "bpm": 100, "tune": "Alle meine Entchen", "keywords": ["monster"],
                "mouth": [[350, 890], ...]}]}

``mouth`` holds the times (ms) the jaw is open, one entry per sung syllable.
The recordings are made offline (elmo-audio/sing); the voice model cannot sing
live. A song asked for by name ("das Lied mit den Keksen") is that song; otherwise
each child hears them in random order, none again until all were sung.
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
_SONG_WORD = {"de": r"lied|sing", "fr": r"chanson|chant", "en": r"song|sing"}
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


# Words of a title that do not tell one song from another.
_TITLE_NOISE = {
  "elmo", "elmos", "lied", "lieder", "song", "chanson", "ist", "ein", "eine", "einen", "hat", "den", "der",
  "die", "das", "dem", "sein", "seine", "auf", "zum", "zur", "sind", "dich", "und", "mit", "von", "singt",
  "singen", "the", "a", "an", "of", "and", "le", "la", "les", "un", "une", "de", "du", "et",
}
# "das Lied nochmal", "dasselbe nochmal": the song that was just sung.
_SAME_AGAIN = {
  "de": r"\b(das ?selbe|das gleiche|dieses lied|das lied)\b[^.!?]*\b(noch ?mal|noch einmal|wieder)\b"
  r"|\b(noch ?mal|noch einmal|wieder)\b[^.!?]*\b(das ?selbe|das gleiche|dieses lied|das lied)\b",
  "fr": r"\b(la même|cette chanson)\b|\bencore la\b",
  "en": r"\b(the same|that song|this song)\b[^.!?]*\b(again|once more)\b|\b(again|once more)\b[^.!?]*\b(the same|that song)\b",
}


def _words(text: str) -> list[str]:
  return re.findall(r"[a-zà-ÿ0-9]+", (text or "").lower())


@dataclass(frozen=True)
class Song:
  id: str
  title: str
  file: Path
  seconds: float
  mouth: tuple[tuple[int, int], ...] = ()
  bpm: float = 104.0
  tune: str = ""
  keywords: tuple[str, ...] = ()  # what a child may call it: "kekse", "stern", ...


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
        str(entry.get("tune") or ""),
        tuple(str(k).lower() for k in entry.get("keywords") or []),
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
    self._last: Song | None = None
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
    # "Das Kekslied!", "Ich will das Lied mit dem Stern": a song called by its name.
    if re.search(_SONG_WORD.get(lang, _SONG_WORD["en"]), text) and self.find(text) is not None:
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

  def find(self, user_text: str) -> Song | None:
    """The song the child names ("das Lied mit den Keksen", "Kleiner Stern"), if one stands out.

    Title words and keywords count double, the tune's name single; compounds
    such as "Kekslied" count too. None when nothing matches or two songs tie.
    """
    text = " ".join(_words(user_text))
    if not text:
      return None

    def has(word: str) -> bool:
      # the word itself, with a plural ending, or as "<word>lied"
      return bool(re.search(rf"\b{re.escape(word)}(e|n|s|en)?(lied\w*|song)?\b", text))

    scores = []
    for song in self._songs:
      named = {w for w in _words(song.title) if w not in _TITLE_NOISE and len(w) > 2}
      named |= {k for k in song.keywords if " " not in k}
      phrases = [k for k in song.keywords if " " in k]
      tune = {w for w in _words(song.tune) if w not in _TITLE_NOISE and len(w) > 3} - named
      score = 2 * sum(has(w) for w in named) + 3 * sum(k in text for k in phrases) + sum(has(w) for w in tune)
      scores.append((score, song))
    scores.sort(key=lambda item: -item[0])
    if not scores or scores[0][0] < 2:
      return None
    if len(scores) > 1 and scores[1][0] == scores[0][0]:
      return None
    return scores[0][1]

  def pick(self, user_text: str) -> Song | None:
    """The song to sing for this request: the one asked for, else one not heard yet."""
    lang = self.language if self.language in _SAME_AGAIN else "en"
    if self._last is not None and re.search(_SAME_AGAIN[lang], (user_text or "").lower()):
      logger.info("Songs: the same again — %s", self._last.title)
      return self._last
    named = self.find(user_text)
    if named is not None:
      logger.info("Songs: asked for %s (%s)", named.title, named.id)
    self._last = named or self.next_song()
    return self._last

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
