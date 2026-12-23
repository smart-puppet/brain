"""Stories the puppet reads aloud instead of letting the LLM improvise one.

A story file holds one language::

    ### 017 | 4 | Elmo und der rote Luftballon
    Text of the story, any number of lines.

``017`` is the id (the same story has the same id in every language), ``4`` the
age it was written for. Each child gets stories for the nearest age band, in
random order, and none again until all of them have been told.
"""

from __future__ import annotations

import json
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_HEADER = re.compile(r"^###\s*(?P<id>[\w-]+)\s*\|\s*(?P<age>\d+)\s*\|\s*(?P<title>.+?)\s*$")

_REQUEST = {
  "de": (
    r"\b(geschichte|märchen)\b",
    r"\b(erzähl\w*|vorlesen|lies|liest|les\w*|noch|nochmal|möchte\w*|will|willst|kannst|kennst|bitte|hören|andere)\b",
    r"\b(war|waren|gefallen|gefällt|mochte|mag|fand)\b",
  ),
  "fr": (
    r"\b(histoire|conte)\b",
    r"\b(racont\w*|lis|lire|encore|veux|voudrais|peux|connais|plaît|écouter|autre)\b",
    r"\b(était|plu|aimé|adoré|aime|adore)\b",
  ),
  "en": (
    r"\b(story|tale)\b",
    r"\b(tell|read|another|want|can|could|know|please|hear|more)\b",
    r"\b(was|liked|loved|like|love)\b",
  ),
}
# The child accepts a story the puppet offered ("Soll Elmo dir eine Geschichte erzählen?").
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
# Right after a story: "Noch eine!"
_MORE = {
  "de": r"\b(noch (eine?|mal)|nochmal|weiter|mehr)\b",
  "fr": r"\b(encore|une autre)\b",
  "en": r"\b(another|one more|again|more)\b",
}
_INTRO = {
  "de": "Oh ja! Elmo erzählt dir eine Geschichte. Sie heißt: {title}.",
  "fr": "Oh oui ! Elmo te raconte une histoire. Elle s'appelle : {title}.",
  "en": "Oh yes! Here comes a story. It is called: {title}.",
}
_OUTRO = {
  "de": "Ende. Hat dir die Geschichte gefallen?",
  "fr": "Fin. Est-ce que l'histoire t'a plu ?",
  "en": "The end. Did you like the story?",
}
_SUMMARY = {
  "de": "Elmo hat die Geschichte „{title}“ vorgelesen. {gist}",
  "fr": "Elmo a lu l'histoire « {title} ». {gist}",
  "en": 'Elmo read the story "{title}". {gist}',
}


@dataclass(frozen=True)
class Story:
  id: str
  age: int
  title: str
  text: str


def parse_stories(source: str) -> list[Story]:
  stories: list[Story] = []
  header: re.Match[str] | None = None
  body: list[str] = []

  def flush() -> None:
    text = " ".join(line.strip() for line in body if line.strip())
    if header is not None and text:
      stories.append(Story(header["id"], int(header["age"]), header["title"], text))

  for line in source.splitlines():
    match = _HEADER.match(line)
    if match:
      flush()
      header, body = match, []
    elif header is not None:
      body.append(line)
  flush()
  return stories


_SENTENCE_END = re.compile(r"[.!?…]+(?:\s?[“”»\"])*\s+")


def split_sentences(text: str) -> list[str]:
  """Sentences for the voice: a quote stays with its "said Elmo" tail."""
  sentences: list[str] = []
  start = 0
  for match in _SENTENCE_END.finditer(text):
    following = text[match.end() : match.end() + 1]
    if following and (following.islower() or following in ",;:"):
      continue  # „Danke!“, ruft Elmo. / « Merci ! » crie Elmo.
    sentences.append(text[start : match.end()].strip())
    start = match.end()
  tail = text[start:].strip()
  if tail:
    sentences.append(tail)
  return sentences


def language_code(language: str) -> str:
  return (language or "de").strip().lower().replace("_", "-").split("-", 1)[0]


class StoryLibrary:
  """Stories of one language for one child."""

  def __init__(
    self,
    directory: str | Path,
    *,
    language: str,
    child: str = "child",
    age: int | None = None,
    rng: random.Random | None = None,
  ) -> None:
    self._dir = Path(directory)
    self.language = language_code(language)
    self._child = re.sub(r"[^\w-]+", "_", child.strip().lower()) or "child"
    self._rng = rng or random.Random()
    path = self._dir / f"stories.{self.language}.txt"
    stories = parse_stories(path.read_text(encoding="utf-8")) if path.is_file() else []
    bands = sorted({s.age for s in stories})
    # The band written for the age closest to the child's (the older one on a tie).
    self.band = max(bands, key=lambda b: (-abs(b - age), b)) if bands and age is not None else None
    self._stories = [s for s in stories if self.band is None or s.age == self.band]
    self._state_path = self._dir / f"read_{self._child}.json"
    if self._stories:
      logger.info(
        "Stories: %d in %s for %s%s",
        len(self._stories),
        self.language,
        self._child,
        f" (age band {self.band})" if self.band is not None else "",
      )

  def __len__(self) -> int:
    return len(self._stories)

  def wants_story(
    self, user_text: str, *, previous_reply: str = "", after_story: bool = False
  ) -> bool:
    """True when the child asks for a story, accepts one that was offered, or wants one more."""
    if not self._stories:
      return False
    lang = self.language if self.language in _REQUEST else "en"
    topic, request, comment = _REQUEST[lang]
    text = (user_text or "").lower()
    if re.search(_NO[lang], text):
      return False
    if re.search(topic, text) and re.search(request, text) and not re.search(comment, text):
      return True
    if after_story:
      return bool(re.search(_MORE[lang], text))
    previous = previous_reply.lower()
    offered = (
      "?" in previous
      and re.search(topic, previous)
      and re.search(request, previous)
      and not re.search(comment, previous)
    )
    return bool(offered and len(text.split()) <= 4 and re.search(_YES[lang], text))

  def _read_ids(self) -> list[str]:
    try:
      data = json.loads(self._state_path.read_text(encoding="utf-8"))
      return [str(x) for x in data.get("read", [])]
    except (OSError, ValueError):
      return []

  def next_story(self) -> Story | None:
    """A story this child has not heard yet (starts over once all are told)."""
    if not self._stories:
      return None
    read = self._read_ids()
    unread = [s for s in self._stories if s.id not in read]
    if not unread:
      logger.info("Stories: %s has heard all %d — starting over", self._child, len(self._stories))
      last = read[-1] if read else None
      unread = [s for s in self._stories if s.id != last] or list(self._stories)
    return self._rng.choice(unread)

  def mark_read(self, story: Story) -> None:
    """Remember a story that was told to the end."""
    read = self._read_ids()
    if all(s.id in read or s.id == story.id for s in self._stories):
      read = []  # every story told: the next round starts fresh
    read = [x for x in read if x != story.id] + [story.id]
    try:
      self._state_path.write_text(json.dumps({"read": read}), encoding="utf-8")
    except OSError as exc:
      logger.warning("Stories: could not save progress (%s)", exc)

  def spoken(self, story: Story) -> str:
    """The story as the puppet says it, with a title line and an ending."""
    intro = _INTRO.get(self.language, _INTRO["en"]).format(title=story.title.rstrip(".!?"))
    return f"{intro} {story.text} {_OUTRO.get(self.language, _OUTRO['en'])}"

  def summary(self, story: Story) -> str:
    """What goes into the conversation history instead of the full text."""
    gist = " ".join(re.split(r"(?<=[.!?])\s+", story.text)[:2])
    return _SUMMARY.get(self.language, _SUMMARY["en"]).format(title=story.title, gist=gist)


def create_story_library(config: dict[str, Any]) -> StoryLibrary | None:
  cfg = config.get("stories") or {}
  if not cfg.get("enabled", False):
    return None
  library = StoryLibrary(
    cfg.get("dir", "brain/stories"),
    language=str((config.get("stt") or {}).get("language", "de")),
    child=str(cfg.get("child") or (config.get("llm") or {}).get("memory_namespace") or "child"),
    age=int(cfg["age"]) if cfg.get("age") is not None else None,
  )
  return library if len(library) else None
