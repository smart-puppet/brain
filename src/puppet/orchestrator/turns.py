"""Spot utterances a child has not finished yet.

Children pause mid-sentence ("Ähm, Elmo, kannst du mir eine ... Geschichte
erzählen?"). The VAD closes the turn after a short silence, so a transcript that
visibly trails off is held for a moment instead of being answered at once.
"""

from __future__ import annotations

import re

_FILLERS = {
  "de": {"ähm", "äh", "ähh", "ah", "eh", "hm", "hmm", "mhm", "also"},
  "fr": {"euh", "heu", "hum", "hmm", "ah", "eh", "ben", "bah", "alors"},
  "en": {"um", "uh", "uhm", "ah", "eh", "hm", "hmm", "er", "so", "well"},
}

# Words that cannot end a sentence a child means to say. Kept short on purpose:
# a false "incomplete" costs latency on every such turn.
_DANGLING = {
  "de": {
    "und", "oder", "aber", "weil", "dass", "wenn", "ob", "von", "vom", "zum", "zur", "für",
    "ein", "eine", "einen", "einem", "einer", "mein", "meine", "meinen", "dein", "deine", "deinen",
  },
  "fr": {
    "et", "ou", "mais", "parce", "que", "de", "du", "des", "le", "la", "les", "un", "une",
    "au", "aux", "pour", "mon", "ma", "mes", "ton", "ta", "tes",
  },
  "en": {
    "and", "or", "but", "because", "the", "a", "an", "to", "of", "with", "for", "my", "your",
  },
}

_TRAILING_OFF = ("...", "…", ",", "-", "–", "—")
# Whole-utterance STT puts a full stop on whatever it heard, so "." proves nothing.
_TERMINAL = ("!", "?")
_WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def looks_incomplete(text: str, lang: str = "de") -> bool:
  """True when the transcript trails off and the speaker is likely to continue."""
  stripped = text.strip()
  if not stripped:
    return False
  code = (lang or "de").strip().lower().replace("_", "-").split("-", 1)[0]
  fillers = _FILLERS.get(code, set())
  words = [w.lower() for w in _WORD_RE.findall(stripped)]
  if not words:
    return False
  if all(word in fillers for word in words):
    return True
  if stripped.endswith(_TRAILING_OFF):
    return True
  if stripped.endswith(_TERMINAL):
    return False
  if stripped.endswith("."):
    stripped = stripped.rstrip(". ")
    if stripped.endswith(_TRAILING_OFF):
      return True
  last = words[-1]
  return last in fillers or last in _DANGLING.get(code, set())
