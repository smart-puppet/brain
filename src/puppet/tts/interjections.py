"""Spell interjections the way espeak pronounces them as intended.

The LLM writes "Ooh", "Juhu!", "Haha!", "Hmm". espeak's German rules drop the
inner h ("Juhu" -> "juuu", "Haha" -> "haaa"), add a breathy h to "Ooh" and
"Aah", spell "Hmm" letter by letter and read "Wow" as "wohf", so the voice
sounds as if it fails on exactly the excited bits.
"""

from __future__ import annotations

import re

_GERMAN = [
  (re.compile(r"\bo{2,}h+\b|\boh{2,}\b", re.IGNORECASE), "Oooh"),  # long, no trailing h
  (re.compile(r"\ba{2,}h*\b|\bah{2,}\b", re.IGNORECASE), "Ah"),
  (re.compile(r"\bjuhu+\b", re.IGNORECASE), "Ju-hu"),
  (re.compile(r"\bha(?:ha){2,}\b", re.IGNORECASE), "Ha ha ha"),
  (re.compile(r"\bhaha\b", re.IGNORECASE), "Ha ha"),
  (re.compile(r"\bhm{2,}\b|\bm{2,}h+\b", re.IGNORECASE), "Hm"),
  (re.compile(r"\bwow\b", re.IGNORECASE), "Wau"),
]
_RULES = {"de": _GERMAN}


def fix_interjections(text: str, language: str) -> str:
  """Rewrite interjections for the TTS voice of ``language`` (others pass through)."""
  rules = _RULES.get((language or "").lower().replace("_", "-").split("-", 1)[0])
  if not rules:
    return text
  for pattern, spoken in rules:
    text = pattern.sub(
      lambda m, spoken=spoken: spoken if m.group(0)[0].isupper() else spoken.lower(), text
    )
  return text


def respell(text: str, pronounce: dict[str, str] | None) -> str:
  """Replace words the voice mispronounces with a spelling it gets right.

  ``pronounce`` maps the word as written to the spelling to speak, e.g. a
  French first name for a German voice (profile key ``tts_pronounce``).
  """
  for written, spoken in (pronounce or {}).items():
    if written:
      text = re.sub(rf"(?<!\w){re.escape(written)}(?!\w)", spoken, text, flags=re.IGNORECASE)
  return text
