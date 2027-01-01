"""Is what was just heard meant for the puppet?

With a television on, or adults talking in the room, the recogniser delivers
clear sentences that nobody said to the puppet. Loudness does not tell them
apart. What does, in this order of trust: being called by name, a request the
puppet acts on, a known voice, being in the middle of a conversation, and how
the sentence is built. The decision is made from things that are already
known when the transcript arrives, so it costs no time.

While a conversation is going on nearly everything is taken: a child's answer
can be anything. When nobody has talked to the puppet for a while it wants a
reason to think it is being spoken to.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Heard:
  text: str
  language: str = "de"
  names: tuple[str, ...] = ()
  since_reply_s: float | None = None  # from the end of the puppet's last words to the start of this speech
  asked: bool = False  # the puppet's last words were a question
  continuing: bool = False  # more words for a sentence already taken
  request: bool = False  # stop, follow, dance, a song, a story: something the puppet acts on
  voice: bool | None = None  # True a known voice, False clearly a stranger's, None unknown or not checked
  person_ahead: bool | None = None  # the camera sees somebody in front; None: no picture (only logged so far)
  sure: bool = True  # the recogniser was sure of the words
  rms: float | None = None  # loudness of the utterance at the microphone


# Openings: a greeting or a call. A goodbye is not one ("Tschüss, bis zum nächsten Mal" ends a broadcast).
_GREETING = {
  "de": r"\b(hallo|hallöchen|hi|hey|huhu|guten (morgen|tag|abend)|moin|servus)\b",
  "fr": r"\b(coucou|salut|bonjour|bonsoir|hé|hey)\b",
  "en": r"\b(hello|hi|hey|good (morning|evening|afternoon))\b",
}
# Spoken to one person: "du", or telling somebody to do something.
_TO_YOU = {
  "de": (
    r"\b(du|dich|dir|dein\w*|bist du|hast du|kannst du|willst du|magst du|weißt du|kennst du|machst du)\b"
    r"|^\W*(erzähl|sing|tanz|komm|spiel|schau|guck|sag|mach|zeig|rate|hör|warte|fahr|dreh|such)\w*\b"
  ),
  "fr": (
    r"\b(tu|toi|te|t'|ton|ta|tes)\b"
    r"|^\W*(raconte|chante|danse|viens|joue|regarde|dis|fais|montre|devine|écoute|attends|cherche)\b"
  ),
  "en": (
    r"\b(you|your|yours)\b"
    r"|^\W*(tell|sing|dance|come|play|look|say|show|guess|listen|wait|find)\b"
  ),
}


def _lang(language: str) -> str:
  code = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
  return code if code in _GREETING else "en"


def called_by_name(text: str, names: tuple[str, ...]) -> bool:
  return any(name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) for name in names)


def meant_for_me(
  heard: Heard,
  *,
  engaged_s: float = 10.0,
  engaged_asked_s: float = 20.0,
  quiet_rms: float = 0.012,
  loud_rms: float = 0.03,
) -> tuple[bool, str]:
  """(answer it?, why). ``engaged_s``: how long after its own words the puppet counts as in a conversation."""
  lang = _lang(heard.language)
  text = (heard.text or "").strip()
  words = len(text.split())
  if not text:
    return False, "nothing"
  if heard.request:
    return True, "a request"  # "Stopp!" must never be filtered
  if called_by_name(text, heard.names):
    return True, "called by name"
  if heard.continuing:
    return True, "the sentence goes on"
  if heard.voice is False:
    return False, "a stranger's voice"
  if heard.voice is True:
    return True, "a known voice"

  quiet = heard.rms is not None and heard.rms < quiet_rms
  loud = heard.rms is not None and heard.rms >= loud_rms
  greeting = bool(re.search(_GREETING[lang], text, re.IGNORECASE))
  to_you = bool(re.search(_TO_YOU[lang], text, re.IGNORECASE))
  window = engaged_asked_s if heard.asked else engaged_s
  engaged = heard.since_reply_s is not None and heard.since_reply_s <= window

  if quiet and not (greeting or to_you):
    return False, "as quiet as the room"  # the level of the television, not of somebody next to the puppet
  if engaged:
    if heard.sure or heard.asked:
      return True, "in conversation"
    if loud and words <= 2:
      return True, "a short answer"  # "Ja!" next to the puppet: the recogniser is never sure of those
    if to_you or greeting:
      return True, "in conversation"
    return False, "unclear words"  # guessed words nobody asked for
  # Nobody has talked to the puppet for a while.
  if greeting and (heard.sure or loud):
    return True, "a greeting"
  if to_you and heard.sure:
    # Not refused when the camera sees nobody: a small child close to the puppet is often out of its view.
    return True, "spoken to, and somebody is there" if heard.person_ahead else "spoken to somebody"
  return False, "not for me"
