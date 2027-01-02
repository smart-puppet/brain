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

import difflib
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
  "de": r"\b(hallo|hallöchen|hi|hey|huhu|guten (morgen|tag|abend)|gute nacht|moin|servus)\b",
  "fr": r"\b(coucou|salut|bonjour|bonsoir|bonne nuit|hé|hey|ça va)\b",
  "en": r"\b(hello|hi|hey|good (morning|evening|afternoon|night))\b",
}

# Said to one person. In German and French the familiar "du" / "tu" says so by itself. English "you" does
# not (it is also "one", and the plural): it counts in a question, after a verb that takes a person, or
# in a short sentence, and never in "thank you" or "see you".
_TO_YOU = {
  "de": r"\b(du|dich|dir|dein\w*)\b",
  "fr": r"\b(tu|toi|ton|ta|tes)\b|\bt'|-tu\b|\bs'il te pla[iî]t\b",
  "en": (
    r"^\W*(?:and |so |but |well,? |now,? )?(?:are|aren't|do|don't|did|didn't|can|can't|could|couldn't|will|won't|would|wouldn't"
    r"|have|haven't|were|should|what|who|where|why|how|when)\b[^.!?]{0,24}\byou\b"
    r"|\b(?:love|like|miss|hear|help|show|tell|ask) you\b"
    r"|^\W*you(?:'re| are| look| can| have|'ve| did| know)\b[^.!?,]{0,40}[.!?]*$"
    r"|\byour (?:name|favou?rite)\b"
  ),
}
_NOT_TO_YOU = {
  "de": r"^$",
  "fr": r"^$",
  "en": r"\b(thank you|thanks|see you|if you|when you|you know,|as you)\b",
}

# A question somebody wants answered: it begins like one. ("A stranger?" is an echo, not a question to anybody.)
_QUESTION = {
  "de": (
    r"^\W*(?:und |aber |sag mal,? )?(?:was|wer|wen|wem|wie|wo|wann|warum|wieso|weshalb|welche\w*|wie ?viele?|woher|wohin|womit"
    r"|kannst|kann|könntest|willst|magst|möchtest|bist|hast|weißt|kennst|darf|soll|ist|sind|hat|gibt|geht)\b"
  ),
  "fr": (
    r"^\W*(?:et |mais |dis,? )?(?:quel(?:le)?s?|qui|que|qu'|quoi|où|quand|comment|combien|pourquoi|est-ce|c'est quoi|peux|sais|veux|as|es)\b"
    r"|\b(?:c'est|il est|elle est|ils sont) (?:quoi|où|qui|quand|comment)\b|\best où\b"
  ),
  "en": (
    r"^\W*(?:and |so |but )?(?:what|what's|who|who's|where|where's|when|why|how|how's|which|whose"
    r"|is|are|am|was|were|do|does|did|can|could|will|would|should|shall|may|have|has)\b"
  ),
}

# Telling somebody to do something: the sentence begins with a verb in the form a command has.
_VERBS = {
  "de": (
    "spiel spiele sag sage erzähl erzähle sing singe tanz tanze komm schau guck zeig zeige mach mache gib finde such suche "
    "öffne starte stell stelle schalte lösche erinnere füge erstelle entferne sende schick schicke lies lese schreib schreibe "
    "ruf rufe hör höre warte fahr fahre dreh drehe rate zähl zähle mal male hilf geh gehe lass nimm bring wiederhole erklär "
    "erkläre beschreibe antworte stopp halt weck wecke lauf folge versteck ändere setze prüfe überprüfe buche bestelle plane "
    "speichere erhöhe reduziere dimme trage lösch denk zieh"
  ),
  "fr": (
    "joue dis mets montre donne trouve ouvre rappelle allume éteins ajoute envoie vérifie change lis parle supprime baisse "
    "augmente démarre commence fais lance passe appelle arrête raconte chante danse viens regarde écoute attends cherche "
    "devine compte dessine aide réveille réponds répète explique écris prends va suis cache réserve commande affiche "
    "recherche note crée efface annule ferme monte descends tourne avance recule"
  ),
  "en": (
    "play tell sing show give find make start stop open read put go come look listen say let let's turn set add send remind "
    "remove delete check get change call search repeat wake take write explain describe help dance guess count draw watch "
    "wait try follow hide bring answer ask switch cancel save skip mute dim lower raise increase reply book order create "
    "list define resume clear erase schedule recommend close move roll spin"
  ),
}
_COMMAND = {
  lang: r"^\W*(?:(?:bitte|please|s'il te pla[iî]t|und|and|et|now|jetzt|alors|okay|ok),? )?(?:" + "|".join(verbs.split()) + r")(?:-(?:moi|toi|nous|le|la|les|lui))?\b[^?]*$"
  for lang, verbs in _VERBS.items()
}
# Asking for something: a wish, or the word that makes a request of anything.
_WISH = {
  "de": r"\b(bitte|ich (will|möchte|mag|hätte gern\w*|brauche)|kann ich|darf ich|lass uns|wollen wir|noch (ein|eine|einen|mal)\b)",
  "fr": r"\b(s'il te pla[iî]t|je (veux|voudrais|peux)|j'aimerais|j'ai besoin|on (joue|fait|danse|chante)|encore (un|une)\b)",
  "en": r"\b(please|i (want|wanna|need)|i'd like|can i|may i|let's|one more)\b",
}


def _lang(language: str) -> str:
  code = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
  return code if code in _GREETING else "en"


def differs_much(other: str, text: str) -> bool:
  """Two recognisers heard different sentences, not one sentence spelt two ways ("Meili" / "Miley")."""
  if not other.strip():
    return False
  a, b = (re.sub(r"\W+", " ", t.lower()).strip() for t in (other, text))
  return difflib.SequenceMatcher(None, a, b).ratio() < 0.7


def called_by_name(text: str, names: tuple[str, ...]) -> bool:
  return any(name and re.search(rf"(?<!\w){re.escape(name)}(?!\w)", text, re.IGNORECASE) for name in names)


def meant_for_me(
  heard: Heard,
  *,
  engaged_s: float = 10.0,
  engaged_asked_s: float = 20.0,
  quiet_rms: float = 0.012,
  loud_rms: float = 0.025,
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
  loud = heard.rms is None or heard.rms >= loud_rms  # no measure: the benefit of the doubt
  lowered = text.lower()
  greeting = bool(re.search(_GREETING[lang], lowered))
  to_you = bool(re.search(_TO_YOU[lang], lowered)) and not re.search(_NOT_TO_YOU[lang], lowered)
  # Weaker signs, which people talking to each other give as well: they count next to the puppet only.
  # The recogniser writes "?" after a question; text without any punctuation gets the benefit of the doubt.
  asks = words >= 3 and bool(re.search(_QUESTION[lang], lowered)) and not re.search(r"[.!…]\W*$", lowered)
  tells = words >= 2 and bool(re.search(_COMMAND[lang], lowered))
  wishes = bool(re.search(_WISH[lang], lowered))
  window = engaged_asked_s if heard.asked else engaged_s
  engaged = heard.since_reply_s is not None and heard.since_reply_s <= window

  if quiet:
    return False, "as quiet as the room"  # the level of the television, not of somebody near the puppet
  if engaged:
    if heard.sure or heard.asked:
      return True, "in conversation"
    if heard.rms is not None and heard.rms >= loud_rms and words <= 2:
      return True, "a short answer"  # "Ja!" next to the puppet: the recogniser is never sure of those
    if to_you or greeting:
      return True, "in conversation"
    # The recogniser is rarely sure of a child's words (of 184 utterances of a morning of
    # play it was sure of 80), and "Komm!", "Zeig mal!", "Was ist das?" went unanswered.
    # Words that make a question, a command or a wish are taken as heard.
    if asks or wishes or re.search(_COMMAND[lang], lowered):
      return True, "in conversation"
    return False, "unclear words"  # guessed words nobody asked for
  # Nobody has talked to the puppet for a while: it wants a reason to think it is spoken to.
  if greeting and (heard.sure or (heard.rms is not None and heard.rms >= loud_rms)):
    return True, "a greeting"
  # Next to the puppet, also when the recogniser was not sure of the words (see above).
  near = heard.rms is not None and heard.rms >= loud_rms
  if (heard.sure and loud or near) and asks:
    return True, "a question, close by"
  if (heard.sure and loud or near) and tells:
    return True, "told to do something, close by"
  if (heard.sure and loud or near) and wishes:
    return True, "asked for something, close by"
  if not heard.sure:
    return False, "unclear words"
  if to_you:
    return True, "spoken to somebody"
  return False, "not for me"
