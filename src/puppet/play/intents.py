"""What the child asks the robot to do with its wheels, read from the child's own words.

The LLM is also told to tag such requests (<<follow>>, <<seek>>, <<forward>>,
<<back>>), but it does so unreliably: on the robot "Komm mal zu mir!" and
"Geh zurück!" mostly got a chat answer and no motion. A clear, short request is
therefore acted on directly, with a fixed spoken line; everything else still
goes to the LLM.

Only short utterances count (a television says "zurück" and "komm" too), and
only imperatives or questions to the puppet, not talk about someone moving.
"""

from __future__ import annotations

import re

MAX_WORDS = 9

# Per language: intent -> pattern. Checked in this order.
_PATTERNS: dict[str, list[tuple[str, str]]] = {
  "de": [
    (
      "seek",
      r"\bversteck(en|e|spiel)?\b.*\b(spiel\w*|wir|uns|mich)\b|\b(spiel\w*|wir)\b.*\bverstecke?n?\b"
      r"|\bsuch(e|st)? (mich|uns)\b|\bfinde? (mich|uns)\b",
    ),
    (
      "back",
      r"\b(fahr|geh|roll|lauf|rück|beweg dich)\w* (\w+ ){0,3}(zurück|rückwärts|nach hinten|weg)\b"
      r"|\b(zurück|rückwärts|nach hinten) ?(fahren|gehen|rollen)\b"
      r"|^\W*(elmo\W+)?(zurück|rückwärts)\W*(elmo)?\W*$",
    ),
    (
      "forward",
      r"\b(fahr|geh|roll|lauf|beweg dich)\w* (\w+ ){0,3}(vor|vorwärts|nach vorne?|näher|weiter)\b"
      r"|\bkomm\w* (\w+ ){0,2}näher\b|\b(vorwärts|nach vorne?) ?(fahren|gehen|rollen)\b"
      r"|^\W*(elmo\W+)?(vorwärts|nach vorne?)\W*(elmo)?\W*$",
    ),
    (
      "follow",
      r"\bfolg(e|st)? (mir|uns)\b|\b(mir|uns) (nach)?folgen\b|\b(lauf|fahr|komm)\w* (mir|uns) (hinter)?her\b"
      r"|\bkomm\w* (\w+ ){0,2}(her|hierher|zu mir|zu uns)\b"
      r"|\bkomm\w* (\w+ ){0,2}mit( mir| uns)?\s*(elmo)?\W*$"
      r"|\bkannst du (bitte )?(zu mir )?kommen\b|\bdu kannst kommen\b",
    ),
  ],
  "fr": [
    ("seek", r"\bcache[ -]cache\b|\bcherche[ -]moi\b|\btrouve[ -]moi\b|\bje me cache\b"),
    ("back", r"\brecule\w*\b|\b(va|vas) en arrière\b|\ben arrière\b\W*$"),
    ("forward", r"\bavance\w*\b|\b(viens|approche)\w* plus près\b|\bapproche[ -]toi\b"),
    ("follow", r"\bsuis[ -]moi\b|\bviens (ici|avec moi|vers moi|là)\b|\btu peux (venir|me suivre)\b"),
  ],
  "en": [
    ("seek", r"\bhide[ -]and[ -]seek\b|\b(come )?find me\b|\blook for me\b|\bi(?:'m| am| will|'ll) hid(e|ing)\b"),
    ("back", r"\b(go|move|roll|drive|back) (\w+ ){0,2}(back|backwards?|away|up)\b|^\W*(elmo\W+)?backwards?\W*$"),
    ("forward", r"\b(go|move|roll|drive|come) (\w+ ){0,2}(forwards?|closer|ahead)\b|^\W*(elmo\W+)?forwards?\W*$"),
    ("follow", r"\bfollow (me|us)\b|\bcome (here|with me|with us|to me|over here)\b|\bcan you come\b"),
  ],
}
# Someone else moving, or a past event: not a request to the puppet.
_NOT_A_REQUEST = {
  "de": r"\b(ich|er|sie|es|man|ihr|mama|papa|oma|opa)\b (\w+ )?(geh|fahr|lauf|komm|roll|versteck)\w*"
  r"|\bwir (\w+ )?(geh|fahr|lauf|komm)\w*"
  r"|\b(gestern|morgen|war|waren|hatte|habe?n?) \b|\bge(gangen|fahren|laufen|kommen|spielt)\b"
  r"|\b(nicht|kein\w*|nie)\b",
  "fr": r"\b(je|il|elle|on|nous|maman|papa) (\w+ )?(vais|va|viens|vient|avance|recule)\b|\b(hier|était)\b|\b(ne|pas|jamais)\b",
  "en": r"\b(i|he|she|they|we|mom|mum|dad) (\w+ )?(go|went|come|came|move|follow)\w*\b|\b(yesterday|was|were)\b|\b(not|don't|never)\b",
}
# "ich verstecke mich", "I'm hiding", "je me cache": first person, yet a request.
_FIRST_PERSON_OK = {
  "de": r"\bich versteck\w* mich\b",
  "fr": r"\bje me cache\b",
  "en": r"\bi(?:'m| am| will|'ll) hid(e|ing)\b",
}
_SEEK_START = {
  "de": "Au ja! Verstecken spielen! Versteck dich gut!",
  "fr": "Oh oui ! On joue à cache-cache ! Cache-toi bien !",
  "en": "Oh yes! Hide and seek! Hide well!",
}
_BLOCKED = {
  "de": "Oh! Da ist etwas im Weg. Elmo kann nicht weiter vor.",
  "fr": "Oh ! Il y a quelque chose devant. Elmo ne peut pas avancer.",
  "en": "Oh! Something is in the way. Elmo cannot go further.",
}


def _lang(language: str) -> str:
  code = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
  return code if code in _PATTERNS else "en"


def motion_intent(user_text: str, language: str) -> str | None:
  """"follow", "seek", "forward" or "back" when the child clearly asks for it, else None."""
  lang = _lang(language)
  text = re.sub(r"\s+", " ", re.sub(r"[,;:]", " ", (user_text or "").lower())).strip()
  if not text or len(text.split()) > MAX_WORDS:
    return None
  if re.search(_FIRST_PERSON_OK[lang], text):
    return "seek"
  if re.search(_NOT_A_REQUEST[lang], text):
    return None
  for intent, pattern in _PATTERNS[lang]:
    if re.search(pattern, text):
      return intent
  return None


# After a roll: "ein bisschen mehr", "noch ein Stück", "weiter" mean the same again.
_MORE = {
  "de": r"\b(mehr|weiter|noch ?mal|noch (ein|einen) ?(stück|bisschen|bissel|wenig|schritt|mal)|noch weiter)\b",
  "fr": r"\b(encore|plus|un peu plus)\b",
  "en": r"\b(more|further|again|a bit more|keep going)\b",
}


def wants_more(user_text: str, language: str) -> bool:
  """True for a short "a bit more" (only meaningful right after a forward or backward roll)."""
  text = (user_text or "").lower()
  return 0 < len(text.split()) <= 5 and bool(re.search(_MORE[_lang(language)], text))


def seek_start_line(language: str) -> str:
  return _SEEK_START[_lang(language)]


def blocked_line(language: str) -> str:
  return _BLOCKED[_lang(language)]
