"""Which feeling a sentence carries, for the eyes.

Read from the words themselves, in a few microseconds: asking the LLM for a
feeling would cost tokens before the first spoken word, and it forgets tags.
The replies open with an exclamation most of the time ("Oh nein!", "Haha!",
"Hm,"), which says most of what the eyes need.
"""

from __future__ import annotations

import re

# The moods the eyes know (wink's MOODS); a test compares the two lists.
MOODS = (
  "neutral", "happy", "joy", "laugh", "sad", "cry", "angry", "surprised", "scared", "sleepy", "asleep", "love",
  "excited", "suspicious", "confused", "thinking", "listening", "shy", "smug", "bored", "dizzy", "ko",
)

# First match wins, so the stronger feelings come first: "Oh nein, wie schade,
# das war so schön" is sad, not happy.
_RULES: dict[str, list[tuple[str, str]]] = {
  "de": [
    ("joy", r"\beins,? zwei,? drei\b"),  # counting with the eyes shut
    ("love", r"\b(hab\w* dich (\w+ )?lieb|lieb\w* dich|kuschel\w*|umarm\w*|knuddel\w*|küsschen|bussi|drück\w* dich)\b"),
    ("cry", r"\b(wein(t|te|en|st)|schluchz\w*|tränen?)\b"),
    ("sad", r"\b(oh,? nein|oje+|o je|schade|traurig\w*|tut mir leid|leider|aua|autsch|weh ?getan|vermiss\w*|kaputt|steck\w* fest)\b"),
    ("scared", r"\b(angst|grusel\w*|unheimlich\w*|erschr\w*|fürcht\w*|zitter\w*)\b"),
    ("angry", r"\b(wütend\w*|sauer|ärger\w*|schimpf\w*|grr+|brumm\w*|stampf\w*)\b"),
    ("laugh", r"\b(ha ?ha(?: ?ha)*|hi ?hi(?: ?hi)*|kicher\w*|lustig\w*|witzig\w*|lach\w*|kitzel\w*|quatsch\w*|pups\w*)\b"),
    ("surprised", r"\b(wow|o{2,}h*|oh{2,}|oh(?=[!,])(?!,? ja)|huch|nanu|hoppla|ups|unglaublich\w*|überrasch\w*|staun\w*|plötzlich|wirklich\?|echt\?)"),
    ("excited", r"\b(ju-?hu+|hurra+|juchhu+|jippie+|yippie+|super\w*|toll\w*|klasse|prima|spitze|au ja+|oh,? ja+|fantastisch\w*|großartig\w*|geschafft|gewonnen|gefunden|bravo)\b"),
    ("sleepy", r"\b(müde|gähn\w*|gute nacht|schl[aä]f\w*|schnarch\w*|träum\w*)\b"),
    ("shy", r"\b(schüchtern\w*|peinlich|verlegen)\b"),
    ("confused", r"\b(wie bitte|nicht verstanden|verstehe? \w* ?nicht|was meinst du|hä)\b"),
    ("thinking", r"\b(hm+|überleg\w*|weiß (\w+ )?nicht|vielleicht|mal sehen|rätsel\w*|rate mal)\b"),
    ("happy", r"\b(schön\w*|gern\w*|freu\w*|spaß|danke|lecker\w*|lieblings\w*|hallo|guten morgen|gut gemacht|okay|na klar|klar)\b"),
  ],
  "fr": [
    ("joy", r"\bun,? deux,? trois\b"),
    ("love", r"\b(je t'aime|câlin\w*|bisou\w*|te serre)\b"),
    ("cry", r"\b(pleur\w*|sanglot\w*|larmes?)\b"),
    ("sad", r"(\b(oh,? non|oh là là|dommage|triste\w*|désolée?|malheureusement|aïe|ouille|fait mal|cassée?|coincée?)\b|\bmanque)"),
    ("scared", r"\b(peur|effray\w*|au secours|trembl\w*)\b"),
    ("angry", r"\b(fâchée?s?|en colère|grogn\w*|grr+)\b"),
    ("laugh", r"\b(ha ?ha(?: ?ha)*|hi ?hi(?: ?hi)*|rigol\w*|drôle\w*|rire|rit|ris|chatouill\w*|blague\w*)\b"),
    ("surprised", r"(\b(waouh+|wow|o{2,}h*|oh{2,}|oh(?= ?[!,])(?!,? oui)|oups|incroyable|surpris\w*|soudain|tout à coup)\b|vraiment \?|ah bon)"),
    ("excited", r"\b(youpi+|hourra+|super|génial\w*|bravo|chouette|oh,? oui+|gagné|trouvée?|formidable)\b"),
    ("sleepy", r"\b(fatiguée?|bâill\w*|bonne nuit|dor[mst]\w*|dodo|rêv\w*)\b"),
    ("shy", r"\b(timide\w*|gênée?)\b"),
    ("confused", r"\b(comment \?|pas compris|comprends pas|quoi \?|hein)\b"),
    ("thinking", r"\b(hm+|réfléch\w*|sais pas|peut-être|voyons|devine\w*)\b"),
    ("happy", r"\b(joli\w*|content\w*|plaisir|merci|miam|préférée?s?|coucou|bonjour|salut|d'accord)\b"),
  ],
  "en": [
    ("joy", r"\bone,? two,? three\b"),
    ("love", r"\b(love you|hugs?|cuddl\w*|kiss\w*)\b"),
    ("cry", r"\b(cry\w*|cries|cried|sobb?\w*|tears?)\b"),
    ("sad", r"\b(oh,? no|oh dear|sad\w*|sorry|unfortunately|ouch|hurts?|miss you|broken|stuck)\b"),
    ("scared", r"\b(scar\w*|afraid|spooky|frighten\w*|trembl\w*)\b"),
    ("angry", r"\b(angry|mad|cross|grumpy|grr+|growl\w*)\b"),
    ("laugh", r"\b(ha ?ha(?: ?ha)*|hee ?hee|giggl\w*|funny|silly|laugh\w*|tickl\w*|jokes?)\b"),
    ("surprised", r"(\b(wow|whoa|o{2,}h*|oh{2,}|oh(?=[!,])(?!,? yes)|oops|incredible|surpris\w*|suddenly)\b|really\?)"),
    ("excited", r"\b(yay+|hooray|hurray|yippee+|super|great|awesome|oh,? yes+|won|found you|bravo|fantastic)\b"),
    ("sleepy", r"\b(tired|sleepy|yawn\w*|good ?night|sleep\w*|snor\w*|dream\w*)\b"),
    ("shy", r"\b(shy|embarrass\w*)\b"),
    ("confused", r"\b(pardon|did not understand|didn't understand|don't understand|what do you mean|huh)\b"),
    ("thinking", r"\b(hm+|let me think|thinking|don't know|maybe|let's see|guess)\b"),
    ("happy", r"\b(nice|lovely|glad|fun|thank\w*|yummy|favou?rite|hello|hi|good morning|well done|okay|sure)\b"),
  ],
}
_COMPILED = {
  lang: [(mood, re.compile(pattern, re.IGNORECASE)) for mood, pattern in rules] for lang, rules in _RULES.items()
}

# The child's feeling is answered, not mirrored: a frightened child gets a
# concerned look, not a frightened puppet.
_ANSWER = {
  "love": "love", "laugh": "laugh", "excited": "excited", "sleepy": "sleepy",
  "sad": "sad", "cry": "sad", "scared": "sad", "angry": "sad",
}


def _lang(language: str) -> str:
  code = (language or "en").strip().lower().replace("_", "-").split("-", 1)[0]
  return code if code in _COMPILED else "en"


def mood_for_speech(text: str, language: str) -> str | None:
  """The mood for a phrase the puppet says (or a sentence of a story); None when it carries none."""
  for mood, pattern in _COMPILED[_lang(language)]:
    if pattern.search(text or ""):
      return mood
  return None


def mood_for_child(text: str, language: str) -> str | None:
  """How the eyes answer what the child just said, before the first word of the reply."""
  return _ANSWER.get(mood_for_speech(text, language) or "")


def ends_with_question(text: str) -> bool:
  return (text or "").rstrip(" \"'»“”)").endswith("?")
