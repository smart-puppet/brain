"""Which household language is a transcript written in?

Whisper's audio language ID mistakes accented speech (German spoken by a French
family) for the other language. A second transcript of the same audio settles
it: function words are unmistakable in writing.
"""

from __future__ import annotations

import re

# Function words that exist in one of the three languages only. Words shared
# between them ("du", "was", "die", "in", "so", "es") are left out on purpose.
_MARKERS = {
  "de": """
    ich bist bin ist sind wir ihr nicht und oder aber auch noch mal bitte danke ja nein
    der das den dem ein eine einen einem mein meine dein deine für mit auf aus bei nach von zu zum zur
    wie wo wer wann warum kannst kann können möchte möchtest will willst habe hast hat haben machen
    machst mich dich mir dir uns heute gerne gern sehr ganz jetzt dann schon hier dort hallo tschüss
    erzähl spielen spielst komm guck sag gibt geht weiß
  """,
  "fr": """
    je tu il elle nous vous ils elles ne pas et ou mais aussi encore merci oui non bonjour salut
    le la les un une des mon ma mes ton ta tes pour avec sur dans chez vers est sont suis es
    que qui quoi comment pourquoi quand où peux peut veux veut fais fait vas va allons avez ai as a
    moi toi lui ça ce cette c j qu l d n très bien maintenant alors ici là parles parle dis raconte
    regarde viens joue jouer faire aller cinq minutes
  """,
  "en": """
    i you he she we they not and or but also still please thanks thank yes no hello hi bye
    the a an my your his her our for with on at from to of is are am was were be
    what how why where who when can could will would do does did have has make made me him us
    this that these those very now then here there tell play come look say know everybody hear
  """,
}
_WORDS = {lang: frozenset(words.split()) for lang, words in _MARKERS.items()}
_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)


def text_language(text: str, candidates: list[str] | tuple[str, ...]) -> str | None:
  """The candidate language the text is clearly written in, or None when unsure."""
  tokens = _TOKEN.findall((text or "").lower().replace("’", "'"))
  scores = {
    lang: sum(1 for token in tokens if token in _WORDS[lang])
    for lang in candidates
    if lang in _WORDS
  }
  if not scores:
    return None
  ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
  best, best_score = ranked[0]
  runner_up = ranked[1][1] if len(ranked) > 1 else 0
  if runner_up == 0:
    return best if best_score >= 1 else None  # "Hallo Elmo!", "Oui !"
  return best if best_score >= 2 * runner_up else None
