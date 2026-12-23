from __future__ import annotations

import pytest

from puppet.stt.textlang import text_language

LANGS = ["de", "fr", "en"]


@pytest.mark.parametrize(
  ("text", "lang"),
  [
    ("Was kannst du für mich machen, Elmo?", "de"),
    ("Hallo Elmo!", "de"),
    ("Wie alt bist du?", "de"),
    ("Ja.", "de"),
    ("Sprichst du eine andere Sprache?", "de"),
    ("Bonjour Elmo, est-ce que tu parles français ?", "fr"),
    ("On y va dans cinq minutes.", "fr"),
    ("Oui !", "fr"),
    ("Qu\'est-ce que tu fais ?", "fr"),
    ("So, can everybody hear me?", "en"),
    ("What are you doing?", "en"),
    ("I\'ll call you back later.", "en"),
  ],
)
def test_text_language_recognises_household_languages(text: str, lang: str) -> None:
  assert text_language(text, LANGS) == lang


@pytest.mark.parametrize("text", ["", "Elmo!", "Okay.", "Mia", "Du"])
def test_text_language_is_unsure_without_function_words(text: str) -> None:
  assert text_language(text, LANGS) is None
