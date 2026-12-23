from __future__ import annotations

import pytest

from puppet.orchestrator.turns import looks_incomplete


@pytest.mark.parametrize(
  ("text", "lang"),
  [
    ("Ähm", "de"),
    ("Ah!", "de"),
    ("Ähm, äh ...", "de-DE"),
    ("Elmo, kannst du mir eine", "de"),
    ("Ich war heute im Kindergarten und", "de"),
    ("Ich war heute im Kindergarten und.", "de"),
    ("Ich mag Nudeln,", "de"),
    ("Kannst du mir...", "de"),
    ("Euh", "fr"),
    ("Je veux jouer avec toi et", "fr-FR"),
    ("Est-ce que tu peux me raconter une", "fr"),
    ("Um", "en"),
    ("Can you tell me a story about the", "en-US"),
    ("I want to play and", "en"),
  ],
)
def test_trailing_off_utterances_are_incomplete(text: str, lang: str) -> None:
  assert looks_incomplete(text, lang) is True


@pytest.mark.parametrize(
  ("text", "lang"),
  [
    ("Ja.", "de"),
    ("Ja", "de"),
    ("Nein!", "de"),
    ("Wie alt bist du?", "de"),
    ("Was ist das?", "de"),
    ("Komm mit!", "de"),
    ("Komm mit.", "de"),
    ("Ich hab dich lieb.", "de"),
    ("Das ist meine Mama.", "de"),
    ("Was machst du", "de"),
    ("Hallo Elmo", "de"),
    ("Oui", "fr"),
    ("Qu'est-ce que tu fais ?", "fr"),
    ("Tu viens avec moi", "fr"),
    ("Yes", "en"),
    ("What do you see?", "en"),
    ("Come over here", "en"),
    ("", "de"),
    ("...", "de"),
  ],
)
def test_finished_utterances_are_complete(text: str, lang: str) -> None:
  assert looks_incomplete(text, lang) is False
