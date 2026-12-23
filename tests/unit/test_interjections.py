from __future__ import annotations

import pytest

from puppet.tts.interjections import fix_interjections, respell


@pytest.mark.parametrize(
  ("text", "spoken"),
  [
    ("Ooh, Mia!", "Oooh, Mia!"),
    ("Ohh!", "Oooh!"),
    ("Oooooh, schau mal!", "Oooh, schau mal!"),
    ("Aah!", "Ah!"),
    ("Ahhh, das ist schön.", "Ah, das ist schön."),
    ("Juhu! Elmo tanzt.", "Ju-hu! Elmo tanzt."),
    ("Haha! Das kitzelt.", "Ha ha! Das kitzelt."),
    ("Hahaha!", "Ha ha ha!"),
    ("Hmm, mal sehen.", "Hm, mal sehen."),
    ("Wow, toll!", "Wau, toll!"),
    ("und dann, ooh, ein Hund!", "und dann, oooh, ein Hund!"),
  ],
)
def test_german_interjections_are_respelled(text: str, spoken: str) -> None:
  assert fix_interjections(text, "de") == spoken


@pytest.mark.parametrize(
  "text",
  ["Oh, toll!", "Ah!", "Ein Aal schwimmt im Zoo.", "Elmo wohnt im Wohnzimmer.", "Ja, hallo Mia!", "Hm."],
)
def test_ordinary_german_is_left_alone(text: str) -> None:
  assert fix_interjections(text, "de") == text


def test_other_languages_pass_through() -> None:
  assert fix_interjections("Wow! Haha!", "en-us") == "Wow! Haha!"
  assert fix_interjections("Ooh là là !", "fr") == "Ooh là là !"


def test_respell_replaces_whole_words_only() -> None:
  pronounce = {"Mia": "Mija", "Chloé": "Chloe"}
  assert respell("Hallo Mia! Mia, komm. Chloé auch.", pronounce) == "Hallo Mija! Mija, komm. Chloe auch."
  assert respell("Miau, sagt die Katze.", pronounce) == "Miau, sagt die Katze."
  assert respell("Hallo mia!", pronounce) == "Hallo Mija!"
  assert respell("Hallo Mia!", None) == "Hallo Mia!"
