"""Canned kid phrases for play start/stop (Piper; no LLM)."""

from __future__ import annotations

_PHRASES: dict[str, dict[str, str]] = {
  "follow": {
    "en": "Okay! I will follow you. Say stop if you want me to stay.",
    "fr": "D'accord! Je te suis. Dis arrete si tu veux que je reste.",
    "de": "Okay! Ich folge dir. Sag Stopp wenn ich stehen bleiben soll.",
  },
  # To twenty: counting to ten took under five seconds, and the children were
  # still standing in front of the puppet when it said "Ich komme!".
  "seek": {
    "en": (
      "One, two, three, four, five, six, seven, eight, nine, ten, eleven, twelve, thirteen, fourteen, "
      "fifteen, sixteen, seventeen, eighteen, nineteen, twenty. Ready or not, here I come!"
    ),
    "fr": (
      "Un, deux, trois, quatre, cinq, six, sept, huit, neuf, dix, onze, douze, treize, quatorze, "
      "quinze, seize, dix-sept, dix-huit, dix-neuf, vingt. J'arrive!"
    ),
    "de": (
      "Eins, zwei, drei, vier, fünf, sechs, sieben, acht, neun, zehn, elf, zwölf, dreizehn, vierzehn, "
      "fünfzehn, sechzehn, siebzehn, achtzehn, neunzehn, zwanzig. Ich komme!"
    ),
  },
  "found": {
    "en": "Found you!",
    "fr": "Te voila ! Je t'ai trouve !",
    "de": "Gefunden! Da bist du!",
  },
  "giveup": {
    "en": "I cannot find you. Let's stop.",
    "fr": "Je ne te trouve pas. On arrete ?",
    "de": "Ich finde dich nicht. Wir hoeren auf.",
  },
  "nofollow": {
    "en": "I don't see anyone to follow.",
    "fr": "Je ne vois personne a suivre.",
    "de": "Ich sehe niemanden, dem ich folgen kann.",
  },
  "stuck": {
    "en": "Oh no, I am stuck! Can you help me?",
    "fr": "Oh non, je suis coincé ! Tu peux m'aider ?",
    "de": "Oh nein, ich stecke fest! Kannst du mir helfen?",
  },
  "closer": {
    "en": "I'm coming closer!",
    "fr": "J'arrive, je me rapproche!",
    "de": "Ich komme naeher!",
  },
  "idle": {
    "en": "Okay, I will stay here.",
    "fr": "D'accord, je reste ici.",
    "de": "Okay, ich bleibe hier.",
  },
  "back": {
    "en": "Okay, I will roll backward a little.",
    "fr": "D'accord, je recule un peu.",
    "de": "Okay, ich fahre ein Stueck zurueck.",
  },
  "forward": {
    "en": "Okay, I will roll forward a little.",
    "fr": "D'accord, j'avance un peu.",
    "de": "Okay, ich fahre ein Stueck vor.",
  },
  "voice_learn": {
    "en": "I am learning your voice now. Tell me: what did you do today?",
    "fr": "J'apprends ta voix maintenant. Raconte : qu'est-ce que tu as fait aujourd'hui ?",
    "de": "Ich lerne jetzt deine Stimme. Erzähl mal: was hast du heute gemacht?",
  },
  "voice_learned": {
    "en": "Now I know your voice!",
    "fr": "Maintenant je connais ta voix !",
    "de": "Jetzt kenne ich deine Stimme!",
  },
  "voice_failed": {
    "en": "I did not hear you well enough. Let us try again later.",
    "fr": "Je ne t'ai pas assez bien entendu. On réessaie plus tard.",
    "de": "Ich habe dich nicht gut genug gehört. Wir versuchen es später noch einmal.",
  },
  "ack": {
    "en": "Okay!",
    "fr": "D'accord !",
    "de": "Okay!",
  },
  "disabled": {
    "en": "I would love to roll, but moving is switched off right now.",
    "fr": "J'aimerais bien rouler, mais le mouvement est coupe pour l'instant.",
    "de": "Ich wuerde gern fahren, aber Bewegung ist gerade aus.",
  },
  "no_drive": {
    "en": "I cannot roll yet. The wheels are not ready.",
    "fr": "Je ne peux pas encore rouler. Les roues ne sont pas pretes.",
    "de": "Ich kann noch nicht fahren. Die Raeder sind nicht bereit.",
  },
}


def play_phrase(kind: str, lang: str = "en") -> str:
  lang = (lang or "en").lower()[:2]
  row = _PHRASES.get(kind) or _PHRASES["idle"]
  return row.get(lang) or row["en"]
