from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Iterable

from puppet.core.types import LlmMessage

logger = logging.getLogger(__name__)

_MEMORY_HEADER_BY_LANG: dict[str, str] = {
  "en": "Memories from past chats (use naturally when relevant, never read as a list):",
  "fr": "Souvenirs de conversations passées (utilise-les naturellement si utile, ne les lis jamais en liste) :",
  "de": "Erinnerungen aus früheren Gesprächen (nur natürlich nutzen wenn es passt, nie als Liste vorlesen):",
}

_EXTRACT_SYSTEM_BY_LANG: dict[str, str] = {
  "en": (
    "Extract durable personal facts worth remembering about the child from the chat "
    "(favorites, pets, friends, hobbies, favorite stories/games, memorable events). "
    "Merge with existing memories, drop duplicates or stale trivial chatter (greetings, robot commands). "
    "Output ONLY short bullet lines starting with '- ' (max {max_facts} lines, each under 90 chars). "
    "If nothing is worth keeping, output '- NONE'."
  ),
  "fr": (
    "Extrais les faits durables utiles à retenir sur l'enfant à partir de la discussion "
    "(préférences, animaux, amis, activités, histoires/jeux aimés, moments marquants). "
    "Fusionne avec les souvenirs existants, supprime les doublons et le bavardage trivial (salutations, commandes robot). "
    "Réponds UNIQUEMENT par des lignes commençant par '- ' (max {max_facts} lignes, moins de 90 caractères chacune). "
    "S'il n'y a rien à retenir, écris '- AUCUN'."
  ),
  "de": (
    "Extrahiere bleibende persönliche Fakten über das Kind aus dem Gespräch "
    "(Lieblingsdinge, Haustiere, Freunde, Hobbys, Lieblingsgeschichten/-spiele, schöne Erlebnisse). "
    "Führe sie mit bestehenden Erinnerungen zusammen, streiche Doppeltes und belanglosen Smalltalk (Hallo, Roboterbefehle). "
    "Gib NUR kurze Zeilen mit '- ' am Anfang aus (max. {max_facts} Zeilen, je unter 90 Zeichen). "
    "Wenn nichts zu merken ist, gib '- KEINE' aus."
  ),
}

_EMPTY_MARKERS = {"none", "aucun", "aucune", "keine", "nichts", "nothing", "n/a"}
_TAG_RE = re.compile(r"<<[^>]+>>")


def _lang_key(lang: str) -> str:
  key = (lang or "en").strip().lower()[:2]
  return key if key in _MEMORY_HEADER_BY_LANG else "en"


def parse_memory_facts(raw: str, *, max_facts: int = 12, max_chars: int = 96) -> list[str]:
  """Parse bullet lines from an LLM memory summary into clean, deduplicated facts."""
  facts: list[str] = []
  seen: set[str] = set()
  for line in (raw or "").splitlines():
    stripped = line.strip()
    if not stripped:
      continue
    if stripped[0] in ("-", "*", "•"):
      stripped = stripped[1:].strip()
    else:
      continue
    stripped = _TAG_RE.sub("", stripped).strip(" \"'*-•")
    stripped = re.sub(r"\s+", " ", stripped)
    if not stripped or stripped.lower().rstrip(".") in _EMPTY_MARKERS:
      continue
    if len(stripped) > max_chars:
      stripped = stripped[:max_chars].rsplit(" ", 1)[0].rstrip(",;:")
    norm = stripped.lower()
    if norm in seen:
      continue
    seen.add(norm)
    facts.append(stripped)
    if len(facts) >= max_facts:
      break
  return facts


class MemoryStore:
  """Small local JSON store for persistent child facts (stored in gitignored brain/)."""

  def __init__(
    self,
    path: str | Path,
    *,
    max_facts: int = 12,
    namespace: str = "default",
  ) -> None:
    self._path = Path(path)
    self._max_facts = max(1, int(max_facts))
    self._namespace = (namespace or "default").strip() or "default"
    self._data: dict[str, list[str]] = {}
    self.load()

  @property
  def path(self) -> Path:
    return self._path

  def load(self) -> list[str]:
    if not self._path.is_file():
      self._data = {}
      return []
    try:
      raw = json.loads(self._path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
      logger.warning("Failed to read memory store %s: %s", self._path, exc)
      self._data = {}
      return []
    buckets = raw.get("facts") if isinstance(raw, dict) else None
    if isinstance(buckets, dict):
      cleaned: dict[str, list[str]] = {}
      for key, items in buckets.items():
        if isinstance(items, list):
          cleaned[str(key)] = [
            str(x).strip() for x in items if isinstance(x, str) and x.strip()
          ][: self._max_facts]
      self._data = cleaned
    else:
      self._data = {}
    return self.facts()

  def facts(self) -> list[str]:
    return list(self._data.get(self._namespace, []))

  def set_facts(self, facts: Iterable[str]) -> bool:
    """Replace namespace facts and persist atomically. Returns True if changed."""
    deduped: list[str] = []
    seen: set[str] = set()
    for item in facts:
      text = re.sub(r"\s+", " ", str(item or "")).strip()
      if not text:
        continue
      norm = text.lower()
      if norm in seen:
        continue
      seen.add(norm)
      deduped.append(text[:96])
      if len(deduped) >= self._max_facts:
        break
    if deduped == self._data.get(self._namespace, []):
      return False
    self._data[self._namespace] = deduped
    self._save()
    return True

  def _save(self) -> None:
    try:
      self._path.parent.mkdir(parents=True, exist_ok=True)
      tmp = self._path.with_name(self._path.name + ".tmp")
      payload = {"version": 1, "facts": self._data}
      tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
      )
      tmp.replace(self._path)
    except OSError as exc:
      logger.warning("Failed to save memory store %s: %s", self._path, exc)

  def format_block(self, language: str) -> str:
    items = self.facts()
    if not items:
      return ""
    header = _MEMORY_HEADER_BY_LANG[_lang_key(language)]
    lines = "\n".join(f"- {item}" for item in items)
    return f"{header}\n{lines}"

  def build_extraction_messages(
    self,
    language: str,
    recent_messages: list[LlmMessage],
  ) -> list[dict[str, str]]:
    lang = _lang_key(language)
    sys_prompt = _EXTRACT_SYSTEM_BY_LANG[lang].format(max_facts=self._max_facts)
    existing = self.facts()
    existing_text = "\n".join(f"- {f}" for f in existing) if existing else "(none)"
    transcript_lines = []
    for msg in recent_messages:
      role = "Child" if msg.role == "user" else "Puppet"
      text = _TAG_RE.sub("", msg.content or "").strip()
      if text:
        transcript_lines.append(f"{role}: {text}")
    user_content = (
      f"Existing memories:\n{existing_text}\n\n"
      f"Recent conversation:\n" + "\n".join(transcript_lines)
    )
    return [
      {"role": "system", "content": sys_prompt},
      {"role": "user", "content": user_content},
    ]
