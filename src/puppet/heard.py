"""What one child has already heard (stories told, songs sung): nothing comes twice in a round."""

from __future__ import annotations

import json
import logging
import random
from pathlib import Path
from typing import Sequence

logger = logging.getLogger(__name__)


class HeardList:
  """Ids already heard, kept in ``<dir>/read_<child>.json`` across restarts."""

  def __init__(self, path: str | Path, *, what: str = "items") -> None:
    self._path = Path(path)
    self._what = what

  def ids(self) -> list[str]:
    try:
      data = json.loads(self._path.read_text(encoding="utf-8"))
      return [str(x) for x in data.get("read", [])]
    except (OSError, ValueError, AttributeError):
      return []

  def choose(self, all_ids: Sequence[str], rng: random.Random) -> str | None:
    """A random id not heard yet. Once all are heard a new round starts, not with the last one."""
    if not all_ids:
      return None
    heard = self.ids()
    fresh = [i for i in all_ids if i not in heard]
    if not fresh:
      logger.info("%s: all %d heard — starting over", self._what, len(all_ids))
      last = heard[-1] if heard else None
      fresh = [i for i in all_ids if i != last] or list(all_ids)
    return rng.choice(fresh)

  def add(self, item_id: str, all_ids: Sequence[str]) -> None:
    """Remember an item that was heard to the end."""
    heard = self.ids()
    if all(i in heard or i == item_id for i in all_ids):
      heard = []  # every one heard: the next round starts fresh
    heard = [i for i in heard if i != item_id] + [item_id]
    try:
      self._path.parent.mkdir(parents=True, exist_ok=True)
      self._path.write_text(json.dumps({"read": heard}), encoding="utf-8")
    except OSError as exc:
      logger.warning("%s: could not save progress (%s)", self._what, exc)
