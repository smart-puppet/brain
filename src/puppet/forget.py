"""Forget one child: remembered facts and the lists of stories and songs already heard.

The Eye HMI cannot edit these files while the brain runs (the brain holds the
facts in memory and would write them back), so it leaves a request file next to
the memory store and restarts the brain. The request is carried out here, at
start-up, before anything loads the memory.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

REQUEST_FILE = "memory_reset.request"


def child_key(name: str) -> str:
  """File-name form of a child's name (the profile's memory_namespace)."""
  return re.sub(r"[^\w-]+", "_", (name or "").strip().lower()) or "child"


def forget_child(
  namespace: str, *, memory_path: str | Path, state_dirs: Iterable[str | Path]
) -> dict[str, int]:
  """Delete what is stored about one child. Returns what was removed."""
  removed = {"facts": 0, "lists": 0}
  memory = Path(memory_path)
  if memory.is_file():
    try:
      data = json.loads(memory.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
      logger.warning("Could not read %s: %s", memory, exc)
      data = None
    buckets = data.get("facts") if isinstance(data, dict) else None
    if isinstance(buckets, dict):
      for key in [k for k in buckets if child_key(str(k)) == child_key(namespace)]:
        removed["facts"] += len(buckets.pop(key) or [])
      tmp = memory.with_name(memory.name + ".tmp")
      tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
      tmp.replace(memory)
  for directory in state_dirs:
    path = Path(directory) / f"read_{child_key(namespace)}.json"
    if path.is_file():
      path.unlink()
      removed["lists"] += 1
  return removed


def apply_pending_resets(config: dict[str, Any]) -> list[str]:
  """Carry out the resets the HMI asked for. Call before the memory is loaded."""
  llm_cfg = config.get("llm") or {}
  memory_path = Path(llm_cfg.get("memory_path") or "brain/memory.json")
  request = memory_path.parent / REQUEST_FILE
  if not request.is_file():
    return []
  try:
    raw = json.loads(request.read_text(encoding="utf-8"))
    names = [str(n) for n in (raw.get("namespaces") if isinstance(raw, dict) else raw) or []]
  except (OSError, ValueError) as exc:
    logger.warning("Ignoring unreadable %s: %s", request, exc)
    names = []
  state_dirs = [
    (config.get(section) or {}).get("dir") or f"brain/{section}" for section in ("stories", "songs")
  ]
  done = []
  for name in names:
    if not name.strip():
      continue
    removed = forget_child(name, memory_path=memory_path, state_dirs=state_dirs)
    logger.warning(
      "Memory reset for %r: %d remembered fact(s) and %d list(s) of stories/songs deleted",
      name,
      removed["facts"],
      removed["lists"],
    )
    done.append(name)
  request.unlink(missing_ok=True)
  return done
