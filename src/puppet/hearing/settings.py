"""The listening switches of the HMI: kept in ``<config>/hearing.settings`` and applied live over MQTT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SETTINGS_FILE = "hearing.settings"
SWITCHES = ("tv_guard", "addressed", "known_voices")
DEFAULTS = {
  "tv_guard": True,  # end a turn when only background speech is left (vad.near_talker)
  "addressed": False,  # answer only what seems meant for the puppet (config/puppet.yaml switches it on)
  "known_voices": False,  # take known voices for the children and clearly strange ones for the television
}


def normalize_switches(data: Any, defaults: dict[str, bool] | None = None) -> dict[str, bool]:
  base = {**DEFAULTS, **{k: bool(v) for k, v in (defaults or {}).items() if k in SWITCHES}}
  src = data if isinstance(data, dict) else {}
  return {key: bool(src[key]) if key in src else base[key] for key in SWITCHES}


def read_switches(config_dir: str | Path, defaults: dict[str, bool] | None = None) -> dict[str, bool]:
  try:
    raw = json.loads((Path(config_dir) / SETTINGS_FILE).read_text(encoding="utf-8"))
  except (OSError, ValueError):
    raw = {}
  return normalize_switches(raw, defaults)


def write_switches(config_dir: str | Path, switches: dict[str, Any]) -> tuple[Path, dict[str, bool]]:
  path = Path(config_dir) / SETTINGS_FILE
  path.parent.mkdir(parents=True, exist_ok=True)
  normalized = normalize_switches(switches)
  tmp = path.with_name(path.name + ".tmp")
  tmp.write_text(json.dumps(normalized) + "\n", encoding="utf-8")
  tmp.replace(path)
  return path, normalized
