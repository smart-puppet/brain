from __future__ import annotations

import json
from pathlib import Path

from puppet.forget import REQUEST_FILE, apply_pending_resets, child_key, forget_child


def _brain(tmp_path: Path) -> tuple[dict, Path]:
  brain = tmp_path / "brain"
  (brain / "stories").mkdir(parents=True)
  (brain / "songs").mkdir()
  (brain / "memory.json").write_text(
    json.dumps({"version": 1, "facts": {"mia": ["Mag Rot.", "Hat einen Hund."], "ben": ["Mag Blau."]}}),
    encoding="utf-8",
  )
  for child in ("mia", "ben"):
    (brain / "stories" / f"read_{child}.json").write_text('{"read": ["001"]}', encoding="utf-8")
    (brain / "songs" / f"read_{child}.json").write_text('{"read": ["s01"]}', encoding="utf-8")
  config = {
    "llm": {"memory_path": str(brain / "memory.json")},
    "stories": {"dir": str(brain / "stories")},
    "songs": {"dir": str(brain / "songs")},
  }
  return config, brain


def test_forget_child_removes_facts_and_heard_lists_of_that_child_only(tmp_path: Path) -> None:
  config, brain = _brain(tmp_path)
  removed = forget_child(
    "Mia", memory_path=brain / "memory.json", state_dirs=[brain / "stories", brain / "songs"]
  )
  assert removed == {"facts": 2, "lists": 2}
  facts = json.loads((brain / "memory.json").read_text(encoding="utf-8"))["facts"]
  assert facts == {"ben": ["Mag Blau."]}
  assert not (brain / "stories" / "read_mia.json").exists()
  assert not (brain / "songs" / "read_mia.json").exists()
  assert (brain / "stories" / "read_ben.json").exists()
  assert (brain / "songs" / "read_ben.json").exists()


def test_pending_request_is_carried_out_once_at_startup(tmp_path: Path) -> None:
  config, brain = _brain(tmp_path)
  (brain / REQUEST_FILE).write_text(json.dumps({"namespaces": ["mia"]}), encoding="utf-8")

  assert apply_pending_resets(config) == ["mia"]
  assert not (brain / REQUEST_FILE).exists()
  assert "mia" not in json.loads((brain / "memory.json").read_text(encoding="utf-8"))["facts"]
  assert apply_pending_resets(config) == []  # nothing left to do
  assert (brain / "stories" / "read_ben.json").exists()


def test_no_request_and_broken_request_change_nothing(tmp_path: Path) -> None:
  config, brain = _brain(tmp_path)
  before = (brain / "memory.json").read_text(encoding="utf-8")
  assert apply_pending_resets(config) == []
  (brain / REQUEST_FILE).write_text("not json", encoding="utf-8")
  assert apply_pending_resets(config) == []
  assert not (brain / REQUEST_FILE).exists()
  assert (brain / "memory.json").read_text(encoding="utf-8") == before
  assert (brain / "stories" / "read_mia.json").exists()


def test_child_key_matches_the_story_progress_file_name() -> None:
  assert child_key(" Mia ") == "mia"
  assert child_key("Anna Lena") == "anna_lena"
