"""Follow and hide-and-seek in simulated rooms (tests/sim/play_sim.py).

Not a proof that the robot finds a child in a real living room: a check that
the policy still does in the simulated ones what it did when it was tuned, and
that it never drives into furniture there.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))

import play_sim as sim  # noqa: E402

SEEDS = range(14)


def _seek(**kwargs):
  return [r for s in SEEDS if (r := sim.run_seek(s, sim.real_config(), ms_per_deg=18, m_per_s=0.30, **kwargs))]


def test_child_standing_in_the_open_is_found_quickly() -> None:
  results = _seek(hidden=False)
  found = [r for r in results if r.outcome == "found"]
  assert len(found) >= len(results) - 1
  assert max(r.seconds for r in found) < 90
  assert sum(r.bumps for r in results) == 0


def test_child_hidden_behind_furniture_is_found_in_most_rooms() -> None:
  results = _seek(hidden=True)
  found = [r for r in results if r.outcome == "found"]
  assert len(found) >= 0.6 * len(results)
  assert sum(r.bumps for r in results) == 0


def test_gyro_headings_help_and_a_reversed_gyro_does_no_harm() -> None:
  plain = sum(r.outcome == "found" for r in _seek(hidden=True))
  gyro = sum(r.outcome == "found" for r in _seek(hidden=True, gyro=True))
  reversed_gyro = _seek(hidden=True, gyro=True, gyro_sign=-1.0)
  assert gyro >= plain
  assert sum(r.outcome == "found" for r in reversed_gyro) >= plain
  assert sum(r.bumps for r in reversed_gyro) <= 2  # a table leg beside the robot is out of view


def test_stations_search_does_not_touch_furniture_where_the_earlier_one_did() -> None:
  assert sim.real_config().seek_strategy == "stations"
  seeds = range(40)
  old = [r for s in seeds if (r := sim.run_seek(s, sim.real_config(seek_strategy="wander"), ms_per_deg=18, m_per_s=0.30))]
  new = [r for s in seeds if (r := sim.run_seek(s, sim.real_config(), ms_per_deg=18, m_per_s=0.30))]
  assert sum(r.bumps for r in new) == 0 < sum(r.bumps for r in old)
  assert sum(r.outcome == "found" for r in new) >= sum(r.outcome == "found" for r in old) - 2


def test_following_a_strolling_child_mostly_keeps_up() -> None:
  results = [r for s in SEEDS if (r := sim.run_follow(s, sim.real_config(), ms_per_deg=18, m_per_s=0.30))]
  lost = [r for r in results if r.outcome == "lost"]
  assert len(lost) <= 0.3 * len(results)
  assert sum(r.bumps for r in results) == 0
