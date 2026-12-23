"""Hide-and-seek search: look all the way round, go to the widest opening, look again.

The camera sees 62 degrees. A full turn on the spot therefore shows everything
in line of sight from where the robot stands, and each picture also says how
far the floor is clear in that direction. The search is a loop over "stations":

1. look: turn a full circle in camera-wide steps, noting the clear range at
   every heading;
2. choose the heading with the longest clear run that does not lead back to
   where the robot has been;
3. roll that way until the run is used up or something comes close;
4. repeat.

It never reverses (the camera does not see behind), and it only rolls when the
picture shows room ahead and to both sides.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StationMemory:
  phase: str = "look"  # look / face / go
  heading: float = 0.0  # degrees turned since the game began (left is positive)
  x: float = 0.0  # dead-reckoned position, metres
  y: float = 0.0
  look_turned: float = 0.0
  samples: list[tuple[float, float]] = field(default_factory=list)  # (heading, clear range)
  target: Optional[float] = None
  go_left_m: float = 0.0
  went_m: float = 0.0
  came_from: Optional[float] = None  # heading that leads back to the previous station
  visited: list[tuple[float, float]] = field(default_factory=list)
  tried: list[float] = field(default_factory=list)  # headings from this station that led nowhere
  stations: int = 0
  dead_ends: int = 0
  pending_turn: float = 0.0  # degrees just commanded (left positive), not yet confirmed
  pending_look: bool = False
  gyro: bool = False  # headings come from the gyro, not from "milliseconds per degree"
  last_center: Optional[float] = None  # range ahead before the last roll
  last_roll_m: float = 0.0
  stalls: int = 0

  def restart_look(self) -> None:
    """Start a fresh look round from wherever the robot is now."""
    self.phase = "look"
    self.samples.clear()
    self.tried.clear()
    self.look_turned = 0.0
    self.came_from = None
    self.target = None


def _wrap(deg: float) -> float:
  return (deg + 180.0) % 360.0 - 180.0


def _m(value: Any) -> Optional[float]:
  try:
    value = float(value)
  except (TypeError, ValueError):
    return None
  return value if value == value and value > 0 else None


def _note_samples(st: StationMemory, scene: dict[str, Any], hfov_deg: float) -> None:
  sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
  third = hfov_deg / 3.0
  for offset, key in ((third, "left"), (0.0, "center"), (-third, "right")):
    rng = _m(sectors.get(key))
    if rng is not None:
      st.samples.append((st.heading + offset, rng))


def _choose(st: StationMemory, *, open_m: float, stop_m: float, go_max_m: float) -> Optional[tuple[float, float]]:
  """(heading, distance to roll) of the best opening seen from this station."""
  best: Optional[tuple[float, float, float]] = None
  for heading, rng in st.samples:
    if rng < open_m:
      continue
    if any(abs(_wrap(heading - bad)) < 25.0 for bad in st.tried):
      continue
    # An opening must be wide enough for the robot: the neighbouring views too.
    near = [r for h, r in st.samples if abs(_wrap(h - heading)) <= 22.0]
    run = min(near) if near else rng
    if run < open_m:
      continue
    roll = min(go_max_m, run - stop_m)
    if roll < 0.35:
      continue
    score = roll
    if st.came_from is not None and abs(_wrap(heading - st.came_from)) < 70.0:
      score -= 1.5  # that is where the robot just was
    ex = st.x + roll * math.cos(math.radians(heading))
    ey = st.y + roll * math.sin(math.radians(heading))
    # Positions are only worth comparing when the headings are measured.
    if st.gyro and any(math.hypot(ex - vx, ey - vy) < 1.0 for vx, vy in st.visited):
      score -= 1.0  # already looked around from there
    if best is None or score > best[0]:
      best = (score, heading, roll)
  return (best[1], best[2]) if best is not None else None


def _turn(st: StationMemory, deg: float, *, look: bool = False) -> None:
  """Book a commanded turn (left positive); the gyro may correct it on the next call."""
  st.heading += deg
  if look:
    st.look_turned += deg
  st.pending_turn, st.pending_look = deg, look


def plan_station_search(
  scene: dict[str, Any],
  st: StationMemory,
  cfg: Any,
  *,
  measured_turn_deg: Optional[float] = None,
) -> tuple[str, int, str]:
  """Next move as (command, duration ms, reason). ("idle", 0, "giveup") ends the game.

  ``measured_turn_deg``: how far the gyro says the chassis turned since the
  last call. Its size replaces the commanded amount; its sign is not trusted
  (a gyro mounted the other way round must not send the robot in circles).
  """
  if st.pending_turn:
    commanded = st.pending_turn
    if measured_turn_deg is not None and 0.2 * abs(commanded) <= abs(measured_turn_deg) <= 3.0 * abs(commanded):
      fix = math.copysign(abs(measured_turn_deg), commanded) - commanded
      st.heading += fix
      if st.pending_look:
        st.look_turned += fix
      st.gyro = True
    st.pending_turn, st.pending_look = 0.0, False
  ms_per_deg = max(1, int(cfg.turn_ms_per_deg))
  step_ms = max(80, min(max(int(cfg.search_turn_dur_ms), int(cfg.search_turn_deg) * ms_per_deg), int(cfg.search_turn_max_ms)))
  sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
  center = _m(sectors.get("center"))
  left = _m(sectors.get("left"))
  right = _m(sectors.get("right"))
  closest = _m(scene.get("closest_m"))
  floor = scene.get("floor_ahead_pct")
  stop_m = float(cfg.seek_stop_m)
  side_m = float(cfg.seek_side_m)

  if st.phase == "look":
    _note_samples(st, scene, float(cfg.camera_hfov_deg))
    # A little more than a full circle: the turn rate is only roughly known.
    full = 365.0 if st.gyro else float(cfg.seek_look_round_deg)
    if st.look_turned < full:
      dur = int(min(step_ms, max(80.0, (full - st.look_turned) * ms_per_deg)))
      _turn(st, dur / ms_per_deg, look=True)
      return "turn_left", dur, "scan"
    # Seen all round and nobody here: where next?
    st.stations += 1
    st.visited.append((st.x, st.y))
    st.phase = "choose"

  if st.phase == "choose":
    go_max = float(cfg.seek_station_m)
    pick = _choose(st, open_m=float(cfg.seek_open_m), stop_m=stop_m, go_max_m=go_max)
    if pick is None:
      # A cramped corner has no wide opening: take the longest clear run there is.
      pick = _choose(st, open_m=stop_m + 0.35, stop_m=stop_m, go_max_m=go_max)
    if pick is None:
      st.dead_ends += 1
      if st.dead_ends >= 2 or not st.tried:
        return "idle", 0, "giveup"  # boxed in: nowhere to roll
      # Every opening from here was tried: allow them once more after a fresh look.
      st.tried.clear()
      st.samples.clear()
      st.look_turned = 0.0
      st.phase = "look"
      return plan_station_search(scene, st, cfg)
    st.target, st.go_left_m = pick
    st.went_m = 0.0
    st.phase = "face"

  if st.phase == "face":
    # Without a gyro, turn back the way the look came, not the short way round:
    # the headings were noted in "degrees commanded", and if the chassis turns a
    # little more or less than commanded, only undoing the same turn lands on
    # the opening.
    delta = (st.target or 0.0) - st.heading
    if st.gyro:
      delta = _wrap(delta)
    if abs(delta) > 8.0:
      dur = int(min(int(cfg.search_turn_max_ms), max(80.0, abs(delta) * ms_per_deg)))
      _turn(st, (1 if delta > 0 else -1) * dur / ms_per_deg)
      return ("turn_left" if delta > 0 else "turn_right"), dur, "search"
    st.phase = "go"

  # go: roll while the picture shows room ahead and on both sides
  blocked = (
    (center is not None and center < stop_m)
    or (closest is not None and closest < side_m)
    or (left is not None and left < side_m)
    or (right is not None and right < side_m)
    or (isinstance(floor, (int, float)) and floor < float(cfg.floor_block_pct))
  )
  # Rolled but the view ahead did not come nearer: the wheels are stuck on
  # something the camera does not see (a table leg beside the robot).
  if st.last_center is not None and center is not None and st.last_roll_m > 0:
    st.stalls = st.stalls + 1 if (st.last_center - center) < 0.3 * st.last_roll_m else 0
  st.last_center, st.last_roll_m = None, 0.0
  stuck = st.stalls >= 2
  if stuck:
    st.stalls = 0
    st.went_m = 0.0  # it did not get anywhere: try another opening from this look
  if blocked or stuck or st.go_left_m <= 0.05:
    if st.went_m < 0.3:
      # Barely moved: the opening was not one. Try the next best from the same look.
      st.tried.append(st.target or st.heading)
      st.phase = "choose"
      return plan_station_search(scene, st, cfg)
    # New station.
    st.came_from = _wrap(st.heading + 180.0)
    st.samples.clear()
    st.tried.clear()
    st.look_turned = 0.0
    st.dead_ends = 0
    st.phase = "look"
    return plan_station_search(scene, st, cfg)
  room = st.go_left_m if center is None else min(st.go_left_m, center - stop_m)
  speed = max(0.15, float(cfg.forward_m_per_s))
  dur = int(max(300.0, min(float(cfg.seek_forward_max_ms), room / speed * 1000.0)))
  rolled = speed * dur / 1000.0
  st.last_center, st.last_roll_m = center, rolled
  st.go_left_m -= rolled
  st.went_m += rolled
  st.x += rolled * math.cos(math.radians(st.heading))
  st.y += rolled * math.sin(math.radians(st.heading))
  return "forward", dur, "search"
