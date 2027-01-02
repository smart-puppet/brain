"""Continuous navigation for a room the robot has never seen and that keeps changing.

What the robot has to work with: a camera that sees 75 degrees ahead and gives
a distance to the nearest obstacle in each of 25 bearings ten times a second,
a distance sensor that measures the middle 45 degrees and the floor in front
of the wheels fifteen times a second (eyes puts both into the camera's 25
ranges, and sends the sensor's own on top, see ``ingest_tof``), a gyro whose
heading can be trusted, wheel encoders that are good going straight and slip
in turns, and nothing looking sideways or backwards.

A map of the whole room built from that drifts faster than it helps (there is
nothing to correct it against), and a room with children in it changes anyway.
So the robot keeps only a short memory around itself and steers reactively:

- LocalMap: where obstacles were seen in the last half minute, in the frame of
  the wheel odometry. It covers what has left the picture (the camera is
  narrow), and anything the camera now sees through is erased at once, so a
  child who walked away is not remembered as a wall.
- Steering: a corridor as wide as the robot is tested in every direction; the
  robot takes the free direction nearest to where it wants to go, turns toward
  it and scales its speed with the room ahead. Speed and turn rate are held by
  the motor controller, so the motion is one curve, not pulses.
- Stuck: wheels that do not turn, a turn that does not turn, motors pushing at
  full power, wheels that turn while nothing in the picture comes closer, or
  no ground gained for a while. The robot then backs out, marks the spot as an
  obstacle, turns to the most open side and goes on; after several failed
  tries it stops and asks for help.

Where it wants to go depends on the mode: ``roam`` prefers places it has not
been, ``follow`` keeps a person at a distance, ``seek`` alternates looking all
the way round with moving on, ``join`` goes toward a voice.
"""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np


def wrap_deg(angle: float) -> float:
  return (angle + 180.0) % 360.0 - 180.0


@dataclass
class NavConfig:
  # Speeds
  cruise_mps: float = 0.15
  follow_max_mps: float = 0.16       # the motor controller's velocity mode tops out at 2000 counts/s
  reverse_mps: float = 0.08
  max_turn_dps: float = 60.0
  # Turning on the spot to find a way on. Seen on the robot: at 60 deg/s it
  # swept past the opening before the picture of it had arrived, and stood
  # "boxed in" in a room with plenty of space.
  pivot_dps: float = 28.0
  spin_dps: float = 38.0          # looking round: slow enough for the detector
  turn_gain: float = 2.0          # deg/s per degree of heading error
  pivot_deg: float = 40.0         # further off than this: turn on the spot first
  # The robot's body, seen from above. Distances are from the point it turns
  # about (between the wheels); camera and distance sensor look out from
  # ``sensor_forward_m`` ahead of it. Since the distance sensor the ranges are
  # true metres. Before, the depth network read about 1.6 times too far, so
  # the old 0.45 m "stop" was 0.28 m in the room; with the old numbers taken
  # literally the robot found no way through a room with toys on the floor.
  radius_m: float = 0.11          # the puppet is 22 cm wide (measured)
  margin_m: float = 0.07
  sensor_forward_m: float = 0.10  # measured
  stop_m: float = 0.30            # never roll with something this near straight ahead (20 cm from the puppet's front)
  slow_m: float = 0.65            # full speed only with this much room
  open_weight: float = 10.0       # how much a metre of free room counts against a degree off the wanted heading
  explore_open_weight: float = 25.0   # ... when looking for a way on with no place to reach (roaming, searching)
  turn_slowdown: float = 0.8      # share of the speed given up when steering pivot_deg off straight ahead
  lookahead_m: float = 0.60       # a direction is free when the corridor is clear this far
  # Memory of obstacles
  cell_m: float = 0.08
  memory_s: float = 30.0
  memory_range_m: float = 4.5
  clear_margin_m: float = 0.25
  # A hit is kept this long after it was last seen, whatever is seen through
  # it. Things at the edge of what a sensor resolves (a chair leg, a low toy)
  # are there in one frame and not in the next; erased and re-added ten times
  # a second they made the robot steer left, straight, left, straight.
  hit_hold_s: float = 0.6
  scene_stale_s: float = 0.6
  # Distance sensor (true distances, sees the floor right in front of the wheels)
  tof_stale_s: float = 0.5
  tof_stop_m: float = 0.18        # never roll forward with something this near the sensor, in the robot's path
  tof_clear_m: float = 1.5        # where it sees no obstacle, the floor is free this far
  low_memory_s: float = 15.0      # how long what only the sensor saw is remembered once out of its view
  # Follow. Seen with the children: they stand 0.6 to 0.9 m in front of the
  # puppet and call "Komm!"; with 0.9 m kept and 0.3 m before it started again
  # it stood still for 39 % of a game of following.
  follow_stop_m: float = 0.55
  follow_gain: float = 0.5        # m/s per metre beyond the stop distance
  follow_center_deg: float = 6.0
  follow_restart_m: float = 0.20  # start rolling again when they are this much further than wanted
  follow_lost_s: float = 2.5      # a missing detection this short is the detector, not the person
  follow_chase_s: float = 9.0     # out of sight: go to where they were for at most this long
  person_conf: float = 0.45
  # Hide and seek
  found_m: float = 2.2
  seek_leg_m: float = 1.8         # move on this far between two looks round
  seek_leg_s: float = 14.0
  seek_giveup_s: float = 180.0
  seek_blocked_found_s: float = 4.0
  # Whoever stands in front of the puppet when it has finished counting has
  # not hidden (yet), or is not playing. Seen with the children: "Gefunden!"
  # half a second after "Ich komme!", in four games of six. So it first stands
  # and notes who is there, looks all the way round, and only finds somebody
  # at one of those spots when the look round has found nobody else.
  seek_settle_s: float = 0.7
  seek_bystander_m: float = 0.6
  # Going toward a voice
  join_max_m: float = 2.5
  join_max_s: float = 18.0
  join_stop_m: float = 1.0
  # Stuck
  stuck_wheel_s: float = 0.8
  stuck_turn_s: float = 1.3
  stuck_push_pwm: int = 215
  stuck_push_s: float = 0.7
  stuck_slip_m: float = 0.4       # checked over this much rolling, twice in a row
  stuck_dither_s: float = 14.0
  stuck_dither_m: float = 0.25
  escape_back_m: float = 0.12     # backing out is blind (nothing looks backwards): a little at a time
  escape_turn_deg: float = 75.0
  escape_mark_s: float = 45.0
  escape_max: int = 4
  escape_forget_s: float = 20.0
  # Odometry
  meters_per_count: float = 0.0000813
  visited_cell_m: float = 0.5


@dataclass(frozen=True)
class NavCommand:
  v_mps: float = 0.0
  w_dps: float = 0.0
  reason: str = "idle"
  event: Optional[str] = None     # found | giveup | nofollow | arrived | stuck_giveup


@dataclass
class Person:
  x: float
  y: float
  dist_m: float
  bearing_deg: float
  seen_at: float


class LocalMap:
  """Obstacle hits around the robot, in the odometry frame, that fade with time.

  A hit is ``low`` when the distance sensor put it there. The camera looks over
  low things (a toy on the floor), so a picture that shows nothing in that
  direction does not erase them; only the sensor seeing through the spot does.
  """

  def __init__(self, cfg: NavConfig) -> None:
    self.cfg = cfg
    self._hits: dict[tuple[int, int], tuple[float, bool, bool, float]] = {}  # cell -> (expires, sticky, low, seen at)

  def __len__(self) -> int:
    return len(self._hits)

  def clear(self) -> None:
    self._hits.clear()

  def _cell(self, x: float, y: float) -> tuple[int, int]:
    c = self.cfg.cell_m
    return (int(math.floor(x / c)), int(math.floor(y / c)))

  def mark(
    self,
    x: float,
    y: float,
    now: float,
    *,
    life_s: Optional[float] = None,
    sticky: bool = False,
    low: bool = False,
  ) -> None:
    life = self.cfg.memory_s if life_s is None else life_s
    key = self._cell(x, y)
    old = self._hits.get(key)
    if old is not None and old[1] and not sticky:
      return  # a spot where the robot got stuck is not downgraded by the camera
    if old is not None and old[2] and not low and not sticky:
      # The sensor's hit stays the sensor's: a picture of the same spot only keeps it alive.
      self._hits[key] = (max(old[0], now + min(life, self.cfg.low_memory_s)), False, True, now)
      return
    self._hits[key] = (now + life, sticky, low, now)

  def _sweep(
    self,
    x: float,
    y: float,
    yaw_deg: float,
    reach: list[Optional[float]],
    fov_deg: float,
    now: float,
    *,
    low: bool,
  ) -> None:
    """Drop what has expired or is far away, and the ``low`` (or not low) hits nearer than ``reach``.

    ``reach``: per bearing, how far the sensor saw; None = it did not look there.
    """
    cfg = self.cfg
    n = len(reach)
    half = fov_deg / 2.0
    step = fov_deg / n
    gone = []
    far2 = cfg.memory_range_m * cfg.memory_range_m
    c = cfg.cell_m
    for key, (expires, sticky, is_low, seen_at) in self._hits.items():
      cx = (key[0] + 0.5) * c - x
      cy = (key[1] + 0.5) * c - y
      d2 = cx * cx + cy * cy
      if expires <= now or d2 > far2:
        gone.append(key)
        continue
      if sticky or is_low != low or now - seen_at < cfg.hit_hold_s:
        continue
      rel = wrap_deg(math.degrees(math.atan2(cy, cx)) - yaw_deg)
      if abs(rel) >= half - step * 0.5:
        continue
      i = min(n - 1, max(0, int((half - rel) / step)))
      if reach[i] is not None and math.sqrt(d2) < reach[i] - cfg.clear_margin_m:
        gone.append(key)
    for key in gone:
      del self._hits[key]

  def add_scan(
    self,
    x: float,
    y: float,
    yaw_deg: float,
    ranges: list[Optional[float]],
    fov_deg: float,
    max_m: float,
    now: float,
  ) -> None:
    """Erase what the camera now sees through, then add what it sees."""
    n = len(ranges)
    if n == 0:
      return
    half = fov_deg / 2.0
    step = fov_deg / n
    self._sweep(x, y, yaw_deg, [max_m if r is None else float(r) for r in ranges], fov_deg, now, low=False)
    for i, r in enumerate(ranges):
      if r is None:
        continue
      ang = math.radians(yaw_deg + half - (i + 0.5) * step)
      self.mark(x + r * math.cos(ang), y + r * math.sin(ang), now)

  def add_tof(
    self,
    x: float,
    y: float,
    yaw_deg: float,
    ranges: list[Optional[float]],
    covered: list[bool],
    fov_deg: float,
    now: float,
  ) -> None:
    """The distance sensor's frame: erase its own earlier hits that it now sees through, add what it sees.

    It looks lower than the camera, so seeing past a spot says nothing about
    what the camera remembered there (a table top): only ``low`` hits go.
    ``covered``: the bearings it looked into; where it saw no obstacle the
    floor is free as far as its lower rows reach (``tof_clear_m``).
    """
    cfg = self.cfg
    n = len(ranges)
    if n == 0:
      return
    half = fov_deg / 2.0
    step = fov_deg / n
    reach: list[Optional[float]] = []
    for i, r in enumerate(ranges):
      looked = covered[i] if i < len(covered) else r is not None
      reach.append(None if not looked else (cfg.tof_clear_m if r is None else min(float(r), cfg.memory_range_m)))
    self._sweep(x, y, yaw_deg, reach, fov_deg, now, low=True)
    for i, r in enumerate(ranges):
      if r is None or r > cfg.memory_range_m:
        continue
      ang = math.radians(yaw_deg + half - (i + 0.5) * step)
      self.mark(x + r * math.cos(ang), y + r * math.sin(ang), now, life_s=cfg.low_memory_s, low=True)

  def points_robot_frame(self, x: float, y: float, yaw_deg: float) -> np.ndarray:
    """Hits as (forward, left) in metres, relative to the robot."""
    if not self._hits:
      return np.zeros((0, 2), dtype=np.float32)
    c = self.cfg.cell_m
    pts = np.array([((k[0] + 0.5) * c - x, (k[1] + 0.5) * c - y) for k in self._hits], dtype=np.float32)
    th = math.radians(yaw_deg)
    cos_t, sin_t = math.cos(th), math.sin(th)
    fwd = pts[:, 0] * cos_t + pts[:, 1] * sin_t
    left = -pts[:, 0] * sin_t + pts[:, 1] * cos_t
    return np.stack([fwd, left], axis=1)


def corridor_clearance(points: np.ndarray, headings_deg: np.ndarray, half_width: float, max_m: float) -> np.ndarray:
  """How far a body ``2 * half_width`` wide can go in each heading before a hit."""
  out = np.full(len(headings_deg), max_m, dtype=np.float32)
  if len(points) == 0:
    return out
  th = np.radians(headings_deg)[:, None]
  along = points[None, :, 0] * np.cos(th) + points[None, :, 1] * np.sin(th)
  side = -points[None, :, 0] * np.sin(th) + points[None, :, 1] * np.cos(th)
  inside = (np.abs(side) < half_width) & (along > 0.0)
  # The body is round: a hit near the edge of the corridor is reached a little later.
  reach = along - np.sqrt(np.maximum(0.0, half_width * half_width - side * side)) * 0.5
  reach = np.where(inside, reach, max_m)
  return np.minimum(out, reach.min(axis=1)).clip(0.0, max_m)


class StuckMonitor:
  """Decides from the wheel and gyro stream that the robot is not doing what it was told."""

  def __init__(self, cfg: NavConfig) -> None:
    self.cfg = cfg
    self._hist: deque[tuple[float, float, float, float, float, float]] = deque()  # t, fwd_m, yaw, pwm, v_ref, w_ref
    self._stall = False
    self._yaw = 0.0
    self._last_t_ms: Optional[int] = None
    self._last_yaw_in: Optional[float] = None
    # Measured / asked turn rate. The chassis slips when it turns, far more while it rolls.
    self.turn_track_roll = 0.7
    self.turn_track_spot = 1.0

  def reset(self) -> None:
    self._hist.clear()
    self._stall = False

  def note_stall(self) -> None:
    self._stall = True

  def ingest(self, sample: dict[str, Any], yaw_deg: float, now: float) -> None:
    try:
      fwd_m = -0.5 * (float(sample["left"]) + float(sample["right"])) * self.cfg.meters_per_count
    except (KeyError, TypeError, ValueError):
      return
    if self._last_yaw_in is not None:
      self._yaw += wrap_deg(yaw_deg - self._last_yaw_in)
    self._last_yaw_in = yaw_deg
    pwm = max(abs(float(sample.get("pwm_l") or 0)), abs(float(sample.get("pwm_r") or 0)))
    v_ref = float(sample.get("v_ref") or 0) * self.cfg.meters_per_count
    w_ref = float(sample.get("w_ref") or 0)
    self._hist.append((now, fwd_m, self._yaw, pwm, v_ref, w_ref))
    while self._hist and now - self._hist[0][0] > 2.5:
      self._hist.popleft()
    # How well the chassis follows a turn request (for the steering gain).
    win = [h for h in self._hist if now - h[0] <= 1.0]
    if len(win) >= 8:
      asked = sum(h[5] for h in win) / len(win)
      span = win[-1][0] - win[0][0]
      if min(abs(h[5]) for h in win) >= 10.0 and span > 0.5:
        got = (win[-1][2] - win[0][2]) / span
        ratio = max(0.35, min(1.0, got / asked))
        speeds = [abs(h[4]) for h in win]
        if min(speeds) > 0.05:
          self.turn_track_roll += 0.1 * (ratio - self.turn_track_roll)
        elif max(speeds) < 0.03:
          self.turn_track_spot += 0.1 * (ratio - self.turn_track_spot)

  def _window(self, now: float, seconds: float):
    win = [h for h in self._hist if now - h[0] <= seconds]
    if len(win) < 6 or win[-1][0] - win[0][0] < seconds * 0.8:
      return None
    return win

  def check(self, now: float) -> Optional[str]:
    """"stall", "wheels", "turn" or "push" when the robot is held, else None."""
    cfg = self.cfg
    if self._stall:
      self._stall = False
      return "stall"
    win = self._window(now, cfg.stuck_wheel_s)
    if win is not None:
      span = win[-1][0] - win[0][0]
      v_ref = sum(h[4] for h in win) / len(win)
      if min(abs(h[4]) for h in win) > 0.04:
        got = (win[-1][1] - win[0][1]) / span
        if got * (1 if v_ref > 0 else -1) < 0.25 * abs(v_ref):
          return "wheels"
    win = self._window(now, cfg.stuck_turn_s)
    if win is not None:
      span = win[-1][0] - win[0][0]
      w_ref = sum(h[5] for h in win) / len(win)
      if min(abs(h[5]) for h in win) >= 15.0 and max(abs(h[4]) for h in win) < 0.03:
        got = (win[-1][2] - win[0][2]) / span
        if got * (1 if w_ref > 0 else -1) < 0.2 * abs(w_ref):
          return "turn"
    win = self._window(now, cfg.stuck_push_s)
    if win is not None and min(h[3] for h in win) >= cfg.stuck_push_pwm:
      return "push"
    return None


@dataclass
class _Escape:
  phase: str = "stop"            # stop | back | turn | arc
  until: float = 0.0
  start_x: float = 0.0
  start_y: float = 0.0
  start_yaw: float = 0.0
  turn_to: float = 0.0           # absolute odometry heading to end at
  forward: bool = False          # stuck while reversing: get out forwards
  why: str = ""


class Navigator:
  """One instance per play session. Feed it scenes and odometry, ask it for a command."""

  HEADINGS = np.arange(-100.0, 100.1, 5.0, dtype=np.float32)
  WIDE = np.arange(-180.0, 180.0, 10.0, dtype=np.float32)

  def __init__(self, cfg: Optional[NavConfig] = None, *, rng: Optional[random.Random] = None) -> None:
    self.cfg = cfg or NavConfig()
    self.rng = rng or random.Random()
    self.map = LocalMap(self.cfg)
    self.stuck = StuckMonitor(self.cfg)
    self.mode = "idle"
    self.reset("idle", 0.0)

  # ------------------------------------------------------------------ inputs

  def reset(self, mode: str, now: float) -> None:
    self.mode = mode
    self.map.clear()
    self.stuck.reset()
    self._started = now
    self._scene_at = -1e9
    self._w_out = 0.0
    self._was_rolling = False
    self._tof_at = -1e9
    self._tof_ahead: Optional[float] = None
    self._tof_cliff: Optional[float] = None
    self._ranges: list[Optional[float]] = []
    self._fov = 75.0
    self._range_max = 4.0
    self._person: Optional[Person] = None
    self._person_hits = 0
    self._last_choice = 0.0
    self._escape: Optional[_Escape] = None
    self._escapes: list[tuple[float, float, float]] = []   # (time, x, y)
    self._escape_side = 1 if self.rng.random() < 0.5 else -1
    self._visited: dict[tuple[int, int], float] = {}
    self._track: deque[tuple[float, float, float, float]] = deque()  # t, x, y, yaw (unwrapped)
    self._yaw_unwrapped = 0.0
    self._last_yaw: Optional[float] = None
    self._slip_ref: Optional[tuple[float, float, float, float]] = None  # x, y, yaw, range ahead
    self._spin_left = 0.0
    self._spin_dir = 1
    self._phase = "look" if mode == "seek" else "go"
    self._phase_at = now
    self._leg_from: Optional[tuple[float, float]] = None
    self._look_spots: list[tuple[float, float]] = []
    self._blocked_since: Optional[float] = None
    self._voice: Optional[tuple[float, float]] = None     # (absolute heading, heard at)
    self._first_look = mode == "seek"                     # hide and seek: the look round right after counting
    self._bystanders: list[tuple[float, float]] = []      # where people stood when the counting ended
    self._stayed: Optional[Person] = None                 # the last of them seen still standing there
    self._join_from: Optional[tuple[float, float]] = None
    self._lost_phase = ""
    self._lost_at = 0.0
    self._lost_from: Optional[tuple[float, float]] = None
    self._closing = True
    self._slip_strikes = 0
    self._wanted_motion_at = now
    if mode == "seek":
      self._begin_spin(360.0, 1)

  def ingest_scene(self, scene: dict[str, Any], x: float, y: float, yaw_deg: float, now: float) -> None:
    ranges = scene.get("ranges")
    if not isinstance(ranges, list) or not ranges:
      return
    self._ranges = [None if r is None else float(r) for r in ranges]
    self._fov = float(scene.get("fov_deg") or 75.0)
    self._range_max = float(scene.get("range_max_m") or 4.0)
    self._scene_at = now
    sx, sy = self._sensor_at(x, y, yaw_deg)
    self.map.add_scan(sx, sy, yaw_deg, self._ranges, self._fov, self._range_max, now)
    people = []
    for dist, bearing in self._people(scene):
      ang = math.radians(yaw_deg + bearing)
      people.append(Person(sx + dist * math.cos(ang), sy + dist * math.sin(ang), dist, bearing, now))
    if self.mode == "seek" and self._first_look:
      if now - self._started <= self.cfg.seek_settle_s:
        self._bystanders.extend((p.x, p.y) for p in people)
      stayed = [p for p in people if self._is_bystander(p)]
      if stayed:
        self._stayed = stayed[0]
      people = [p for p in people if not self._is_bystander(p)]
    if not people:
      self._person_hits = 0
      return
    self._person = people[0]
    self._person_hits += 1

  def _is_bystander(self, person: Person) -> bool:
    reach = self.cfg.seek_bystander_m
    return any(math.hypot(person.x - bx, person.y - by) < reach for bx, by in self._bystanders)

  def _sensor_at(self, x: float, y: float, yaw_deg: float) -> tuple[float, float]:
    """Where camera and distance sensor are when the robot is at (x, y) facing ``yaw_deg``."""
    ang = math.radians(yaw_deg)
    s = self.cfg.sensor_forward_m
    return x + s * math.cos(ang), y + s * math.sin(ang)

  def ingest_tof(self, scan: dict[str, Any], x: float, y: float, yaw_deg: float, now: float) -> None:
    """What the distance sensor sees, taken at pose (x, y, yaw_deg).

    ``ranges``: nearest obstacle per bearing over ``fov_deg`` (None = none or
    not looked at), ``ahead_m``: nearest thing in the robot's own path,
    ``cliff_m``: where the floor ends (a step down), both None when there is
    none. Its obstacles go into the memory at once, between two camera scenes.
    """
    def _dist(value: Any) -> Optional[float]:
      return float(value) if isinstance(value, (int, float)) and value >= 0 else None

    self._tof_at = now
    self._tof_ahead = _dist(scan.get("ahead_m"))
    self._tof_cliff = _dist(scan.get("cliff_m"))
    ranges = scan.get("ranges")
    if isinstance(ranges, list) and ranges:
      covered = scan.get("covered")
      sx, sy = self._sensor_at(x, y, yaw_deg)
      self.map.add_tof(
        sx,
        sy,
        yaw_deg,
        [_dist(r) for r in ranges],
        [bool(c) for c in covered] if isinstance(covered, list) else [],
        float(scan.get("fov_deg") or 75.0),
        now,
      )

  def _tof_ahead_now(self, now: float) -> Optional[float]:
    """Nearest thing the distance sensor has in the robot's path, None when clear or no fresh data."""
    if now - self._tof_at > self.cfg.tof_stale_s:
      return None
    return self._tof_ahead

  def _people(self, scene: dict[str, Any]) -> list[tuple[float, float]]:
    """(distance, bearing) of everybody in the picture, nearest first."""
    found: list[tuple[float, float]] = []
    for obj in scene.get("objects") or []:
      if not isinstance(obj, dict) or str(obj.get("label") or "").lower() != "person":
        continue
      conf = obj.get("conf")
      if isinstance(conf, (int, float)) and conf < self.cfg.person_conf:
        continue
      try:
        dist = float(obj.get("dist_m"))
      except (TypeError, ValueError):
        continue
      if not 0.1 < dist < 8.0:
        continue
      bearing = obj.get("bearing_deg")
      if not isinstance(bearing, (int, float)):
        cx = obj.get("cx")
        bearing = -float(cx) * self._fov / 2.0 if isinstance(cx, (int, float)) else 0.0
      found.append((dist, float(bearing)))
    return sorted(found)

  def ingest_odo(self, sample: dict[str, Any], yaw_deg: float, now: float) -> None:
    self.stuck.ingest(sample, yaw_deg, now)

  def note_stall(self) -> None:
    self.stuck.note_stall()

  def note_voice(self, bearing_rel_deg: float, yaw_deg: float, now: float) -> None:
    """A voice was heard ``bearing_rel_deg`` to the left of straight ahead."""
    self._voice = (wrap_deg(yaw_deg + bearing_rel_deg), now)

  # ------------------------------------------------------------------ helpers

  def _begin_spin(self, degrees: float, direction: int) -> None:
    self._spin_left = abs(degrees)
    self._spin_dir = 1 if direction >= 0 else -1

  def _person_fresh(self, now: float, max_age: float = 0.35) -> Optional[Person]:
    p = self._person
    return p if p is not None and now - p.seen_at <= max_age else None

  def _ahead_m(self) -> Optional[float]:
    """Range straight ahead from the scene alone (median of the middle bins), None when clear."""
    n = len(self._ranges)
    if n < 5:
      return None
    mid = [r for r in self._ranges[n // 2 - 2 : n // 2 + 3] if r is not None]
    if len(mid) < 3:
      return None
    mid.sort()
    return mid[len(mid) // 2]

  def _visit_penalty(self, x: float, y: float, yaw_deg: float, heading: float, now: float) -> float:
    ang = math.radians(yaw_deg + heading)
    c = self.cfg.visited_cell_m
    key = (int(math.floor((x + 1.0 * math.cos(ang)) / c)), int(math.floor((y + 1.0 * math.sin(ang)) / c)))
    seen = self._visited.get(key)
    if seen is None:
      return 0.0
    return max(0.0, 1.0 - (now - seen) / 90.0)

  def _steer(
    self,
    x: float,
    y: float,
    yaw_deg: float,
    now: float,
    *,
    goal_rel: float,
    v_des: float,
    need_m: Optional[float] = None,
    explore: bool = False,
    reason: str = "go",
    ignore: Optional[tuple[float, float]] = None,
  ) -> NavCommand:
    """Head for ``goal_rel`` (degrees left of straight ahead) around what is in the way.

    ``ignore``: (distance, bearing) of the person being approached; the camera
    sees their legs as an obstacle, and they must not block the way to them.
    """
    cfg = self.cfg
    pts = self.map.points_robot_frame(x, y, yaw_deg)
    if ignore is not None and len(pts):
      ang = math.radians(ignore[1])
      px, py = ignore[0] * math.cos(ang), ignore[0] * math.sin(ang)
      pts = pts[np.hypot(pts[:, 0] - px, pts[:, 1] - py) > 0.5]
    half = cfg.radius_m + cfg.margin_m
    clear = corridor_clearance(pts, self.HEADINGS, half, 3.0)
    need = cfg.lookahead_m if need_m is None else max(cfg.stop_m, min(cfg.lookahead_m, need_m))
    cost = np.abs(self.HEADINGS - goal_rel) + 0.5 * np.abs(self.HEADINGS - self._last_choice)
    cost = cost - (cfg.explore_open_weight if explore else cfg.open_weight) * np.minimum(clear, 2.0)
    if explore:
      cost = cost + np.array(
        [45.0 * self._visit_penalty(x, y, yaw_deg, float(h), now) for h in self.HEADINGS], dtype=np.float32
      )
    free = clear >= need
    if not free.any():
      # A tight spot: accept a shorter clear stretch and creep.
      free = clear >= max(cfg.stop_m + 0.10, 0.6 * need)
    if free.any():
      choice = float(self.HEADINGS[np.where(free, cost, np.inf).argmin()])
      self._blocked_since = None
    else:
      # Nothing free in front: turn on the spot toward the most open side all round.
      if self._blocked_since is None:
        self._blocked_since = now
      wide = corridor_clearance(pts, self.WIDE, half, 3.0)
      wide_cost = -wide * 30.0 + 0.2 * np.abs(self.WIDE - self._last_choice) + 0.05 * np.abs(self.WIDE - goal_rel)
      choice = float(self.WIDE[wide_cost.argmin()])
      self._last_choice = choice
      if abs(choice) < 8.0:
        return NavCommand(0.0, 0.0, "blocked")  # the most open side is this one, and it is not open
      w = math.copysign(min(cfg.pivot_dps, max(18.0, cfg.turn_gain * abs(choice))), choice)
      return NavCommand(0.0, w, "blocked")
    self._last_choice = choice
    ahead = float(clear[len(self.HEADINGS) // 2])
    w = max(-cfg.max_turn_dps, min(cfg.max_turn_dps, cfg.turn_gain * choice))
    if abs(choice) > cfg.pivot_deg or ahead < cfg.stop_m:
      if abs(choice) < 4.0:
        return NavCommand(0.0, 0.0, "wait")  # goal straight ahead and no room: stand
      return NavCommand(0.0, math.copysign(min(cfg.pivot_dps, max(abs(w), 18.0)), choice), "turn")
    # Speed goes by the room where the robot is heading (it is already turning
    # that way), not by what it is steering away from; what is straight ahead
    # only has to leave room to stop. Going by straight ahead alone, the robot
    # crept at a third of its speed past every chair leg.
    go = float(clear[int(np.abs(self.HEADINGS - choice).argmin())])
    reach = max(ahead, min(go, ahead + 0.6))
    room = max(0.0, min(1.0, (reach - cfg.stop_m) / max(0.05, cfg.slow_m - cfg.stop_m)))
    v = v_des * max(0.3, room) * max(0.35, 1.0 - cfg.turn_slowdown * abs(choice) / cfg.pivot_deg)
    v = min(v, 0.03 + 2.0 * (ahead - cfg.stop_m))
    return NavCommand(v, w, reason if abs(choice - goal_rel) < 12.0 else "avoid")

  # ------------------------------------------------------------------ stuck

  def _note_pose(self, x: float, y: float, yaw_deg: float, now: float) -> None:
    if self._last_yaw is not None:
      self._yaw_unwrapped += wrap_deg(yaw_deg - self._last_yaw)
    self._last_yaw = yaw_deg
    self._track.append((now, x, y, self._yaw_unwrapped))
    while self._track and now - self._track[0][0] > self.cfg.stuck_dither_s + 1.0:
      self._track.popleft()
    c = self.cfg.visited_cell_m
    self._visited[(int(math.floor(x / c)), int(math.floor(y / c)))] = now

  def _slipping(self, x: float, y: float, yaw_deg: float, cmd: NavCommand) -> bool:
    """Wheels turn, yet what is straight ahead does not come closer."""
    ahead = self._ahead_m()
    person_about = self._person is not None and self._scene_at - self._person.seen_at < 3.0
    if cmd.v_mps < 0.08 or ahead is None or ahead > 3.0 or abs(cmd.w_dps) > 15.0 or person_about:
      # People walk away as the robot comes: that is not slipping.
      self._slip_ref = None
      self._slip_strikes = 0
      return False
    ref = self._slip_ref
    if ref is None or abs(wrap_deg(yaw_deg - ref[2])) > 10.0:
      self._slip_ref = (x, y, yaw_deg, ahead)
      return False
    rolled = math.hypot(x - ref[0], y - ref[1])
    if rolled < self.cfg.stuck_slip_m:
      return False
    closer = ref[3] - ahead
    self._slip_ref = (x, y, yaw_deg, ahead)
    self._slip_strikes = self._slip_strikes + 1 if closer < 0.3 * rolled else 0
    return self._slip_strikes >= 2

  def _dithering(self, x: float, y: float, now: float) -> bool:
    """Wanted to move for a while and is still on the same spot, facing much the same way."""
    cfg = self.cfg
    if now - self._wanted_motion_at < cfg.stuck_dither_s or not self._track:
      return False
    if now - self._track[0][0] < cfg.stuck_dither_s * 0.9:
      return False
    far = max(math.hypot(px - x, py - y) for _t, px, py, _yw in self._track)
    yaws = [yw for _t, _px, _py, yw in self._track]
    return far < cfg.stuck_dither_m and max(yaws) - min(yaws) < 200.0

  def _begin_escape(self, why: str, x: float, y: float, yaw_deg: float, now: float, *, was_reversing: bool) -> Optional[NavCommand]:
    cfg = self.cfg
    self._escapes = [e for e in self._escapes if now - e[0] <= cfg.escape_forget_s]
    self._escapes.append((now, x, y))
    if len(self._escapes) > cfg.escape_max:
      return NavCommand(0.0, 0.0, "stuck", "stuck_giveup")
    if not was_reversing and why != "turn":
      # Whatever held the robot is right in front of it: remember that for a while.
      for off in (-35.0, -17.0, 0.0, 17.0, 35.0):
        ang = math.radians(yaw_deg + off)
        d = cfg.radius_m + 0.12
        self.map.mark(x + d * math.cos(ang), y + d * math.sin(ang), now, life_s=cfg.escape_mark_s, sticky=True)
    # Turn to the most open side, away from where it was heading; alternate when it repeats.
    pts = self.map.points_robot_frame(x, y, yaw_deg)
    wide = corridor_clearance(pts, self.WIDE, cfg.radius_m + cfg.margin_m, 3.0)
    away = np.abs(self.WIDE) >= cfg.escape_turn_deg - 1.0
    score = np.where(away, wide * 30.0 - 0.1 * np.abs(self.WIDE) + 12.0 * np.sign(self.WIDE) * self._escape_side, -np.inf)
    turn = float(self.WIDE[score.argmax()])
    self._escape_side = -self._escape_side if len(self._escapes) > 1 else self._escape_side
    self._escape = _Escape(
      phase="stop",
      until=now + 0.3,
      start_x=x,
      start_y=y,
      start_yaw=yaw_deg,
      turn_to=wrap_deg(yaw_deg + turn),
      forward=was_reversing,
      why=why,
    )
    self.stuck.reset()
    self._slip_ref = None
    self._track.clear()
    self._wanted_motion_at = now
    return None

  def _run_escape(self, x: float, y: float, yaw_deg: float, now: float) -> NavCommand:
    cfg = self.cfg
    esc = self._escape
    assert esc is not None
    held = self.stuck.check(now)
    if esc.phase == "stop":
      if now < esc.until:
        return NavCommand(0.0, 0.0, "unstick")
      if esc.why in ("dither", "boxed"):
        # Not held by anything: turn to where there is room instead of backing into what nothing sees.
        esc.phase = "turn"
        esc.until = now + 6.0
      else:
        esc.phase = "back"
        esc.until = now + cfg.escape_back_m * (1 + len(self._escapes)) / cfg.reverse_mps + 1.0
      self.stuck.reset()
    if esc.phase == "back":
      want = cfg.escape_back_m * min(3, len(self._escapes))
      gone = math.hypot(x - esc.start_x, y - esc.start_y)
      if gone >= want or now >= esc.until or held in ("wheels", "stall", "push"):
        esc.phase = "turn"
        esc.until = now + 6.0
        self.stuck.reset()
        held = None
      else:
        v = cfg.reverse_mps if esc.forward else -cfg.reverse_mps
        return NavCommand(v, 0.0, "unstick")
    if esc.phase == "turn":
      err = wrap_deg(esc.turn_to - yaw_deg)
      if abs(err) <= 8.0 or now >= esc.until:
        self._escape = None
        self._last_choice = 0.0
        self._wanted_motion_at = now
        return NavCommand(0.0, 0.0, "unstick")
      if held == "turn":
        # The body is caught when turning this way: back off in an arc the other way.
        esc.phase = "arc"
        esc.until = now + 1.6
        esc.turn_to = wrap_deg(yaw_deg - math.copysign(cfg.escape_turn_deg, err))
        self.stuck.reset()
      else:
        return NavCommand(0.0, math.copysign(min(cfg.pivot_dps + 10.0, max(20.0, cfg.turn_gain * abs(err))), err), "unstick")
    if esc.phase == "arc":
      err = wrap_deg(esc.turn_to - yaw_deg)
      if now >= esc.until or abs(err) <= 10.0:
        self._escape = None
        self._wanted_motion_at = now
        return NavCommand(0.0, 0.0, "unstick")
      return NavCommand(-cfg.reverse_mps, math.copysign(35.0, err), "unstick")
    return NavCommand(0.0, 0.0, "unstick")

  # ------------------------------------------------------------------ behaviours

  def _roam(self, x: float, y: float, yaw: float, now: float) -> NavCommand:
    return self._steer(x, y, yaw, now, goal_rel=0.0, v_des=self.cfg.cruise_mps, explore=True, reason="roam")

  def _approach(self, person: Person, x: float, y: float, yaw: float, now: float, *, stop_m: float) -> NavCommand:
    """Keep a visible person centred and ``stop_m`` away."""
    cfg = self.cfg
    gap = person.dist_m - stop_m
    # Start rolling only when they are clearly further than wanted, stop when
    # near enough: the measured distance wobbles by a few centimetres.
    if gap <= 0.05:
      self._closing = False
    elif gap >= cfg.follow_restart_m:
      self._closing = True
    if not self._closing:
      if abs(person.bearing_deg) <= cfg.follow_center_deg:
        return NavCommand(0.0, 0.0, "close")
      w = max(-cfg.spin_dps, min(cfg.spin_dps, cfg.turn_gain * person.bearing_deg))
      return NavCommand(0.0, w, "close")
    v_des = min(cfg.follow_max_mps, max(0.08, cfg.follow_gain * gap))
    return self._steer(
      x,
      y,
      yaw,
      now,
      goal_rel=person.bearing_deg,
      v_des=v_des,
      need_m=person.dist_m - 0.35,
      reason="approach",
      ignore=(person.dist_m, person.bearing_deg),
    )

  def _follow(self, x: float, y: float, yaw: float, now: float) -> NavCommand:
    cfg = self.cfg
    person = self._person_fresh(now)
    if person is not None:
      self._lost_phase = ""
      self._lost_from = None
      self._spin_left = 0.0
      return self._approach(person, x, y, yaw, now, stop_m=cfg.follow_stop_m)
    last = self._person
    if self._lost_phase == "":
      self._lost_phase = "wait" if last is not None else "look"
      self._lost_at = now
      if last is None:
        self._begin_spin(400.0, 1)
    if self._voice is not None and now - self._voice[1] < 1.0:
      # They called: that is where to look.
      err = wrap_deg(self._voice[0] - yaw)
      self._begin_spin(abs(err) + 30.0, 1 if err >= 0 else -1)
      self._voice = None
      self._lost_phase = "look"
      self._lost_at = now
    rel = dist = 0.0
    if last is not None:
      dx, dy = last.x - x, last.y - y
      dist = math.hypot(dx, dy)
      rel = wrap_deg(math.degrees(math.atan2(dy, dx)) - yaw)
    if self._lost_phase == "wait":
      # A missing box for a moment is the detector, or the person stepping aside: face where they were.
      if now - self._lost_at <= cfg.follow_lost_s:
        if abs(rel) <= cfg.follow_center_deg:
          return NavCommand(0.0, 0.0, "wait")
        return NavCommand(0.0, max(-cfg.spin_dps, min(cfg.spin_dps, cfg.turn_gain * rel)), "wait")
      self._lost_phase = "chase"
      self._lost_at = now
    if self._lost_phase == "chase":
      # Out of sight: go to where they were (round the corner, behind the sofa).
      if dist > 0.5 and now - self._lost_at <= cfg.follow_chase_s:
        cmd = self._steer(x, y, yaw, now, goal_rel=rel, v_des=cfg.cruise_mps, need_m=dist, reason="chase")
        if cmd.reason != "blocked":
          return cmd
      self._lost_phase = "look"
      self._lost_at = now
      self._begin_spin(400.0, 1 if (last is None or last.bearing_deg >= 0) else -1)
    if self._lost_phase == "look":
      if self._spin_left > 0.0:
        return NavCommand(0.0, self._spin_dir * cfg.spin_dps, "search")
      if self._lost_from is not None:
        return NavCommand(0.0, 0.0, "lost", "nofollow")
      self._lost_phase = "wander"
      self._lost_at = now
      self._lost_from = (x, y)
    # Looked all round and saw nobody: move on a little and look once more.
    gone = math.hypot(x - self._lost_from[0], y - self._lost_from[1]) if self._lost_from else 0.0
    if gone >= 1.5 or now - self._lost_at >= 10.0:
      self._lost_phase = "look"
      self._begin_spin(400.0, self._spin_dir)
      return NavCommand(0.0, self._spin_dir * cfg.spin_dps, "search")
    return self._steer(x, y, yaw, now, goal_rel=0.0, v_des=cfg.cruise_mps, explore=True, reason="search")

  def _seek(self, x: float, y: float, yaw: float, now: float) -> NavCommand:
    cfg = self.cfg
    if now - self._started >= cfg.seek_giveup_s:
      return NavCommand(0.0, 0.0, "giveup", "giveup")
    if self._first_look:
      if now - self._started <= cfg.seek_settle_s:
        return NavCommand(0.0, 0.0, "look")  # who is standing there?
      if self._spin_left <= 0.0:
        # Nobody else turned up all the way round: whoever stayed where they were is found after all.
        self._first_look = False
        self._bystanders = []
        if self._person_fresh(now) is None and self._stayed is not None and now - self._stayed.seen_at <= 0.35:
          self._person = self._stayed
          self._person_hits = 2
    person = self._person_fresh(now)
    if person is not None and self._person_hits >= 2:
      if person.dist_m <= cfg.found_m:
        return NavCommand(0.0, 0.0, "found", "found")
      cmd = self._approach(person, x, y, yaw, now, stop_m=cfg.found_m - 0.3)
      if cmd.reason in ("blocked", "turn", "wait") and self._blocked_since is not None:
        if now - self._blocked_since >= cfg.seek_blocked_found_s:
          return NavCommand(0.0, 0.0, "found", "found")  # in plain sight, out of reach
      return cmd
    if self._phase == "look":
      if self._spin_left > 0.0:
        return NavCommand(0.0, self._spin_dir * cfg.spin_dps, "look")
      self._look_spots.append((x, y))
      self._phase = "go"
      self._phase_at = now
      self._leg_from = (x, y)
    leg = math.hypot(x - self._leg_from[0], y - self._leg_from[1]) if self._leg_from else 0.0
    new_place = all(math.hypot(x - sx, y - sy) >= 1.0 for sx, sy in self._look_spots)
    if (leg >= cfg.seek_leg_m and new_place) or now - self._phase_at >= cfg.seek_leg_s:
      self._phase = "look"
      self._phase_at = now
      self._begin_spin(360.0, self._spin_dir)
      return NavCommand(0.0, self._spin_dir * cfg.spin_dps, "look")
    return self._steer(x, y, yaw, now, goal_rel=0.0, v_des=cfg.cruise_mps, explore=True, reason="search")

  def _join(self, x: float, y: float, yaw: float, now: float) -> NavCommand:
    cfg = self.cfg
    if self._join_from is None:
      self._join_from = (x, y)
    person = self._person_fresh(now)
    if person is not None:
      if person.dist_m <= cfg.join_stop_m + 0.15 and abs(person.bearing_deg) <= 2.0 * cfg.follow_center_deg:
        return NavCommand(0.0, 0.0, "arrived", "arrived")
      return self._approach(person, x, y, yaw, now, stop_m=cfg.join_stop_m)
    gone = math.hypot(x - self._join_from[0], y - self._join_from[1])
    if self._voice is None or gone >= cfg.join_max_m or now - self._started >= cfg.join_max_s:
      return NavCommand(0.0, 0.0, "arrived", "arrived")
    rel = wrap_deg(self._voice[0] - yaw)
    cmd = self._steer(x, y, yaw, now, goal_rel=rel, v_des=cfg.cruise_mps, reason="join")
    if cmd.reason == "blocked" and self._blocked_since is not None and now - self._blocked_since > 3.0:
      return NavCommand(0.0, 0.0, "arrived", "arrived")
    return cmd

  # ------------------------------------------------------------------ main step

  def step(self, x: float, y: float, yaw_deg: float, now: float, *, hold: bool = False) -> NavCommand:
    """Speed and turn rate for the next tenth of a second."""
    cfg = self.cfg
    self._note_pose(x, y, yaw_deg, now)
    if self.mode == "idle":
      return NavCommand()
    if hold:
      self.stuck.reset()
      self._slip_ref = None
      self._wanted_motion_at = now
      return NavCommand(0.0, 0.0, "listen")
    if now - self._scene_at > cfg.scene_stale_s:
      self._wanted_motion_at = now
      return NavCommand(0.0, 0.0, "blind")

    if self._escape is not None:
      return self._run_escape(x, y, yaw_deg, now)

    if self._spin_left > 0.0 and len(self._track) >= 2:
      self._spin_left -= abs(self._track[-1][3] - self._track[-2][3])

    if self.mode == "follow":
      cmd = self._follow(x, y, yaw_deg, now)
    elif self.mode == "seek":
      cmd = self._seek(x, y, yaw_deg, now)
    elif self.mode == "join":
      cmd = self._join(x, y, yaw_deg, now)
    else:
      cmd = self._roam(x, y, yaw_deg, now)
    if cmd.event is not None:
      return cmd

    moving = abs(cmd.v_mps) > 0.02 or abs(cmd.w_dps) > 5.0
    wants_ground = cmd.reason in ("roam", "search", "avoid", "blocked", "turn", "join", "chase", "approach") and self._spin_left <= 0.0
    if not wants_ground:
      self._wanted_motion_at = now
    why = self.stuck.check(now) if moving else None
    if why is None and self._slipping(x, y, yaw_deg, cmd):
      why = "slip"
    if why is None and wants_ground and self._dithering(x, y, now):
      why = "dither"
    if why is None and cmd.reason == "blocked" and self._blocked_since is not None and now - self._blocked_since > 5.0:
      why = "boxed"  # nothing free in front for five seconds: turn right away from it
      self._blocked_since = now
    if why is not None:
      gave_up = self._begin_escape(why, x, y, yaw_deg, now, was_reversing=cmd.v_mps < -0.02)
      if gave_up is not None:
        return gave_up
      return NavCommand(0.0, 0.0, "stuck:" + why)

    cmd = self._tof_guard(cmd, x, y, yaw_deg, now)

    # While rolling, the turn rate follows the steering gradually: a choice
    # that changes from one picture to the next must not jerk the wheels.
    # (Not coming out of a turn on the spot: carried over, the spin of a look
    # round took the robot past the person it had just seen.)
    rolling = abs(cmd.v_mps) > 0.02
    if rolling and self._was_rolling:
      w = self._w_out + 0.4 * (cmd.w_dps - self._w_out)
      cmd = NavCommand(cmd.v_mps, w, cmd.reason, cmd.event)
    self._w_out = cmd.w_dps
    self._was_rolling = rolling

    # The chassis turns less than asked while it rolls: ask for more.
    if abs(cmd.w_dps) > 1.0 and abs(cmd.v_mps) > 0.05:
      boost = 1.0 / max(0.45, self.stuck.turn_track_roll)
      w = max(-cfg.max_turn_dps * 1.6, min(cfg.max_turn_dps * 1.6, cmd.w_dps * boost))
      cmd = NavCommand(cmd.v_mps, w, cmd.reason, cmd.event)
    return cmd

  def _tof_guard(self, cmd: NavCommand, x: float, y: float, yaw_deg: float, now: float) -> NavCommand:
    """Never roll into what the distance sensor has right in front, whatever the memory says.

    The memory is built from pictures a quarter of a second old and from
    odometry; a foot put down in front of the robot, or a step down, is in
    the sensor's next frame.
    """
    cfg = self.cfg
    ahead = self._tof_ahead_now(now)
    if cmd.v_mps <= 0.0 or ahead is None or ahead > cfg.tof_stop_m:
      return cmd
    if cmd.reason in ("approach", "close") and self._person is not None and now - self._person.seen_at < 0.5:
      if abs(self._person.bearing_deg) < 20.0 and self._person.dist_m < ahead + 0.6:
        return NavCommand(0.0, cmd.w_dps, "close")  # the person being approached: near enough
    # Remember it where it is, so the steering goes round it from the next step on.
    ang = math.radians(yaw_deg)
    reach = cfg.sensor_forward_m + ahead
    for side in (-0.12, 0.0, 0.12):
      self.map.mark(
        x + reach * math.cos(ang) - side * math.sin(ang),
        y + reach * math.sin(ang) + side * math.cos(ang),
        now,
        life_s=cfg.low_memory_s,
        low=True,
      )
    w = max(-cfg.pivot_dps, min(cfg.pivot_dps, cmd.w_dps))
    if abs(w) < 18.0:
      pts = self.map.points_robot_frame(x, y, yaw_deg)
      sides = corridor_clearance(pts, np.array([50.0, -50.0], dtype=np.float32), cfg.radius_m + cfg.margin_m, 2.0)
      w = cfg.pivot_dps if sides[0] >= sides[1] else -cfg.pivot_dps
    return NavCommand(0.0, w, "blocked")

  def snapshot(self) -> dict[str, Any]:
    return {
      "hits": len(self.map),
      "escapes": len(self._escapes),
      "escaping": self._escape.phase if self._escape else None,
      "phase": self._phase,
      "turn_track": [round(self.stuck.turn_track_spot, 2), round(self.stuck.turn_track_roll, 2)],
      "person_m": None if self._person is None else round(self._person.dist_m, 2),
      "tof_ahead_m": self._tof_ahead,
      "tof_cliff_m": self._tof_cliff,
    }
