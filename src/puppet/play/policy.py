"""Pure scene → nudge policy for follow / seek (no MQTT, easy to test).

Person follow uses YOLO ``person`` in ``robot/nav/scene``. Obstacle checks
use ``closest_m`` and ``sectors``, but treat the tracked person as *not* an
obstacle (eyes marks people as no-go in the costmap).
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Optional

from puppet.play.explore import OccupancyMap
from puppet.play.stations import StationMemory, plan_station_search


@dataclass
class PlayConfig:
  follow_stop_m: float = 1.5
  obstacle_m: float = 0.8
  sector_block_m: float = 0.7
  person_margin_m: float = 0.2
  floor_block_pct: float = 0.12
  # Physical footprint for seek — stop this far from furniture (radius + margin).
  robot_radius_m: float = 0.35
  seek_clearance_m: float = 1.15
  forward_speed: int = 105
  forward_dur_ms: int = 500
  backward_speed: int = 105
  backward_dur_ms: int = 500
  turn_speed: int = 125
  seek_turn_speed: int = 125
  turn_dur_ms: int = 280
  search_turn_dur_ms: int = 500
  # A look-around step also covers at least this angle (the camera sees 62°).
  # With a slow turn speed the fixed pulse above is only ~20°, and a full look
  # took close to half a minute.
  search_turn_deg: int = 40
  search_turn_max_ms: int = 1200
  search_turn_ticks: int = 1
  search_forward_ticks: int = 12
  search_forward_dur_ms: int = 900
  lost_ticks_max: int = 2
  # A person standing right at the robot fills the frame and the detector drops
  # them now and then: wait this many frames before searching for them.
  close_lost_ticks_max: int = 4
  # Person no longer detected but something stands where they stood (legs fill
  # the picture): stay put this many frames (about 0.3 s each), then look for them.
  close_wait_ticks_max: int = 12
  # A person last seen further out than this (0 centre, 1 frame edge) walked out
  # of the picture; nearer the centre, a missing box is the detector flickering
  # or the person stepping behind something.
  follow_exit_cx: float = 0.55
  # Lost in the middle of the picture: roll up to this far toward where they
  # were before looking around (they went round a corner or behind furniture).
  follow_chase_m: float = 2.0
  # Something stands between the robot and the person: after this many turns
  # away that did not open a path, stay put facing them instead of turning
  # away and back for ever.
  follow_avoid_max: int = 3
  # Hide-and-seek search. "stations": full look round, roll to the widest
  # opening, look again (see stations.py). "wander": the earlier reactive search.
  seek_strategy: str = "stations"
  seek_stop_m: float = 0.9          # stop rolling when the range ahead falls below this
  seek_side_m: float = 0.5          # never roll with anything nearer than this in view
  seek_forward_max_ms: int = 1100
  seek_look_round_deg: int = 400    # a full look, with margin for an imprecise turn rate
  found_m: float = 2.0
  seek_giveup_ticks: int = 240
  seek_giveup_s: float = 180.0
  seek_map: bool = True
  forward_m_per_s: float = 0.30
  map_res_m: float = 0.1
  map_size_m: float = 12.0
  turn_ms_per_deg: int = 8
  follow_spin_deg: int = 360
  follow_recover_deg: int = 180
  seek_scan_deg: int = 180
  seek_look_deg: int = 100
  seek_face_deg: int = 45
  seek_station_m: float = 1.2
  seek_view_m: float = 2.6
  seek_open_m: float = 1.4
  doa_deadband_deg: float = 25.0
  camera_hfov_deg: float = 62.0
  follow_center_deadband: float = 0.18
  follow_turn_gain: float = 0.85
  follow_min_turn_ms: int = 100
  follow_use_doa: bool = True
  # 0 = mechanical (tests). YAML default ~0.25 = livelier wander; speeds stay as set on Eye.
  alive_jitter: float = 0.0
  unstick_after: int = 2
  # After this many reverses without escaping, commit to a U-turn toward the freer side.
  uturn_after: int = 3
  uturn_ticks: int = 2
  uturn_dur_ms: int = 900
  # Jittered pulses shorter than this feel like twitching instead of rolling.
  min_pulse_ms: int = 320


@dataclass
class PlayMemory:
  lost_ticks: int = 0
  search_dir: str = "turn_left"
  cycle_turn_n: int = 0
  cycle_fwd_n: int = 0
  stuck_ticks: int = 0
  last_stuck: str = ""
  wander_i: int = 0
  retreats: int = 0
  uturn_left: int = 0
  committed_dir: str = ""
  had_person: bool = False
  last_person_side: str = ""
  last_person_m: Optional[float] = None
  close_lost_ticks: int = 0
  close_wait_ticks: int = 0
  # Where in the frame the person should be now (-1 left edge .. +1 right edge).
  last_person_cx: Optional[float] = None
  chase_left_m: float = 0.0
  avoid_ticks: int = 0
  approach_from_m: Optional[float] = None  # person distance before the last approach roll
  approach_stalls: int = 0
  search_phase: str = ""
  spun_ms: int = 0
  last_roll_dir: str = ""
  face_target_ms: int = 0
  had_scan: bool = False
  chasing: bool = False
  stations: Any = field(default=None, repr=False)
  odo_yaw: Optional[float] = None
  explore: Any = field(default=None, repr=False)
  rng: Any = field(default=None, repr=False, compare=False)


@dataclass(frozen=True)
class DriveNudge:
  cmd: str
  speed: int = 0
  dur_ms: int = 0
  reason: str = ""
  person: Optional[dict[str, Any]] = field(default=None, compare=False)


def _finite_m(value: Any) -> Optional[float]:
  if value is None:
    return None
  try:
    dist = float(value)
  except (TypeError, ValueError):
    return None
  if dist != dist or dist < 0:  # NaN
    return None
  return dist


def _rng(mem: PlayMemory) -> random.Random:
  if mem.rng is None:
    mem.rng = random.Random()
  return mem.rng


def _dur(cfg: PlayConfig, base_ms: int, mem: PlayMemory) -> int:
  """Jitter pulse length, not wheel speed (Eye sliders stay in charge)."""
  base = max(80, int(base_ms))
  if cfg.alive_jitter <= 0:
    return base
  lo = max(0.55, 1.0 - cfg.alive_jitter)
  hi = 1.0 + min(0.55, cfg.alive_jitter)
  return max(max(80, cfg.min_pulse_ms), int(base * _rng(mem).uniform(lo, hi)))


def nearest_person(scene: dict[str, Any]) -> Optional[dict[str, Any]]:
  objects = scene.get("objects") or []
  if not isinstance(objects, list):
    return None
  people: list[tuple[float, dict[str, Any]]] = []
  for obj in objects:
    if not isinstance(obj, dict):
      continue
    if str(obj.get("label") or "").replace("_", " ").strip().lower() != "person":
      continue
    dist = _finite_m(obj.get("dist_m"))
    people.append((dist if dist is not None else 99.0, obj))
  if not people:
    return None
  people.sort(key=lambda item: item[0])
  return people[0][1]


def _freer_turn(
  sectors: dict[str, Any],
  mem: Optional[PlayMemory] = None,
  *,
  jitter: float = 0.0,
) -> str:
  left = _finite_m(sectors.get("left")) or 0.0
  right = _finite_m(sectors.get("right")) or 0.0
  if abs(left - right) < 0.25 and mem is not None and jitter > 0:
    return "turn_left" if _rng(mem).random() < 0.5 else "turn_right"
  return "turn_left" if left >= right else "turn_right"


def _blocked_ahead_of_person(
  *,
  person_m: Optional[float],
  closest_m: Optional[float],
  center_m: Optional[float],
  cfg: PlayConfig,
  floor_ahead_pct: Optional[float] = None,
) -> bool:
  """True when something other than the person sits in the path."""
  if closest_m is not None and closest_m < cfg.obstacle_m:
    if person_m is None or closest_m + cfg.person_margin_m < person_m:
      return True
  if center_m is not None and center_m < cfg.sector_block_m:
    if person_m is None or center_m + cfg.person_margin_m < person_m:
      return True
  if (
    floor_ahead_pct is not None
    and floor_ahead_pct < cfg.floor_block_pct
    and (person_m is None or person_m > cfg.follow_stop_m + 0.4)
  ):
    return True
  return False


def _clear_stuck(mem: PlayMemory) -> None:
  mem.stuck_ticks = 0
  mem.last_stuck = ""
  mem.retreats = 0
  mem.uturn_left = 0
  mem.committed_dir = ""


def _escaped(
  *,
  closest_m: Optional[float],
  floor_ahead_pct: Optional[float],
  cfg: PlayConfig,
) -> bool:
  """True when the view is open enough to leave a corner, not a 1 m twitch-gap."""
  far = closest_m is None or closest_m >= cfg.obstacle_m + 0.45
  open_floor = floor_ahead_pct is None or floor_ahead_pct >= 0.28
  return far and open_floor


def _still_trapped(
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  blocked: bool,
  closest_m: Optional[float],
  floor_ahead_pct: Optional[float],
) -> bool:
  if _escaped(
    closest_m=closest_m, floor_ahead_pct=floor_ahead_pct, cfg=cfg
  ):
    return False
  if mem.uturn_left > 0:
    return True
  if blocked:
    return True
  return False


def _commit_turn(
  mem: PlayMemory,
  sectors: dict[str, Any],
  *,
  jitter: float = 0.0,
) -> str:
  """Pick a side once and keep it until the corner is actually left."""
  if mem.committed_dir in ("turn_left", "turn_right"):
    mem.search_dir = mem.committed_dir
    return mem.search_dir
  mem.search_dir = _freer_turn(sectors, mem, jitter=jitter)
  mem.committed_dir = mem.search_dir
  return mem.search_dir


def _both_sides_tight(sectors: dict[str, Any], cfg: PlayConfig) -> bool:
  lim = max(cfg.sector_block_m, cfg.obstacle_m)
  left = _finite_m(sectors.get("left"))
  right = _finite_m(sectors.get("right"))
  # Missing range is unknown, not a wall — wood-floor NaNs used to reverse forever.
  return (left is not None and left < lim) and (right is not None and right < lim)


def _unstick(
  mem: PlayMemory,
  cfg: PlayConfig,
  sectors: dict[str, Any],
  *,
  person: Optional[dict[str, Any]] = None,
  closest_m: Optional[float] = None,
  turn_reason: str = "avoid",
) -> DriveNudge:
  """Simple recovery: reverse, then re-capture and re-plan on next tick."""
  del sectors, closest_m, turn_reason
  mem.stuck_ticks += 1
  mem.last_stuck = "back"
  mem.retreats += 1
  mem.uturn_left = 0
  mem.committed_dir = ""
  return DriveNudge(
    "backward",
    speed=cfg.backward_speed,
    dur_ms=_dur(cfg, cfg.backward_dur_ms, mem),
    reason="unstick",
    person=person,
  )


def _floor_pct(scene: dict[str, Any]) -> Optional[float]:
  value = scene.get("floor_ahead_pct")
  if isinstance(value, (int, float)):
    return float(value)
  return None


def _left_the_frame(mem: PlayMemory, cfg: PlayConfig) -> bool:
  """True when the person was last seen near a frame edge, so they walked out sideways."""
  if mem.last_person_side not in ("left", "right"):
    return False
  if mem.last_person_cx is None:
    return True  # no position, only "left"/"right": trust it
  return abs(mem.last_person_cx) >= cfg.follow_exit_cx


def plan_follow(
  scene: dict[str, Any],
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  heading_error_deg: Optional[float] = None,
) -> DriveNudge:
  person = nearest_person(scene)
  sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
  closest_m = _finite_m(scene.get("closest_m"))
  center_m = _finite_m(sectors.get("center"))

  if person is None:
    # Last seen within arm's reach and something is still that close: the
    # child has not left, the detector lost them. Turning now would spin away.
    if (
      mem.had_person
      and mem.last_person_m is not None
      and mem.last_person_m <= cfg.follow_stop_m
      and closest_m is not None
      and closest_m <= cfg.follow_stop_m
    ):
      mem.close_lost_ticks += 1
      if mem.close_lost_ticks <= max(0, cfg.close_lost_ticks_max):
        return DriveNudge("idle", reason="close")
    # Close legs often drop the box while the child is still in front.
    # If they walked off left/right, turn that way — do not stand still.
    exited = _left_the_frame(mem, cfg)
    if (
      mem.had_person
      and not exited
      and not mem.search_phase
      and mem.last_person_m is not None
      and mem.last_person_m <= cfg.follow_stop_m + 0.3
      and closest_m is not None
      # ...and something still stands about where they stood, not a sofa further off
      and closest_m <= min(cfg.follow_stop_m, mem.last_person_m + 0.3)
    ):
      # Not for ever: on the robot it stood like this for two minutes facing a
      # piece of furniture after the child had walked away.
      mem.close_wait_ticks += 1
      if mem.close_wait_ticks <= max(0, cfg.close_wait_ticks_max):
        return DriveNudge("idle", reason="close")
    return _plan_lost(
      scene,
      mem,
      cfg,
      heading_error_deg=heading_error_deg,
      use_doa=cfg.follow_use_doa,
    )

  mem.lost_ticks = 0
  mem.wander_i = 0
  mem.had_person = True
  mem.search_phase = ""
  mem.spun_ms = 0
  mem.close_lost_ticks = 0
  mem.close_wait_ticks = 0
  person_m = _finite_m(person.get("dist_m"))
  mem.last_person_m = person_m
  mem.chase_left_m = (
    min(cfg.follow_chase_m, max(0.0, person_m - 0.5 * cfg.follow_stop_m)) if person_m is not None else 0.0
  )
  raw_cx = person.get("cx")
  cx: Optional[float] = None
  if isinstance(raw_cx, (int, float)) and raw_cx == raw_cx:
    cx = max(-1.0, min(1.0, float(raw_cx)))

  bearing = str(person.get("bearing") or "center").lower()
  if cx is not None:
    if cx < -cfg.follow_center_deadband:
      bearing = "left"
    elif cx > cfg.follow_center_deadband:
      bearing = "right"
    else:
      bearing = "center"

  if bearing in ("left", "right"):
    mem.last_person_side = bearing
  elif not mem.last_person_side:
    mem.last_person_side = "center"
  mem.last_person_cx = cx
  _clear_stuck(mem)
  if bearing != "center":
    mem.approach_from_m = None

  # Close enough: stay put, but keep facing a person who is off to one side
  # (otherwise they slip out of the frame and the search starts turning).
  if person_m is not None and person_m <= cfg.follow_stop_m and bearing == "center":
    return DriveNudge("idle", reason="close", person=person)

  if bearing in ("left", "right"):
    if cx is not None:
      turn_deg = abs(cx) * (cfg.camera_hfov_deg * 0.5) * cfg.follow_turn_gain
      raw_ms = int(round(turn_deg * max(1, int(cfg.turn_ms_per_deg))))
      max_ms = max(int(cfg.turn_dur_ms), 360)
      dur_ms = max(int(cfg.follow_min_turn_ms), min(max_ms, raw_ms))
      # After this turn the person should sit this much nearer the centre.
      turned = dur_ms / max(1, int(cfg.turn_ms_per_deg)) / (cfg.camera_hfov_deg * 0.5)
      mem.last_person_cx = (1 if cx > 0 else -1) * max(0.0, abs(cx) - turned)
    else:
      dur_ms = _dur(cfg, cfg.turn_dur_ms, mem)
    return DriveNudge(
      "turn_left" if bearing == "left" else "turn_right",
      speed=cfg.turn_speed,
      dur_ms=dur_ms,
      reason="turn_to_person",
      person=person,
    )

  if person_m is not None and person_m <= cfg.follow_stop_m:
    return DriveNudge("idle", reason="close", person=person)

  if _blocked_ahead_of_person(
    person_m=person_m,
    closest_m=closest_m,
    center_m=center_m,
    cfg=cfg,
    floor_ahead_pct=_floor_pct(scene),
  ):
    mem.avoid_ticks += 1
    if _both_sides_tight(sectors, cfg) or mem.avoid_ticks > max(0, cfg.follow_avoid_max):
      return DriveNudge("idle", reason="blocked", person=person)
    avoid_dir = _freer_turn(sectors, mem)
    return DriveNudge(
      avoid_dir,
      speed=cfg.turn_speed,
      dur_ms=max(140, int(cfg.turn_dur_ms)),
      reason="avoid",
      person=person,
    )

  mem.avoid_ticks = 0
  # Rolling toward them but not getting nearer: the wheels are held by something
  # the camera does not see. Stop pushing; they are in plain sight anyway.
  if mem.approach_from_m is not None and person_m is not None:
    mem.approach_stalls = mem.approach_stalls + 1 if person_m > mem.approach_from_m - 0.03 else 0
  if mem.approach_stalls >= 4:
    mem.approach_stalls = 0
    mem.approach_from_m = None
    return DriveNudge("idle", reason="blocked", person=person)
  mem.approach_from_m = person_m
  fwd_ms = _dur(cfg, cfg.forward_dur_ms, mem)
  if person_m is not None and person_m < cfg.follow_stop_m + 0.8:
    frac = max(0.35, min(1.0, (person_m - cfg.follow_stop_m) / 0.8))
    fwd_ms = max(180, int(round(cfg.forward_dur_ms * frac)))

  return DriveNudge(
    "forward",
    speed=cfg.forward_speed,
    dur_ms=fwd_ms,
    reason="approach",
    person=person,
  )


def _search_step_ms(cfg: PlayConfig) -> int:
  """Duration of one look-around turn."""
  by_angle = int(cfg.search_turn_deg) * max(1, int(cfg.turn_ms_per_deg))
  return max(80, min(max(int(cfg.search_turn_dur_ms), by_angle), int(cfg.search_turn_max_ms)))


def _spin_target_ms(cfg: PlayConfig, deg: int) -> int:
  return max(1, int(deg) * max(1, int(cfg.turn_ms_per_deg)))


def _begin_follow_search(
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  heading_error_deg: Optional[float] = None,
  use_doa: bool = False,
) -> None:
  if mem.search_phase:
    return
  if mem.had_person and mem.last_person_side in ("left", "right"):
    mem.search_phase = "recover"
    mem.search_dir = "turn_left" if mem.last_person_side == "left" else "turn_right"
  else:
    mem.search_phase = "spin"
    if (
      use_doa
      and heading_error_deg is not None
      and abs(heading_error_deg) >= cfg.doa_deadband_deg
    ):
      mem.search_dir = "turn_right" if heading_error_deg > 0 else "turn_left"
    elif mem.search_dir not in ("turn_left", "turn_right"):
      mem.search_dir = "turn_left"
  mem.spun_ms = 0
  _clear_stuck(mem)


def _plan_lost(
  scene: dict[str, Any],
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  heading_error_deg: Optional[float],
  use_doa: bool = False,
) -> DriveNudge:
  """No YOLO person: spin in place until someone appears, then give up.

  Start / no last side: one full turn (biased toward voice DoA in follow mode).
  Person walked off left/right: keep turning that way until they are back or
  180°, then the same full-turn look.
  """
  exited = _left_the_frame(mem, cfg)
  voice_points_elsewhere = (
    not mem.had_person
    and use_doa
    and heading_error_deg is not None
    and abs(heading_error_deg) >= cfg.doa_deadband_deg
  )
  if not exited and not mem.search_phase and not voice_points_elsewhere:
    # In the middle of the picture a moment ago (or the game has just begun and
    # the child stands in front): first wait out a detector flicker, then roll
    # toward where they were (round the corner they took).
    mem.lost_ticks += 1
    if mem.lost_ticks <= max(0, cfg.lost_ticks_max):
      return DriveNudge("idle", reason="lost")
    if mem.had_person and mem.chase_left_m > 0.3:
      sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
      if _blocked_ahead_of_person(
        person_m=None,
        closest_m=_finite_m(scene.get("closest_m")),
        center_m=_finite_m(sectors.get("center")),
        cfg=cfg,
        floor_ahead_pct=_floor_pct(scene),
      ):
        mem.chase_left_m = 0.0
      else:
        dur = max(180, int(cfg.forward_dur_ms))
        mem.chase_left_m -= max(0.15, float(cfg.forward_m_per_s)) * dur / 1000.0
        return DriveNudge("forward", speed=cfg.forward_speed, dur_ms=dur, reason="chase")
  _begin_follow_search(mem, cfg, heading_error_deg=heading_error_deg, use_doa=use_doa)
  recover_ms = _spin_target_ms(cfg, cfg.follow_recover_deg)
  spin_ms = _spin_target_ms(cfg, cfg.follow_spin_deg)
  if mem.search_phase == "recover" and mem.spun_ms >= recover_ms:
    mem.search_phase = "spin"
    mem.spun_ms = 0
  if mem.search_phase == "spin" and mem.spun_ms >= spin_ms:
    return DriveNudge("idle", reason="nofollow")
  target_ms = recover_ms if mem.search_phase == "recover" else spin_ms
  remaining = max(80, target_ms - mem.spun_ms)
  dur = min(_search_step_ms(cfg), remaining)
  mem.spun_ms += dur
  return DriveNudge(
    mem.search_dir,
    speed=cfg.turn_speed,
    dur_ms=dur,
    reason="recover" if mem.search_phase == "recover" else "scan",
  )


def _seek_clearance_m(cfg: PlayConfig) -> float:
  """Stop this far from furniture while seeking (body + bumper margin)."""
  return max(
    float(cfg.seek_clearance_m),
    float(cfg.robot_radius_m) + 0.75,
    float(cfg.obstacle_m),
  )


def _seek_path_blocked(
  *,
  closest_m: Optional[float],
  center_m: Optional[float],
  floor_ahead_pct: Optional[float],
  cfg: PlayConfig,
) -> bool:
  clear = _seek_clearance_m(cfg)
  if closest_m is not None and closest_m < clear:
    return True
  if center_m is not None and center_m < clear * 0.9:
    return True
  if floor_ahead_pct is not None and floor_ahead_pct < max(cfg.floor_block_pct, 0.18):
    return True
  return False


def _furniture_closes_view(
  sectors: dict[str, Any],
  *,
  closest_m: Optional[float],
  floor_ahead_pct: Optional[float],
  cfg: PlayConfig,
) -> bool:
  """True when furniture pinches the view — no need to drive deeper."""
  clear = _seek_clearance_m(cfg)
  center = _finite_m(sectors.get("center"))
  left = _finite_m(sectors.get("left"))
  right = _finite_m(sectors.get("right"))
  if floor_ahead_pct is not None and floor_ahead_pct < 0.20:
    # Floor dying only counts when something is also mid-range (furniture pinch).
    if closest_m is not None and closest_m < float(cfg.seek_view_m):
      return True
  if closest_m is not None and clear <= closest_m < cfg.seek_view_m * 0.85:
    if left is not None and right is not None and left < clear + 0.25 and right < clear + 0.25:
      return True
  if center is not None and center < cfg.seek_view_m:
    side_lim = clear + 0.35
    left_tight = left is not None and left < side_lim
    right_tight = right is not None and right < side_lim
    if left_tight and right_tight:
      return True
  return False


def _sector_is_opening(dist_m: Optional[float], cfg: PlayConfig) -> bool:
  if dist_m is None:
    return True
  return dist_m >= max(cfg.seek_open_m, _seek_clearance_m(cfg) + 0.15)


def _pick_seek_opening(
  mem: PlayMemory,
  sectors: dict[str, Any],
  cfg: PlayConfig,
) -> tuple[str, int, bool]:
  """Prefer left/right room openings alternately; small face turns, not 90° spins."""
  left_m = _finite_m(sectors.get("left"))
  right_m = _finite_m(sectors.get("right"))
  center_m = _finite_m(sectors.get("center"))
  left_open = _sector_is_opening(left_m, cfg)
  right_open = _sector_is_opening(right_m, cfg)
  center_open = _sector_is_opening(center_m, cfg)

  prefer_other = mem.last_roll_dir in ("turn_left", "turn_right")
  if left_open and right_open:
    if prefer_other:
      direction = "turn_right" if mem.last_roll_dir == "turn_left" else "turn_left"
    else:
      direction = "turn_left" if (left_m or 0) >= (right_m or 0) else "turn_right"
  elif left_open:
    direction = "turn_left"
  elif right_open:
    direction = "turn_right"
  elif center_open:
    # Corridor ahead — roll with almost no face turn.
    return mem.search_dir if mem.search_dir in ("turn_left", "turn_right") else "turn_left", 80, True
  else:
    direction = _seek_next_dir(mem, sectors, cfg)

  face_deg = max(0, int(cfg.seek_face_deg))
  if face_deg <= 0:
    return direction, 80, True
  return direction, _spin_target_ms(cfg, face_deg), False


def _seek_roll_enough(mem: PlayMemory, cfg: PlayConfig) -> bool:
  """Stop shallow: camera already sees far, no need to drive deep into an opening."""
  pulses = max(0, int(mem.wander_i))
  if pulses <= 0:
    return False
  approx_m = pulses * (max(200, int(cfg.search_forward_dur_ms)) / 1000.0) * max(0.15, float(cfg.forward_m_per_s))
  return approx_m >= max(0.6, float(cfg.seek_station_m))


def _begin_seek_station_look(mem: PlayMemory, cfg: PlayConfig, sectors: dict[str, Any]) -> None:
  if cfg.seek_map and mem.explore is not None:
    mem.explore.mark_station(radius_m=max(1.2, float(cfg.seek_station_m)))
  direction, face_ms, skip = _pick_seek_opening(mem, sectors, cfg)
  # After a short roll, look toward the other opening / room side.
  if mem.last_roll_dir in ("turn_left", "turn_right"):
    direction = "turn_right" if mem.last_roll_dir == "turn_left" else "turn_left"
  mem.search_dir = direction
  mem.last_roll_dir = direction
  look_ms = _spin_target_ms(cfg, max(45, int(cfg.seek_look_deg)))
  mem.face_target_ms = max(face_ms, look_ms)
  mem.search_phase = "face" if skip else "look"
  mem.spun_ms = 0
  mem.wander_i = 0
  mem.had_scan = True


def _seek_next_dir(mem: PlayMemory, sectors: dict[str, Any], cfg: PlayConfig) -> str:
  """After a station look, roll toward the freer side — prefer not retracing."""
  left_m = _finite_m(sectors.get("left")) or 0.0
  right_m = _finite_m(sectors.get("right")) or 0.0
  freer = "turn_left" if left_m >= right_m else "turn_right"
  other = "turn_right" if freer == "turn_left" else "turn_left"
  other_m = right_m if other == "turn_right" else left_m
  if mem.last_roll_dir == freer and other_m >= cfg.sector_block_m:
    return other
  if abs(left_m - right_m) < 0.25 and mem.last_roll_dir in ("turn_left", "turn_right"):
    return other
  return freer


def _begin_seek_search(mem: PlayMemory) -> None:
  if mem.search_phase:
    return
  if mem.had_person and mem.last_person_side in ("left", "right"):
    mem.search_phase = "recover"
    mem.search_dir = "turn_left" if mem.last_person_side == "left" else "turn_right"
  else:
    mem.search_phase = "scan"
    if mem.search_dir not in ("turn_left", "turn_right"):
      mem.search_dir = "turn_left"
  mem.spun_ms = 0
  mem.wander_i = 0


def _seek_map(mem: PlayMemory, cfg: PlayConfig) -> OccupancyMap:
  if mem.explore is None:
    mem.explore = OccupancyMap(
      res_m=cfg.map_res_m,
      size_m=cfg.map_size_m,
      robot_radius_m=cfg.robot_radius_m,
    )
  return mem.explore


def _commit_seek(mem: PlayMemory, cfg: PlayConfig, nudge: DriveNudge) -> DriveNudge:
  if cfg.seek_map and nudge.cmd != "idle" and nudge.dur_ms > 0:
    _seek_map(mem, cfg).apply_nudge(nudge, cfg)
  return nudge


def _seek_should_giveup(mem: PlayMemory, cfg: PlayConfig) -> bool:
  if mem.lost_ticks >= max(1, cfg.seek_giveup_ticks):
    return True
  if cfg.seek_giveup_s > 0 and mem.explore is not None:
    return mem.explore.elapsed_s() >= cfg.seek_giveup_s
  return False


def _pick_seek_heading(
  mem: PlayMemory,
  sectors: dict[str, Any],
  cfg: PlayConfig,
  *,
  blocked: bool = False,
) -> tuple[str, int, bool]:
  # Prefer collision-free planned frontier path when occupancy map has one;
  # fall back to local sector openings when no frontier is reachable yet.
  if cfg.seek_map and mem.explore is not None:
    bearing = mem.explore.frontier_bearing_deg()
    if bearing is not None and not (blocked and abs(bearing) <= 35.0):
      direction = "turn_left" if bearing > 0 else "turn_right"
      face_ms = max(80, int(min(135.0, abs(bearing)) * max(1, int(cfg.turn_ms_per_deg))))
      return direction, face_ms, abs(bearing) <= 22.0
  return _pick_seek_opening(mem, sectors, cfg)


def _seek_boxed_in(
  *,
  closest_m: Optional[float],
  floor_ahead_pct: Optional[float],
  blocked: bool,
  cfg: PlayConfig,
) -> bool:
  if blocked:
    return True
  clear = _seek_clearance_m(cfg)
  if closest_m is not None and closest_m < clear:
    return True
  if floor_ahead_pct is not None and floor_ahead_pct < 0.22:
    return True
  return False


def _seek_dead_end(
  sectors: dict[str, Any],
  *,
  boxed: bool,
  cfg: PlayConfig,
) -> bool:
  """True when closed ahead and neither side is an opening worth checking."""
  if not boxed:
    return False
  open_m = max(1.1, float(cfg.seek_open_m) * 0.85)
  left = _finite_m(sectors.get("left"))
  right = _finite_m(sectors.get("right"))
  left_open = left is None or left >= open_m
  right_open = right is None or right >= open_m
  return not left_open and not right_open


def _end_seek_chase(mem: PlayMemory) -> None:
  mem.chasing = False
  mem.had_person = False
  mem.last_person_side = ""
  mem.search_phase = "roll"
  mem.had_scan = True
  mem.spun_ms = 0
  mem.wander_i = 0
  mem.face_target_ms = 0


def _seek_spin_nudge(mem: PlayMemory, cfg: PlayConfig, *, target_ms: int, reason: str) -> DriveNudge:
  remaining = max(80, target_ms - mem.spun_ms)
  dur = min(_search_step_ms(cfg), remaining)
  mem.spun_ms += dur
  return DriveNudge(
    mem.search_dir,
    speed=cfg.seek_turn_speed,
    dur_ms=dur,
    reason=reason,
  )


def plan_seek(
  scene: dict[str, Any],
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  heading_error_deg: Optional[float] = None,
  odom_pose: Any = None,
) -> DriveNudge:
  """Look around the room until a person is seen, then follow until close (found).

  Lost: half-turn look, then visit openings / room sides shallowly (camera sees far).
  Stop early when furniture pinches the view; prefer corners via the occupancy map.
  Keep clearance for the robot body. If YOLO captures a person, chase like follow
  until ``follow_stop_m``. Do not chase last-voice DoA.
  Give up after ``seek_giveup_s`` or ``seek_giveup_ticks``.
  """
  if cfg.seek_map:
    exp = _seek_map(mem, cfg)
    if odom_pose is not None and getattr(odom_pose, "live", False):
      exp.sync_pose(odom_pose.x, odom_pose.y, odom_pose.yaw_deg, live=True)
    exp.integrate(scene)
  if _seek_should_giveup(mem, cfg):
    return DriveNudge("idle", reason="giveup")

  person = nearest_person(scene)
  if person is not None:
    mem.chasing = True
    if mem.stations is not None:
      # The chase moves the robot: if the person gets away, look round afresh.
      mem.stations.restart_look()
    nudge = plan_follow(scene, mem, cfg, heading_error_deg=heading_error_deg)
    # Close enough, or in plain sight with furniture in between: found.
    if nudge.reason in ("close", "blocked"):
      mem.lost_ticks = 0
      mem.wander_i = 0
      mem.search_phase = ""
      mem.spun_ms = 0
      mem.chasing = False
      return DriveNudge("idle", reason="found", person=person)
    return _commit_seek(mem, cfg, nudge)

  if mem.chasing or (mem.had_person and mem.last_person_side in ("left", "right")):
    mem.chasing = True
    lost = _plan_lost(scene, mem, cfg, heading_error_deg=heading_error_deg)
    if lost.reason == "nofollow":
      _end_seek_chase(mem)
    else:
      return _commit_seek(mem, cfg, lost)
  return _plan_seek_lost(scene, mem, cfg, odom_pose)


def _plan_seek_stations(
  scene: dict[str, Any], mem: PlayMemory, cfg: PlayConfig, odom_pose: Any = None
) -> DriveNudge:
  mem.lost_ticks += 1
  if _seek_should_giveup(mem, cfg):
    return DriveNudge("idle", reason="giveup")
  if mem.stations is None:
    mem.stations = StationMemory()
  measured = None
  if odom_pose is not None and getattr(odom_pose, "live", False):
    yaw = float(odom_pose.yaw_deg)
    if mem.odo_yaw is not None:
      measured = (yaw - mem.odo_yaw + 180.0) % 360.0 - 180.0
    mem.odo_yaw = yaw
  else:
    mem.odo_yaw = None
  cmd, dur_ms, reason = plan_station_search(scene, mem.stations, cfg, measured_turn_deg=measured)
  speed = cfg.forward_speed if cmd == "forward" else cfg.seek_turn_speed
  return _commit_seek(mem, cfg, DriveNudge(cmd, speed=speed if cmd != "idle" else 0, dur_ms=dur_ms, reason=reason))


def _plan_seek_lost(
  scene: dict[str, Any],
  mem: PlayMemory,
  cfg: PlayConfig,
  odom_pose: Any = None,
) -> DriveNudge:
  if cfg.seek_strategy == "stations":
    return _plan_seek_stations(scene, mem, cfg, odom_pose)
  mem.lost_ticks += 1
  if _seek_should_giveup(mem, cfg):
    return DriveNudge("idle", reason="giveup")
  exited = mem.last_person_side in ("left", "right")
  if mem.had_person and not exited and not mem.search_phase:
    if mem.lost_ticks <= max(0, cfg.lost_ticks_max):
      return DriveNudge("idle", reason="lost")

  sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
  closest_m = _finite_m(scene.get("closest_m"))
  center_m = _finite_m(sectors.get("center"))
  floor_ahead_pct = _floor_pct(scene)
  blocked = _seek_path_blocked(
    closest_m=closest_m,
    center_m=center_m,
    floor_ahead_pct=floor_ahead_pct,
    cfg=cfg,
  )
  view_closed = _furniture_closes_view(
    sectors,
    closest_m=closest_m,
    floor_ahead_pct=floor_ahead_pct,
    cfg=cfg,
  )
  boxed = _seek_boxed_in(
    closest_m=closest_m,
    floor_ahead_pct=floor_ahead_pct,
    blocked=blocked,
    cfg=cfg,
  )
  dead_end = _seek_dead_end(sectors, boxed=boxed, cfg=cfg)
  # Abort cruise into a closed corner / pinched view — finish the opening look first.
  if boxed and mem.search_phase == "roll":
    mem.search_phase = "escape"
    mem.wander_i = 0
    mem.spun_ms = 0
  elif view_closed and mem.search_phase == "roll" and mem.wander_i >= 1:
    _begin_seek_station_look(mem, cfg, sectors)

  if mem.search_phase == "escape":
    if mem.wander_i == 0:
      if cfg.seek_map and mem.explore is not None:
        mem.explore.mark_dead_ahead()
        mem.explore.mark_station()
      mem.wander_i = 1
      return _commit_seek(
        mem,
        cfg,
        DriveNudge(
          "backward",
          speed=cfg.backward_speed,
          dur_ms=_dur(cfg, cfg.backward_dur_ms, mem),
          reason="search",
        ),
      )
    if not boxed:
      _begin_seek_station_look(mem, cfg, sectors)
    else:
      mem.search_dir = _freer_turn(sectors, mem, jitter=cfg.alive_jitter)
      mem.last_roll_dir = mem.search_dir
      mem.face_target_ms = _spin_target_ms(cfg, 120 if dead_end else 70)
      mem.search_phase = "face"
      mem.had_scan = True
      mem.spun_ms = 0
      mem.wander_i = 0

  _begin_seek_search(mem)
  recover_ms = _spin_target_ms(cfg, cfg.follow_recover_deg)
  scan_deg = int(cfg.seek_scan_deg) if int(cfg.seek_scan_deg) > 0 else int(cfg.follow_spin_deg)
  scan_ms = _spin_target_ms(cfg, scan_deg)
  face_ms = mem.face_target_ms if mem.face_target_ms > 0 else _spin_target_ms(cfg, max(0, int(cfg.seek_face_deg)))
  look_ms = mem.face_target_ms if mem.face_target_ms > 0 else _spin_target_ms(cfg, max(45, int(cfg.seek_look_deg)))

  if mem.search_phase == "recover" and mem.spun_ms >= recover_ms:
    mem.search_phase = "roll"
    mem.had_scan = True
    mem.wander_i = 0
    mem.spun_ms = 0
  if mem.search_phase == "scan" and mem.spun_ms >= scan_ms:
    mem.had_scan = True
    if cfg.seek_map and mem.explore is not None:
      mem.explore.mark_station()
    direction, face_ms, skip_face = _pick_seek_heading(mem, sectors, cfg, blocked=blocked)
    mem.search_dir = direction
    mem.last_roll_dir = direction
    mem.face_target_ms = face_ms
    mem.spun_ms = 0
    if skip_face:
      mem.search_phase = "roll"
      mem.wander_i = 0
    else:
      mem.search_phase = "face"
  if mem.search_phase == "look" and mem.spun_ms >= look_ms:
    direction, face_ms, skip_face = _pick_seek_heading(mem, sectors, cfg, blocked=blocked)
    mem.search_dir = direction
    mem.last_roll_dir = direction
    mem.face_target_ms = face_ms
    mem.spun_ms = 0
    mem.wander_i = 0
    mem.search_phase = "roll" if skip_face else "face"
  if mem.search_phase == "face" and mem.spun_ms >= (mem.face_target_ms or face_ms):
    mem.search_phase = "roll"
    mem.wander_i = 0
  if mem.search_phase == "roll":
    if boxed:
      mem.search_phase = "escape"
      mem.wander_i = 1
      mem.spun_ms = 0
      if cfg.seek_map and mem.explore is not None:
        mem.explore.mark_dead_ahead()
        mem.explore.mark_station()
      return _commit_seek(
        mem,
        cfg,
        DriveNudge(
          "backward",
          speed=cfg.backward_speed,
          dur_ms=_dur(cfg, cfg.backward_dur_ms, mem),
          reason="search",
        ),
      )
    # Shallow explore: stop when the camera already sees deep, or furniture pinches the view.
    far_enough = closest_m is not None and closest_m >= float(cfg.seek_view_m)
    shallow_stop = (mem.wander_i >= 1 and (view_closed or far_enough)) or _seek_roll_enough(mem, cfg)
    if shallow_stop:
      _begin_seek_station_look(mem, cfg, sectors)
      return _commit_seek(
        mem,
        cfg,
        _seek_spin_nudge(mem, cfg, target_ms=mem.face_target_ms or look_ms, reason="search"),
      )
    mem.wander_i += 1
    return _commit_seek(
      mem,
      cfg,
      DriveNudge(
        "forward",
        speed=cfg.forward_speed,
        dur_ms=_dur(cfg, cfg.search_forward_dur_ms, mem),
        reason="search",
      ),
    )

  if mem.search_phase == "recover":
    return _commit_seek(mem, cfg, _seek_spin_nudge(mem, cfg, target_ms=recover_ms, reason="recover"))
  if mem.search_phase == "look":
    return _commit_seek(
      mem, cfg, _seek_spin_nudge(mem, cfg, target_ms=look_ms, reason="search")
    )
  if mem.search_phase == "face":
    return _commit_seek(
      mem, cfg, _seek_spin_nudge(mem, cfg, target_ms=mem.face_target_ms or face_ms, reason="search")
    )
  return _commit_seek(mem, cfg, _seek_spin_nudge(mem, cfg, target_ms=scan_ms, reason="scan"))


def plan(
  mode: str,
  scene: dict[str, Any],
  mem: PlayMemory,
  cfg: PlayConfig,
  *,
  heading_error_deg: Optional[float] = None,
  odom_pose: Any = None,
) -> DriveNudge:
  if mode == "follow":
    return plan_follow(scene, mem, cfg, heading_error_deg=heading_error_deg)
  if mode == "seek":
    return plan_seek(scene, mem, cfg, heading_error_deg=heading_error_deg, odom_pose=odom_pose)
  return DriveNudge("idle", reason="idle")
