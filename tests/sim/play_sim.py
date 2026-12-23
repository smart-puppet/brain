"""A small 2-D room to run follow and hide-and-seek in, without the robot.

The policy (puppet.play.policy) only sees what the camera pipeline reports:
ranges in three sectors, the closest range, how much free floor lies ahead,
and people the detector found. This module produces that report from a floor
plan by ray casting, moves a simulated chassis by the commands the policy
returns, and counts what a parent would notice: was the child found, how long
it took, and how often the robot bumped into furniture.

Run it:  PYTHONPATH=src python tests/sim/play_sim.py [--runs 200] [--show 3]
"""

from __future__ import annotations

import argparse
import math
import random
from dataclasses import dataclass, field

from puppet.play.policy import PlayConfig, PlayMemory, plan_follow, plan_seek

HFOV = 62.0
MAX_RANGE = 5.0
ROBOT_R = 0.20
PERSON_R = 0.18


@dataclass
class Box:
  x0: float
  y0: float
  x1: float
  y1: float
  tall: bool = True  # a cupboard hides a standing person; a sofa or table does not

  def contains(self, x: float, y: float, pad: float = 0.0) -> bool:
    return self.x0 - pad <= x <= self.x1 + pad and self.y0 - pad <= y <= self.y1 + pad


@dataclass
class Room:
  w: float
  h: float
  boxes: list[Box] = field(default_factory=list)

  def free(self, x: float, y: float, pad: float) -> bool:
    if not (pad <= x <= self.w - pad and pad <= y <= self.h - pad):
      return False
    return not any(b.contains(x, y, pad) for b in self.boxes)

  def ray(self, x: float, y: float, ang_deg: float, extra: list[tuple[float, float, float]] = (), *, tall_only: bool = False) -> float:
    """Distance to the first wall, box or circle (x, y, r) along a ray."""
    dx, dy = math.cos(math.radians(ang_deg)), math.sin(math.radians(ang_deg))
    best = MAX_RANGE
    # walls
    for t in (
      (self.w - x) / dx if dx > 1e-9 else None,
      (0 - x) / dx if dx < -1e-9 else None,
      (self.h - y) / dy if dy > 1e-9 else None,
      (0 - y) / dy if dy < -1e-9 else None,
    ):
      if t is not None and 0 < t < best:
        best = t
    for b in self.boxes:
      if tall_only and not b.tall:
        continue
      tmin, tmax = 0.0, best
      ok = True
      for o, d, lo, hi in ((x, dx, b.x0, b.x1), (y, dy, b.y0, b.y1)):
        if abs(d) < 1e-9:
          if not lo <= o <= hi:
            ok = False
            break
          continue
        t1, t2 = (lo - o) / d, (hi - o) / d
        if t1 > t2:
          t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
          ok = False
          break
      if ok and 0 < tmin < best:
        best = tmin
    for cx, cy, r in extra:
      ox, oy = cx - x, cy - y
      along = ox * dx + oy * dy
      if along <= 0:
        continue
      off2 = ox * ox + oy * oy - along * along
      if off2 < r * r:
        t = along - math.sqrt(r * r - off2)
        if 0 < t < best:
          best = t
    return best


@dataclass
class Robot:
  x: float
  y: float
  th: float  # degrees, counter-clockwise; turn_left increases it
  bumps: int = 0
  travelled: float = 0.0


def scene_for(room: Room, robot: Robot, person: tuple[float, float] | None, rng: random.Random, *, detect_p: float = 0.85, standing: bool = False) -> dict:
  """What the camera pipeline reports. ``standing``: the person is seen over low furniture."""
  people = [(person[0], person[1], PERSON_R)] if person else []
  n = 31
  rays = []
  for i in range(n):
    rel = HFOV / 2 - i * HFOV / (n - 1)  # left to right
    d = room.ray(robot.x, robot.y, robot.th + rel, people)
    rays.append((rel, max(0.05, d * math.cos(math.radians(rel)) + rng.gauss(0, 0.03))))
  third = n // 3

  def low(vals: list[float]) -> float:
    vals = sorted(vals)
    return round(vals[max(0, len(vals) // 5 - 1)], 2)

  left = low([d for _r, d in rays[:third]])
  center = low([d for _r, d in rays[third : n - third]])
  right = low([d for _r, d in rays[n - third :]])
  closest = round(min(d for _r, d in rays), 2)
  floor = max(0.0, min(1.0, (center - 0.45) / 1.6 + rng.gauss(0, 0.08)))
  objects = []
  if person:
    px, py = person
    dist = math.hypot(px - robot.x, py - robot.y)
    bearing = (math.degrees(math.atan2(py - robot.y, px - robot.x)) - robot.th + 180) % 360 - 180
    if abs(bearing) < HFOV / 2 - 2 and 0.45 < dist < MAX_RANGE:
      sight = room.ray(robot.x, robot.y, robot.th + bearing, tall_only=standing)  # furniture and walls only
      p = detect_p * (0.6 if dist > 3.5 else 1.0) * (0.5 if dist < 0.8 else 1.0)
      if sight > dist - PERSON_R and rng.random() < p:
        cx = max(-1.0, min(1.0, -bearing / (HFOV / 2)))
        objects.append(
          {
            "label": "person",
            "dist_m": round(dist - PERSON_R + rng.gauss(0, 0.05), 2),
            "cx": round(cx, 3),
            "bearing": "left" if cx < -0.33 else "right" if cx > 0.33 else "center",
          }
        )
  return {
    "closest_m": closest,
    "sectors": {"left": left, "center": center, "right": right},
    "floor_ahead_pct": round(floor, 2),
    "objects": objects,
  }


def apply(room: Room, robot: Robot, cmd: str, dur_ms: int, *, ms_per_deg: float, m_per_s: float, person=None) -> None:
  if cmd in ("turn_left", "turn_right"):
    robot.th += (1 if cmd == "turn_left" else -1) * dur_ms / ms_per_deg
    return
  if cmd not in ("forward", "backward"):
    return
  sign = 1 if cmd == "forward" else -1
  remaining = m_per_s * dur_ms / 1000.0
  step = 0.02
  while remaining > 0:
    nx = robot.x + sign * step * math.cos(math.radians(robot.th))
    ny = robot.y + sign * step * math.sin(math.radians(robot.th))
    hit_person = person is not None and math.hypot(nx - person[0], ny - person[1]) < ROBOT_R + PERSON_R
    if not room.free(nx, ny, ROBOT_R) or hit_person:
      robot.bumps += 1
      return
    robot.x, robot.y = nx, ny
    robot.travelled += step
    remaining -= step


def random_room(rng: random.Random) -> Room:
  room = Room(w=rng.uniform(3.8, 5.5), h=rng.uniform(3.5, 5.0))
  for _ in range(rng.choice((2, 3, 3, 4))):
    for _try in range(30):
      bw, bh = rng.choice(((1.9, 0.9), (0.9, 1.9), (1.2, 0.8), (0.5, 1.4), (1.4, 0.5), (0.6, 0.6)))
      x0 = rng.uniform(0.0, room.w - bw)
      y0 = rng.uniform(0.0, room.h - bh)
      box = Box(x0, y0, x0 + bw, y0 + bh, tall=min(bw, bh) <= 0.6)
      # Keep a passable gap (0.8 m) between pieces, or flush against a wall.
      gap_ok = all(
        box.x1 + 0.8 < b.x0 or b.x1 + 0.8 < box.x0 or box.y1 + 0.8 < b.y0 or b.y1 + 0.8 < box.y0
        for b in room.boxes
      )
      wall_ok = all(g < 0.05 or g > 0.8 for g in (box.x0, box.y0, room.w - box.x1, room.h - box.y1))
      if gap_ok and wall_ok:
        room.boxes.append(box)
        break
  return room


def place(room: Room, rng: random.Random, pad: float, *, far_from=None, min_d: float = 0.0):
  for _ in range(500):
    x, y = rng.uniform(pad, room.w - pad), rng.uniform(pad, room.h - pad)
    if room.free(x, y, pad) and (far_from is None or math.hypot(x - far_from[0], y - far_from[1]) >= min_d):
      return x, y
  return None


@dataclass
class Result:
  outcome: str
  seconds: float
  bumps: int
  travelled: float
  turned_only: bool
  trace: list[str] = field(default_factory=list)


@dataclass
class _Pose:
  yaw_deg: float
  live: bool = True
  x: float = 0.0
  y: float = 0.0


def run_seek(seed: int, cfg: PlayConfig, *, ms_per_deg: float, m_per_s: float, capture_s: float = 0.9, hidden: bool = True, limit_s: float = 200.0, gyro: bool = False, gyro_sign: float = 1.0) -> Result | None:
  rng = random.Random(seed)
  room = random_room(rng)
  start = place(room, rng, 0.6)
  if start is None:
    return None
  robot = Robot(start[0], start[1], rng.uniform(0, 360))
  person = None
  for _ in range(200):
    cand = place(room, rng, PERSON_R + 0.05, far_from=start, min_d=1.8)
    if cand is None:
      return None
    seen_now = bool(scene_for(room, robot, cand, random.Random(1), detect_p=1.0)["objects"])
    # "hidden": no straight line from the robot's start (behind furniture), not merely behind its back
    blocked = room.ray(start[0], start[1], math.degrees(math.atan2(cand[1] - start[1], cand[0] - start[0]))) < math.hypot(cand[0] - start[0], cand[1] - start[1]) - PERSON_R
    if (hidden and blocked) or (not hidden and not blocked and not seen_now):
      person = cand
      break
  if person is None:
    return None
  mem = PlayMemory()
  mem.rng = random.Random(seed)
  t = 0.0
  trace = []
  moved = False
  while t < limit_s:
    scene = scene_for(room, robot, person, rng)
    # A gyro that drifts a little and reads 3% off; possibly mounted the other way round.
    pose = _Pose(gyro_sign * robot.th * 1.03 + 0.05 * t) if gyro else None
    nudge = plan_seek(scene, mem, cfg, odom_pose=pose)
    trace.append(f"{t:5.1f}s {nudge.cmd:10s} {nudge.dur_ms:4d}ms {nudge.reason:14s} phase={mem.search_phase or '-':7s} closest={scene['closest_m']:.2f} sectors={scene['sectors']} floor={scene['floor_ahead_pct']} person={'yes' if scene['objects'] else 'no'}")
    if nudge.reason in ("found", "giveup"):
      return Result(nudge.reason, t, robot.bumps, robot.travelled, not moved, trace)
    if nudge.cmd in ("forward", "backward") and nudge.dur_ms > 0:
      moved = True
    apply(room, robot, nudge.cmd, nudge.dur_ms, ms_per_deg=ms_per_deg, m_per_s=m_per_s, person=person)
    t += capture_s + max(0, nudge.dur_ms) / 1000.0
    if mem.explore is not None and hasattr(mem.explore, "_t0"):
      pass
  return Result("timeout", t, robot.bumps, robot.travelled, not moved, trace)


def run_follow(seed: int, cfg: PlayConfig, *, ms_per_deg: float, m_per_s: float, capture_s: float = 0.9, seconds: float = 60.0) -> Result | None:
  """A child walks around the room; the robot should stay with them."""
  rng = random.Random(seed)
  room = random_room(rng)
  start = place(room, rng, 0.6)
  if start is None:
    return None
  child = None
  for _ in range(100):
    cand = place(room, rng, 0.4, far_from=start, min_d=1.6)
    if cand is None:
      return None
    ang = math.degrees(math.atan2(cand[1] - start[1], cand[0] - start[0]))
    if room.ray(start[0], start[1], ang, tall_only=True) > math.hypot(cand[0] - start[0], cand[1] - start[1]):
      child = cand
      break
  if child is None:
    return None
  robot = Robot(start[0], start[1], math.degrees(math.atan2(child[1] - start[1], child[0] - start[0])) + rng.uniform(-20, 20))
  goal = child
  mem = PlayMemory()
  mem.rng = random.Random(seed)
  t = 0.0
  near_time = 0.0
  trace = []
  dists = []
  while t < seconds:
    scene = scene_for(room, robot, child, rng, standing=True)
    nudge = plan_follow(scene, mem, cfg)
    d = math.hypot(child[0] - robot.x, child[1] - robot.y)
    dists.append(d)
    trace.append(f"{t:5.1f}s {nudge.cmd:10s} {nudge.dur_ms:4d}ms {nudge.reason:14s} child at {d:.2f} m person={'yes' if scene['objects'] else 'no'}")
    if nudge.reason == "nofollow":
      return Result("lost", t, robot.bumps, robot.travelled, False, trace)
    apply(room, robot, nudge.cmd, nudge.dur_ms, ms_per_deg=ms_per_deg, m_per_s=m_per_s, person=child)
    dt = capture_s + max(0, nudge.dur_ms) / 1000.0
    # the child strolls at 0.35 m/s toward a goal, pausing now and then
    if math.hypot(goal[0] - child[0], goal[1] - child[1]) < 0.2:
      goal = place(room, rng, 0.4) or goal
    if rng.random() < 0.8:
      gx, gy = goal[0] - child[0], goal[1] - child[1]
      g = math.hypot(gx, gy) or 1.0
      step = min(0.35 * dt, g)
      nx, ny = child[0] + gx / g * step, child[1] + gy / g * step
      if room.free(nx, ny, PERSON_R) and math.hypot(nx - robot.x, ny - robot.y) > ROBOT_R + PERSON_R:
        child = (nx, ny)
      else:
        goal = place(room, rng, 0.4) or goal
    if d <= 2.5:
      near_time += dt
    t += dt
  return Result(f"near {100 * near_time / t:.0f}%", t, robot.bumps, robot.travelled, False, trace)


def real_config(**over) -> PlayConfig:
  """The robot's settings (config/default.yaml, HMI speeds)."""
  base = dict(
    follow_stop_m=1.5, obstacle_m=0.8, sector_block_m=0.7, forward_speed=171, forward_dur_ms=450,
    backward_speed=105, backward_dur_ms=500, turn_speed=93, seek_turn_speed=96, turn_dur_ms=280,
    search_turn_dur_ms=420, search_forward_dur_ms=650, lost_ticks_max=2, seek_giveup_s=180.0,
    seek_map=True, forward_m_per_s=0.30, turn_ms_per_deg=16, follow_spin_deg=360, follow_recover_deg=180,
    seek_scan_deg=180, seek_look_deg=100, seek_face_deg=45, seek_station_m=1.2, seek_view_m=2.6,
    seek_open_m=1.4, robot_radius_m=0.35, seek_clearance_m=1.15, alive_jitter=0.25, floor_block_pct=0.12,
    unstick_after=2, uturn_after=3, uturn_ticks=2, uturn_dur_ms=900, min_pulse_ms=320,
  )
  base.update(over)
  return PlayConfig(**base)


def summarise(name: str, results: list[Result]) -> None:
  n = len(results)
  found = [r for r in results if r.outcome == "found"]
  times = sorted(r.seconds for r in found)
  med = times[len(times) // 2] if times else float("nan")
  p90 = times[int(len(times) * 0.9)] if times else float("nan")
  print(
    f"{name:44s} found {len(found):3d}/{n} ({100 * len(found) / max(1, n):3.0f}%) | "
    f"median {med:5.1f}s p90 {p90:5.1f}s | gave up {sum(r.outcome == 'giveup' for r in results):3d} "
    f"timeout {sum(r.outcome == 'timeout' for r in results):3d} | never rolled {sum(r.turned_only for r in results if r.outcome != 'found'):3d} | "
    f"bumps per run {sum(r.bumps for r in results) / max(1, n):.2f} (runs with a bump {sum(r.bumps > 0 for r in results)})"
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", type=int, default=200)
  ap.add_argument("--show", type=int, default=0, help="print the trace of this many failed seek runs")
  args = ap.parse_args()
  cfg = real_config()
  for strategy in ("stations", "wander"):
    for name, hidden in ((f"seek ({strategy}), child hidden behind furniture", True), (f"seek ({strategy}), child standing in the open", False)):
      results = [r for s in range(args.runs) if (r := run_seek(s, real_config(seek_strategy=strategy), ms_per_deg=18, m_per_s=0.30, hidden=hidden))]
      summarise(name, results)
      if hidden and args.show and strategy == "stations":
        for r in [r for r in results if r.outcome != "found"][: args.show]:
          print(f"--- {r.outcome} after {r.seconds:.0f}s, travelled {r.travelled:.1f} m, bumps {r.bumps}")
          print("\n".join(r.trace[:60]))
  results = [r for s in range(args.runs) if (r := run_seek(s, real_config(), ms_per_deg=18, m_per_s=0.30, gyro=True))]
  summarise("seek, hidden, with the gyro", results)
  results = [r for s in range(args.runs) if (r := run_seek(s, real_config(), ms_per_deg=22, m_per_s=0.30, gyro=True, gyro_sign=-1.0))]
  summarise("seek, hidden, gyro reversed, turns 25% slower", results)
  results = [r for s in range(args.runs) if (r := run_seek(s, real_config(), ms_per_deg=22, m_per_s=0.30))]
  summarise("seek, hidden, chassis turns 25% slower", results)
  results = [r for s in range(args.runs) if (r := run_seek(s, real_config(turn_ms_per_deg=8), ms_per_deg=18, m_per_s=0.30))]
  summarise("seek, hidden, old turn rate (8 ms/deg)", results)
  results = [r for s in range(args.runs) if (r := run_seek(s, real_config(), ms_per_deg=18, m_per_s=0.45))]
  summarise("seek, hidden, robot rolls 50% faster than assumed", results)
  follow = [r for s in range(args.runs) if (r := run_follow(s, cfg, ms_per_deg=18, m_per_s=0.30))]
  lost = sum(r.outcome == "lost" for r in follow)
  near = [float(r.outcome.split()[1].rstrip("%")) for r in follow if r.outcome.startswith("near")]
  print(
    f"{'follow, child strolling 60 s':44s} gave up (\"nobody to follow\") {lost}/{len(follow)} | "
    f"within 2.5 m of the child {sum(near) / max(1, len(near)):.0f}% of the time | bumps per run {sum(r.bumps for r in follow) / max(1, len(follow)):.2f}"
  )


if __name__ == "__main__":
  main()
