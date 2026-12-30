"""Rooms to try the continuous navigator (puppet.play.nav) in, without the robot.

The navigator sees what the robot sees: 25 ranges across 75 degrees ten times
a second (0.15 s old, a few percent off), people the detector finds, a
wheel/gyro stream, and the distance sensor: the middle 45 degrees, true to a
centimetre, fifteen times a second, to 3 m, including low things on the floor
within a metre and a half that the camera looks over. The simulated chassis has what was measured on the real
one: it speeds up and slows down gradually, turns less than asked while it
rolls, and its wheels either stop or keep turning when it is held.

Things the camera cannot see are part of the test: low objects that stop the
robot without ever showing up in its ranges (a toy, which the distance sensor
does see when it is in front; every third one is flat like a rug edge, which
nothing sees), and things that move (another child walking through).

Run it:  PYTHONPATH=src python tests/sim/nav_sim.py [--runs 100] [--show 2]
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from play_sim import PERSON_R, Room, place, random_room  # noqa: E402

from puppet.play.nav import NavConfig, Navigator, wrap_deg  # noqa: E402

FOV = 75.0
BINS = 25
MAX_RANGE = 4.0
TOF_FOV = 45.0
TOF_RANGE = 3.0
TOF_LOW_RANGE = 1.5      # low things are in its lower rows only when this near
TOF_PATH_HALF = 0.18
SENSOR_FWD = 0.10        # camera and sensor look out from this far ahead of the wheels
ROBOT_R = 0.11           # as play.nav.radius_m: the puppet is 22 cm wide
DT = 0.05
MPC = 0.0000813


@dataclass
class Mover:
  """Something that walks back and forth (visible to the camera)."""

  x: float
  y: float
  vx: float
  vy: float
  r: float = 0.18


@dataclass
class World:
  room: Room
  low: list[tuple[float, float, float]] = field(default_factory=list)   # invisible: x, y, r
  movers: list[Mover] = field(default_factory=list)
  person: tuple[float, float] | None = None

  def blocked(self, x: float, y: float) -> str | None:
    """What stops a robot centred at (x, y): "wall", "low", "mover", "person" or None."""
    if not self.room.free(x, y, ROBOT_R):
      return "wall"
    for lx, ly, lr in self.low:
      if math.hypot(x - lx, y - ly) < ROBOT_R + lr:
        return "low"
    for m in self.movers:
      if math.hypot(x - m.x, y - m.y) < ROBOT_R + m.r:
        return "mover"
    if self.person is not None and math.hypot(x - self.person[0], y - self.person[1]) < ROBOT_R + PERSON_R:
      return "person"
    return None

  def step_movers(self) -> None:
    for m in self.movers:
      nx, ny = m.x + m.vx * DT, m.y + m.vy * DT
      if not self.room.free(nx, ny, m.r):
        m.vx, m.vy = -m.vx, -m.vy
      else:
        m.x, m.y = nx, ny


@dataclass
class Bot:
  x: float
  y: float
  th: float
  v: float = 0.0
  w: float = 0.0
  # what the odometry believes
  ox: float = 0.0
  oy: float = 0.0
  oth: float = 0.0
  counts: float = 0.0
  pwm: float = 0.0
  v_ref: float = 0.0
  w_ref: float = 0.0
  held: str | None = None
  held_slips: bool = False
  contacts: dict = field(default_factory=dict)
  travelled: float = 0.0
  still_s: float = 0.0


def _sensor(bot: Bot) -> tuple[float, float]:
  return (
    bot.x + SENSOR_FWD * math.cos(math.radians(bot.th)),
    bot.y + SENSOR_FWD * math.sin(math.radians(bot.th)),
  )


def scan(world: World, bot: Bot, rng: random.Random, *, detect_p: float = 0.85) -> dict:
  extra = [(m.x, m.y, m.r) for m in world.movers]
  if world.person is not None:
    extra.append((world.person[0], world.person[1], PERSON_R))
  ranges = []
  step = FOV / BINS
  ex, ey = _sensor(bot)
  for i in range(BINS):
    rel = FOV / 2 - (i + 0.5) * step
    d = world.room.ray(ex, ey, bot.th + rel, extra)
    d *= 1.0 + rng.gauss(0, 0.04)
    ranges.append(None if d >= MAX_RANGE else round(max(0.2, d), 2))
  objects = []
  if world.person is not None:
    px, py = world.person
    dist = math.hypot(px - bot.x, py - bot.y)
    bearing = wrap_deg(math.degrees(math.atan2(py - bot.y, px - bot.x)) - bot.th)
    if abs(bearing) < FOV / 2 - 2 and 0.4 < dist < 5.0:
      sight = world.room.ray(bot.x, bot.y, bot.th + bearing, [(m.x, m.y, m.r) for m in world.movers])
      p = detect_p * (0.6 if dist > 3.5 else 1.0) * (0.6 if abs(bot.w) > 30 else 1.0)
      if sight > dist - PERSON_R and rng.random() < p:
        objects.append(
          {
            "label": "person",
            "conf": 0.7,
            "dist_m": round(dist - PERSON_R + rng.gauss(0, 0.06), 2),
            "bearing_deg": round(bearing + rng.gauss(0, 1.5), 1),
          }
        )
  return {"ranges": ranges, "fov_deg": FOV, "range_max_m": MAX_RANGE, "objects": objects}


def tof_scan(world: World, bot: Bot, rng: random.Random) -> dict:
  """What eyes sends for the distance sensor: its obstacles in the camera's 25 bearings."""
  tall = [(m.x, m.y, m.r) for m in world.movers]
  if world.person is not None:
    tall.append((world.person[0], world.person[1], PERSON_R))
  low = [item for i, item in enumerate(world.low) if i % 3 != 2]   # every third one is flat: unseen
  ranges: list = [None] * BINS
  covered = [False] * BINS
  ahead = None
  step = FOV / BINS
  ex, ey = _sensor(bot)
  for i in range(BINS):
    rel = FOV / 2 - (i + 0.5) * step
    if abs(rel) > TOF_FOV / 2:
      continue
    covered[i] = True
    d = world.room.ray(ex, ey, bot.th + rel, tall)
    d_low = world.room.ray(ex, ey, bot.th + rel, tall + low)
    if d_low < d and d_low <= TOF_LOW_RANGE:
      d = d_low
    if d >= TOF_RANGE:
      continue
    d = max(0.05, d + rng.gauss(0, 0.01))
    ranges[i] = round(d, 2)
    if abs(d * math.sin(math.radians(rel))) <= TOF_PATH_HALF:
      fwd = d * math.cos(math.radians(rel))
      ahead = fwd if ahead is None else min(ahead, fwd)
  return {
    "ranges": ranges,
    "covered": covered,
    "fov_deg": FOV,
    "ahead_m": None if ahead is None else round(ahead, 2),
    "cliff_m": None,
  }


def drive(world: World, bot: Bot, v_cmd: float, w_cmd: float, rng: random.Random) -> None:
  """Advance the chassis by DT toward the commanded speed and turn rate."""
  # The motor controller ramps: 2000 counts/s² up (0.16 m/s²), 4000 down, 300 deg/s²; top speed 2000 counts/s.
  acc = 0.32 if abs(v_cmd) < abs(bot.v_ref) else 0.16
  v_cmd = max(-0.163, min(0.163, v_cmd))
  bot.v_ref += max(-acc * DT, min(acc * DT, v_cmd - bot.v_ref))
  bot.w_ref += max(-300 * DT, min(300 * DT, w_cmd - bot.w_ref))
  # Turning: the chassis gives about 0.9 of the asked rate on the spot and 0.55 while rolling.
  track = 0.9 if abs(bot.v_ref) < 0.05 else 0.55
  bot.w += 0.35 * (bot.w_ref * track - bot.w)
  bot.th = wrap_deg(bot.th + bot.w * DT)
  bot.oth = wrap_deg(bot.oth + bot.w * DT + 0.02 * DT)  # the gyro: right, with a slow drift
  want = bot.v_ref
  nx = bot.x + want * DT * math.cos(math.radians(bot.th))
  ny = bot.y + want * DT * math.sin(math.radians(bot.th))
  hit = world.blocked(nx, ny) if abs(want) > 1e-3 else None
  if hit is not None and world.blocked(bot.x, bot.y) is not None:
    hit = None if _moving_apart(world, bot, nx, ny) else hit  # already touching: allow backing out
  if hit is None:
    bot.x, bot.y = nx, ny
    bot.v = want
    bot.travelled += abs(want) * DT
    wheel = want
    bot.held = None
    bot.pwm += 0.3 * ((40 + abs(want) * 600 + abs(bot.w_ref) * 1.2) * (1 if want or bot.w_ref else 0) - bot.pwm)
  else:
    if bot.held is None:
      bot.held = hit
      bot.held_slips = rng.random() < 0.5   # wheels spin on the floor, or stop dead
      if hit == "mover":
        # Somebody walking into the robot from the side or behind is not the robot's doing.
        m = min(world.movers, key=lambda q: math.hypot(q.x - nx, q.y - ny))
        rel = wrap_deg(math.degrees(math.atan2(m.y - bot.y, m.x - bot.x)) - bot.th)
        ahead = abs(rel) < 45 if want > 0 else abs(rel) > 135
        hit = "mover ahead" if ahead else "mover from the side"
      bot.contacts[hit] = bot.contacts.get(hit, 0) + 1
    bot.v = 0.0
    wheel = want if bot.held_slips else 0.0
    bot.pwm = bot.pwm if bot.held_slips else min(260.0, bot.pwm + 220 * DT)
  bot.counts -= wheel * DT / MPC * (1.0 + 0.03)  # forward makes the counts go down
  bot.ox += wheel * DT * 1.03 * math.cos(math.radians(bot.oth))
  bot.oy += wheel * DT * 1.03 * math.sin(math.radians(bot.oth))
  if abs(bot.v) < 0.01 and abs(bot.w) < 3:
    bot.still_s += DT


def _moving_apart(world: World, bot: Bot, nx: float, ny: float) -> bool:
  """True when the step takes the robot further out of whatever it overlaps."""
  def depth(x: float, y: float) -> float:
    worst = 0.0
    room = world.room
    worst = max(worst, ROBOT_R - x, ROBOT_R - y, x - (room.w - ROBOT_R), y - (room.h - ROBOT_R))
    for b in room.boxes:
      if b.contains(x, y, ROBOT_R):
        worst = max(worst, min(x - (b.x0 - ROBOT_R), (b.x1 + ROBOT_R) - x, y - (b.y0 - ROBOT_R), (b.y1 + ROBOT_R) - y))
    for cx, cy, cr in [(lx, ly, lr) for lx, ly, lr in world.low] + [(m.x, m.y, m.r) for m in world.movers]:
      worst = max(worst, ROBOT_R + cr - math.hypot(x - cx, y - cy))
    return worst
  return depth(nx, ny) < depth(bot.x, bot.y) - 1e-6


def odo_sample(bot: Bot) -> dict:
  return {
    "left": bot.counts,
    "right": bot.counts,
    "pwm_l": bot.pwm,
    "pwm_r": bot.pwm,
    "v_ref": bot.v_ref / MPC,
    "w_ref": bot.w_ref,
  }


@dataclass
class Result:
  ok: bool = False
  seconds: float = 0.0
  event: str | None = None
  coverage: float = 0.0
  travelled: float = 0.0
  still: float = 0.0
  contacts: dict = field(default_factory=dict)
  escapes: int = 0
  gap_err: float = 0.0
  in_reach: float = 0.0
  trace: list = field(default_factory=list)


def run(
  world: World,
  bot: Bot,
  mode: str,
  seconds: float,
  rng: random.Random,
  *,
  cfg: NavConfig | None = None,
  person_path=None,
  voice_rel: float | None = None,
  until=None,
  tof: bool = True,
) -> Result:
  nav = Navigator(cfg or NavConfig(meters_per_count=MPC), rng=rng)
  nav.reset(mode, 0.0)
  if voice_rel is not None:
    nav.note_voice(voice_rel, bot.oth, 0.0)
  res = Result()
  pending: deque = deque()
  tof_pending: deque = deque()
  cmd_v = cmd_w = 0.0
  free_cells, seen_cells = set(), set()
  c = 0.5
  for i in range(int(world.room.w / c) + 1):
    for j in range(int(world.room.h / c) + 1):
      if world.blocked((i + 0.5) * c, (j + 0.5) * c) is None:
        free_cells.add((i, j))
  gaps, reach = [], 0
  escapes_seen = 0
  steps = int(seconds / DT)
  for k in range(steps):
    now = k * DT
    world.step_movers()
    if person_path is not None:
      world.person = person_path(now)
    drive(world, bot, cmd_v, cmd_w, rng)
    seen_cells.add((int(bot.x / c), int(bot.y / c)))
    nav.ingest_odo(odo_sample(bot), bot.oth, now)
    if tof and k % 4 != 3:   # fifteen frames a second, each 0.08 s old when it arrives
      tof_pending.append((now + 0.08, tof_scan(world, bot, rng), bot.ox, bot.oy, bot.oth))
    while tof_pending and tof_pending[0][0] <= now:
      _t, frame, sx, sy, syaw = tof_pending.popleft()
      nav.ingest_tof(frame, sx, sy, syaw, now)
    if k % 2 == 0:
      pending.append((now + 0.15, scan(world, bot, rng), bot.ox, bot.oy, bot.oth))
      while pending and pending[0][0] <= now:
        _t, scene, sx, sy, syaw = pending.popleft()
        nav.ingest_scene(scene, sx, sy, syaw, now)
      cmd = nav.step(bot.ox, bot.oy, bot.oth, now)
      cmd_v, cmd_w = cmd.v_mps, cmd.w_dps
      snap = nav.snapshot()
      escapes_seen = max(escapes_seen, snap["escapes"])
      if len(res.trace) < 4000:
        res.trace.append((round(now, 2), round(bot.x, 2), round(bot.y, 2), round(bot.th), cmd.reason, bot.held))
      if world.person is not None and mode == "follow":
        d = math.hypot(world.person[0] - bot.x, world.person[1] - bot.y)
        gaps.append(abs(d - PERSON_R - nav.cfg.follow_stop_m))
        reach += d < 2.6
      if cmd.event is not None:
        res.event = cmd.event
        res.seconds = now
        break
      if until is not None and until(world, bot):
        res.ok = True
        res.seconds = now
        break
  else:
    res.seconds = seconds
  res.coverage = len(seen_cells & free_cells) / max(1, len(free_cells))
  res.travelled = bot.travelled
  res.still = bot.still_s / max(DT, res.seconds)
  res.contacts = dict(bot.contacts)
  res.escapes = len(nav._escapes) if res.event == "stuck_giveup" else escapes_seen
  if gaps:
    res.gap_err = sum(gaps) / len(gaps)
    res.in_reach = reach / len(gaps)
  return res


def make_world(rng: random.Random, *, low: int = 0, movers: int = 0) -> tuple[World, Bot] | None:
  room = random_room(rng)
  start = place(room, rng, ROBOT_R + 0.25)
  if start is None:
    return None
  world = World(room)
  for _ in range(low):
    spot = place(room, rng, 0.15, far_from=start, min_d=0.8)
    if spot is not None:
      world.low.append((spot[0], spot[1], rng.uniform(0.06, 0.12)))
  for _ in range(movers):
    spot = place(room, rng, 0.3, far_from=start, min_d=1.2)
    if spot is not None:
      ang = rng.uniform(0, 2 * math.pi)
      speed = rng.uniform(0.25, 0.6)
      world.movers.append(Mover(spot[0], spot[1], speed * math.cos(ang), speed * math.sin(ang)))
  return world, Bot(start[0], start[1], rng.uniform(-180, 180))


def roam_case(seed: int, *, low: int, movers: int, seconds: float = 120.0, tof: bool = True) -> Result | None:
  rng = random.Random(seed)
  made = make_world(rng, low=low, movers=movers)
  if made is None:
    return None
  world, bot = made
  return run(world, bot, "roam", seconds, rng, tof=tof)


def seek_case(seed: int, *, hidden: bool) -> Result | None:
  rng = random.Random(seed)
  made = make_world(rng)
  if made is None:
    return None
  world, bot = made
  for _ in range(200):
    spot = place(world.room, rng, PERSON_R + 0.1, far_from=(bot.x, bot.y), min_d=1.6)
    if spot is None:
      return None
    d = math.hypot(spot[0] - bot.x, spot[1] - bot.y)
    ang = math.degrees(math.atan2(spot[1] - bot.y, spot[0] - bot.x))
    behind = world.room.ray(bot.x, bot.y, ang) < d - PERSON_R
    if behind == hidden:
      world.person = spot
      break
  else:
    return None
  res = run(world, bot, "seek", 200.0, rng)
  res.ok = res.event == "found"
  return res


def follow_case(seed: int) -> Result | None:
  rng = random.Random(seed)
  made = make_world(rng)
  if made is None:
    return None
  world, bot = made
  def walkable(a, b) -> bool:
    n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1))
    return all(
      world.room.free(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n, PERSON_R + 0.05) for i in range(n + 1)
    )

  # The child stands where the robot can see them, then strolls from point to point round the furniture.
  first = None
  for _ in range(200):
    cand = place(world.room, rng, PERSON_R + 0.3, far_from=(bot.x, bot.y), min_d=1.5)
    if cand is not None and walkable((bot.x, bot.y), cand):
      first = cand
      break
  if first is None:
    return None
  pts = [first]
  for _ in range(6):
    for _try in range(100):
      nxt = place(world.room, rng, PERSON_R + 0.3, far_from=pts[-1], min_d=1.2)
      if nxt is not None and walkable(pts[-1], nxt):
        pts.append(nxt)
        break
  bot.th = math.degrees(math.atan2(first[1] - bot.y, first[0] - bot.x)) + rng.uniform(-25, 25)
  speed = 0.35
  legs = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(pts, pts[1:])]

  def path(t: float):
    # stand 3 s, walk to the next point, stand 3 s, ...
    for (a, b), length in zip(zip(pts, pts[1:]), legs):
      if t < 3.0:
        return a
      t -= 3.0
      dur = length / speed
      if t < dur:
        f = t / dur
        return (a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f)
      t -= dur
    return pts[-1]

  res = run(world, bot, "follow", 60.0, rng, person_path=path)
  res.ok = res.event is None
  return res


def join_case(seed: int) -> Result | None:
  rng = random.Random(seed)
  made = make_world(rng)
  if made is None:
    return None
  world, bot = made
  spot = place(world.room, rng, PERSON_R + 0.2, far_from=(bot.x, bot.y), min_d=1.8)
  if spot is None:
    return None
  world.person = spot
  true_rel = wrap_deg(math.degrees(math.atan2(spot[1] - bot.y, spot[0] - bot.x)) - bot.th)
  heard = true_rel + rng.gauss(0, 15)   # the microphone array is this imprecise
  start = math.hypot(spot[0] - bot.x, spot[1] - bot.y)
  res = run(world, bot, "join", 25.0, rng, voice_rel=heard)
  end = math.hypot(spot[0] - bot.x, spot[1] - bot.y)
  res.ok = end < max(2.0, start - 1.0)
  res.gap_err = end
  return res


def summarise(name: str, results: list[Result], extra: str = "") -> None:
  n = len(results)
  if n == 0:
    print(f"{name}: no runs")
    return
  contacts: dict[str, int] = {}
  for r in results:
    for kind, count in r.contacts.items():
      contacts[kind] = contacts.get(kind, 0) + count
  per = ", ".join(f"{k} {v / n:.2f}" for k, v in sorted(contacts.items())) or "none"
  print(
    f"{name}: {n} runs | ok {100 * sum(r.ok for r in results) / n:.0f}% | "
    f"{sum(r.seconds for r in results) / n:.0f} s | rolled {sum(r.travelled for r in results) / n:.1f} m | "
    f"standing {100 * sum(r.still for r in results) / n:.0f}% | touched per run: {per} | "
    f"gave up stuck {sum(r.event == 'stuck_giveup' for r in results)} {extra}"
  )


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("--runs", type=int, default=100)
  ap.add_argument("--show", type=int, default=0)
  args = ap.parse_args()
  seeds = range(args.runs)

  def collect(fn, **kw):
    return [r for r in (fn(s, **kw) for s in seeds) if r is not None]

  res = collect(roam_case, low=0, movers=0)
  for r in res:
    r.ok = r.event is None and r.coverage > 0.5
  summarise("roam, furniture only    ", res, f"| room covered {100 * sum(r.coverage for r in res) / max(1, len(res)):.0f}%")
  if args.show:
    for r in res[: args.show]:
      print("   ", r.contacts, r.event, f"cover {r.coverage:.2f}", [t for t in r.trace if t[5]][:6])
  res = collect(roam_case, low=3, movers=0)
  for r in res:
    r.ok = r.event is None and r.coverage > 0.5
  summarise("roam, 3 low things       ", res, f"| room covered {100 * sum(r.coverage for r in res) / max(1, len(res)):.0f}% | escapes {sum(r.escapes for r in res) / max(1, len(res)):.1f}")
  res = collect(roam_case, low=3, movers=0, tof=False)
  for r in res:
    r.ok = r.event is None and r.coverage > 0.5
  summarise("  same, camera alone     ", res, f"| room covered {100 * sum(r.coverage for r in res) / max(1, len(res)):.0f}% | escapes {sum(r.escapes for r in res) / max(1, len(res)):.1f}")
  res = collect(roam_case, low=0, movers=2)
  for r in res:
    r.ok = r.event is None and r.coverage > 0.5
  summarise("roam, 2 things walking   ", res, f"| room covered {100 * sum(r.coverage for r in res) / max(1, len(res)):.0f}%")
  summarise("seek, child in the open  ", collect(seek_case, hidden=False))
  summarise("seek, child hidden       ", collect(seek_case, hidden=True))
  res = collect(follow_case)
  summarise(
    "follow a strolling child ",
    res,
    f"| off the wanted distance by {sum(r.gap_err for r in res) / max(1, len(res)):.2f} m | within reach {100 * sum(r.in_reach for r in res) / max(1, len(res)):.0f}% of the time",
  )
  res = collect(join_case)
  summarise("go toward a voice        ", res, f"| ends {sum(r.gap_err for r in res) / max(1, len(res)):.1f} m from the speaker")


if __name__ == "__main__":
  main()
