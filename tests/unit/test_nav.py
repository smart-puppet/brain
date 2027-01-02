"""The continuous navigator (puppet.play.nav) and the rooms it is tried in."""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sim"))

import nav_sim as sim  # noqa: E402

from puppet.play.nav import LocalMap, NavConfig, Navigator, StuckMonitor, corridor_clearance, wrap_deg  # noqa: E402
from puppet.play.odometry import OdomTracker  # noqa: E402

import numpy as np  # noqa: E402

FOV = 75.0


def _scene(ranges, objects=()):
  return {"ranges": list(ranges), "fov_deg": FOV, "range_max_m": 4.0, "objects": list(objects)}


def _wall(dist, bins=25):
  return [dist] * bins


def test_forward_roll_moves_the_pose_forward_on_this_chassis() -> None:
  # Measured on the robot: the counts go down when it rolls forward.
  odom = OdomTracker(meters_per_count=0.0000813, forward_count_sign=-1.0)
  odom.update_kalman({"t_ms": 1000, "left": 0, "right": 0, "gz": 0}, now=1.0)
  pose = odom.update_kalman({"t_ms": 1100, "left": -1100, "right": -1100, "gz": 0}, now=1.1)
  assert 0.085 < pose.x < 0.095


def test_gyro_offset_is_learnt_standing_and_the_heading_holds() -> None:
  # Measured on the robot: -18 LSB about the vertical at rest. Unnoticed, the heading ran off by 38 degrees a minute.
  odom = OdomTracker(meters_per_count=0.0000813, forward_count_sign=-1.0)
  t_ms = 0
  for _ in range(200):   # ten seconds standing
    t_ms += 50
    pose = odom.update_kalman({"t_ms": t_ms, "left": 0, "right": 0, "gz": -18, "ax": 0, "ay": 0, "az": 16384}, now=t_ms / 1000)
  assert abs(pose.yaw_deg) < 0.3
  assert abs(odom.gyro_bias_dps() + 0.63) < 0.05
  # A turn to the left at 30 deg/s for 3 s reads 30/0.035 - 18 LSB; the wheels count while it lasts.
  left = right = 0
  for _ in range(60):
    t_ms += 50
    left += 20
    right -= 20
    pose = odom.update_kalman(
      {"t_ms": t_ms, "left": left, "right": right, "gz": int(30 / 0.035) - 18, "ax": 0, "ay": 0, "az": 16384, "w_ref": 30},
      now=t_ms / 1000,
    )
  assert 87.0 < pose.yaw_deg < 93.0
  odom.reset()             # a new trip keeps what was learnt about the sensor
  assert odom.gyro_bias_dps() is not None


def test_corridor_is_blocked_only_by_what_lies_in_it() -> None:
  pts = np.array([[1.0, 0.0], [1.0, 0.6]], dtype=np.float32)   # one ahead, one off to the left
  clear = corridor_clearance(pts, np.array([0.0, -40.0, 31.0], dtype=np.float32), 0.3, 3.0)
  assert clear[0] < 1.0          # straight ahead: the first point
  assert clear[1] == 3.0         # to the right: nothing
  assert clear[2] < 1.3          # toward the second point


def test_what_the_camera_sees_through_is_forgotten_within_a_second() -> None:
  m = LocalMap(NavConfig())
  m.add_scan(0, 0, 0, _wall(1.0), FOV, 4.0, now=0.0)
  assert len(m) > 5
  m.add_scan(0, 0, 0, [None] * 25, FOV, 4.0, now=0.2)   # missing in one picture: could be the sensor
  assert len(m) > 5
  m.add_scan(0, 0, 0, [None] * 25, FOV, 4.0, now=0.8)   # still missing: whoever stood there walked away
  assert len(m) == 0


def test_what_left_the_picture_is_remembered_and_then_fades() -> None:
  cfg = NavConfig()
  m = LocalMap(cfg)
  m.add_scan(0, 0, 0, _wall(1.0), FOV, 4.0, now=0.0)
  m.add_scan(0, 0, 120, [None] * 25, FOV, 4.0, now=1.0)   # turned away: the wall is out of view
  assert len(m) > 5
  m.add_scan(0, 0, 120, [None] * 25, FOV, 4.0, now=cfg.memory_s + 2.0)
  assert len(m) == 0


def test_open_room_means_full_speed_straight_on() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.0)
  cmd = nav.step(0, 0, 0, 0.05)
  assert cmd.v_mps > 0.14 and abs(cmd.w_dps) < 5


def test_slows_before_a_wall_and_turns_instead_of_touching_it() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  nav.ingest_scene(_scene(_wall(0.45)), 0, 0, 0, 0.0)       # 0.55 m from the wheels: less than slow_m
  near = nav.step(0, 0, 0, 0.05)
  nav.ingest_scene(_scene(_wall(0.2)), 0, 0, 0, 0.1)        # 0.2 m from the lens, 0.3 m from the wheels
  at = nav.step(0, 0, 0, 0.15)
  assert near.v_mps < 0.14
  assert at.v_mps == 0.0 and abs(at.w_dps) > 15   # turns on the spot


def test_goes_round_an_obstacle_on_the_open_side() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  ranges = [None] * 12 + [0.45] * 13       # blocked ahead and to the right, open to the left
  nav.ingest_scene(_scene(ranges), 0, 0, 0, 0.0)
  cmd = nav.step(0, 0, 0, 0.05)
  assert cmd.w_dps > 10


def test_stands_still_without_a_fresh_picture_and_while_someone_talks() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.0)
  assert nav.step(0, 0, 0, 0.1).v_mps > 0
  assert nav.step(0, 0, 0, 0.1, hold=True).reason == "listen"
  blind = nav.step(0, 0, 0, 2.0)
  assert blind.reason == "blind" and blind.v_mps == 0 and blind.w_dps == 0


def test_follow_keeps_its_distance_and_does_not_creep_back_and_forth() -> None:
  nav = Navigator(NavConfig(follow_stop_m=1.2), rng=random.Random(1))
  nav.reset("follow", 0.0)

  def see(dist, bearing, t):
    person = {"label": "person", "conf": 0.8, "dist_m": dist, "bearing_deg": bearing}
    nav.ingest_scene(_scene([None] * 25, [person]), 0, 0, 0, t)
    return nav.step(0, 0, 0, t + 0.01)

  far = see(2.5, 0.0, 0.0)
  assert far.v_mps > 0.12 and far.reason == "approach"
  assert see(1.2, 0.0, 0.2).v_mps == 0.0            # near enough: stop
  assert see(1.35, 0.0, 0.4).v_mps == 0.0           # a wobble in the measured distance: stay
  assert see(1.7, 0.0, 0.6).v_mps > 0.0             # they really moved on
  side = see(1.2, 25.0, 0.8)
  assert side.v_mps == 0.0 and side.w_dps > 10      # keeps them in the middle of the picture


def test_the_person_followed_is_not_an_obstacle() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("follow", 0.0)
  ranges = [None] * 10 + [2.0] * 5 + [None] * 10    # their legs, straight ahead
  person = {"label": "person", "conf": 0.8, "dist_m": 2.0, "bearing_deg": 0.0}
  nav.ingest_scene(_scene(ranges, [person]), 0, 0, 0, 0.0)
  cmd = nav.step(0, 0, 0, 0.05)
  assert cmd.reason == "approach" and abs(cmd.w_dps) < 8


def test_seek_finds_a_person_seen_twice_within_reach() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("seek", 0.0)
  person = {"label": "person", "conf": 0.8, "dist_m": 1.8, "bearing_deg": 10.0}
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.0)
  nav.step(0, 0, 0, 0.05)
  nav.ingest_scene(_scene([None] * 25, [person]), 0, 0, 20, 2.0)   # turns up while it looks round
  assert nav.step(0, 0, 20, 2.05).event is None      # once could be the detector
  nav.ingest_scene(_scene([None] * 25, [person]), 0, 0, 20, 2.1)
  assert nav.step(0, 0, 20, 2.15).event == "found"


def _look_round(nav, start: float, person=None, *, every: int = 1) -> tuple[float, object]:
  """Turn with the navigator until the look round is over (or something ends the game)."""
  now, yaw, cmd = start, 0.0, None
  for k in range(400):
    now += 0.1
    rel = wrap_deg(person[1] - yaw) if person else 99.0
    seen = [{"label": "person", "conf": 0.8, "dist_m": person[0], "bearing_deg": rel}] if abs(rel) < 35 else []
    nav.ingest_scene(_scene([None] * 25, seen), 0, 0, yaw, now)
    cmd = nav.step(0, 0, yaw, now + 0.02)
    if cmd.event is not None or cmd.reason != "look":
      break
    yaw = wrap_deg(yaw + cmd.w_dps * 0.1)
  return now, cmd


def test_whoever_still_stands_there_after_the_count_is_found_only_after_a_look_round() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("seek", 0.0)
  now, cmd = _look_round(nav, 0.0, person=(1.4, 0.0))
  assert cmd.event == "found"
  assert now > 8.0   # it turned all the way round first, and did not shout "found" into their face


def test_someone_else_seen_during_the_look_round_is_found_at_once() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("seek", 0.0)
  stays = {"label": "person", "conf": 0.8, "dist_m": 1.4, "bearing_deg": 0.0}
  for k in range(8):
    nav.ingest_scene(_scene([None] * 25, [stays]), 0, 0, 0, k * 0.1)
    assert nav.step(0, 0, 0, k * 0.1 + 0.02).event is None
  hider = {"label": "person", "conf": 0.8, "dist_m": 1.9, "bearing_deg": -25.0}   # 0.9 m from where the other stands
  nav.ingest_scene(_scene([None] * 25, [stays, hider]), 0, 0, 0, 1.0)
  nav.step(0, 0, 0, 1.02)
  nav.ingest_scene(_scene([None] * 25, [stays, hider]), 0, 0, 0, 1.1)
  assert nav.step(0, 0, 0, 1.12).event == "found"


def test_follow_comes_to_a_child_who_stands_a_step_away() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("follow", 0.0)
  cmd = None
  for k in range(6):
    child = {"label": "person", "conf": 0.8, "dist_m": 0.8, "bearing_deg": 0.0}   # where they stood and called "Komm!"
    nav.ingest_scene(_scene([None] * 25, [child]), 0, 0, 0, k * 0.1)
    cmd = nav.step(0, 0, 0, k * 0.1 + 0.02)
  assert cmd.reason == "approach" and cmd.v_mps > 0.05
  for k in range(6, 12):
    child = {"label": "person", "conf": 0.8, "dist_m": 0.58, "bearing_deg": 0.0}
    nav.ingest_scene(_scene([None] * 25, [child]), 0, 0, 0, k * 0.1)
    cmd = nav.step(0, 0, 0, k * 0.1 + 0.02)
  assert cmd.reason == "close" and cmd.v_mps == 0.0


def _odo(counts, pwm=80.0, v_ref=800.0, w_ref=0.0):
  return {"left": counts, "right": counts, "pwm_l": pwm, "pwm_r": pwm, "v_ref": v_ref, "w_ref": w_ref}


def _tof(ahead=None, ranges=None, cliff=None):
  return {"ranges": ranges or [None] * 25, "covered": [True] * 25, "fov_deg": FOV, "ahead_m": ahead, "cliff_m": cliff}


def test_distance_sensor_stops_a_roll_into_what_the_camera_looks_over() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.0)        # the camera: nothing in the way
  assert nav.step(0, 0, 0, 0.05).v_mps > 0.1
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.1)
  nav.ingest_tof(_tof(ahead=0.15), 0, 0, 0, 0.12)            # a toy right in front of the wheels
  cmd = nav.step(0, 0, 0, 0.15)
  assert cmd.v_mps == 0.0 and abs(cmd.w_dps) >= 20.0         # stops, and turns away instead of freezing
  # ... and remembers it, so the next step steers round it without the sensor having to say so again.
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.9)
  assert nav.step(0, 0, 0, 0.95).v_mps == 0.0


def test_distance_sensor_obstacles_are_remembered_until_the_sensor_sees_through_them() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  ranges = [None] * 25
  ranges[12] = 0.7                                            # a toy straight ahead
  nav.ingest_tof(_tof(ahead=0.7, ranges=ranges), 0, 0, 0, 0.0)
  assert len(nav.map) == 1
  # The camera looks over it: a picture with nothing in it does not make the toy go away ...
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 0.1)
  assert len(nav.map) == 1
  # ... not even when the robot has turned and the sensor no longer points at it.
  away = _tof()
  away["covered"] = [False] * 25
  nav.ingest_tof(away, 0, 0, 60, 0.2)
  assert len(nav.map) == 1
  # The sensor looking at the spot again and finding the floor free does.
  nav.ingest_tof(_tof(), 0, 0, 0, 0.9)
  assert len(nav.map) == 0


def test_distance_sensor_does_not_erase_what_only_the_camera_sees() -> None:
  # The sensor looks under a table top; the camera's memory of it stays.
  m = LocalMap(NavConfig())
  m.add_scan(0, 0, 0, _wall(1.0), FOV, 4.0, now=0.0)
  before = len(m)
  m.add_tof(0, 0, 0, [None] * 25, [True] * 25, FOV, now=0.1)
  assert len(m) == before


def test_old_distance_sensor_data_does_not_hold_the_robot() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(1))
  nav.reset("roam", 0.0)
  nav.ingest_tof(_tof(ahead=0.2), 0, 0, 0, 0.0)
  nav.map.clear()
  nav.ingest_scene(_scene([None] * 25), 0, 0, 0, 2.0)
  assert nav.step(0, 0, 0, 2.05).v_mps > 0.1                  # two seconds old: the sensor is not believed any more


def test_wheels_that_do_not_turn_are_noticed() -> None:
  mon = StuckMonitor(NavConfig())
  for i in range(30):
    mon.ingest(_odo(0), 0.0, i * 0.05)                # asked to roll, counts stand still
  assert mon.check(1.5) == "wheels"


def test_rolling_as_asked_is_not_stuck() -> None:
  mon = StuckMonitor(NavConfig())
  for i in range(30):
    mon.ingest(_odo(-800 * 0.05 * i), 0.0, i * 0.05)  # forward: counts go down
  assert mon.check(1.5) is None


def test_a_turn_that_does_not_turn_is_noticed() -> None:
  mon = StuckMonitor(NavConfig())
  for i in range(40):
    mon.ingest(_odo(0, v_ref=0.0, w_ref=40.0), 0.0, i * 0.05)
  assert mon.check(2.0) == "turn"


def test_motors_at_full_power_are_noticed() -> None:
  mon = StuckMonitor(NavConfig())
  for i in range(30):
    mon.ingest(_odo(-800 * 0.05 * i, pwm=240.0), 0.0, i * 0.05)
  assert mon.check(1.5) == "push"


def test_stuck_backs_out_marks_the_spot_and_turns_away() -> None:
  nav = Navigator(NavConfig(), rng=random.Random(3))
  nav.reset("roam", 0.0)
  t = 0.0
  x = 0.0
  reasons = []
  for i in range(200):
    t = i * 0.1
    nav.ingest_scene(_scene([None] * 25), x, 0, 0, t)
    if i == 10:
      held_at = x
      nav.note_stall()                                 # the motor controller: wheels held
    for k in range(2):
      nav.ingest_odo(_odo(-x / 0.0000813, v_ref=0.0), 0.0, t + k * 0.05)
    cmd = nav.step(x, 0, 0, t + 0.01)
    x += cmd.v_mps * 0.1
    reasons.append(cmd.reason)
    if cmd.reason == "unstick" and cmd.v_mps == 0 and abs(cmd.w_dps) > 0:
      break
  assert "stuck:stall" in reasons
  assert x < held_at - 0.08                            # backed out (a little: nothing looks backwards)
  assert len(nav.map) >= 3                             # and remembers where it was held
  assert abs(cmd.w_dps) >= 25                          # then turns away


def test_gives_up_and_asks_for_help_after_repeated_failures() -> None:
  cfg = NavConfig(escape_max=2)
  nav = Navigator(cfg, rng=random.Random(3))
  nav.reset("roam", 0.0)
  event = None
  for i in range(600):
    t = i * 0.1
    nav.ingest_scene(_scene([None] * 25), 0, 0, 0, t)
    nav.note_stall()                                   # held whatever it tries
    cmd = nav.step(0, 0, 0, t + 0.01)
    if cmd.event:
      event = cmd.event
      break
  assert event == "stuck_giveup"


# ---- simulated rooms -----------------------------------------------------

SEEDS = range(16)


def _runs(fn, **kw):
  return [r for s in SEEDS if (r := fn(s, **kw)) is not None]


def test_roaming_a_furnished_room_does_not_touch_the_furniture() -> None:
  results = _runs(sim.roam_case, low=0, movers=0, seconds=60.0)
  assert sum(r.contacts.get("wall", 0) for r in results) <= 1
  assert all(r.event is None for r in results)
  assert sum(r.travelled for r in results) / len(results) > 5.0   # and it does move


def test_gets_free_of_things_the_camera_cannot_see() -> None:
  results = _runs(sim.roam_case, low=3, movers=0, seconds=90.0)
  held = sum(r.contacts.get("low", 0) for r in results)
  assert held >= 5                                               # the test does exercise it
  assert sum(r.event == "stuck_giveup" for r in results) <= 1
  assert sum(r.travelled for r in results) / len(results) > 5.0


def test_hide_and_seek_in_simulated_rooms() -> None:
  open_ = _runs(sim.seek_case, hidden=False)
  hidden = _runs(sim.seek_case, hidden=True)
  assert sum(r.ok for r in open_) >= len(open_) - 1
  assert sum(r.ok for r in hidden) >= 0.8 * len(hidden)
  assert sum(r.contacts.get("wall", 0) for r in open_ + hidden) <= 1


def test_follow_in_simulated_rooms() -> None:
  results = _runs(sim.follow_case)
  assert sum(r.event == "nofollow" for r in results) <= 0.2 * len(results)
  assert sum(r.in_reach for r in results) / len(results) > 0.85


def test_goes_toward_a_voice() -> None:
  results = _runs(sim.join_case)
  assert sum(r.ok for r in results) >= 0.8 * len(results)
