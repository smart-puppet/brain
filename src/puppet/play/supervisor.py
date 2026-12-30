"""Background play loop.

Two ways of driving. ``smooth`` (the default): eyes streams a scene ten times a
second and the navigator (nav.py) answers each with a speed and a turn rate
that the motor controller holds, so the robot moves in one curve and reacts
while it moves. ``pulse`` (the earlier way, kept as a fallback): ask for one
picture, decide, send one timed nudge, wait for it to end and for the body to
come to rest, repeat.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

from collections import deque

from puppet.mqtt.drive import DriveClient
from puppet.mqtt.scene import SceneIngest
from puppet.play.nav import NavCommand, NavConfig, Navigator
from puppet.play.odometry import OdomTracker
from puppet.play.policy import DriveNudge, PlayConfig, PlayMemory, plan

logger = logging.getLogger(__name__)

BusyFn = Callable[[], bool]

# Modes in which the wheels are the supervisor's. "roam" and "join" exist only
# with the smooth navigator.
DRIVE_MODES = ("follow", "seek", "roam", "join")


class PlaySupervisor:
  """Owns follow / seek while the voice pipeline stays free to talk.

  Safety:
  - only ``dur>0`` nudges (MCU self-limits)
  - idle when the voice pipeline is busy (thinking / speaking)
  - idle immediately on ``stop()`` / ``idle`` mode
  - ``allow_motion`` must be true to publish anything but idle
  """

  def __init__(
    self,
    *,
    scene: SceneIngest,
    drive: DriveClient,
    config: Optional[PlayConfig] = None,
    allow_motion: bool = False,
    tick_s: float = 0.15,
    cmd_topic: str = "robot/play/cmd",
    status_topic: str = "robot/play/status",
    speeds_topic: str = "robot/play/speeds",
    drive_odo_topic: str = "robot/drive/odo",
    tof_topic: str = "robot/nav/tof",
    tof_latency_ms: int = 80,
    drive_status_topic: str = "robot/drive/status",
    odom: Optional[OdomTracker] = None,
    odom_period_ms: int = 50,
    busy_fn: Optional[BusyFn] = None,
    heading_fn: Optional[Callable[[], Optional[float]]] = None,
    announce_fn: Optional[Callable[[str], None]] = None,
    settle_roll_ms: int = 450,
    settle_turn_ms: int = 200,
    navigator: str = "smooth",
    nav_config: Optional[NavConfig] = None,
    hold_fn: Optional[Callable[[], str]] = None,
    stream_hz: float = 10.0,
    scene_latency_ms: int = 120,
  ) -> None:
    self._smooth = str(navigator).strip().lower() != "pulse"
    self._nav = Navigator(nav_config or NavConfig())
    self._nav_lock = threading.Lock()
    self._hold_fn = hold_fn
    self._stream_hz = max(2.0, min(20.0, float(stream_hz)))
    self._scene_latency_s = max(0, int(scene_latency_ms)) / 1000.0
    self._pose_hist: deque[tuple[float, float, float, float]] = deque(maxlen=80)
    self._nav_seq: Any = None
    self._nav_reason = ""
    self._nav_log_at = 0.0
    self._nav_status_at = 0.0
    self._nav_zero_sent = 0
    self._nav_started_at = 0.0
    self._nav_odo_asked_at = 0.0
    self._nav_voice_seen: Optional[float] = None
    self._nav_eyes_busy = False
    self._settle_roll_s = max(0, int(settle_roll_ms)) / 1000.0
    self._settle_turn_s = max(0, int(settle_turn_ms)) / 1000.0
    self._scene = scene
    self._drive = drive
    self.cfg = config or PlayConfig()
    self.allow_motion = bool(allow_motion)
    self._tick_s = max(0.05, float(tick_s))
    self.cmd_topic = cmd_topic
    self.status_topic = status_topic
    self.speeds_topic = speeds_topic
    self.drive_odo_topic = drive_odo_topic
    # The distance sensor's own stream from eyes (fifteen a second).
    self.tof_topic = tof_topic
    self._tof_latency_s = max(0, int(tof_latency_ms)) / 1000.0
    self._tof_last: Optional[tuple[float, dict[str, Any]]] = None
    self.drive_status_topic = drive_status_topic
    self._odom = odom or OdomTracker()
    self._odom_period_ms = max(20, min(200, int(odom_period_ms)))
    self._last_capture_move_seq = -1
    self._moved_since_capture = True
    self._busy_fn = busy_fn
    self._heading_fn = heading_fn
    self._announce_fn = announce_fn
    self._lock = threading.Lock()
    self._mode = "idle"
    self._mem = PlayMemory()
    # Turn just commanded as (duration ms, yaw before): measured against the gyro
    # at the next tick, so "look all the way round" really is a full turn.
    self._pending_turn: Optional[tuple[int, float]] = None
    self._turn_calibrated = False
    self._thread: Optional[threading.Thread] = None
    self._stop = threading.Event()
    self._last_cmd: Optional[str] = None
    self._status: dict[str, Any] = {"mode": "idle", "reason": "idle"}
    self._cmd_client = None
    self._pending_announce: Optional[str] = None

  @property
  def mode(self) -> str:
    with self._lock:
      return self._mode

  def status(self) -> dict[str, Any]:
    with self._lock:
      return dict(self._status)

  def start(self) -> None:
    if self._thread is not None:
      return
    self._stop.clear()
    self._thread = threading.Thread(target=self._run, name="puppet-play", daemon=True)
    self._thread.start()
    self._start_cmd_listener()
    logger.info(
      "Play supervisor started (motion=%s tick=%.2fs)",
      "on" if self.allow_motion else "off",
      self._tick_s,
    )

  def close(self) -> None:
    self.set_mode("idle")
    self._idle(force=True)
    self._stop.set()
    if self._thread is not None:
      self._thread.join(timeout=2.0)
      self._thread = None
    if self._cmd_client is not None:
      try:
        self._cmd_client.loop_stop()
        self._cmd_client.disconnect()
      except Exception:
        pass
      self._cmd_client = None

  def start_join(self, bearing_left_deg: float) -> bool:
    """Roll toward a voice heard ``bearing_left_deg`` to the left of straight ahead."""
    if not self._smooth or not self.allow_motion or self.mode != "idle":
      return False
    self.set_mode("join", announce=False)
    pose = self._odom.pose()
    with self._nav_lock:
      # Odometry was just reset for the new mode: the heading starts at zero.
      self._nav.note_voice(float(bearing_left_deg), 0.0 if not pose.live else pose.yaw_deg, time.monotonic())
    logger.info("Play join: voice %+.0f° (left positive)", bearing_left_deg)
    return True

  def set_mode(self, mode: str, *, announce: bool = True) -> str:
    mode = (mode or "idle").strip().lower()
    allowed = ("idle",) + (DRIVE_MODES if self._smooth else ("follow", "seek"))
    if mode not in allowed:
      mode = "idle"
    busy = self._is_busy()
    with self._lock:
      previous = self._mode
      same = mode == previous
      self._mode = mode
      if not same:
        self._mem = PlayMemory()
      self._status = {
        "mode": mode,
        "reason": "start" if mode != "idle" else "idle",
        "busy": busy,
      }
      if announce and not same and mode == "seek":
        self._pending_announce = "seek"
    if not same:
      if mode in DRIVE_MODES:
        self._odom.reset()
        self._last_capture_move_seq = -1
        self._moved_since_capture = True
        self._drive.set_odometry(True, period_ms=self._odom_period_ms)
        now = time.monotonic()
        with self._nav_lock:
          self._pose_hist.clear()
          self._nav.reset(mode, now)
        self._nav_seq = None
        self._nav_reason = ""
        self._nav_zero_sent = 0
        self._nav_started_at = now
        self._nav_odo_asked_at = now
        self._nav_voice_seen = None
        self._nav_eyes_busy = False
      else:
        if self._smooth and previous in DRIVE_MODES:
          self._drive.velocity(0, 0)
        self._drive.set_odometry(False)
    if mode == "idle":
      self._idle(force=True)
    if not same:
      logger.info("Play mode → %s", mode)
      self._publish_status()
    return mode

  def take_pending_announce(self) -> Optional[str]:
    with self._lock:
      kind = self._pending_announce
      self._pending_announce = None
      return kind

  def apply_speeds(self, payload: dict[str, Any]) -> dict[str, int]:
    """Live follow-turn / seek-turn / forward from Eye sliders."""
    from puppet.play.speeds import normalize_speeds

    current = {
      "follow_turn": self.cfg.turn_speed,
      "seek_turn": self.cfg.seek_turn_speed,
      "forward": self.cfg.forward_speed,
    }
    speeds = normalize_speeds(payload, current)
    with self._lock:
      self.cfg.turn_speed = speeds["follow_turn"]
      self.cfg.seek_turn_speed = speeds["seek_turn"]
      self.cfg.forward_speed = speeds["forward"]
    self._drive.turn_speed = speeds["follow_turn"]
    logger.info(
      "Play speeds follow_turn=%s seek_turn=%s forward=%s",
      speeds["follow_turn"],
      speeds["seek_turn"],
      speeds["forward"],
    )
    return speeds

  def backup_once(self) -> None:
    """Stop follow/seek, then one timed reverse nudge."""
    self.set_mode("idle", announce=False)
    self._apply(
      DriveNudge(
        "backward",
        speed=self.cfg.backward_speed,
        dur_ms=self.cfg.backward_dur_ms,
        reason="voice_back",
      )
    )

  def path_ahead_clear(self, *, min_m: float = 0.45, timeout_s: float = 2.5) -> bool:
    """False when something is right in front of the robot.

    The distance sensor answers when it is alive: it measures, and it sees the
    floor in front of the wheels, which the camera looks over. Otherwise one
    picture is taken. Without either the answer is True: the forward nudge is
    short, and a camera that is down must not make the robot refuse to move.
    """
    alive, ahead = self.tof_ahead_m()
    if alive:
      if ahead is not None and ahead < min_m:
        logger.info("Play forward refused: the distance sensor has something %.2f m ahead", ahead)
        return False
      return True
    result = self._scene.request_capture(timeout_s=timeout_s)
    if not result.get("ok"):
      logger.info("Play forward: no picture (%s) — not checking the path", result.get("error"))
      return True
    sectors = result.get("sectors") if isinstance(result.get("sectors"), dict) else {}
    ranges = []
    for value in (result.get("closest_m"), sectors.get("center")):
      try:
        value = float(value)
      except (TypeError, ValueError):
        continue
      if value == value and value > 0:
        ranges.append(value)
    if ranges and min(ranges) < min_m:
      logger.info("Play forward refused: something %.2f m ahead", min(ranges))
      return False
    return True

  def forward_once(self) -> None:
    """Stop follow/seek, then one timed forward nudge."""
    self.set_mode("idle", announce=False)
    self._apply(
      DriveNudge(
        "forward",
        speed=self.cfg.forward_speed,
        dur_ms=self.cfg.forward_dur_ms,
        reason="voice_forward",
      )
    )

  def _start_cmd_listener(self) -> None:
    try:
      import paho.mqtt.client as mqtt
    except ImportError:
      return
    client = mqtt.Client(
      mqtt.CallbackAPIVersion.VERSION2,
      client_id=f"puppet_play_{os.getpid()}",
    )

    def _on_connect(c, userdata, flags, reason_code, properties=None):
      c.subscribe(self.cmd_topic, qos=1)
      c.subscribe(self.speeds_topic, qos=1)
      if self.drive_odo_topic:
        c.subscribe(self.drive_odo_topic, qos=0)
      if self.tof_topic:
        c.subscribe(self.tof_topic, qos=0)
      if self.drive_status_topic:
        c.subscribe(self.drive_status_topic, qos=0)

    def _on_message(c, userdata, msg):
      try:
        payload = json.loads(msg.payload.decode("utf-8"))
      except Exception:
        return
      if not isinstance(payload, dict):
        return
      topic = msg.topic or ""
      if topic == self.drive_odo_topic:
        pose = self._odom.update_kalman(payload)
        self._on_odometry(payload, pose)
        return
      if topic == self.tof_topic:
        self._on_tof(payload)
        return
      if topic == self.drive_status_topic:
        self._odom.update_status(payload)
        if payload.get("event") == "stall":
          with self._nav_lock:
            self._nav.note_stall()
        return
      if topic == self.speeds_topic:
        self.apply_speeds(payload)
        return
      mode = str(payload.get("mode") or payload.get("cmd") or "").lower()
      if mode == "dance":
        # The voice pipeline sings and dances; hand it over from the play thread.
        self.set_mode("idle", announce=False)
        with self._lock:
          self._pending_announce = "dance"
        return
      if mode in ("stop", "idle"):
        with self._lock:
          self._pending_announce = "stop_dance"
      if mode in ("stop", "idle", "back", "forward") + DRIVE_MODES[:3]:
        if mode == "back":
          self.backup_once()
        elif mode == "forward":
          self.forward_once()
        else:
          self.set_mode("idle" if mode == "stop" else mode)

    client.on_connect = _on_connect
    client.on_message = _on_message
    try:
      client.connect(self._scene.broker, self._scene.port, keepalive=30)
      client.loop_start()
      self._cmd_client = client
    except Exception as exc:  # noqa: BLE001
      logger.warning("Play cmd MQTT failed: %s", exc)

  def _publish_status(self) -> None:
    if self._cmd_client is None:
      return
    status = self.status()
    if self._smooth and status.get("mode") in DRIVE_MODES:
      # Tells eyes to send a scene for every frame instead of waiting to be asked.
      status["stream"] = True
      status["stream_hz"] = self._stream_hz
    try:
      self._cmd_client.publish(self.status_topic, json.dumps(status), qos=0)
    except Exception:
      pass

  # ------------------------------------------------------------- smooth driving

  def _on_odometry(self, payload: dict[str, Any], pose) -> None:
    """Wheel and gyro sample from the motor controller (MQTT thread, 20 a second)."""
    if not self._smooth or self.mode not in DRIVE_MODES:
      return
    now = time.monotonic()
    with self._nav_lock:
      self._pose_hist.append((now, pose.x, pose.y, pose.yaw_deg))
      self._nav.ingest_odo(payload, pose.yaw_deg, now)

  def _on_tof(self, payload: dict[str, Any]) -> None:
    """A frame of the distance sensor (MQTT thread, fifteen a second)."""
    now = time.monotonic()
    self._tof_last = (now, payload)
    if not self._smooth or self.mode not in DRIVE_MODES:
      return
    with self._nav_lock:
      at = self._pose_at(now - self._tof_latency_s)
      if at is not None:
        self._nav.ingest_tof(payload, at[0], at[1], at[2], now)

  def tof_ahead_m(self, max_age_s: float = 0.5) -> tuple[bool, Optional[float]]:
    """(the sensor is alive, nearest thing in the robot's path or None when it is clear)."""
    last = self._tof_last
    if last is None or time.monotonic() - last[0] > max_age_s:
      return False, None
    ahead = last[1].get("ahead_m")
    return True, float(ahead) if isinstance(ahead, (int, float)) else None

  def _pose_at(self, when: float) -> Optional[tuple[float, float, float]]:
    """Where the robot was when a picture was taken (the newest sample not after it)."""
    best = None
    for t, x, y, yaw in self._pose_hist:
      if t <= when or best is None:
        best = (x, y, yaw)
      else:
        break
    return best

  def _nav_tick(self, mode: str) -> None:
    now = time.monotonic()
    why_hold = ""
    if self._hold_fn is not None:
      try:
        why_hold = str(self._hold_fn() or "")
      except Exception:
        why_hold = ""
    elif self._is_busy():
      why_hold = "think"
    eyes_busy = why_hold == "think"  # speech recognition and the LLM want the GPU to themselves
    if eyes_busy != self._nav_eyes_busy:
      self._nav_eyes_busy = eyes_busy
      with self._lock:
        self._status = {**self._status, "mode": mode, "busy": eyes_busy}
      self._publish_status()

    pose = self._odom.pose()
    if not pose.live:
      # The wheel stream is not up (yet): ask again now and then, and stand still.
      if now - self._nav_odo_asked_at > 1.5:
        self._nav_odo_asked_at = now
        self._drive.set_odometry(True, period_ms=self._odom_period_ms)
        if now - self._nav_started_at > 3.0:
          logger.warning("Play %s: no wheel odometry from the drive bridge — standing still", mode)
      return

    scene = self._scene.latest_scene()
    age = self._scene.scene_age_s()
    voice = None
    if self._heading_fn is not None and mode == "follow":
      try:
        voice = self._heading_fn()
      except Exception:
        voice = None
    with self._nav_lock:
      if scene.get("stream") and scene.get("seq") != self._nav_seq and age < 1.0:
        self._nav_seq = scene.get("seq")
        taken = now - age - self._scene_latency_s
        at = self._pose_at(taken) or (pose.x, pose.y, pose.yaw_deg)
        self._nav.ingest_scene(scene, at[0], at[1], at[2], now - age)
      if voice is not None and voice != self._nav_voice_seen:
        self._nav_voice_seen = voice
        self._nav.note_voice(-float(voice), pose.yaw_deg, now)  # heading_fn: positive = right
      cmd = self._nav.step(pose.x, pose.y, pose.yaw_deg, now, hold=bool(why_hold))
      snap = self._nav.snapshot()

    if cmd.event is None:
      self._send_velocity(cmd)
    person = snap.get("person_m")
    status = {
      "mode": mode,
      "reason": cmd.reason,
      "cmd": "vw",
      "v": round(cmd.v_mps, 2),
      "w": round(cmd.w_dps),
      "person_m": person,
      "closest_m": scene.get("closest_m"),
      "tof_ahead_m": snap.get("tof_ahead_m"),
      "busy": eyes_busy,
      "nav": snap,
      "ts": time.time(),
    }
    with self._lock:
      self._status = status
    changed = cmd.reason != self._nav_reason
    if changed or now - self._nav_log_at >= 2.0:
      self._nav_log_at = now
      logger.info(
        "Play %s → %s v=%.2f m/s w=%+.0f°/s pose=%.2f,%.2f yaw=%.0f closest=%s tof=%s person=%s hits=%s track=%s",
        mode,
        cmd.reason,
        cmd.v_mps,
        cmd.w_dps,
        pose.x,
        pose.y,
        pose.yaw_deg,
        scene.get("closest_m"),
        snap.get("tof_ahead_m"),
        person,
        snap.get("hits"),
        snap.get("turn_track"),
      )
    if changed or now - self._nav_status_at >= 1.0:
      self._nav_status_at = now
      self._publish_status()
    self._nav_reason = cmd.reason

    if cmd.event is not None:
      logger.info("Play %s ended: %s", mode, cmd.event)
      self._drive.velocity(0, 0)
      self.set_mode("idle", announce=False)
      if self._announce_fn is not None and cmd.event != "arrived":
        try:
          self._announce_fn("stuck" if cmd.event == "stuck_giveup" else cmd.event)
        except Exception:
          logger.exception("Play announce failed (%s)", cmd.event)

  def _send_velocity(self, cmd: NavCommand) -> None:
    if not self.allow_motion:
      return
    if cmd.v_mps == 0.0 and cmd.w_dps == 0.0:
      # A few zeros ramp the chassis down; after that the controller is at rest.
      self._nav_zero_sent += 1
      if self._nav_zero_sent > 5:
        return
    else:
      self._nav_zero_sent = 0
    self._drive.velocity(cmd.v_mps / self._nav.cfg.meters_per_count, cmd.w_dps)
    self._last_cmd = "vw"

  def _is_busy(self) -> bool:
    return self._busy_fn is not None and bool(self._busy_fn())

  def _idle(self, *, force: bool = False) -> None:
    if not force and self._last_cmd == "idle":
      return
    self._drive.idle()
    self._last_cmd = "idle"

  def _calibrate_turn(self, pose) -> None:
    """Learn how long the chassis takes per degree from the last turn and the gyro.

    The look-around and the turn-to-person durations are computed from
    ``turn_ms_per_deg``. Its configured value is for one speed; the speeds are
    set on the HMI, so with a slow setting a "full turn" stopped after a third
    of the circle and reported that nobody was there.
    """
    pending, self._pending_turn = self._pending_turn, None
    if pending is None or not getattr(pose, "live", False):
      return
    dur_ms, yaw_before = pending
    turned = abs(((float(pose.yaw_deg) - yaw_before + 180.0) % 360.0) - 180.0)
    if dur_ms < 150 or turned < 5.0:
      return  # too small to measure, or the wheels were blocked
    observed = dur_ms / turned
    if not 3.0 <= observed <= 80.0:
      return
    with self._lock:
      old = float(self.cfg.turn_ms_per_deg)
      value = observed if not self._turn_calibrated else 0.6 * old + 0.4 * observed
      self._turn_calibrated = True
      self.cfg.turn_ms_per_deg = max(1, int(round(value)))
      new = self.cfg.turn_ms_per_deg
    if abs(new - old) >= 2:
      logger.info(
        "Play turn calibration: %d ms turned %.0f° → %d ms per degree (was %d)",
        dur_ms,
        turned,
        new,
        int(old),
      )

  def _apply(self, nudge) -> None:
    if nudge.cmd == "idle":
      self._idle()
      return
    if not self.allow_motion:
      logger.warning("Play would %s dur=%sms but allow_motion=false", nudge.cmd, nudge.dur_ms)
      self._idle()
      return
    result = self._drive.nudge(nudge.cmd, dur_ms=nudge.dur_ms, speed=nudge.speed)
    if result.get("ok"):
      self._last_cmd = nudge.cmd
      if nudge.dur_ms > 0:
        self._moved_since_capture = True
      logger.info(
        "Play drive %s speed=%s dur=%sms reason=%s",
        nudge.cmd,
        nudge.speed,
        nudge.dur_ms,
        nudge.reason,
      )
    else:
      logger.warning("Play nudge failed: %s", result.get("error"))

  def _run(self) -> None:
    last_busy: Optional[bool] = None
    while True:
      with self._lock:
        driving = self._smooth and self._mode in DRIVE_MODES
      if self._stop.wait(1.0 / self._stream_hz if driving else self._tick_s):
        break
      with self._lock:
        mode = self._mode
      if self._smooth and mode in DRIVE_MODES:
        kind = self.take_pending_announce()
        if kind:
          # The count before hide and seek: stand still while it is spoken.
          self._drive.velocity(0, 0)
          if self._announce_fn is not None:
            try:
              self._announce_fn(kind)
            except Exception:
              logger.exception("Play announce failed (%s)", kind)
          with self._nav_lock:
            self._nav.reset(mode, time.monotonic())
          continue
        try:
          self._nav_tick(mode)
        except Exception:
          logger.exception("Play navigator tick failed — stopping")
          self._drive.velocity(0, 0)
          self.set_mode("idle", announce=False)
        continue
      busy = self._is_busy()
      if mode in ("follow", "seek") and busy != last_busy:
        last_busy = busy
        with self._lock:
          self._status = {**self._status, "mode": mode, "busy": busy}
        self._publish_status()
      # Run seek/found announce even while the voice pipeline is busy — otherwise
      # the 1–10 count waits until chat TTS / Silero goes quiet ("started later").
      kind = self.take_pending_announce()
      if kind:
        if kind == "seek":
          self._idle(force=True)
        if self._announce_fn is not None:
          try:
            self._announce_fn(kind)
          except Exception:
            logger.exception("Play announce failed (%s)", kind)
        continue
      if mode == "idle":
        last_busy = None
        continue
      if busy:
        # Skip motion ticks; status.busy pauses the DeepStream camera pipeline.
        continue
      if self._odom.is_unsticking():
        # Let the MCU auto-unstick sequence finish without preempting it.
        continue
      cur_seq = self._odom.move_seq()
      reset_floor = self._moved_since_capture or (cur_seq != self._last_capture_move_seq)
      result = self._scene.request_capture(reset_floor=reset_floor)
      self._last_capture_move_seq = cur_seq
      self._moved_since_capture = False
      if not result.get("ok"):
        age = self._scene.scene_age_s()
        cached = self._scene.latest_scene()
        if cached and age < 2.5:
          logger.warning(
            "Play capture failed (%s); using cached scene age=%.1fs",
            result.get("error"),
            age,
          )
          result = {"ok": True, **cached}
        else:
          logger.warning("Play capture failed: %s", result.get("error"))
          # Do not publish idle — that stops the chassis while DoA face-turns still work.
          continue
      with self._lock:
        mem = self._mem
        cfg = self.cfg
        mode_now = self._mode
      heading_error_deg = None
      if self._heading_fn is not None:
        try:
          heading_error_deg = self._heading_fn()
        except Exception:
          heading_error_deg = None
      odom_pose = self._odom.pose()
      self._calibrate_turn(odom_pose)
      nudge = plan(
        mode_now,
        result,
        mem,
        cfg,
        heading_error_deg=heading_error_deg,
        odom_pose=odom_pose,
      )
      person = nudge.person or {}
      status = {
        "mode": mode_now,
        "reason": nudge.reason,
        "cmd": nudge.cmd,
        "dur": nudge.dur_ms,
        "person_m": person.get("dist_m"),
        "person_side": person.get("bearing"),
        "closest_m": result.get("closest_m"),
        "busy": False,
        "ts": time.time(),
      }
      if mode_now == "seek" and getattr(mem, "explore", None) is not None:
        status["explore"] = mem.explore.snapshot()
      with self._lock:
        self._status = status
      logger.info(
        "Play %s → %s (%s) person=%s/%s closest=%s floor=%s",
        mode_now,
        nudge.cmd,
        nudge.reason,
        person.get("bearing"),
        person.get("dist_m"),
        result.get("closest_m"),
        result.get("floor_ahead_pct"),
      )
      if mode_now == "seek" and status.get("explore"):
        exp = status["explore"]
        logger.info(
          "Play explore frontiers=%s known=%s pose=%.2f,%.2f yaw=%.0f odom=%s",
          exp.get("frontiers"),
          exp.get("known"),
          exp.get("x") or 0.0,
          exp.get("y") or 0.0,
          exp.get("yaw") or 0.0,
          "live" if exp.get("odom_live") else "dr",
        )
      self._apply(nudge)
      if (
        nudge.cmd in ("turn_left", "turn_right")
        and nudge.dur_ms > 0
        and self.allow_motion
        and getattr(odom_pose, "live", False)
      ):
        self._pending_turn = (int(nudge.dur_ms), float(odom_pose.yaw_deg))
      self._publish_status()
      if nudge.reason in ("found", "giveup", "nofollow"):
        self.set_mode("idle", announce=False)
        if self._announce_fn is not None:
          try:
            self._announce_fn(nudge.reason)
          except Exception:
            logger.exception("Play announce failed (%s)", nudge.reason)
        continue
      if nudge.dur_ms > 0 and nudge.cmd != "idle":
        # A new dur>0 command preempts the chassis. Finish this sweep first, then
        # let the body come to rest: the tall puppet rocks after a roll, and a
        # picture taken while it nods at the floor reads "something 0.5 m ahead".
        settle_s = self._settle_roll_s if nudge.cmd in ("forward", "backward") else self._settle_turn_s
        self._stop.wait(min(nudge.dur_ms, 8000) / 1000.0 + settle_s)
