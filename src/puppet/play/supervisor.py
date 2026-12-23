"""Background play loop: capture scene → policy → timed drive nudges."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from typing import Any, Callable, Optional

from puppet.mqtt.drive import DriveClient
from puppet.mqtt.scene import SceneIngest
from puppet.play.odometry import OdomTracker
from puppet.play.policy import DriveNudge, PlayConfig, PlayMemory, plan

logger = logging.getLogger(__name__)

BusyFn = Callable[[], bool]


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
    drive_status_topic: str = "robot/drive/status",
    odom: Optional[OdomTracker] = None,
    odom_period_ms: int = 50,
    busy_fn: Optional[BusyFn] = None,
    heading_fn: Optional[Callable[[], Optional[float]]] = None,
    announce_fn: Optional[Callable[[str], None]] = None,
    settle_roll_ms: int = 450,
    settle_turn_ms: int = 200,
  ) -> None:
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

  def set_mode(self, mode: str, *, announce: bool = True) -> str:
    mode = (mode or "idle").strip().lower()
    if mode not in ("idle", "follow", "seek"):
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
      if mode in ("follow", "seek"):
        self._odom.reset()
        self._last_capture_move_seq = -1
        self._moved_since_capture = True
        self._drive.set_odometry(True, period_ms=self._odom_period_ms)
      else:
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
    """False when the camera sees something right in front of the robot.

    Without a picture the answer is True: the forward nudge is short, and a
    camera that is down must not make the robot refuse to move.
    """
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
        self._odom.update_kalman(payload)
        return
      if topic == self.drive_status_topic:
        self._odom.update_status(payload)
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
      if mode in ("stop", "idle", "follow", "seek", "back", "forward"):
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
    try:
      self._cmd_client.publish(self.status_topic, json.dumps(self.status()), qos=0)
    except Exception:
      pass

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
    while not self._stop.wait(self._tick_s):
      with self._lock:
        mode = self._mode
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
