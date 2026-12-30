"""Publish one-shot drive turns so the chassis can face the speaker."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

from puppet.core.audio.respeaker import signed_heading_error_deg

logger = logging.getLogger(__name__)


class DriveClient:
  """MQTT publisher for robot/drive/cmd (DoA face + timed play nudges)."""

  def __init__(
    self,
    *,
    broker: str = "127.0.0.1",
    port: int = 1883,
    cmd_topic: str = "robot/drive/cmd",
    stop_topic: str = "robot/drive/stop",
    front_deg: float = 60.0,
    deadband_deg: float = 25.0,
    max_turn_deg: float = 120.0,
    ms_per_deg: float = 8.0,
    turn_speed: int = 120,
    ttl_ms: int = 300,
    invert: bool = False,
  ) -> None:
    self.broker = broker
    self.port = port
    self.cmd_topic = cmd_topic
    self.stop_topic = stop_topic
    self.front_deg = float(front_deg)
    self.deadband_deg = float(deadband_deg)
    self.max_turn_deg = float(max_turn_deg)
    self.ms_per_deg = float(ms_per_deg)
    self.turn_speed = int(turn_speed)
    self.ttl_ms = int(ttl_ms)
    self.invert = bool(invert)
    self._client = None
    self._error: Optional[str] = None
    # Until when the last timed motion runs (monotonic): the motors are loud in the mic.
    self.moving_until = 0.0

  def start(self) -> None:
    try:
      import paho.mqtt.client as mqtt
    except ImportError:
      self._error = "paho-mqtt not installed"
      logger.warning(self._error)
      return
    client = mqtt.Client(
      mqtt.CallbackAPIVersion.VERSION2,
      client_id=f"puppet_drive_{os.getpid()}",
    )
    try:
      client.connect(self.broker, self.port, keepalive=30)
      client.loop_start()
      self._client = client
      logger.info("Drive MQTT publisher → %s @ %s:%s", self.cmd_topic, self.broker, self.port)
    except Exception as exc:  # noqa: BLE001
      self._error = str(exc)
      logger.warning("Drive MQTT connect failed: %s", exc)

  def stop(self) -> None:
    if self._client is not None:
      self._client.loop_stop()
      self._client.disconnect()
      self._client = None

  def publish_cmd(self, body: dict[str, Any]) -> dict[str, Any]:
    if self._client is None:
      return {"ok": False, "error": self._error or "mqtt not connected"}
    try:
      self._client.publish(self.cmd_topic, json.dumps(body), qos=1)
    except Exception as exc:  # noqa: BLE001
      return {"ok": False, "error": str(exc)}
    self._note_motion(body)
    return {"ok": True, "published": body}

  def _note_motion(self, body: dict[str, Any]) -> None:
    cmd = str(body.get("cmd") or "")
    if cmd in ("turn_left", "turn_right", "forward", "backward"):
      self.moving_until = time.monotonic() + max(0, int(body.get("dur") or 0)) / 1000.0
    elif cmd == "idle":
      self.moving_until = time.monotonic()

  def nudge(self, cmd: str, *, dur_ms: int, speed: int | None = None) -> dict[str, Any]:
    """One-shot timed motion (preferred for play / planner ticks)."""
    body = {
      "cmd": cmd,
      "speed": int(speed if speed is not None else self.turn_speed),
      "ttl": self.ttl_ms,
      "dur": max(0, int(dur_ms)),
    }
    return self.publish_cmd(body)

  def idle(self) -> dict[str, Any]:
    """Stop the current segment without latching estop."""
    return self.publish_cmd({"cmd": "idle"})

  def velocity(self, v_counts_s: float, w_deg_s: float, *, ttl_ms: Optional[int] = None) -> dict[str, Any]:
    """Hold a forward speed (encoder counts/s) and a turn rate (deg/s, left positive).

    The motor controller ramps to them and keeps them until the next call; a
    call that is not repeated within ``ttl_ms`` stops the robot, so this is
    sent about ten times a second while driving. (0, 0) ramps down to rest.
    """
    if self._client is None:
      return {"ok": False, "error": self._error or "mqtt not connected"}
    v = int(round(v_counts_s))
    w = int(round(w_deg_s))
    body = {"cmd": "vw", "v": v, "w": w, "ttl": int(ttl_ms if ttl_ms is not None else self.ttl_ms)}
    try:
      self._client.publish(self.cmd_topic, json.dumps(body), qos=0)
    except Exception as exc:  # noqa: BLE001
      return {"ok": False, "error": str(exc)}
    if v or w:
      self.moving_until = time.monotonic() + body["ttl"] / 1000.0
    return {"ok": True, "published": body}

  def set_odometry(self, enabled: bool, *, period_ms: int = 50) -> dict[str, Any]:
    """Enable/disable MCU ``KAL`` encoder+IMU streaming on robot/drive/odo."""
    body: dict[str, Any] = {"cmd": "kal", "on": 1 if enabled else 0}
    if enabled:
      body["period"] = max(10, min(200, int(period_ms)))
    return self.publish_cmd(body)

  def estop(self) -> dict[str, Any]:
    """Immediate estop latch (needs a later clear)."""
    if self._client is None:
      return {"ok": False, "error": self._error or "mqtt not connected"}
    try:
      self._client.publish(self.stop_topic, json.dumps({}), qos=1)
    except Exception as exc:  # noqa: BLE001
      return {"ok": False, "error": str(exc)}
    return {"ok": True, "estop": True}

  def turn_by(
    self, error_deg: float, *, source: str = "doa", limit_deg: float | None = None
  ) -> dict[str, Any]:
    """One-shot turn by a signed angle (positive = right), capped at max_turn_deg.

    ``limit_deg`` replaces the cap (the way back from a search can be longer).
    """
    cap = self.max_turn_deg if limit_deg is None else float(limit_deg)
    turn_deg = min(abs(float(error_deg)), cap)
    if turn_deg <= 0:
      return {"ok": True, "skipped": True, "error_deg": float(error_deg)}
    dur_ms = max(80, int(round(turn_deg * self.ms_per_deg)))
    cmd = "turn_right" if error_deg > 0 else "turn_left"
    body = {
      "cmd": cmd,
      "speed": self.turn_speed,
      "ttl": self.ttl_ms,
      "dur": dur_ms,
    }
    result = self.publish_cmd(body)
    if result.get("ok"):
      logger.info("Face turn (%s) err=%+.0f° → %s dur=%sms", source, error_deg, cmd, dur_ms)
    else:
      logger.warning("Face turn failed: %s", result.get("error"))
    result.update({"error_deg": float(error_deg), "turn_deg": turn_deg, "cmd": cmd, "dur": dur_ms})
    return result

  def face_azimuth(self, azimuth_deg: float) -> dict[str, Any]:
    """Turn left/right so chassis front aligns with the given DoA azimuth."""
    error = signed_heading_error_deg(azimuth_deg, front_deg=self.front_deg)
    if self.invert:
      error = -error
    if abs(error) < self.deadband_deg:
      logger.info(
        "DoA face skip (within deadband): az=%s° front=%s° err=%+.0f°",
        int(azimuth_deg) % 360,
        int(self.front_deg),
        error,
      )
      return {"ok": True, "skipped": True, "error_deg": error, "azimuth_deg": int(azimuth_deg) % 360}
    result = self.turn_by(error)
    result["azimuth_deg"] = int(azimuth_deg) % 360
    return result
