"""2D pose tracker fusing Balboa 32U4 wheel encoders + LSM6 gyro (robot/drive/odo)."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class Pose2D:
  x: float = 0.0
  y: float = 0.0
  yaw_deg: float = 0.0
  live: bool = False
  samples: int = 0


def _wrap_deg(angle: float) -> float:
  return (angle + 180.0) % 360.0 - 180.0


def _delta_u32(curr: int, prev: int) -> int:
  return (curr - prev) & 0xFFFFFFFF


class OdomTracker:
  """Integrate MCU ``KAL`` packets (wheel encoders L/R + LSM6 gz) into 2D pose.

  Coordinate convention matches ``OccupancyMap``:
  +x forward (m), +y left (m), yaw 0 = +x, left turn increases yaw_deg.
  """

  def __init__(
    self,
    *,
    meters_per_count: float = 0.00028,
    wheel_base_m: float = 0.105,
    gyro_deg_per_s_per_lsb: float = 0.035,
    gyro_z_sign: float = 1.0,
    gyro_deadband_lsb: int = 8,
    stale_s: float = 1.5,
    forward_count_sign: float = 1.0,
  ) -> None:
    # On this chassis the encoder counts go DOWN when it rolls forward. With the
    # sign wrong the pose moved backwards while the robot drove forwards, and
    # every map built on it put the obstacles in the wrong place.
    self.forward_count_sign = 1.0 if float(forward_count_sign) >= 0 else -1.0
    self.meters_per_count = max(1e-6, float(meters_per_count))
    self.wheel_base_m = max(0.02, float(wheel_base_m))
    self.gyro_deg_per_s_per_lsb = float(gyro_deg_per_s_per_lsb)
    self.gyro_z_sign = 1.0 if float(gyro_z_sign) >= 0 else -1.0
    self.gyro_deadband_lsb = max(0, int(gyro_deadband_lsb))
    self.stale_s = max(0.2, float(stale_s))

    self._lock = threading.Lock()
    self._x = 0.0
    self._y = 0.0
    self._yaw_deg = 0.0
    self._last_t_ms: Optional[int] = None
    self._last_l: Optional[int] = None
    self._last_r: Optional[int] = None
    self._g_vec: Optional[tuple[float, float, float]] = None
    self._last_rx_mono = 0.0
    self._samples = 0
    self._move_seq = 0
    self._unstick_until = 0.0
    # What the gyro reads about the vertical while the robot stands (LSB). On
    # the robot that is -18 LSB = -0.64 deg/s: more than the deadband, so the
    # heading ran away by 38 degrees a minute and everything remembered about
    # the room turned with it. Learnt whenever the wheels stand still, and kept
    # across resets (it belongs to the sensor, not to the trip).
    self._gyro_bias: Optional[float] = None
    self._still_samples = 0

  def reset(self) -> None:
    with self._lock:
      self._x = 0.0
      self._y = 0.0
      self._yaw_deg = 0.0
      self._last_t_ms = None
      self._last_l = None
      self._last_r = None
      self._g_vec = None
      self._samples = 0
      self._still_samples = 0
      self._move_seq += 1

  def pose(self, *, now: Optional[float] = None) -> Pose2D:
    t = time.monotonic() if now is None else float(now)
    with self._lock:
      live = self._samples >= 2 and (t - self._last_rx_mono) <= self.stale_s
      return Pose2D(
        x=self._x,
        y=self._y,
        yaw_deg=self._yaw_deg,
        live=live,
        samples=self._samples,
      )

  def gyro_bias_dps(self) -> Optional[float]:
    """The gyro's offset about the vertical in deg/s, None until the robot has stood still once."""
    with self._lock:
      return None if self._gyro_bias is None else self._gyro_bias * self.gyro_deg_per_s_per_lsb

  def move_seq(self) -> int:
    with self._lock:
      return self._move_seq

  def is_unsticking(self, *, now: Optional[float] = None) -> bool:
    t = time.monotonic() if now is None else float(now)
    with self._lock:
      return t < self._unstick_until

  def update_status(self, payload: dict[str, Any], *, now: Optional[float] = None) -> None:
    """Track MCU auto-unstick maneuvers published on robot/drive/status."""
    if not isinstance(payload, dict):
      return
    t = time.monotonic() if now is None else float(now)
    event = str(payload.get("event") or "").lower()
    if event == "unstick":
      moves = payload.get("moves")
      total_ms = 0
      if isinstance(moves, list):
        for step in moves:
          if isinstance(step, dict):
            try:
              total_ms += max(0, int(step.get("dur") or 0)) + 100
            except (TypeError, ValueError):
              pass
      dur_s = max(0.8, min(6.0, total_ms / 1000.0)) if total_ms > 0 else 1.5
      with self._lock:
        self._unstick_until = max(self._unstick_until, t + dur_s)
        self._move_seq += 1
    elif event == "stuck" or payload.get("alert") == "stuck":
      with self._lock:
        self._unstick_until = max(self._unstick_until, t + 1.0)
        self._move_seq += 1

  def update_kalman(self, payload: dict[str, Any], *, now: Optional[float] = None) -> Pose2D:
    """Ingest one ``robot/drive/odo`` packet from ``KAL 1``."""
    t = time.monotonic() if now is None else float(now)
    try:
      t_ms = int(payload["t_ms"])
      left = int(payload["left"])
      right = int(payload["right"])
    except (KeyError, TypeError, ValueError):
      return self.pose(now=t)

    def _opt_int(key: str) -> Optional[int]:
      val = payload.get(key)
      if val is None:
        return None
      try:
        return int(val)
      except (TypeError, ValueError):
        return None

    gx, gy, gz = _opt_int("gx"), _opt_int("gy"), _opt_int("gz")
    ax, ay, az = _opt_int("ax"), _opt_int("ay"), _opt_int("az")

    with self._lock:
      self._last_rx_mono = t
      self._samples += 1

      if ax is not None and ay is not None and az is not None:
        norm = math.sqrt(ax * ax + ay * ay + az * az)
        if 8000.0 <= norm <= 28000.0:
          ux, uy, uz = ax / norm, ay / norm, az / norm
          if self._g_vec is None:
            self._g_vec = (ux, uy, uz)
          else:
            # Slow EMA tracks upright/tilted PCB gravity axis regardless of mounting.
            a = 0.05
            gx0, gy0, gz0 = self._g_vec
            nx = gx0 * (1.0 - a) + ux * a
            ny = gy0 * (1.0 - a) + uy * a
            nz = gz0 * (1.0 - a) + uz * a
            nn = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
            self._g_vec = (nx / nn, ny / nn, nz / nn)

      if self._last_t_ms is None or self._last_l is None or self._last_r is None:
        self._last_t_ms = t_ms
        self._last_l = left
        self._last_r = right
        return Pose2D(self._x, self._y, self._yaw_deg, live=False, samples=self._samples)

      dt_ms = _delta_u32(t_ms, self._last_t_ms)
      dl = left - self._last_l
      dr = right - self._last_r
      self._last_t_ms = t_ms
      self._last_l = left
      self._last_r = right

      # Reject reset / pause gaps or corrupted jumps.
      if dt_ms <= 0 or dt_ms > 500 or abs(dl) > 20000 or abs(dr) > 20000:
        return Pose2D(self._x, self._y, self._yaw_deg, live=True, samples=self._samples)

      dt_s = dt_ms / 1000.0
      ds_l = dl * self.meters_per_count * self.forward_count_sign
      ds_r = dr * self.meters_per_count * self.forward_count_sign
      ds = 0.5 * (ds_l + ds_r)

      yaw_lsb: Optional[float] = None
      if self._g_vec is not None and gx is not None and gy is not None and gz is not None:
        # Project 3D gyro onto the vertical (+1g) unit vector (works for vertical Balboa PCB or flat PCB).
        ux, uy, uz = self._g_vec
        yaw_lsb = gx * ux + gy * uy + gz * uz
      elif gz is not None:
        yaw_lsb = float(gz)

      if yaw_lsb is not None:
        still = dl == 0 and dr == 0 and not payload.get("v_ref") and not payload.get("w_ref")
        self._still_samples = self._still_samples + 1 if still else 0
        bias = self._gyro_bias
        if self._still_samples >= 5 and (bias is None or abs(yaw_lsb - bias) < 60.0):
          # A quarter of a second without a wheel count: what the gyro reads now is its offset.
          bias = yaw_lsb if bias is None else bias + 0.05 * (yaw_lsb - bias)
          self._gyro_bias = bias
        rate = yaw_lsb - (bias or 0.0)
        eff = 0.0 if abs(rate) <= self.gyro_deadband_lsb else rate
        dyaw_deg = eff * self.gyro_deg_per_s_per_lsb * self.gyro_z_sign * dt_s
      else:
        dyaw_deg = math.degrees((ds_r - ds_l) / self.wheel_base_m)

      mid_rad = math.radians(self._yaw_deg + 0.5 * dyaw_deg)
      self._x += ds * math.cos(mid_rad)
      self._y += ds * math.sin(mid_rad)
      self._yaw_deg = _wrap_deg(self._yaw_deg + dyaw_deg)

      if abs(ds) >= 0.005 or abs(dyaw_deg) >= 0.8:
        self._move_seq += 1

      return Pose2D(
        x=self._x,
        y=self._y,
        yaw_deg=self._yaw_deg,
        live=True,
        samples=self._samples,
      )
