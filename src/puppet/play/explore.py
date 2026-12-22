"""2D log-odds occupancy map + collision-free frontier planner for hide-and-seek.

Driven by live MCU wheel-encoder + LSM6 gyro odometry when available, falling
back to timed dead-reckoning when offline/in unit tests.
"""

from __future__ import annotations

import heapq
import math
import time
from typing import Any, Optional

import numpy as np

UNKNOWN = 0
FREE = 1
OCCUPIED = 2

_LO_FREE = -0.65
_LO_OCC = 1.35
_LO_MIN = -4.0
_LO_MAX = 6.0
_LO_OCC_THRESH = 0.85
_LO_FREE_THRESH = -0.25

_DIRS_8 = (
  (-1, 0, 1.0),
  (1, 0, 1.0),
  (0, -1, 1.0),
  (0, 1, 1.0),
  (-1, -1, 1.41421356),
  (-1, 1, 1.41421356),
  (1, -1, 1.41421356),
  (1, 1, 1.41421356),
)


def decode_costmap(costmap: Any) -> Optional[np.ndarray]:
  if not isinstance(costmap, dict):
    return None
  try:
    width = int(costmap.get("w") or 0)
    height = int(costmap.get("h") or 0)
  except (TypeError, ValueError):
    return None
  data = costmap.get("data")
  if width <= 0 or height <= 0 or not isinstance(data, list):
    return None
  need = width * height
  flat = np.empty(need, dtype=np.uint8)
  i = 0
  for run in data:
    if not isinstance(run, (list, tuple)) or len(run) < 2:
      return None
    try:
      value = int(run[0])
      count = int(run[1])
    except (TypeError, ValueError):
      return None
    if count <= 0 or i + count > need:
      return None
    flat[i : i + count] = value
    i += count
  if i != need:
    return None
  return flat.reshape(height, width)


def encode_grid_rle(grid: np.ndarray) -> list[list[int]]:
  flat = np.asarray(grid).reshape(-1)
  runs: list[list[int]] = []
  if flat.size == 0:
    return runs
  val = int(flat[0])
  count = 1
  for raw in flat[1:]:
    iv = int(raw)
    if iv == val:
      count += 1
    else:
      runs.append([val, count])
      val, count = iv, 1
  runs.append([val, count])
  return runs


def _inflate_mask(occ: np.ndarray, radius_cells: int) -> np.ndarray:
  if radius_cells <= 0 or not occ.any():
    return occ.copy()
  n, m = occ.shape
  out = occ.copy()
  r2 = radius_cells * radius_cells
  for dr in range(-radius_cells, radius_cells + 1):
    for dc in range(-radius_cells, radius_cells + 1):
      if dr == 0 and dc == 0:
        continue
      if dr * dr + dc * dc > r2:
        continue
      r_src_0 = max(0, -dr)
      r_src_1 = min(n, n - dr)
      c_src_0 = max(0, -dc)
      c_src_1 = min(m, m - dc)
      out[r_src_0 + dr : r_src_1 + dr, c_src_0 + dc : c_src_1 + dc] |= occ[
        r_src_0:r_src_1, c_src_0:c_src_1
      ]
  return out


def _person_wedges(scene: dict[str, Any]) -> list[tuple[float, float]]:
  """Approximate (bearing_deg, dist_m) of detected people so they don't become permanent walls."""
  objects = scene.get("objects")
  if not isinstance(objects, list):
    return []
  out: list[tuple[float, float]] = []
  for obj in objects:
    if not isinstance(obj, dict):
      continue
    if str(obj.get("label") or "").replace("_", " ").strip().lower() != "person":
      continue
    try:
      dist = float(obj.get("dist_m"))
    except (TypeError, ValueError):
      continue
    if dist != dist or dist <= 0:
      continue
    cx = obj.get("cx")
    if isinstance(cx, (int, float)) and cx == cx:
      # cx in [-1, 1]: -1 = left (+30 deg), +1 = right (-30 deg)
      bearing_deg = -float(cx) * 30.0
    else:
      b = str(obj.get("bearing") or "center").lower()
      bearing_deg = 22.0 if b == "left" else (-22.0 if b == "right" else 0.0)
    out.append((bearing_deg, dist))
  return out


class OccupancyMap:
  """Robot-centric at start: +x forward, +y left, yaw 0 = +x, left turn increases yaw."""

  def __init__(
    self,
    *,
    res_m: float = 0.1,
    size_m: float = 12.0,
    robot_radius_m: float = 0.30,
  ) -> None:
    self.res_m = max(0.05, float(res_m))
    self.size_m = max(4.0, float(size_m))
    self.robot_radius_m = max(0.1, float(robot_radius_m))
    n = max(16, int(round(self.size_m / self.res_m)))
    self.n = n
    self.origin = n // 2
    self.grid = np.zeros((n, n), dtype=np.uint8)
    self.log_odds = np.zeros((n, n), dtype=np.float32)
    self.seen = np.zeros((n, n), dtype=np.uint8)
    self.x = 0.0
    self.y = 0.0
    self.yaw_deg = 0.0
    self.odom_live = False
    self.started = time.monotonic()

  def elapsed_s(self) -> float:
    return max(0.0, time.monotonic() - self.started)

  def snapshot(self) -> dict[str, Any]:
    known = int(np.count_nonzero(self.grid != UNKNOWN))
    return {
      "frontiers": self.frontier_count(),
      "known": known,
      "x": round(self.x, 2),
      "y": round(self.y, 2),
      "yaw": round(self.yaw_deg, 1),
      "odom_live": bool(self.odom_live),
      "n": int(self.n),
      "res_m": float(self.res_m),
      "size_m": float(self.size_m),
      "grid": encode_grid_rle(self.grid),
    }

  def sync_pose(self, x: float, y: float, yaw_deg: float, *, live: bool = True) -> None:
    """Sync robot pose from live MCU wheel-encoder + IMU odometry."""
    self.x = float(x)
    self.y = float(y)
    self.yaw_deg = (float(yaw_deg) + 180.0) % 360.0 - 180.0
    self.odom_live = bool(live)
    self._clear_robot_footprint()

  def apply_nudge(self, nudge: Any, cfg: Any) -> None:
    """Dead-reckon fallback when live MCU odometry is not streaming."""
    if self.odom_live:
      return
    cmd = str(getattr(nudge, "cmd", "") or "")
    dur_ms = max(0, int(getattr(nudge, "dur_ms", 0) or 0))
    if dur_ms <= 0:
      return
    ms_per_deg = max(1, int(getattr(cfg, "turn_ms_per_deg", 8)))
    if cmd == "turn_left":
      self.yaw_deg += dur_ms / ms_per_deg
    elif cmd == "turn_right":
      self.yaw_deg -= dur_ms / ms_per_deg
    elif cmd in ("forward", "backward"):
      speed = int(getattr(nudge, "speed", 0) or getattr(cfg, "forward_speed", 105))
      base_speed = max(1, int(getattr(cfg, "forward_speed", 105)))
      rate = float(getattr(cfg, "forward_m_per_s", 0.3)) * (speed / base_speed)
      dist = (dur_ms / 1000.0) * max(0.05, rate)
      if cmd == "backward":
        dist = -dist
      rad = math.radians(self.yaw_deg)
      self.x += dist * math.cos(rad)
      self.y += dist * math.sin(rad)
    self.yaw_deg = (self.yaw_deg + 180.0) % 360.0 - 180.0
    self._clear_robot_footprint()

  def integrate(self, scene: dict[str, Any]) -> None:
    self._clear_robot_footprint()
    people = _person_wedges(scene)
    bev = decode_costmap(scene.get("costmap"))
    if bev is not None:
      self._integrate_bev(
        bev,
        float((scene.get("costmap") or {}).get("res_m") or 0.05),
        people=people,
      )
      return
    sectors = scene.get("sectors") if isinstance(scene.get("sectors"), dict) else {}
    self._integrate_sectors(sectors, people=people)

  def plan_path_to_frontier(self) -> list[tuple[float, float]]:
    """Shortest collision-free world path from robot to best reachable frontier."""
    start = self._world_to_idx(self.x, self.y)
    if start is None:
      return []
    frontier = self._frontier_mask()
    if not frontier.any():
      return []

    occ = self.grid == OCCUPIED
    occ_n = (
      np.roll(occ, 1, 0).astype(np.int16)
      + np.roll(occ, -1, 0)
      + np.roll(occ, 1, 1)
      + np.roll(occ, -1, 1)
    )
    cand = frontier & (occ_n < 2)
    if self.seen.any():
      unseen = cand & (self.seen == 0)
      if unseen.any():
        cand = unseen
    if not cand.any():
      cand = frontier

    inflate_r = max(1, int(round((self.robot_radius_m * 0.85) / self.res_m)))
    for rad in (inflate_r, 0):
      blocked = _inflate_mask(occ, rad) if rad > 0 else occ.copy()
      # Keep immediate robot cell passable so we can plan out of tight margins.
      sr, sc = start
      for dr in range(-1, 2):
        for dc in range(-1, 2):
          rr, cc = sr + dr, sc + dc
          if 0 <= rr < self.n and 0 <= cc < self.n:
            blocked[rr, cc] = False

      path = self._dijkstra_best_frontier(start, cand, occ_n, blocked)
      if path:
        return path
    return []

  def frontier_bearing_deg(self) -> Optional[float]:
    """Bearing (+ = left) to a lookahead waypoint along a collision-free frontier path."""
    path = self.plan_path_to_frontier()
    if not path:
      return None
    # Pick a waypoint ~0.75 m along the path so we curve around furniture rather than cutting corners.
    lookahead_m = 0.75
    goal = path[-1]
    for wx, wy in path:
      if math.hypot(wx - self.x, wy - self.y) >= lookahead_m:
        goal = (wx, wy)
        break
    dx = goal[0] - self.x
    dy = goal[1] - self.y
    rad = math.radians(self.yaw_deg)
    xr = math.cos(rad) * dx + math.sin(rad) * dy
    yr = -math.sin(rad) * dx + math.cos(rad) * dy
    if xr * xr + yr * yr < 0.04:
      return None
    return math.degrees(math.atan2(yr, xr))

  def mark_station(self, radius_m: float = 1.1) -> None:
    """Forget nearby frontiers so the next goal is farther into the room."""
    radius = max(1, int(round(radius_m / self.res_m)))
    idx = self._world_to_idx(self.x, self.y)
    if idx is None:
      return
    cr, cc = idx
    yy, xx = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    disk = xx * xx + yy * yy <= radius * radius
    r0, r1 = cr - radius, cr + radius + 1
    c0, c1 = cc - radius, cc + radius + 1
    sr0, sr1 = max(0, r0), min(self.n, r1)
    sc0, sc1 = max(0, c0), min(self.n, c1)
    self.seen[sr0:sr1, sc0:sc1] = np.maximum(
      self.seen[sr0:sr1, sc0:sc1],
      disk[sr0 - r0 : sr1 - r0, sc0 - c0 : sc1 - c0].astype(np.uint8),
    )

  def mark_dead_ahead(self, range_m: float = 1.8, half_deg: float = 55.0) -> None:
    """Closed-ahead corners are dead ends — do not keep picking them as goals."""
    steps = max(1, int(round(range_m / self.res_m)))
    yaw = math.radians(self.yaw_deg)
    for i in range(1, steps + 1):
      r = i * self.res_m
      for deg in range(-int(half_deg), int(half_deg) + 1, 5):
        bearing = yaw + math.radians(deg)
        wx = self.x + r * math.cos(bearing)
        wy = self.y + r * math.sin(bearing)
        idx = self._world_to_idx(wx, wy)
        if idx is None:
          continue
        row, col = idx
        self.seen[row, col] = 1
        if r >= 0.45 and self.grid[row, col] == UNKNOWN:
          self._update_cell_rc(row, col, OCCUPIED if r >= 0.9 else FREE)

  def frontier_count(self) -> int:
    return int(np.count_nonzero(self._frontier_mask()))

  def has_frontier(self) -> bool:
    return self.frontier_count() > 0

  def _world_to_idx(self, x: float, y: float) -> Optional[tuple[int, int]]:
    col = self.origin + int(round(x / self.res_m))
    row = self.origin - int(round(y / self.res_m))
    if 0 <= row < self.n and 0 <= col < self.n:
      return row, col
    return None

  def _idx_to_world(self, row: int, col: int) -> tuple[float, float]:
    x = (col - self.origin) * self.res_m
    y = (self.origin - row) * self.res_m
    return x, y

  def _clear_robot_footprint(self) -> None:
    idx = self._world_to_idx(self.x, self.y)
    if idx is None:
      return
    cr, cc = idx
    for dr in range(-1, 2):
      for dc in range(-1, 2):
        rr, cc2 = cr + dr, cc + dc
        if 0 <= rr < self.n and 0 <= cc2 < self.n:
          self._update_cell_rc(rr, cc2, FREE)

  def _update_cell_rc(self, row: int, col: int, value: int) -> None:
    delta = _LO_OCC if value == OCCUPIED else _LO_FREE
    lo = float(self.log_odds[row, col]) + delta
    if lo < _LO_MIN:
      lo = _LO_MIN
    elif lo > _LO_MAX:
      lo = _LO_MAX
    self.log_odds[row, col] = lo
    if lo >= _LO_OCC_THRESH:
      self.grid[row, col] = OCCUPIED
    elif lo <= _LO_FREE_THRESH:
      self.grid[row, col] = FREE
    else:
      self.grid[row, col] = UNKNOWN

  def _stamp_cell(self, x: float, y: float, value: int) -> None:
    idx = self._world_to_idx(x, y)
    if idx is None:
      return
    self._update_cell_rc(idx[0], idx[1], value)

  def _is_near_person(self, fwd: float, left: float, people: list[tuple[float, float]]) -> bool:
    if not people:
      return False
    dist = math.hypot(fwd, left)
    bearing = math.degrees(math.atan2(left, max(0.05, fwd)))
    for p_deg, p_dist in people:
      if abs(bearing - p_deg) <= 16.0 and abs(dist - p_dist) <= 0.65:
        return True
    return False

  def _integrate_bev(
    self,
    bev: np.ndarray,
    bev_res: float,
    *,
    people: list[tuple[float, float]] = (),
  ) -> None:
    gh, gw = bev.shape[:2]
    yaw = math.radians(self.yaw_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    res = max(0.04, float(bev_res))
    # Aggregate per target grid cell first so one dense BEV scan counts as 1 observation per cell.
    cell_obs: dict[tuple[int, int], int] = {}
    for row in range(gh):
      fwd = (gh - 1 - row) * res
      for col in range(gw):
        cell = int(bev[row, col])
        if cell == 255:
          continue
        left = ((gw - 1) * 0.5 - col) * res
        is_occ = cell != 0
        if is_occ and people and self._is_near_person(fwd, left, people):
          continue
        wx = self.x + fwd * cy - left * sy
        wy = self.y + fwd * sy + left * cy
        idx = self._world_to_idx(wx, wy)
        if idx is None:
          continue
        # Within a single scan, OCCUPIED takes priority over FREE on the same cell.
        if is_occ:
          cell_obs[idx] = OCCUPIED
        elif idx not in cell_obs:
          cell_obs[idx] = FREE
    for (r, c), val in cell_obs.items():
      self._update_cell_rc(r, c, val)

  def _integrate_sectors(
    self,
    sectors: dict[str, Any],
    *,
    people: list[tuple[float, float]] = (),
  ) -> None:
    wedges = (
      ("left", 50.0),
      ("center", 0.0),
      ("right", -50.0),
    )
    for name, offset in wedges:
      try:
        dist = float(sectors.get(name))
      except (TypeError, ValueError):
        continue
      if dist != dist or dist <= 0.15:
        continue
      bearing = math.radians(self.yaw_deg + offset)
      steps = max(1, int(dist / self.res_m))
      for i in range(1, steps):
        r = i * self.res_m
        self._stamp_cell(self.x + r * math.cos(bearing), self.y + r * math.sin(bearing), FREE)
      if dist < 4.5:
        near_p = any(abs(offset - p_deg) <= 22.0 and abs(dist - p_dist) <= 0.65 for p_deg, p_dist in people)
        if not near_p:
          self._stamp_cell(
            self.x + dist * math.cos(bearing),
            self.y + dist * math.sin(bearing),
            OCCUPIED,
          )

  def _frontier_mask(self) -> np.ndarray:
    free = self.grid == FREE
    unknown = self.grid == UNKNOWN
    neigh = (
      np.roll(free, 1, 0)
      | np.roll(free, -1, 0)
      | np.roll(free, 1, 1)
      | np.roll(free, -1, 1)
    )
    mask = unknown & neigh
    mask[0, :] = False
    mask[-1, :] = False
    mask[:, 0] = False
    mask[:, -1] = False
    return mask

  def _dijkstra_best_frontier(
    self,
    start: tuple[int, int],
    cand: np.ndarray,
    occ_n: np.ndarray,
    blocked: np.ndarray,
  ) -> list[tuple[float, float]]:
    n = self.n
    sr, sc = start
    max_cost = min(6.0, self.size_m * 0.5) / self.res_m
    min_d = 0.55
    max_d = min(4.5, self.size_m * 0.45)

    dist = np.full((n, n), np.inf, dtype=np.float32)
    dist[sr, sc] = 0.0
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    pq: list[tuple[float, int, int]] = [(0.0, sr, sc)]

    best_rc: Optional[tuple[int, int]] = None
    best_score = -1.0

    while pq:
      cost, r, c = heapq.heappop(pq)
      if cost > dist[r, c] + 1e-5:
        continue
      if cost > max_cost:
        break

      # Check if any neighbor is a candidate frontier cell.
      if cost > 0.0 and cand[r, c]:
        path_m = cost * self.res_m
        if min_d <= path_m <= max_d:
          on = int(occ_n[r, c])
          corner_bonus = 1.5 if on == 1 else 1.0
          # Prefer reasonably close reachable frontiers so we explore systematically without ping-ponging.
          score = corner_bonus * (3.0 - float(on)) / (0.6 + path_m * 0.35)
          if score > best_score:
            best_score = score
            best_rc = (r, c)
        continue  # Don't expand through UNKNOWN cells.

      for dr, dc, step in _DIRS_8:
        nr, nc = r + dr, c + dc
        if nr <= 0 or nr >= n - 1 or nc <= 0 or nc >= n - 1:
          continue
        if blocked[nr, nc]:
          continue
        gval = int(self.grid[nr, nc])
        if gval != FREE and not cand[nr, nc]:
          continue
        ncost = cost + step
        if ncost < dist[nr, nc]:
          dist[nr, nc] = ncost
          parent[(nr, nc)] = (r, c)
          heapq.heappush(pq, (ncost, nr, nc))

    if best_rc is None:
      return []

    rev: list[tuple[float, float]] = []
    cur: Optional[tuple[int, int]] = best_rc
    while cur is not None and cur != start:
      rev.append(self._idx_to_world(cur[0], cur[1]))
      cur = parent.get(cur)
    rev.reverse()
    return rev
