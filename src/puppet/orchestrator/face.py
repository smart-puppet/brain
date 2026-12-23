"""Decide how far the chassis turns toward whoever just spoke.

Voice direction (ReSpeaker DoA) is not trusted behind the robot: the array sits
~80 cm high, so a standing adult's voice arrives from above and the planar
azimuth estimate often lands there. A person seen by the camera always wins
over the voice estimate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional


@dataclass(frozen=True)
class FaceDecision:
  turn_deg: float  # signed, positive = turn right; 0.0 = stay put
  source: str  # "vision" | "doa" | "none"
  reason: str


@dataclass(frozen=True)
class DoaEstimate:
  error_deg: float  # signed error from chassis front, positive = right
  concentration: float  # share of the samples that agree on this direction
  samples: int


def _angle_diff(a: float, b: float) -> float:
  return abs(((a - b + 180.0) % 360.0) - 180.0)


def doa_estimate(
  azimuths: Iterable[int],
  *,
  front_deg: float = 60.0,
  invert: bool = False,
  cluster_deg: float = 30.0,
) -> Optional[DoaEstimate]:
  """Where most of the utterance's DoA samples agree, as an error from the front.

  The array's estimate wanders while it locks on (and throws the odd outlier),
  so the direction is the mean of the largest group of samples within
  ``cluster_deg`` of each other; the later group wins a tie.
  """
  values = [float(a) for a in azimuths]
  if not values:
    return None
  best: list[float] = []
  for center in values:
    group = [v for v in values if _angle_diff(v, center) <= cluster_deg]
    if len(group) >= len(best):
      best = group
  xs = sum(math.cos(math.radians(a)) for a in best)
  ys = sum(math.sin(math.radians(a)) for a in best)
  mean = math.degrees(math.atan2(ys, xs)) if math.hypot(xs, ys) > 1e-9 else best[-1]
  error = ((mean - float(front_deg) + 180.0) % 360.0) - 180.0
  if invert:
    error = -error
  return DoaEstimate(error_deg=error, concentration=len(best) / len(values), samples=len(values))


def person_bearing_deg(scene: dict[str, Any], *, camera_hfov_deg: float = 62.0) -> Optional[float]:
  """Bearing of the nearest camera-detected person (positive = right of center)."""
  best: Optional[tuple[float, float]] = None
  for obj in scene.get("objects") or []:
    if not isinstance(obj, dict):
      continue
    if str(obj.get("label") or "").replace("_", " ").strip().lower() != "person":
      continue
    cx = obj.get("cx")
    if not isinstance(cx, (int, float)) or cx != cx:
      continue
    dist = obj.get("dist_m")
    rank = float(dist) if isinstance(dist, (int, float)) and dist == dist else 99.0
    bearing = max(-1.0, min(1.0, float(cx))) * camera_hfov_deg * 0.5
    if best is None or rank < best[0]:
      best = (rank, bearing)
  return None if best is None else best[1]


def plan_face_turn(
  *,
  doa: Optional[DoaEstimate],
  person_bearing: Optional[float],
  front_sector_deg: float = 110.0,
  deadband_deg: float = 25.0,
  max_turn_deg: float = 60.0,
  vision_deadband_deg: float = 8.0,
  min_doa_samples: int = 2,
  min_doa_concentration: float = 0.5,
) -> FaceDecision:
  if person_bearing is not None:
    if abs(person_bearing) < vision_deadband_deg:
      return FaceDecision(0.0, "vision", f"person centered ({person_bearing:+.0f}°)")
    turn = max(-max_turn_deg, min(max_turn_deg, person_bearing))
    return FaceDecision(turn, "vision", f"person at {person_bearing:+.0f}°")

  if doa is None:
    return FaceDecision(0.0, "none", "no voice direction")
  if doa.samples < min_doa_samples:
    return FaceDecision(0.0, "none", f"only {doa.samples} DoA sample(s)")
  if doa.concentration < min_doa_concentration:
    return FaceDecision(
      0.0, "none", f"DoA scattered (concentration {doa.concentration:.2f})"
    )
  if abs(doa.error_deg) > front_sector_deg:
    return FaceDecision(
      0.0, "none", f"DoA {doa.error_deg:+.0f}° is behind (beyond ±{front_sector_deg:.0f}°)"
    )
  if abs(doa.error_deg) < deadband_deg:
    return FaceDecision(0.0, "doa", f"within deadband ({doa.error_deg:+.0f}°)")
  turn = max(-max_turn_deg, min(max_turn_deg, doa.error_deg))
  return FaceDecision(turn, "doa", f"voice at {doa.error_deg:+.0f}°")


def search_headings(
  voice_deg: float,
  *,
  step_deg: float = 45.0,
  extra_looks: int = 2,
  limit_deg: float = 140.0,
  camera_hfov_deg: float = 62.0,
  front_seen: bool = False,
) -> list[float]:
  """Headings to look at for the speaker, relative to where the robot stood.

  First where the voice came from. The voice direction is only rough, so if
  nobody is there: one camera step further out on that side, then one step back
  toward the front. Headings stay within ``limit_deg``; a heading whose view
  the camera has already covered is skipped.
  """
  side = 1.0 if voice_deg >= 0 else -1.0
  wanted = [voice_deg, voice_deg + side * step_deg, voice_deg - side * step_deg]
  half_view = camera_hfov_deg / 2.0

  def clip(heading: float) -> float:
    return max(-limit_deg, min(limit_deg, heading))

  out = [clip(wanted[0])]
  for heading in wanted[1 : 1 + max(0, extra_looks)]:
    heading = clip(heading)
    if front_seen and abs(heading) < half_view:
      continue  # the camera already looked there before the robot turned
    if any(abs(heading - other) < half_view / 2.0 for other in out):
      continue  # nearly the same picture as an earlier look
    out.append(heading)
  return out
