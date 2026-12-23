from __future__ import annotations

import pytest

from puppet.orchestrator.face import (
  doa_estimate,
  person_bearing_deg,
  plan_face_turn,
  search_headings,
)


def test_doa_estimate_reports_signed_error_and_agreement() -> None:
  est = doa_estimate([88, 92, 90], front_deg=60)
  assert est is not None
  assert est.error_deg == pytest.approx(30, abs=1)
  assert est.concentration > 0.99
  assert est.samples == 3
  assert doa_estimate([], front_deg=60) is None


def test_doa_estimate_handles_wraparound_and_invert() -> None:
  est = doa_estimate([350, 10], front_deg=0)
  assert est is not None
  assert est.error_deg == pytest.approx(0, abs=1)
  mirrored = doa_estimate([90], front_deg=60, invert=True)
  assert mirrored is not None
  assert mirrored.error_deg == pytest.approx(-30, abs=1)


def test_scattered_doa_has_low_concentration() -> None:
  est = doa_estimate([60, 240, 150, 330], front_deg=60)
  assert est is not None
  assert est.concentration <= 0.25


def test_doa_estimate_follows_the_direction_most_samples_agree_on() -> None:
  # Real log: the estimate wandered (62, 126), threw one outlier (335), then settled.
  est = doa_estimate([62, 126, 335, 153, 142, 141], front_deg=60)
  assert est is not None
  assert est.error_deg == pytest.approx(80, abs=8)
  assert est.concentration == pytest.approx(4 / 6)
  decision = plan_face_turn(doa=est, person_bearing=None, max_turn_deg=60)
  assert decision.turn_deg == 60 and decision.source == "doa"


def test_speaker_at_the_side_gets_a_turn_but_behind_does_not() -> None:
  side = plan_face_turn(doa=doa_estimate([327, 325], front_deg=60), person_bearing=None)
  assert side.turn_deg == -60  # -94 deg, capped
  behind = plan_face_turn(doa=doa_estimate([215, 219, 221], front_deg=60), person_bearing=None)
  assert behind.turn_deg == 0.0 and "behind" in behind.reason


def test_person_bearing_uses_nearest_person() -> None:
  scene = {
    "objects": [
      {"label": "chair", "cx": -0.9, "dist_m": 0.5},
      {"label": "person", "cx": 0.5, "dist_m": 3.0},
      {"label": "person", "cx": -0.5, "dist_m": 1.2},
    ]
  }
  assert person_bearing_deg(scene, camera_hfov_deg=60) == pytest.approx(-15)
  assert person_bearing_deg({"objects": [{"label": "chair", "cx": 0.1}]}) is None
  assert person_bearing_deg({}) is None


def test_rear_voice_direction_is_ignored() -> None:
  doa = doa_estimate([238, 242, 240], front_deg=60)  # straight behind
  decision = plan_face_turn(doa=doa, person_bearing=None)
  assert decision.turn_deg == 0.0
  assert decision.source == "none"
  assert "behind" in decision.reason


def test_front_voice_direction_turns_but_is_capped() -> None:
  doa = doa_estimate([128, 132, 130], front_deg=60)  # 70° to the right
  decision = plan_face_turn(doa=doa, person_bearing=None, max_turn_deg=60)
  assert decision.source == "doa"
  assert decision.turn_deg == pytest.approx(60)
  left = plan_face_turn(doa=doa_estimate([20, 22], front_deg=60), person_bearing=None)
  assert left.turn_deg == pytest.approx(-39, abs=1)


def test_small_voice_error_stays_put() -> None:
  decision = plan_face_turn(doa=doa_estimate([70, 72], front_deg=60), person_bearing=None)
  assert decision.turn_deg == 0.0
  assert decision.source == "doa"


def test_single_or_scattered_doa_is_not_trusted() -> None:
  one = plan_face_turn(doa=doa_estimate([120], front_deg=60), person_bearing=None)
  assert one.turn_deg == 0.0
  scattered = plan_face_turn(
    doa=doa_estimate([100, 280, 20, 200], front_deg=60), person_bearing=None
  )
  assert scattered.turn_deg == 0.0
  assert "scattered" in scattered.reason


def test_visible_person_overrides_rear_voice() -> None:
  rear = doa_estimate([240, 240, 240], front_deg=60)
  decision = plan_face_turn(doa=rear, person_bearing=20.0)
  assert decision.source == "vision"
  assert decision.turn_deg == pytest.approx(20.0)
  centered = plan_face_turn(doa=rear, person_bearing=3.0)
  assert centered.turn_deg == 0.0
  assert centered.source == "vision"


def test_search_looks_at_the_voice_first_then_further_out_then_back_toward_the_front() -> None:
  assert search_headings(60.0) == [60.0, 105.0, 15.0]
  assert search_headings(-90.0) == [-90.0, -135.0, -45.0]


def test_search_skips_what_the_camera_already_saw_before_turning() -> None:
  assert search_headings(60.0, front_seen=True) == [60.0, 105.0]
  assert search_headings(-30.0, front_seen=True) == [-30.0, -75.0]


def test_search_stays_within_its_limit_and_can_be_switched_off() -> None:
  assert search_headings(110.0, limit_deg=140.0) == [110.0, 140.0, 65.0]
  assert search_headings(135.0, limit_deg=140.0) == [135.0, 90.0]  # 180 clips onto the first look
  assert search_headings(60.0, extra_looks=0) == [60.0]
