from unittest.mock import patch

from puppet.core.audio.respeaker import (
  device_name_matches_respeaker,
  maybe_reset_respeaker_on_start,
  signed_heading_error_deg,
)


def test_device_name_matches_respeaker() -> None:
  assert device_name_matches_respeaker("reSpeaker XVF3800 4-Mic Array: USB Audio")
  assert device_name_matches_respeaker("Seeed Studio device")
  assert not device_name_matches_respeaker("USB PnP Sound Device")


def test_maybe_reset_skips_when_never() -> None:
  assert not maybe_reset_respeaker_on_start({"audio": {"respeaker": {"usb_reset_on_start": "never"}}})


def test_maybe_reset_auto_requires_match() -> None:
  config = {
    "audio": {
      "respeaker": {"usb_reset_on_start": "auto"},
      "input_device": None,
    }
  }
  with patch(
    "puppet.core.audio.respeaker._resolve_input_device_name",
    return_value="Built-in Audio",
  ):
    with patch("puppet.core.audio.respeaker.find_respeaker_usb_devices", return_value=[]):
      assert not maybe_reset_respeaker_on_start(config)


def test_maybe_reset_auto_by_device_name() -> None:
  config = {"audio": {"respeaker": {"usb_reset_on_start": "auto", "settle_ms": 0}}}
  with patch(
    "puppet.core.audio.respeaker._resolve_input_device_name",
    return_value="reSpeaker XVF3800",
  ):
    with patch("puppet.core.audio.respeaker.find_respeaker_usb_devices") as find:
      with patch("puppet.core.audio.respeaker.reset_respeaker_usb", return_value=True) as reset:
        from puppet.core.audio.respeaker import RespeakerUsbDevice

        find.return_value = [RespeakerUsbDevice(0x2886, 0x001A, 1, 5)]
        assert maybe_reset_respeaker_on_start(config)
        reset.assert_called_once()


def test_doa_reading_compass() -> None:
  from puppet.core.audio.respeaker import DoaReading

  assert DoaReading(0, True).compass == "N"
  assert DoaReading(90, True).compass == "E"
  assert DoaReading(180, False).compass == "S"


def test_signed_heading_error_front_and_right() -> None:
  # ~60° = front, ~180° = right of robot
  assert abs(signed_heading_error_deg(60, front_deg=60)) < 1e-6
  assert abs(signed_heading_error_deg(50, front_deg=60) - (-10)) < 1e-6
  assert abs(signed_heading_error_deg(180, front_deg=60) - 120) < 1e-6


def test_doa_monitor_logs_when_speaking() -> None:
  from puppet.core.audio.respeaker import DoaReading, RespeakerDoaMonitor

  monitor = RespeakerDoaMonitor(
    {"audio": {"respeaker": {"doa_debug": True, "doa_poll_ms": 0, "settle_ms": 0}}}
  )
  reading = DoaReading(45, True)
  with patch.object(monitor, "_ensure_usb", return_value=True):
    with patch("puppet.core.audio.respeaker.read_doa", return_value=reading):
      monitor.poll(speech_active=True)
  assert monitor._last_log == (45, True)
  assert monitor.take_utterance_azimuth() == 45
  monitor.close()


def test_doa_monitor_silent_when_not_speaking() -> None:
  from puppet.core.audio.respeaker import RespeakerDoaMonitor

  monitor = RespeakerDoaMonitor({"audio": {"respeaker": {"doa_debug": True}}})
  with patch("puppet.core.audio.respeaker.read_doa") as read_doa:
    monitor.poll(speech_active=False)
    read_doa.assert_not_called()
  monitor.close()


def test_doa_monitor_face_speaker_enables_without_debug() -> None:
  from puppet.core.audio.respeaker import RespeakerDoaMonitor

  monitor = RespeakerDoaMonitor({"audio": {"respeaker": {"face_speaker": True, "doa_debug": False}}})
  assert monitor.enabled
  assert not monitor.debug
  monitor.close()


def test_drive_face_azimuth_turns_right() -> None:
  from puppet.mqtt.drive import DriveClient

  client = DriveClient(front_deg=60, deadband_deg=25, ms_per_deg=8, max_turn_deg=120)
  published: list[dict] = []

  def _pub(body):
    published.append(body)
    return {"ok": True, "published": body}

  client.publish_cmd = _pub  # type: ignore[method-assign]
  result = client.face_azimuth(180)
  assert result["ok"]
  assert not result.get("skipped")
  assert published[0]["cmd"] == "turn_right"
  assert published[0]["dur"] == 120 * 8  # clamped to max_turn_deg


def test_drive_face_azimuth_skips_near_front() -> None:
  from puppet.mqtt.drive import DriveClient

  client = DriveClient(front_deg=60, deadband_deg=25)
  published: list[dict] = []
  client.publish_cmd = lambda body: published.append(body) or {"ok": True}  # type: ignore[method-assign]
  result = client.face_azimuth(50)
  assert result.get("skipped")
  assert published == []


def _doa_with_samples(samples: list[int], stale: int | None):
  from puppet.core.audio.respeaker import RespeakerDoaMonitor

  doa = RespeakerDoaMonitor({"audio": {"respeaker": {}}})
  doa._utterance_samples = list(samples)
  doa._stale_azimuth = stale
  return doa


def test_doa_drops_the_previous_sounds_direction_from_the_start_of_an_utterance() -> None:
  # Real log: 31 deg was left over from the sound before; the speaker was at ~326 deg.
  assert _doa_with_samples([31, 31, 327, 325], stale=31).take_utterance_samples() == [327, 325]


def test_doa_keeps_the_direction_when_it_never_changed() -> None:
  assert _doa_with_samples([31, 31, 31], stale=31).take_utterance_samples() == [31, 31, 31]


def test_doa_keeps_a_later_return_to_the_old_direction() -> None:
  assert _doa_with_samples([31, 90, 31], stale=31).take_utterance_samples() == [90, 31]
