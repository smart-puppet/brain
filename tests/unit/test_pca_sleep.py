from unittest.mock import MagicMock

from puppet.hardware.mouth import PhonemeMouth
from puppet.hardware.pca9685 import PCA9685


def test_pca_sleep_wake_mode1() -> None:
  bus = MagicMock()
  # MODE1 reads: awake with AI, then after sleep bit set, then awake again.
  bus.read_byte_data.side_effect = [0x01, 0x11, 0x01, 0x01]
  pca = PCA9685(bus, address=0x40)
  pca._enabled = True

  pca.sleep()
  assert bus.write_byte_data.call_args_list[-1].args[1:] == (0x00, 0x11)
  assert pca._enabled is False

  pca.wake()
  # clear sleep, then RESTART|AI
  writes = [c.args for c in bus.write_byte_data.call_args_list[-2:]]
  assert writes[0][1:] == (0x00, 0x01)
  assert writes[1][1:] == (0x00, 0x01 | 0x80 | 0x08)
  assert pca._enabled is True


def test_pca_set_enabled_toggles_sleep() -> None:
  bus = MagicMock()
  bus.read_byte_data.return_value = 0x01
  pca = PCA9685(bus, address=0x40)
  pca.set_enabled(True)
  assert pca._enabled is True
  pca.set_enabled(False)
  assert pca._enabled is False
  pca.set_enabled(False)  # idempotent
  assert bus.write_byte_data.call_count >= 2


def test_mouth_wakes_pca_while_talking() -> None:
  pca = MagicMock()
  mouth = PhonemeMouth(pca, channel=15, closed_deg=0.0, open_deg=25.0, mode="word", rest_hold_ms=0)
  pca.reset_mock()

  mouth.on_reply_sync_start()
  pca.set_enabled.assert_called_once_with(True)

  pca.reset_mock()
  mouth.close_for_listen()
  assert pca.set_enabled.call_args_list == [
    ((True,),),
    ((False,),),
  ]
  pca.set_servo_angle.assert_called_with(15, 0.0)


def _calls(pca) -> list:
  """What the servo board was told, in order: ("on"|"off",) and ("angle", degrees)."""
  out = []
  for call in pca.mock_calls:
    name, args = call[0], call[1]
    if name == "set_enabled":
      out.append("on" if args[0] else "off")
    elif name == "set_servo_angle":
      out.append(("angle", args[1]))
  return out


def test_the_jaw_gets_time_to_close_before_the_servo_goes_quiet() -> None:
  import time

  pca = MagicMock()
  mouth = PhonemeMouth(pca, channel=15, closed_deg=10.0, open_deg=25.0, mode="word", rest_hold_ms=80)
  pca.reset_mock()
  started = time.monotonic()
  mouth.close_for_listen()
  assert time.monotonic() - started < 0.03  # the pipeline does not wait for the servo
  assert _calls(pca) == ["on", ("angle", 10.0)]  # still powered: switched off at once, an open jaw stayed open
  time.sleep(0.15)
  assert _calls(pca) == ["on", ("angle", 10.0), "off"]


def test_a_reply_that_starts_during_the_hold_keeps_the_servo_on() -> None:
  import time

  pca = MagicMock()
  mouth = PhonemeMouth(pca, channel=15, closed_deg=10.0, open_deg=25.0, mode="word", rest_hold_ms=80)
  pca.reset_mock()
  mouth.close_for_listen()
  mouth.on_reply_sync_start()  # the puppet speaks again right away
  time.sleep(0.15)
  assert "off" not in _calls(pca)
  mouth.close_for_listen()
  mouth.close_for_listen()  # twice in a row: one switch-off, after the later one
  time.sleep(0.15)
  assert _calls(pca).count("off") == 1 and _calls(pca)[-1] == "off"


def test_mouth_open_at_start_sleeps_after_pose() -> None:
  pca = MagicMock()
  mouth = PhonemeMouth(pca, channel=15, closed_deg=0.0, open_deg=25.0, mode="word", rest_hold_ms=0)
  pca.reset_mock()
  mouth.open_at_start()
  assert pca.set_enabled.call_args_list == [
    ((True,),),
    ((False,),),
  ]
  pca.set_servo_angle.assert_called_once_with(15, 25.0)


def test_mouth_close_sleeps_pca() -> None:
  import time

  pca = MagicMock()
  mouth = PhonemeMouth(pca, channel=15, closed_deg=10.0, open_deg=25.0, mode="word", rest_hold_ms=60)
  pca.reset_mock()
  started = time.monotonic()
  mouth.close()  # shutting down: waits until the jaw is shut
  assert time.monotonic() - started >= 0.05
  assert pca.set_enabled.call_args_list == [
    ((True,),),
    ((False,),),
  ]
  pca.set_servo_angle.assert_called_with(15, 10.0)
