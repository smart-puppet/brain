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
  pca.set_enabled.assert_not_called()   # nothing on the thread that starts the voice
  mouth._apply_open(True, force=True)   # the first word
  assert _calls(pca) == ["on", ("angle", 25.0)]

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
  time.sleep(0.02)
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


class _Bus:
  """A servo board on a bus that fails when told to."""

  def __init__(self) -> None:
    self.reg = {0x00: 0x11, 0xFE: 0x1E}   # as after power-on: asleep, 200 Hz
    self.fail: list[int] = []             # errno of the next exchanges, 0 = works
    self.exchanges = 0

  def _maybe_fail(self) -> None:
    self.exchanges += 1
    if self.fail:
      code = self.fail.pop(0)
      if code:
        raise OSError(code, "bus")

  def read_byte_data(self, address: int, register: int) -> int:
    self._maybe_fail()
    return self.reg.get(register, 0)

  def write_byte_data(self, address: int, register: int, value: int) -> None:
    self._maybe_fail()
    if register == 0x00:
      value &= 0x7F   # RESTART reads back 0 once written
    self.reg[register] = value

  def close(self) -> None:
    pass


def test_a_byte_that_is_not_acknowledged_is_sent_again() -> None:
  bus = _Bus()
  pca = PCA9685(bus)
  pca.set_pwm_frequency(50.0)
  bus.fail = [121, 121, 0]   # twice no answer, then fine
  pca.set_servo_angle(15, 125.0)
  assert bus.reg[0x44] == 0x83 and bus.reg[0x45] == 0x01


def test_a_stuck_bus_is_not_tried_again() -> None:
  import pytest

  bus = _Bus()
  pca = PCA9685(bus)
  pca.set_pwm_frequency(50.0)
  bus.fail = [110]
  before = bus.exchanges
  with pytest.raises(OSError):
    pca.set_servo_angle(15, 125.0)
  assert bus.exchanges == before + 1   # a timeout takes long: no second one


def test_a_board_that_lost_its_settings_is_set_up_again_before_the_servo_gets_pulses() -> None:
  bus = _Bus()
  pca = PCA9685(bus)
  pca.set_pwm_frequency(50.0)
  assert bus.reg[0xFE] == 121
  pca.sleep()
  bus.reg = {0x00: 0x11, 0xFE: 0x1E}   # its power dipped: 200 Hz again, which throws the jaw to its end stop
  pca.wake()
  assert bus.reg[0xFE] == 121 and not bus.reg[0x00] & 0x10


def test_a_bus_that_fails_never_reaches_the_voice() -> None:
  bus = _Bus()
  pca = PCA9685(bus)
  pca.set_pwm_frequency(50.0)
  mouth = PhonemeMouth(pca, channel=15, closed_deg=125.0, open_deg=140.0, mode="word", rest_hold_ms=0, bus=bus)
  bus.fail = [110] * 50
  mouth.on_reply_sync_start()
  mouth._apply_open(True, force=True)     # the thread that moves the jaw goes on
  mouth.close_for_listen()                # the turn ends as always
  mouth.open_at_start()
  assert mouth._io_errors >= 3
  bus.fail = []
  mouth._apply_open(True, force=True)     # and the jaw moves again when the bus is back
  assert bus.reg[0x44] == 0xA5 and not bus.reg[0x00] & 0x10
  bus.fail = [110] * 50
  mouth.close()                           # shutting down does not raise either


def test_the_brain_starts_without_an_answer_from_the_servo_board(monkeypatch) -> None:
  import sys
  import types

  from puppet.hardware import mouth as mouth_module

  bus = _Bus()
  bus.fail = [110] * 40
  monkeypatch.setitem(sys.modules, "smbus2", types.SimpleNamespace(SMBus=lambda n: bus))
  monkeypatch.setattr(mouth_module.time, "sleep", lambda s: None)
  made = mouth_module.create_mouth({"puppet": {"mouth": {"enabled": True, "closed_deg": 125, "open_deg": 140, "rest_hold_ms": 0}}})
  assert isinstance(made, PhonemeMouth)
  bus.fail = []
  made._apply_open(False, force=True)     # the board answers again: set up first, then the pulse
  assert bus.reg[0xFE] == 121 and bus.reg[0x44] == 0x83
