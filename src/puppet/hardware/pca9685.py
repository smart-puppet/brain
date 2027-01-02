from __future__ import annotations

import errno
import logging
import time

logger = logging.getLogger(__name__)

# PCA9685 registers
_MODE1 = 0x00
_PRESCALE = 0xFE
_LED0_ON_L = 0x06

_MODE1_SLEEP = 0x10
_MODE1_AI = 0x08
_MODE1_RESTART = 0x80

_SERVO_MIN_US = 500
_SERVO_MAX_US = 2500


class PCA9685:
  """Minimal PCA9685 driver over I2C (smbus2 SMBus instance)."""

  def __init__(self, bus: object, address: int = 0x40) -> None:
    self._bus = bus
    self._address = address
    self._enabled: bool | None = None
    self._hz: float | None = None
    self._prescale: int | None = None

  def forget_state(self) -> None:
    """An exchange failed half way: whether the chip sleeps is no longer known."""
    self._enabled = None

  def _exchange(self, fn, *args):
    # The bus is shared with the distance sensor and runs next to the servo's
    # wires: now and then a byte is not acknowledged. That costs nothing to
    # try again; a bus that is stuck (timeout) is not tried again, it is slow.
    for attempt in range(3):
      try:
        return fn(self._address, *args)
      except OSError as exc:
        if exc.errno != errno.EREMOTEIO or attempt == 2:
          raise
        time.sleep(0.002)

  def read_byte(self, register: int) -> int:
    return self._exchange(self._bus.read_byte_data, register)

  def _write(self, register: int, value: int) -> None:
    self._exchange(self._bus.write_byte_data, register, value)

  def is_sleeping(self) -> bool:
    return bool(self.read_byte(_MODE1) & _MODE1_SLEEP)

  def sleep(self) -> None:
    """Stop the oscillator — PWM outputs go inactive (servo limp / quiet)."""
    if self._enabled is False:
      return
    mode = self.read_byte(_MODE1)
    # Clear RESTART when entering sleep (datasheet).
    self._write(_MODE1, (mode & ~_MODE1_RESTART) | _MODE1_SLEEP)
    self._enabled = False

  def wake(self) -> None:
    """Start the oscillator and restart PWM from the programmed duty cycles."""
    if self._enabled is True:
      return
    if self._prescale is not None and self.read_byte(_PRESCALE) != self._prescale:
      # The chip lost its settings (its power dipped): it would send the servo
      # pulses four times too fast and too short, which throws the jaw to its end stop.
      logger.warning("Servo board is not set up (it was reset, or never answered): setting it up")
      self.set_pwm_frequency(self._hz)
      return
    mode = self.read_byte(_MODE1)
    # A chip that was put to sleep with its outputs running reads back with
    # RESTART set. Written back as read, that restarts the outputs in the same
    # write that starts the oscillator, before it is stable.
    awake = mode & ~_MODE1_SLEEP & ~_MODE1_RESTART
    self._write(_MODE1, awake)
    # Oscillator needs >= 500 µs after leaving sleep before RESTART.
    time.sleep(0.001)
    self._write(_MODE1, awake | _MODE1_RESTART | _MODE1_AI)
    time.sleep(0.001)
    self._enabled = True

  def set_enabled(self, enabled: bool) -> None:
    """Wake (PWM on) while talking; sleep (PWM off) when idle."""
    if enabled:
      self.wake()
    else:
      self.sleep()

  def set_pwm_frequency(self, hz: float) -> None:
    if not 24 <= hz <= 1526:
      raise ValueError(f"PWM frequency out of range: {hz} Hz")
    prescale = int(round(25_000_000 / (4096 * hz))) - 1
    prescale = max(3, min(prescale, 255))
    # Known from here on, also when the writes below fail: the next wake() sets the chip up.
    self._hz = hz
    self._prescale = prescale
    self._enabled = None

    old_mode = self.read_byte(_MODE1)
    self._write(_MODE1, (old_mode & 0x7F) | _MODE1_SLEEP)
    self._write(_PRESCALE, prescale)
    awake = old_mode & ~_MODE1_SLEEP & ~_MODE1_RESTART
    self._write(_MODE1, awake)
    time.sleep(0.005)
    self._write(_MODE1, awake | _MODE1_RESTART | _MODE1_AI)
    time.sleep(0.005)
    self._enabled = True

  def read_pwm_off(self, channel: int) -> int:
    base = _LED0_ON_L + 4 * channel
    lo = self.read_byte(base + 2)
    hi = self.read_byte(base + 3)
    return ((hi & 0x0F) << 8) | lo

  def set_pwm(self, channel: int, on: int, off: int) -> None:
    if not 0 <= channel <= 15:
      raise ValueError(f"channel must be 0..15, got {channel}")
    on = max(0, min(on, 4095))
    off = max(0, min(off, 4095))
    base = _LED0_ON_L + 4 * channel
    self._write(base, on & 0xFF)
    self._write(base + 1, (on >> 8) & 0x0F)
    self._write(base + 2, off & 0xFF)
    self._write(base + 3, (off >> 8) & 0x0F)

  def set_pulse_us(self, channel: int, pulse_us: int, *, frequency_hz: float = 50.0) -> None:
    period_us = 1_000_000 / frequency_hz
    pulse_us = max(0, min(int(pulse_us), int(period_us)))
    ticks = int(round(pulse_us * 4096 / period_us))
    self.set_pwm(channel, 0, ticks)

  def set_servo_angle(self, channel: int, angle_deg: float) -> None:
    angle_deg = max(0.0, min(float(angle_deg), 180.0))
    span = _SERVO_MAX_US - _SERVO_MIN_US
    pulse_us = _SERVO_MIN_US + (angle_deg / 180.0) * span
    self.set_pulse_us(channel, pulse_us)
