from __future__ import annotations

import ctypes
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator

import numpy as np
import pyaudio

from puppet.core.audio.pcm import int16_mono_to_device
from puppet.core.types import AudioChunk

logger = logging.getLogger(__name__)

# parakeet.cpp streaming API: 16 kHz mono float32 PCM in [-1, 1].
# PyAudio capture: 16 kHz, paInt16 (16-bit signed PCM), mono.
STT_SAMPLE_RATE = 16000
CAPTURE_FORMAT = pyaudio.paInt16
CAPTURE_SAMPLE_WIDTH_BYTES = 2
# Pulse/PipeWire fragment target. PortAudio still uses defaultHigh*Latency unless
# the daemon honors this; keep it set before any PyAudio() construction.
_PULSE_LATENCY_MSEC = "20"


def _prefer_short_device_buffers() -> None:
  os.environ.setdefault("PULSE_LATENCY_MSEC", _PULSE_LATENCY_MSEC)


def _stream_latency_ms(stream: pyaudio.Stream, *, output: bool) -> float:
  try:
    seconds = stream.get_output_latency() if output else stream.get_input_latency()
  except (AttributeError, OSError):
    return 0.0
  return max(0.0, float(seconds) * 1000.0)


@dataclass(frozen=True)
class InputDeviceInfo:
  index: int
  name: str
  max_input_channels: int
  default_sample_rate: float
  supports_16k_int16: bool


def _device_supports_16k_int16(
  pa: pyaudio.PyAudio,
  device_index: int,
  *,
  channels: int = 1,
) -> bool:
  """Return whether PortAudio can open this input at 16 kHz int16."""
  try:
    return pa.is_format_supported(
      STT_SAMPLE_RATE,
      input_device=device_index,
      input_channels=channels,
      input_format=CAPTURE_FORMAT,
    )
  except (ValueError, OSError):
    return False


def list_input_devices(pa: pyaudio.PyAudio | None = None) -> list[InputDeviceInfo]:
  own = pa is None
  if own:
    pa = pyaudio.PyAudio()
  try:
    devices: list[InputDeviceInfo] = []
    for index in range(pa.get_device_count()):
      info = pa.get_device_info_by_index(index)
      if int(info.get("maxInputChannels", 0)) <= 0:
        continue
      supports_16k = _device_supports_16k_int16(pa, index)
      devices.append(
        InputDeviceInfo(
          index=index,
          name=str(info.get("name", f"device-{index}")),
          max_input_channels=int(info["maxInputChannels"]),
          default_sample_rate=float(info["defaultSampleRate"]),
          supports_16k_int16=supports_16k,
        )
      )
    return devices
  finally:
    if own:
      pa.terminate()


def int16_bytes_to_float32(
  raw: bytes,
  *,
  channels: int = 1,
  select_channel: int | None = None,
) -> np.ndarray:
  """Convert PortAudio int16 PCM to mono float32 in [-1, 1]."""
  samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
  if channels > 1:
    frames = samples.reshape(-1, channels)
    if select_channel is not None:
      samples = frames[:, select_channel]
    else:
      samples = frames.mean(axis=1)
  samples /= 32768.0
  return np.clip(samples, -1.0, 1.0)


class AudioCapture:
  _REOPEN_ATTEMPTS = 5
  _REOPEN_BASE_DELAY_S = 0.25

  def __init__(
    self,
    *,
    sample_rate: int = STT_SAMPLE_RATE,
    channels: int = 1,
    input_channel: int | None = None,
    chunk_ms: int = 20,
    device_index: int | None = None,
  ) -> None:
    if sample_rate != STT_SAMPLE_RATE:
      raise ValueError(f"Audio capture must use {STT_SAMPLE_RATE} Hz for STT, got {sample_rate}")
    if channels < 1:
      raise ValueError(f"Audio capture channels must be >= 1, got {channels}")
    if input_channel is not None and not (0 <= input_channel < channels):
      raise ValueError(
        f"input_channel ({input_channel}) must be in [0, {channels - 1}]"
      )

    self.sample_rate = STT_SAMPLE_RATE
    self._requested_channels = int(channels)
    self._requested_input_channel = int(input_channel) if input_channel is not None else None
    self._requested_device_index = device_index
    self.channels = self._requested_channels
    self.input_channel = self._requested_input_channel
    self.chunk_ms = chunk_ms
    self.chunk_samples = max(int(self.sample_rate * chunk_ms / 1000), 1)
    self._pa: pyaudio.PyAudio | None = None
    self._stream: pyaudio.Stream | None = None
    self._closed = False
    self._open_stream()

  def _open_stream(self) -> None:
    _prefer_short_device_buffers()
    pa = pyaudio.PyAudio()
    try:
      device_index = self._resolve_device_index(pa, self._requested_device_index)
      device_info = pa.get_device_info_by_index(device_index)
      device_name = str(device_info.get("name", f"device-{device_index}"))
      channels = self._requested_channels
      input_channel = self._requested_input_channel

      if channels > 1 and not _device_supports_16k_int16(pa, device_index, channels=channels):
        logger.warning(
          "Input device %r (%s) does not support %dch 16 kHz int16 — falling back to mono",
          device_index,
          device_name,
          channels,
        )
        channels = 1
        input_channel = None

      if not _device_supports_16k_int16(pa, device_index, channels=channels):
        raise RuntimeError(
          f"Input device {device_index!r} ({device_name}) does not support "
          f"{self.sample_rate} Hz int16 ({channels}ch). "
          f"Run: python scripts/check_mic.py --list-devices "
          f"and set audio.input_device in config/default.yaml"
        )

      try:
        stream = pa.open(
          format=CAPTURE_FORMAT,
          channels=channels,
          rate=self.sample_rate,
          input=True,
          frames_per_buffer=self.chunk_samples,
          input_device_index=device_index,
        )
        stream.start_stream()
      except Exception as exc:
        raise RuntimeError(
          f"Failed to open mic {device_index!r} ({device_name}) "
          f"at {self.sample_rate} Hz int16 {channels}ch"
        ) from exc
    except Exception:
      try:
        pa.terminate()
      except Exception:
        pass
      raise

    self._pa = pa
    self._stream = stream
    self.device_index = device_index
    self.device_name = device_name
    self.channels = channels
    self.input_channel = input_channel
    self._device_latency_ms = _stream_latency_ms(self._stream, output=False)
    ch_desc = (
      f"{self.channels}ch (using ch{self.input_channel})"
      if self.channels > 1 and self.input_channel is not None
      else ("mono" if self.channels == 1 else f"{self.channels}ch mix")
    )
    logger.info(
      "Mic opened: %r (index=%s) %s Hz int16 %s, period=%s frames (%s ms), device_latency=%.0fms",
      self.device_name,
      self.device_index,
      self.sample_rate,
      ch_desc,
      self.chunk_samples,
      self.chunk_ms,
      self._device_latency_ms,
    )

  def _close_stream(self) -> None:
    stream = self._stream
    self._stream = None
    if stream is not None:
      for fn in (stream.stop_stream, stream.close):
        try:
          fn()
        except OSError:
          pass
    pa = self._pa
    self._pa = None
    if pa is not None:
      try:
        pa.terminate()
      except Exception:
        pass

  def _reopen_stream(self, cause: Exception) -> None:
    logger.warning("Mic capture stream failed (%s) — attempting recovery", cause)
    self._close_stream()
    last_exc: Exception = cause
    for attempt in range(1, self._REOPEN_ATTEMPTS + 1):
      if self._closed:
        raise cause
      time.sleep(self._REOPEN_BASE_DELAY_S * attempt)
      try:
        self._open_stream()
        logger.info("Mic capture stream recovered on attempt %d/%d", attempt, self._REOPEN_ATTEMPTS)
        return
      except Exception as exc:
        last_exc = exc
        logger.warning(
          "Mic reopen attempt %d/%d failed: %s",
          attempt,
          self._REOPEN_ATTEMPTS,
          exc,
        )
    raise last_exc

  def _resolve_device_index(self, pa: pyaudio.PyAudio, device_index: int | None) -> int:
    if device_index is not None:
      return int(device_index)
    default = pa.get_default_input_device_info()
    return int(default["index"])

  def read(self) -> AudioChunk:
    if self._stream is None:
      raise OSError("Audio capture stream is closed")
    try:
      raw = self._stream.read(self.chunk_samples, exception_on_overflow=False)
    except OSError as exc:
      if self._closed:
        raise
      self._reopen_stream(exc)
      return AudioChunk(
        samples=np.zeros(self.chunk_samples, dtype=np.float32),
        sample_rate=self.sample_rate,
      )
    samples = int16_bytes_to_float32(
      raw,
      channels=self.channels,
      select_channel=self.input_channel,
    )
    return AudioChunk(samples=samples, sample_rate=self.sample_rate)

  def close(self) -> None:
    self._closed = True
    self._close_stream()


class _PaSampleSpec(ctypes.Structure):
  _fields_ = [
    ("format", ctypes.c_int),
    ("rate", ctypes.c_uint32),
    ("channels", ctypes.c_uint8),
  ]


class _PaBufferAttr(ctypes.Structure):
  _fields_ = [
    ("maxlength", ctypes.c_uint32),
    ("tlength", ctypes.c_uint32),
    ("prebuf", ctypes.c_uint32),
    ("minreq", ctypes.c_uint32),
    ("fragsize", ctypes.c_uint32),
  ]


_PA_SAMPLE_S16LE = 3
_PA_STREAM_PLAYBACK = 1
_PA_UINT32_MAX = 0xFFFFFFFF


class _PulseSimpleStream:
  """Native libpulse-simple playback stream.

  Bypasses PortAudio -> alsa-plugins-pulse, whose snd_pcm_recover(-EPIPE) loop
  silently drops PCM chunks and recreates Pulse sink-inputs when the sink's
  ALSA period exceeds PortAudio's buffer period.
  """

  def __init__(
    self,
    *,
    rate: int,
    channels: int,
    target_latency_ms: int = 40,
    app_name: str = "puppet-brain",
    stream_name: str = "tts",
  ) -> None:
    lib = ctypes.CDLL("libpulse-simple.so.0")
    lib.pa_simple_new.restype = ctypes.c_void_p
    lib.pa_simple_new.argtypes = [
      ctypes.c_char_p,
      ctypes.c_char_p,
      ctypes.c_int,
      ctypes.c_char_p,
      ctypes.c_char_p,
      ctypes.POINTER(_PaSampleSpec),
      ctypes.c_void_p,
      ctypes.POINTER(_PaBufferAttr),
      ctypes.POINTER(ctypes.c_int),
    ]
    lib.pa_simple_write.restype = ctypes.c_int
    lib.pa_simple_write.argtypes = [
      ctypes.c_void_p,
      ctypes.c_void_p,
      ctypes.c_size_t,
      ctypes.POINTER(ctypes.c_int),
    ]
    lib.pa_simple_drain.restype = ctypes.c_int
    lib.pa_simple_drain.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.pa_simple_flush.restype = ctypes.c_int
    lib.pa_simple_flush.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.pa_simple_get_latency.restype = ctypes.c_uint64
    lib.pa_simple_get_latency.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
    lib.pa_simple_free.restype = None
    lib.pa_simple_free.argtypes = [ctypes.c_void_p]

    self._pa_strerror = None
    try:
      libpulse = ctypes.CDLL("libpulse.so.0")
      libpulse.pa_strerror.restype = ctypes.c_char_p
      libpulse.pa_strerror.argtypes = [ctypes.c_int]
      self._pa_strerror = libpulse.pa_strerror
    except OSError:
      pass

    spec = _PaSampleSpec(_PA_SAMPLE_S16LE, int(rate), int(channels))
    frame_bytes = max(1, int(channels)) * 2
    tlength = max(frame_bytes * 64, int(rate * frame_bytes * max(10, target_latency_ms) / 1000))
    attr = _PaBufferAttr(
      _PA_UINT32_MAX,
      tlength,
      _PA_UINT32_MAX,
      _PA_UINT32_MAX,
      _PA_UINT32_MAX,
    )
    err = ctypes.c_int(0)
    handle = lib.pa_simple_new(
      None,
      app_name.encode("utf-8"),
      _PA_STREAM_PLAYBACK,
      None,
      stream_name.encode("utf-8"),
      ctypes.byref(spec),
      None,
      ctypes.byref(attr),
      ctypes.byref(err),
    )
    if not handle:
      raise OSError(f"pa_simple_new failed: {self._err_text(err.value)}")

    self._lib = lib
    self._handle = handle
    self._io_lock = threading.Lock()
    self._closed = False

  def _err_text(self, code: int) -> str:
    if self._pa_strerror is not None:
      raw = self._pa_strerror(code)
      if raw:
        return raw.decode("utf-8", errors="replace")
    return f"code={code}"

  def write(self, data: bytes, *, exception_on_underflow: bool = False) -> None:
    del exception_on_underflow
    if not data:
      return
    err = ctypes.c_int(0)
    with self._io_lock:
      if self._closed or not self._handle:
        return
      rc = self._lib.pa_simple_write(self._handle, data, len(data), ctypes.byref(err))
    if rc < 0:
      logger.warning("PulseAudio playback write failed: %s", self._err_text(err.value))

  def flush_audio(self) -> None:
    err = ctypes.c_int(0)
    with self._io_lock:
      if self._closed or not self._handle:
        return
      rc = self._lib.pa_simple_flush(self._handle, ctypes.byref(err))
    if rc < 0:
      logger.debug("PulseAudio playback flush failed: %s", self._err_text(err.value))

  def drain_audio(self) -> None:
    err = ctypes.c_int(0)
    with self._io_lock:
      if self._closed or not self._handle:
        return
      rc = self._lib.pa_simple_drain(self._handle, ctypes.byref(err))
    if rc < 0:
      logger.debug("PulseAudio playback drain failed: %s", self._err_text(err.value))

  def get_output_latency(self) -> float:
    err = ctypes.c_int(0)
    with self._io_lock:
      if self._closed or not self._handle:
        return 0.0
      usec = int(self._lib.pa_simple_get_latency(self._handle, ctypes.byref(err)))
    if err.value != 0 or usec < 0:
      return 0.0
    return usec / 1_000_000.0

  def stop_stream(self) -> None:
    self.flush_audio()

  def close(self) -> None:
    with self._io_lock:
      if self._closed or not self._handle:
        return
      self._closed = True
      handle = self._handle
      self._handle = None
      self._lib.pa_simple_free(handle)


def _try_open_pulse_simple(
  *,
  rate: int,
  channels: int,
  target_latency_ms: int = 40,
) -> _PulseSimpleStream | None:
  if os.environ.get("PUPPET_PLAYBACK_BACKEND", "auto").strip().lower() == "portaudio":
    return None
  try:
    return _PulseSimpleStream(
      rate=rate,
      channels=channels,
      target_latency_ms=target_latency_ms,
    )
  except (OSError, AttributeError) as exc:
    logger.debug("libpulse-simple unavailable (%s) — falling back to PortAudio", exc)
    return None


class AudioPlayback:
  def __init__(
    self,
    *,
    sample_rate: int,
    channels: int = 1,
    device_index: int | None = None,
    device_rate: int | None = None,
    frames_per_buffer: int = 512,
    write_chunk_frames: int = 256,
    target_latency_ms: int | None = None,
    on_samples_committed: Callable[[], None] | None = None,
  ) -> None:
    self.sample_rate = sample_rate
    self.channels = max(1, int(channels))
    self._device_rate = int(device_rate or sample_rate)
    self.device_index = device_index
    self._on_samples_committed = on_samples_committed
    self._frames_per_buffer = max(1, int(frames_per_buffer))
    self._frame_bytes = self.channels * 2
    self._src_sample_carry = 0
    stream_bytes = max(self._frame_bytes, self._frames_per_buffer * self._frame_bytes)
    chunk_bytes = max(self._frame_bytes, write_chunk_frames * self._frame_bytes)
    self._write_chunk_bytes = min(chunk_bytes, stream_bytes)
    self._write_buffer = bytearray()
    self._lock = threading.Lock()
    self._sample_clock = threading.Condition(self._lock)
    self._samples_written = 0
    self._stream_anchor_time: float | None = None
    self._stream_anchor_samples = 0
    self._aborted = False
    self._pa: pyaudio.PyAudio | None = None

    pulse_stream = (
      _try_open_pulse_simple(
        rate=self._device_rate,
        channels=self.channels,
        target_latency_ms=(
          max(20, int(target_latency_ms))
          if target_latency_ms
          else max(20, int(round(self._frames_per_buffer * 1000.0 / max(1, self._device_rate) * 2)))
        ),
      )
      if device_index is None
      else None
    )
    if pulse_stream is not None:
      self._stream = pulse_stream
      self.device_name = "pulse-simple"
      self._device_latency_ms = _stream_latency_ms(self._stream, output=True)
      logger.info(
        "Speaker opened: %r %s Hz %sch (src %s Hz mono), write=%d frames, device_latency=%.0fms",
        self.device_name,
        self._device_rate,
        self.channels,
        self.sample_rate,
        max(1, int(write_chunk_frames)),
        self._device_latency_ms,
      )
      return

    _prefer_short_device_buffers()
    self._pa = pyaudio.PyAudio()
    if device_index is None:
      info = self._pa.get_default_output_device_info()
      self.device_index = int(info["index"])
    else:
      info = self._pa.get_device_info_by_index(int(device_index))
      self.device_index = int(device_index)
    self.device_name = str(info.get("name", f"device-{self.device_index}"))
    self._stream = self._pa.open(
      format=CAPTURE_FORMAT,
      channels=self.channels,
      rate=self._device_rate,
      output=True,
      output_device_index=self.device_index,
      frames_per_buffer=self._frames_per_buffer,
    )
    self._device_latency_ms = _stream_latency_ms(self._stream, output=True)
    period_ms = self._frames_per_buffer * 1000.0 / max(1, self._device_rate)
    logger.info(
      "Speaker opened: %r (index=%s) %s Hz %sch (src %s Hz mono), "
      "period=%d frames (%.0fms), write=%d frames, device_latency=%.0fms",
      self.device_name,
      self.device_index,
      self._device_rate,
      self.channels,
      self.sample_rate,
      self._frames_per_buffer,
      period_ms,
      max(1, int(write_chunk_frames)),
      self._device_latency_ms,
    )

  def play_int16(self, pcm: bytes) -> None:
    if not pcm:
      return
    device_pcm = int16_mono_to_device(
      pcm,
      src_rate=self.sample_rate,
      dst_rate=self._device_rate,
      dst_channels=self.channels,
    )
    with self._lock:
      if self._aborted:
        return
      self._write_buffer.extend(device_pcm)
    while True:
      with self._lock:
        if self._aborted:
          return
        if len(self._write_buffer) < self._write_chunk_bytes:
          break
        block = bytes(self._write_buffer[: self._write_chunk_bytes])
        del self._write_buffer[: self._write_chunk_bytes]
      self._stream.write(block, exception_on_underflow=False)
      device_frames = len(block) // self._frame_bytes
      with self._lock:
        self._src_sample_carry += device_frames * self.sample_rate
        src_frames = self._src_sample_carry // max(1, self._device_rate)
        self._src_sample_carry %= max(1, self._device_rate)
        self._commit_samples(src_frames)
      if self._on_samples_committed is not None:
        self._on_samples_committed()

  def _commit_samples(self, count: int) -> None:
    if count <= 0:
      return
    if self._stream_anchor_time is None:
      self._stream_anchor_time = time.monotonic()
      self._stream_anchor_samples = self._samples_written
    self._samples_written += count
    self._sample_clock.notify_all()

  def reset_sample_clock(self) -> None:
    with self._lock:
      self._samples_written = 0
      self._stream_anchor_time = None
      self._stream_anchor_samples = 0
      self._src_sample_carry = 0
      self._sample_clock.notify_all()

  def samples_written(self) -> int:
    with self._lock:
      return self._samples_written

  def device_latency_ms(self) -> float:
    """PortAudio output latency reported after open (ALSA/Pulse buffer)."""
    return self._device_latency_ms

  def playback_position_samples(self) -> int:
    """Estimated playhead (real time), capped by samples committed to ALSA."""
    with self._lock:
      written = self._samples_written
      anchor_time = self._stream_anchor_time
      anchor_samples = self._stream_anchor_samples
    if anchor_time is None:
      return 0
    elapsed = time.monotonic() - anchor_time
    estimated = anchor_samples + int(elapsed * self.sample_rate)
    return max(0, min(estimated, written))

  def wait_until_samples(self, sample_index: int, *, timeout: float | None = None) -> bool:
    deadline = None if timeout is None else time.monotonic() + timeout
    while True:
      if self._aborted:
        return False
      if self.playback_position_samples() >= sample_index:
        return True
      if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
          return False
        wait_s = min(0.02, remaining)
      else:
        wait_s = 0.02
      with self._sample_clock:
        self._sample_clock.wait(timeout=wait_s)

  def warmup(self, silence_ms: int = 150) -> None:
    """Prime the output device so the first real TTS phrase is not clipped."""
    with self._lock:
      self._aborted = False
    n_samples = max(1, int(self.sample_rate * silence_ms / 1000))
    silence = b"\x00\x00" * n_samples
    self.play_int16(silence)
    self.flush()

  def flush(self) -> None:
    with self._lock:
      if not self._write_buffer:
        return
      block = bytes(self._write_buffer)
      self._write_buffer.clear()
    self._stream.write(block, exception_on_underflow=False)
    device_frames = len(block) // self._frame_bytes
    with self._lock:
      self._src_sample_carry += device_frames * self.sample_rate
      src_frames = self._src_sample_carry // max(1, self._device_rate)
      self._src_sample_carry %= max(1, self._device_rate)
      self._commit_samples(src_frames)
    if self._on_samples_committed is not None:
      self._on_samples_committed()

  def drain(self, *, timeout: float | None = None) -> bool:
    """Flush remaining PCM and wait until the speaker finishes playing it.

    ``flush`` only pushes bytes into the audio buffer; without a drain the
    mic can reopen (or ``stop_stream`` run) while the last word is still queued.
    """
    self.flush()
    if self._aborted:
      return False
    drain_audio = getattr(self._stream, "drain_audio", None)
    if callable(drain_audio):
      drain_audio()
      return not self._aborted
    target = self.samples_written()
    if target <= 0:
      return True
    device_rate = getattr(self, "_device_rate", self.sample_rate)
    device_s = self._frames_per_buffer / max(1, device_rate)
    if timeout is None:
      timeout = max(0.5, (target / max(1, self.sample_rate)) + device_s + 0.25)
    ok = self.wait_until_samples(target, timeout=timeout)
    # Playhead is write-clock based; give the hardware buffer time to empty.
    time.sleep(device_s + 0.05)
    return ok

  def abort(self) -> None:
    """Drop buffered PCM that has not been written yet (barge-in / interrupt)."""
    with self._lock:
      self._aborted = True
      self._write_buffer.clear()
      self._src_sample_carry = 0
    flush_audio = getattr(self._stream, "flush_audio", None)
    if callable(flush_audio):
      flush_audio()

  def resume(self) -> None:
    """Allow playback again after :meth:`abort`."""
    with self._lock:
      self._aborted = False

  def play_float32_chunks(self, chunks: Iterator[np.ndarray]) -> None:
    for chunk in chunks:
      pcm = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16).tobytes()
      self.play_int16(pcm)

  def close(self) -> None:
    self.flush()
    self._stream.stop_stream()
    self._stream.close()
    if getattr(self, "_pa", None) is not None:
      self._pa.terminate()
