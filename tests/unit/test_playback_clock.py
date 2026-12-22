import threading
import time

from puppet.core.audio.capture import AudioPlayback


def test_playback_position_advances_with_real_time(monkeypatch) -> None:
  playback = AudioPlayback.__new__(AudioPlayback)
  playback.sample_rate = 22050
  playback.channels = 1
  playback._frame_bytes = 2
  playback._write_chunk_bytes = 4096
  playback._write_buffer = bytearray()
  playback._lock = threading.Lock()
  playback._sample_clock = threading.Condition(playback._lock)
  playback._samples_written = 0
  playback._stream_anchor_time = None
  playback._stream_anchor_samples = 0
  playback._aborted = False
  playback._stream = monkeypatch  # unused

  with playback._lock:
    playback._stream_anchor_time = time.monotonic()
    playback._stream_anchor_samples = 0
    playback._samples_written = 100000

  time.sleep(0.1)
  pos = playback.playback_position_samples()
  assert 1500 <= pos <= 3500


def test_wait_until_samples_uses_playback_position(monkeypatch) -> None:
  playback = AudioPlayback.__new__(AudioPlayback)
  playback.sample_rate = 22050
  playback.channels = 1
  playback._frame_bytes = 2
  playback._frames_per_buffer = 1024
  playback._aborted = False
  playback._stream = monkeypatch
  playback._lock = threading.Lock()
  playback._sample_clock = threading.Condition(playback._lock)
  playback._samples_written = 100000
  playback._stream_anchor_time = time.monotonic()
  playback._stream_anchor_samples = 0

  def advance_time() -> None:
    time.sleep(0.08)
    with playback._lock:
      playback._stream_anchor_time = time.monotonic() - 0.08

  threading.Thread(target=advance_time, daemon=True).start()
  assert playback.wait_until_samples(1500, timeout=1.0)


def test_drain_waits_for_playhead(monkeypatch) -> None:
  playback = AudioPlayback.__new__(AudioPlayback)
  playback.sample_rate = 22050
  playback.channels = 1
  playback._frame_bytes = 2
  playback._frames_per_buffer = 512
  playback._aborted = False
  playback._write_buffer = bytearray()
  playback._on_samples_committed = None
  playback._lock = threading.Lock()
  playback._sample_clock = threading.Condition(playback._lock)
  playback._samples_written = 2205  # 100ms
  playback._stream_anchor_time = time.monotonic()
  playback._stream_anchor_samples = 0

  class _Stream:
    def write(self, *_args, **_kwargs):
      return None

  playback._stream = _Stream()
  assert playback.drain(timeout=1.0)


def test_pulse_style_stream_abort_flushes_and_drain_uses_drain_audio() -> None:
  playback = AudioPlayback.__new__(AudioPlayback)
  playback.sample_rate = 22050
  playback.channels = 2
  playback._device_rate = 22050
  playback._frame_bytes = 4
  playback._frames_per_buffer = 512
  playback._src_sample_carry = 0
  playback._aborted = False
  playback._write_buffer = bytearray(b"\x00" * 16)
  playback._on_samples_committed = None
  playback._lock = threading.Lock()
  playback._sample_clock = threading.Condition(playback._lock)
  playback._samples_written = 0
  playback._stream_anchor_time = None
  playback._stream_anchor_samples = 0

  class _PulseLikeStream:
    def __init__(self) -> None:
      self.writes = 0
      self.flushes = 0
      self.drains = 0

    def write(self, *_args, **_kwargs):
      self.writes += 1

    def flush_audio(self) -> None:
      self.flushes += 1

    def drain_audio(self) -> None:
      self.drains += 1

  stream = _PulseLikeStream()
  playback._stream = stream

  assert playback.drain()
  assert stream.writes == 1
  assert stream.drains == 1

  playback._write_buffer = bytearray(b"\x00" * 16)
  playback.abort()
  assert stream.flushes == 1
  assert len(playback._write_buffer) == 0
  assert not playback.drain()
  assert stream.drains == 1
