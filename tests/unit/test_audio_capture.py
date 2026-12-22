from __future__ import annotations

import numpy as np

from puppet.core.audio.capture import int16_bytes_to_float32


def test_int16_bytes_to_float32_mono() -> None:
  raw = np.array([0, 16384, -16384, 32767], dtype=np.int16).tobytes()
  samples = int16_bytes_to_float32(raw, channels=1)
  assert samples.dtype == np.float32
  assert samples[0] == 0.0
  assert abs(samples[1] - 0.5) < 1e-5
  assert abs(samples[2] + 0.5) < 1e-5
  assert abs(samples[3] - 32767 / 32768.0) < 1e-5


def test_int16_bytes_to_float32_stereo_downmix() -> None:
  raw = np.array([[16384, 0], [0, 16384]], dtype=np.int16).tobytes()
  samples = int16_bytes_to_float32(raw, channels=2)
  assert samples.shape == (2,)
  assert abs(samples[0] - 0.25) < 1e-5
  assert abs(samples[1] - 0.25) < 1e-5


def test_int16_bytes_to_float32_select_channel() -> None:
  raw = np.array([[16384, 100], [-8192, -50]], dtype=np.int16).tobytes()
  ch0 = int16_bytes_to_float32(raw, channels=2, select_channel=0)
  ch1 = int16_bytes_to_float32(raw, channels=2, select_channel=1)
  assert abs(ch0[0] - 0.5) < 1e-5
  assert abs(ch0[1] + 0.25) < 1e-5
  assert abs(ch1[0] - 100 / 32768.0) < 1e-5
  assert abs(ch1[1] + 50 / 32768.0) < 1e-5


def test_audio_capture_recovers_on_stream_oserror_and_safe_close(monkeypatch) -> None:
  import puppet.core.audio.capture as cap_mod

  opened = []

  class FakeStream:
    def __init__(self, fail_once: bool) -> None:
      self.fail_once = fail_once
      self.stopped = False

    def start_stream(self) -> None:
      pass

    def get_input_latency(self) -> float:
      return 0.02

    def read(self, frames: int, exception_on_overflow: bool = False) -> bytes:
      if self.fail_once:
        self.fail_once = False
        raise OSError(-9999, "Unanticipated host error")
      data = np.zeros((frames, 2), dtype=np.int16)
      data[:, 0] = 16384
      return data.tobytes()

    def stop_stream(self) -> None:
      self.stopped = True
      raise OSError("Stream not open")

    def close(self) -> None:
      raise OSError("Stream not open")

  class FakePyAudio:
    def __init__(self) -> None:
      self.terminated = False

    def get_default_input_device_info(self) -> dict[str, object]:
      return {"index": 0, "name": "ReSpeaker"}

    def get_device_info_by_index(self, idx: int) -> dict[str, object]:
      return {"index": idx, "name": "ReSpeaker"}

    def is_format_supported(self, *args, **kwargs) -> bool:
      return True

    def open(self, **kwargs) -> FakeStream:
      st = FakeStream(fail_once=(len(opened) == 0))
      opened.append(st)
      return st

    def terminate(self) -> None:
      self.terminated = True

  monkeypatch.setattr(cap_mod.pyaudio, "PyAudio", FakePyAudio)
  monkeypatch.setattr(cap_mod.time, "sleep", lambda _s: None)

  cap = cap_mod.AudioCapture(channels=2, input_channel=0, chunk_ms=20)
  first = cap.read()
  assert first.samples.shape == (320,)
  assert float(np.max(np.abs(first.samples))) == 0.0
  assert len(opened) == 2

  second = cap.read()
  assert abs(float(second.samples[0]) - 0.5) < 1e-5

  cap.close()
  cap.close()
