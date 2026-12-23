import numpy as np

from puppet.core.audio.pcm import (
  edge_silence_ms,
  StreamingSpeechGain,
  condition_tts_chunk,
  int16_mono_to_device,
  prepend_lead_in_silence,
  resample_linear,
  rms_energy,
)
from puppet.core.audio.buffer import RingBuffer


def test_ring_buffer_read_delayed() -> None:
  buf = RingBuffer(capacity_samples=20)
  buf.write(np.arange(10, dtype=np.float32))
  delayed = buf.read_delayed(4, delay_samples=2)
  assert delayed.tolist() == [4.0, 5.0, 6.0, 7.0]


def test_resample_linear() -> None:
  src = np.array([0.0, 1.0], dtype=np.float32)
  out = resample_linear(src, 100, 200)
  assert out.size == 4
  assert out[0] == 0.0
  assert out[-1] == 1.0


def test_prepend_lead_in_silence() -> None:
  chunk = np.ones(100, dtype=np.float32)
  out = prepend_lead_in_silence(chunk, 22050, 100)
  assert out.size == 100 + 2205
  assert np.all(out[:2205] == 0.0)
  assert np.all(out[2205:] == 1.0)


def test_int16_mono_to_respeaker_stereo_16k() -> None:
  src = np.array([1000, -1000, 2000, -2000], dtype=np.int16).tobytes()
  same_rate = np.frombuffer(
    int16_mono_to_device(src, src_rate=16000, dst_rate=16000, dst_channels=2),
    dtype=np.int16,
  )
  assert same_rate.tolist() == [1000, 1000, -1000, -1000, 2000, 2000, -2000, -2000]
  down = np.frombuffer(
    int16_mono_to_device(src, src_rate=22050, dst_rate=16000, dst_channels=2),
    dtype=np.int16,
  )
  assert down.size % 2 == 0
  assert down.size < same_rate.size
  assert down[0] == down[1]


def test_condition_tts_chunk_applies_headroom_and_edge_fades() -> None:
  raw = np.ones(1000, dtype=np.float32)
  out = condition_tts_chunk(raw, 22050, headroom=0.82, fade_ms=6.0)
  assert out.size == raw.size
  assert float(np.max(np.abs(out))) <= 0.821
  assert abs(float(out[0])) < 1e-6
  assert abs(float(out[-1])) < 1e-6
  assert abs(float(out[500]) - 0.82) < 1e-4


def test_streaming_speech_gain_boosts_quiet_speech_and_keeps_silence_calm() -> None:
  agc = StreamingSpeechGain(target_rms=0.10, max_gain=4.5, noise_floor_rms=0.006)
  t = np.linspace(0.0, 0.08, 1280, endpoint=False, dtype=np.float32)

  silence = 0.002 * np.sin(2.0 * np.pi * 200.0 * t)
  out_silence = agc.process(silence)
  assert abs(agc.gain - 1.0) < 1e-4
  assert rms_energy(out_silence) < 0.003

  quiet = 0.025 * np.sin(2.0 * np.pi * 300.0 * t)
  for _ in range(4):
    out_quiet = agc.process(quiet)
  assert agc.gain > 3.0
  assert rms_energy(out_quiet) > 0.075
  assert float(np.max(np.abs(out_quiet))) <= 0.95

  loud = 0.85 * np.sin(2.0 * np.pi * 300.0 * t)
  out_loud = agc.process(loud)
  assert float(np.max(np.abs(out_loud))) <= 1.0

  agc.reset()
  assert agc.gain == 1.0
  assert agc.peak_input_rms == 0.0


def test_edge_silence_ms_measures_leading_and_trailing_quiet() -> None:
  sr = 16000
  tone = np.full(sr // 10, 0.5, dtype=np.float32)
  padded = np.concatenate([np.zeros(sr // 20, np.float32), tone, np.zeros(sr // 50, np.float32)])
  lead, trail = edge_silence_ms(padded, sr)
  assert abs(lead - 50.0) < 1.0
  assert abs(trail - 20.0) < 1.0
  assert edge_silence_ms(tone, sr) == (0.0, 0.0)
  assert edge_silence_ms(np.zeros(0, np.float32), sr) == (0.0, 0.0)
