from __future__ import annotations

from typing import Callable

import numpy as np


def int16_mono_to_device(
  pcm: bytes,
  *,
  src_rate: int,
  dst_rate: int,
  dst_channels: int,
) -> bytes:
  """Piper mono int16 → device PCM (ReSpeaker AEC wants stereo 16 kHz)."""
  samples = np.frombuffer(pcm, dtype=np.int16)
  if samples.size == 0:
    return b""
  audio = samples.astype(np.float32)
  if int(src_rate) != int(dst_rate):
    audio = resample_linear(audio, int(src_rate), int(dst_rate))
  out = np.clip(np.rint(audio), -32768, 32767).astype(np.int16)
  channels = max(1, int(dst_channels))
  if channels == 1:
    return out.tobytes()
  interleaved = np.empty(out.size * channels, dtype=np.int16)
  for idx in range(channels):
    interleaved[idx::channels] = out
  return interleaved.tobytes()


def resample_linear(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
  if src_rate == dst_rate or samples.size == 0:
    return samples.astype(np.float32, copy=True)
  ratio = dst_rate / src_rate
  dst_len = max(int(samples.size * ratio), 1)
  src_idx = np.linspace(0, samples.size - 1, num=dst_len, dtype=np.float32)
  return np.interp(src_idx, np.arange(samples.size, dtype=np.float32), samples).astype(np.float32)


def rms_energy(samples: np.ndarray) -> float:
  if samples.size == 0:
    return 0.0
  return float(np.sqrt(np.mean(samples.astype(np.float64) ** 2)))


def prepend_lead_in_silence(
  chunk: np.ndarray,
  sample_rate: int,
  lead_in_ms: int,
) -> np.ndarray:
  """Pad the start of a TTS chunk so ALSA does not clip the first phoneme."""
  if lead_in_ms <= 0:
    return chunk.astype(np.float32, copy=False)
  n = max(1, int(sample_rate * lead_in_ms / 1000))
  silence = np.zeros(n, dtype=np.float32)
  if chunk.size == 0:
    return silence
  return np.concatenate([silence, chunk.astype(np.float32, copy=False)])


def loud_ms(samples: np.ndarray, sample_rate: int, threshold: float, *, frame_ms: float = 20.0) -> float:
  """Total duration of the frames whose RMS reaches ``threshold``.

  A whole-buffer RMS is diluted by the pre-roll and the trailing silence around
  a short or quiet utterance; the loud part is what tells speech from an empty buffer.
  """
  frame = max(1, int(sample_rate * frame_ms / 1000.0))
  n = samples.size // frame
  if n == 0:
    return 0.0
  frames = samples[: n * frame].astype(np.float32, copy=False).reshape(n, frame)
  rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
  return float(np.count_nonzero(rms >= threshold)) * frame_ms


def edge_silence_ms(
  samples: np.ndarray,
  sample_rate: int,
  *,
  rel_threshold: float = 0.03,
) -> tuple[float, float]:
  """Leading and trailing near-silence of a TTS chunk, in milliseconds."""
  if samples.size == 0 or sample_rate <= 0:
    return 0.0, 0.0
  mag = np.abs(samples.astype(np.float32, copy=False))
  peak = float(mag.max())
  if peak <= 0.0:
    total = samples.size * 1000.0 / sample_rate
    return total, total
  active = np.flatnonzero(mag > peak * rel_threshold)
  lead = int(active[0])
  trail = int(samples.size - 1 - active[-1])
  return lead * 1000.0 / sample_rate, trail * 1000.0 / sample_rate


def condition_tts_chunk(
  samples: np.ndarray,
  sample_rate: int,
  *,
  headroom: float = 0.82,
  fade_ms: float = 6.0,
) -> np.ndarray:
  """Apply uniform peak headroom and short raised-cosine edge fades to prevent
  resampler intersample clipping and abrupt end-of-phrase clicks."""
  if samples.size == 0:
    return samples.astype(np.float32, copy=False)
  out = samples.astype(np.float32, copy=True)
  if 0.0 < headroom < 1.0:
    out *= float(headroom)
  fade = min(int(round(sample_rate * max(0.0, fade_ms) / 1000.0)), out.size // 2)
  if fade > 1:
    ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, fade, dtype=np.float32))
    out[:fade] *= ramp
    out[-fade:] *= ramp[::-1]
  return np.clip(out, -1.0, 1.0)


class StreamingSpeechGain:
  """Causal, soft-limited per-utterance speech AGC for STT models without internal mel normalization."""

  def __init__(
    self,
    *,
    target_rms: float = 0.10,
    min_gain: float = 1.0,
    max_gain: float = 4.5,
    noise_floor_rms: float = 0.006,
    peak_limit: float = 0.90,
    soft_knee: float = 0.85,
    ramp_samples: int = 160,
  ) -> None:
    self.target_rms = max(1e-4, float(target_rms))
    self.min_gain = max(0.1, float(min_gain))
    self.max_gain = max(self.min_gain, float(max_gain))
    self.noise_floor_rms = max(0.0, float(noise_floor_rms))
    self.peak_limit = min(0.99, max(0.1, float(peak_limit)))
    self.soft_knee = min(self.peak_limit, max(0.1, float(soft_knee)))
    self.ramp_samples = max(0, int(ramp_samples))
    self._gain = self.min_gain
    self.peak_input_rms = 0.0

  @property
  def gain(self) -> float:
    return self._gain

  def reset(self) -> None:
    self._gain = self.min_gain
    self.peak_input_rms = 0.0

  def process(self, samples: np.ndarray) -> np.ndarray:
    if samples.size == 0:
      return samples.astype(np.float32, copy=False)
    x = samples.astype(np.float32, copy=False)
    rms = rms_energy(x)
    if rms > self.peak_input_rms:
      self.peak_input_rms = rms
    peak = float(np.max(np.abs(x)))

    if rms >= self.noise_floor_rms:
      desired = min(max(self.target_rms / rms, self.min_gain), self.max_gain)
      if peak > 1e-6:
        desired = min(desired, self.peak_limit / peak)
      desired = max(desired, 0.5)
      alpha = 0.75 if desired < self._gain else 0.65
    else:
      desired = self.min_gain
      alpha = 0.15

    prev_gain = self._gain
    new_gain = prev_gain + alpha * (desired - prev_gain)
    self._gain = new_gain

    if abs(new_gain - 1.0) < 1e-4 and abs(prev_gain - 1.0) < 1e-4 and peak <= self.soft_knee:
      return x

    out = x.astype(np.float32, copy=True)
    ramp = min(self.ramp_samples, out.size)
    if ramp > 1 and abs(new_gain - prev_gain) > 1e-4:
      out[:ramp] *= np.linspace(prev_gain, new_gain, ramp, dtype=np.float32)
      if ramp < out.size:
        out[ramp:] *= new_gain
    else:
      out *= new_gain

    abs_out = np.abs(out)
    over = abs_out > self.soft_knee
    if np.any(over):
      head = 1.0 - self.soft_knee
      out[over] = np.sign(out[over]) * (
        self.soft_knee + head * np.tanh((abs_out[over] - self.soft_knee) / head)
      )
    return np.clip(out, -1.0, 1.0)


def detect_barge_in(
  mic: np.ndarray,
  *,
  threshold: float = 0.02,
  is_speaking: Callable[[], bool],
) -> bool:
  return is_speaking() and rms_energy(mic) > threshold
