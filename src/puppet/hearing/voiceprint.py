"""A voice as a vector: two recordings of the same person give vectors that point the same way.

The model is a small speaker-verification network (a few million weights,
ONNX, run on one CPU core). It wants Kaldi's log mel filterbank features,
which are computed here with numpy so that nothing else has to be installed.
Models: the "speaker recognition models" published with sherpa-onnx (3D-Speaker
CAM++, WeSpeaker); the preprocessing each one wants is read from its metadata.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_FRAME = 400  # 25 ms
_SHIFT = 160  # 10 ms
_FFT = 512


def _mel(hz: np.ndarray | float) -> np.ndarray | float:
  return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


@lru_cache(maxsize=4)
def _mel_banks(num_bins: int, low_hz: float = 20.0, high_hz: float = SAMPLE_RATE / 2) -> np.ndarray:
  """Kaldi's triangular filters, [num_bins, _FFT / 2 + 1]."""
  fft_hz = np.arange(_FFT // 2 + 1) * (SAMPLE_RATE / _FFT)
  mel_low, mel_high = _mel(low_hz), _mel(high_hz)
  delta = (mel_high - mel_low) / (num_bins + 1)
  mels = _mel(fft_hz)
  banks = np.zeros((num_bins, _FFT // 2 + 1), dtype=np.float64)
  for i in range(num_bins):
    left, center, right = mel_low + i * delta, mel_low + (i + 1) * delta, mel_low + (i + 2) * delta
    up = (mels - left) / (center - left)
    down = (right - mels) / (right - center)
    banks[i] = np.clip(np.minimum(up, down), 0.0, None)
  banks[:, -1] = 0.0  # Kaldi leaves the Nyquist bin out
  return banks


@lru_cache(maxsize=1)
def _povey_window() -> np.ndarray:
  n = np.arange(_FRAME, dtype=np.float64)
  return (0.5 - 0.5 * np.cos(2.0 * np.pi * n / (_FRAME - 1))) ** 0.85


def fbank(samples: np.ndarray, *, num_bins: int = 80, scale: float = 32768.0) -> np.ndarray:
  """Kaldi log mel filterbank of 16 kHz mono audio: [frames, num_bins] float32.

  ``scale``: Kaldi features are made from 16-bit sample values; 1.0 for a model
  that was trained on samples in -1..1.
  """
  wave = np.asarray(samples, dtype=np.float64) * scale
  if wave.size < _FRAME:
    return np.zeros((0, num_bins), dtype=np.float32)
  count = 1 + (wave.size - _FRAME) // _SHIFT
  index = np.arange(_FRAME)[None, :] + _SHIFT * np.arange(count)[:, None]
  frames = wave[index]
  frames = frames - frames.mean(axis=1, keepdims=True)  # remove the DC offset
  frames = np.concatenate([frames[:, :1] * (1.0 - 0.97), frames[:, 1:] - 0.97 * frames[:, :-1]], axis=1)
  frames = frames * _povey_window()
  power = np.abs(np.fft.rfft(frames, n=_FFT, axis=1)) ** 2
  energies = power @ _mel_banks(num_bins).T
  return np.log(np.maximum(energies, np.finfo(np.float32).eps)).astype(np.float32)


class VoiceModel:
  """Turns an utterance into a unit vector."""

  def __init__(self, model_path: str | Path, *, threads: int = 1) -> None:
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = max(1, int(threads))
    options.inter_op_num_threads = 1
    self._session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
    meta = self._session.get_modelmeta().custom_metadata_map
    # sherpa-onnx's exports say how the features were made; WeSpeaker's own runtime
    # subtracts the mean over time although its exports do not say so.
    self._scale = 1.0 if str(meta.get("normalize_samples", "0")).strip() == "1" else 32768.0
    framework = str(meta.get("framework", "")).lower()
    self._subtract_mean = "mean" in str(meta.get("feature_normalize_type", "")).lower() or framework == "wespeaker"
    self._input = self._session.get_inputs()[0].name
    self.name = Path(model_path).stem
    self.dim = int(meta.get("output_dim", 0) or 0)

  def embed(self, samples: np.ndarray) -> np.ndarray | None:
    """The voice in ``samples`` (16 kHz mono, -1..1); None when there is too little of it."""
    features = fbank(samples, scale=self._scale)
    if features.shape[0] < 30:  # a third of a second
      return None
    if self._subtract_mean:
      features = features - features.mean(axis=0, keepdims=True)
    vector = self._session.run(None, {self._input: features[None, :, :]})[0].reshape(-1).astype(np.float32)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else None


def similarity(a: np.ndarray, b: np.ndarray) -> float:
  """Cosine of the angle between two voices: near 1 the same person, near 0 strangers."""
  return float(np.dot(a, b))
