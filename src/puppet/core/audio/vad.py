from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
import logging
from pathlib import Path
import threading
from typing import Any, Literal

import numpy as np

logger = logging.getLogger(__name__)

VadEventKind = Literal["start", "end"]


@dataclass(frozen=True)
class VadEvent:
  kind: VadEventKind


class VoiceActivityDetector(ABC):
  @abstractmethod
  def feed(self, samples: np.ndarray) -> list[VadEvent]:
    """Feed mono float32 PCM; return any speech boundary events."""

  @property
  @abstractmethod
  def is_speech(self) -> bool:
    """True while the stream is inside a speech segment."""

  @abstractmethod
  def reset(self) -> None:
    pass

  @property
  def last_prob(self) -> float:
    """Latest Silero speech probability, or 1.0 for passthrough."""
    return 0.0


class PassthroughVad(VoiceActivityDetector):
  """No-op VAD: treats all audio as speech."""

  def feed(self, samples: np.ndarray) -> list[VadEvent]:
    return []

  @property
  def is_speech(self) -> bool:
    return True

  @property
  def last_prob(self) -> float:
    return 1.0

  def reset(self) -> None:
    pass


def _window_size(sample_rate: int) -> int:
  return 512 if sample_rate == 16000 else 256


class _OnnxSileroModel:
  """Silero VAD ONNX session (numpy only, no torch)."""

  def __init__(self, model_path: str | Path, *, force_cpu: bool = True) -> None:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.inter_op_num_threads = 1
    opts.intra_op_num_threads = 1
    providers = ["CPUExecutionProvider"]
    if not force_cpu:
      providers = ort.get_available_providers()
    self._session = ort.InferenceSession(
      str(model_path),
      providers=providers,
      sess_options=opts,
    )
    self._sample_rates = [16000] if "16k" in str(model_path) else [8000, 16000]
    self.reset_states()

  def reset_states(self, batch_size: int = 1) -> None:
    self._state = np.zeros((2, batch_size, 128), dtype=np.float32)
    self._context = np.zeros((batch_size, 0), dtype=np.float32)
    self._last_sr = 0
    self._last_batch_size = 0

  def _validate_input(self, x: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    if x.ndim == 1:
      x = x.reshape(1, -1)
    if x.ndim > 2:
      raise ValueError(f"Too many dimensions for input audio chunk: {x.ndim}")

    if sr != 16000 and sr % 16000 == 0:
      step = sr // 16000
      x = x[:, ::step]
      sr = 16000

    if sr not in self._sample_rates:
      raise ValueError(f"Supported sampling rates: {self._sample_rates}")
    if sr / x.shape[1] > 31.25:
      raise ValueError("Input audio chunk is too short")
    return x.astype(np.float32, copy=False), sr

  def predict(self, x: np.ndarray, sr: int) -> float:
    x, sr = self._validate_input(x, sr)
    num_samples = 512 if sr == 16000 else 256
    if x.shape[-1] != num_samples:
      raise ValueError(
        f"Expected {num_samples} samples for {sr} Hz, got {x.shape[-1]}"
      )

    batch_size = x.shape[0]
    context_size = 64 if sr == 16000 else 32

    if not self._last_batch_size:
      self.reset_states(batch_size)
    if self._last_sr and self._last_sr != sr:
      self.reset_states(batch_size)
    if self._last_batch_size and self._last_batch_size != batch_size:
      self.reset_states(batch_size)

    if self._context.shape[1] == 0:
      self._context = np.zeros((batch_size, context_size), dtype=np.float32)

    x = np.concatenate([self._context, x], axis=1)
    ort_inputs = {
      "input": x,
      "state": self._state,
      "sr": np.array(sr, dtype=np.int64),
    }
    out, state = self._session.run(None, ort_inputs)
    self._state = state
    self._context = x[:, -context_size:]
    self._last_sr = sr
    self._last_batch_size = batch_size
    return float(np.asarray(out).reshape(-1)[0])


class _StreamingVadIterator:
  """Streaming state machine matching Silero VADIterator semantics."""

  def __init__(
    self,
    model: _OnnxSileroModel,
    *,
    threshold: float,
    sampling_rate: int,
    min_silence_duration_ms: int,
    speech_pad_ms: int,
    end_threshold: float | None = None,
  ) -> None:
    if sampling_rate not in (8000, 16000):
      raise ValueError("VAD supports 8000 or 16000 Hz sample rates")
    self._model = model
    self._threshold = threshold
    # Speech ends below this; by default 0.15 under the start threshold (Silero's hysteresis).
    self._end_threshold = end_threshold
    self._sampling_rate = sampling_rate
    self._min_silence_samples = sampling_rate * min_silence_duration_ms / 1000
    self._speech_pad_samples = sampling_rate * speech_pad_ms / 1000
    self.triggered = False
    self._temp_end = 0
    self._current_sample = 0
    self._speech_prob = 0.0

  def reset_states(self) -> None:
    self._model.reset_states()
    self.triggered = False
    self._temp_end = 0
    self._current_sample = 0
    self._speech_prob = 0.0

  def process(self, window: np.ndarray) -> VadEvent | None:
    window_size_samples = window.size
    self._current_sample += window_size_samples
    speech_prob = self._model.predict(window, self._sampling_rate)
    self._speech_prob = float(speech_prob)

    if speech_prob >= self._threshold and self._temp_end:
      self._temp_end = 0

    if speech_prob >= self._threshold and not self.triggered:
      self.triggered = True
      return VadEvent(kind="start")

    end_threshold = (
      self._end_threshold if self._end_threshold is not None else self._threshold - 0.15
    )
    if speech_prob < min(end_threshold, self._threshold) and self.triggered:
      if not self._temp_end:
        self._temp_end = self._current_sample
      if self._current_sample - self._temp_end < self._min_silence_samples:
        return None
      self._temp_end = 0
      self.triggered = False
      # The recurrent state left by one voice makes the model score the next
      # speaker far lower (a child after an adult: 0.95 fresh, 0.3 carried over).
      self._model.reset_states()
      return VadEvent(kind="end")

    return None


class _EnergyAssist:
  """Loudness as a second witness once the speech model has confirmed a talker.

  Silero occasionally scores a child's whole sentence near zero after catching
  only its first word. Loudness alone never starts an utterance from cold (toys,
  music), but for a few seconds after confirmed speech it keeps the utterance
  open and may re-open it.
  """

  def __init__(
    self,
    window_s: float,
    *,
    min_rms: float = 0.006,
    floor_ratio: float = 4.0,
    onset_ms: float = 200.0,
    hang_ms: float = 450.0,
    reopen_s: float = 3.0,
    max_unconfirmed_s: float = 4.0,
    open_prob: float | None = None,
  ) -> None:
    self._dt = window_s
    # A sustained loud sound opens an utterance on weak evidence from the speech
    # model (None = never): some children's voices never reach its threshold.
    self._open_prob = None if open_prob is None else float(open_prob)
    self._min_rms = float(min_rms)
    self._floor_ratio = float(floor_ratio)
    self._onset_windows = max(2, int(round(onset_ms / 1000.0 / window_s)) + 2)
    self._onset_needed = max(2, int(round(onset_ms / 1000.0 / window_s)))
    self._hang_s = hang_ms / 1000.0
    self._reopen_s = float(reopen_s)
    self._max_unconfirmed_s = float(max_unconfirmed_s)
    self._floor: float | None = None
    self.reset()

  def reset(self) -> None:
    self._t = 0.0
    self._recent: list[bool] = []
    self._recent_prob: list[float] = []
    self._last_loud_t = float("-inf")
    self._last_confirmed_t = float("-inf")
    self.open = False
    # Diagnostics: a loud sound the detector never opened on, as (seconds, peak rms, max prob).
    self.unheard: tuple[float, float, float] | None = None
    self._run = [0, 0.0, 0.0]

  def step(self, raw_window: np.ndarray, confirmed: bool, enabled: bool, prob: float = 0.0) -> bool:
    """Advance one window. ``confirmed`` is the speech model's own open/closed state."""
    self._t += self._dt
    rms = float(np.sqrt(np.mean(np.square(raw_window, dtype=np.float64))))
    # Noise floor: follows quiet instantly, creeps up slowly (doubles in about 7 s).
    floor = rms if self._floor is None else min(rms, self._floor * 1.003)
    self._floor = min(max(floor, 1e-4), 0.01)
    loud = rms >= max(self._floor_ratio * self._floor, self._min_rms)
    if loud:
      self._last_loud_t = self._t
    self._recent = (self._recent + [loud])[-self._onset_windows :]
    self._recent_prob = (self._recent_prob + [prob])[-self._onset_windows :]
    if confirmed:
      self._last_confirmed_t = self._t
    since_confirmed = self._t - self._last_confirmed_t
    if confirmed or not enabled:
      self.open = confirmed
    elif self.open:
      self.open = (
        self._t - self._last_loud_t <= self._hang_s and since_confirmed <= self._max_unconfirmed_s
      )
    elif sum(self._recent) >= self._onset_needed:
      if since_confirmed <= self._reopen_s:
        self.open = True
      elif self._open_prob is not None and max(self._recent_prob) >= self._open_prob:
        self.open = True
        self._last_confirmed_t = self._t  # held from here for at most max_unconfirmed_s
    self._track_unheard(loud and enabled, rms, prob)
    return self.open

  def _track_unheard(self, loud: bool, rms: float, prob: float) -> None:
    run = self._run
    if self.open:
      run[:] = [0, 0.0, 0.0]
    elif loud:
      run[:] = [run[0] + 1, max(run[1], rms), max(run[2], prob)]
    elif self._t - self._last_loud_t > 0.2:
      if run[0] * self._dt >= 0.3:
        self.unheard = (run[0] * self._dt, run[1], run[2])
      run[:] = [0, 0.0, 0.0]


class _NearTalker:
  """Tells the talker next to the robot from speech in the background (a television).

  The detector is made very sensitive so that it hears a quiet child, and it
  hears a television across the room as speech too: the utterance then stays
  open until the programme pauses, and nothing is answered meanwhile. But the
  child next to the robot is far louder at the microphone than the television
  (measured: 20 to 50 times). So:

  - an utterance ends when the mic has been far below the level of its loudest
    talker for ``far_ms``, whatever the speech model still hears;
  - for a while afterwards only sound that comes near that level opens a new
    one. The memory of the level fades (``halflife_s``), so that somebody
    quieter is heard again when the conversation is over.

  With nobody louder around, everything is as without it.
  """

  def __init__(
    self,
    window_s: float,
    *,
    far_ratio: float = 0.15,
    far_ms: float = 700.0,
    halflife_s: float = 6.0,
    shout_halflife_s: float = 2.0,
  ) -> None:
    self._ratio = float(far_ratio)
    self._far_windows = max(1, int(round(far_ms / 1000.0 / window_s)))
    self._fade = 0.5 ** (window_s / max(1e-3, float(halflife_s)))
    # Within an utterance the talker's level follows the voice down again: a
    # shouted "HALLO!" must not make the normal words after it look far away.
    self._shout_fade = 0.5 ** (window_s / max(1e-3, float(shout_halflife_s)))
    self._smooth: deque[float] = deque(maxlen=3)  # about 100 ms: a click is not a talker
    self._recent: deque[float] = deque(maxlen=max(3, int(round(0.5 / window_s))))
    self._ref = 0.0  # level of the last talker, fading; survives reset()
    self.closed_far = False  # the last utterance ended because only the background was left
    self.reset()

  def reset(self) -> None:
    self.open = False
    self._peak = 0.0  # the talker's level, following the voice down within the utterance
    self._quiet = 0

  @property
  def gate(self) -> float:
    """Level a sound must reach to open an utterance (0: anything the detector takes for speech)."""
    return self._ratio * self._ref

  def step(self, raw_window: np.ndarray, speech: bool, track: bool) -> bool:
    """Advance one window. ``speech``: what the detector says. ``track``: the robot itself is silent."""
    self._smooth.append(float(np.sqrt(np.mean(np.square(raw_window, dtype=np.float64)))))
    level = sum(self._smooth) / len(self._smooth)
    self._recent.append(level)
    if not self.open:
      if track:
        self._ref *= self._fade
      if speech and max(self._recent) >= self.gate:
        self.open = True
        self.closed_far = False
        self._peak = max(self._recent)
        self._quiet = 0
      return self.open
    if not speech:
      self._close()
      return False
    if track:
      self._peak = max(level, self._peak * self._shout_fade)
      self._quiet = self._quiet + 1 if level < self._ratio * self._peak else 0
      if self._quiet >= self._far_windows:
        self._close()
        self.closed_far = True
    return self.open

  def _close(self) -> None:
    self.open = False
    # The level the talker ended on, not the loudest moment: after a shouted
    # greeting the same child, speaking normally, must still get through.
    self._ref = max(self._ref, self._peak)
    self._quiet = 0


class SileroVad(VoiceActivityDetector):
  """Streaming Silero VAD via onnxruntime (512-sample windows at 16 kHz)."""

  def __init__(
    self,
    model_path: str | Path,
    *,
    sample_rate: int = 16000,
    threshold: float = 0.5,
    min_silence_duration_ms: int = 300,
    speech_pad_ms: int = 30,
    force_cpu: bool = True,
    input_gain: float = 1.0,
    end_threshold: float | None = None,
    energy_assist: dict[str, Any] | None = None,
    near_talker: dict[str, Any] | None = None,
  ) -> None:
    # Silero scores quiet and high-pitched (children's) speech low. Gain is
    # applied to the detector's copy of the audio only; STT gets the raw signal.
    self.input_gain = max(0.0, float(input_gain))
    path = Path(model_path)
    if not path.is_file():
      raise FileNotFoundError(
        f"Silero VAD model not found: {path}. Run ./scripts/download_models.sh"
      )

    self._window = _window_size(sample_rate)
    self._iterator = _StreamingVadIterator(
      _OnnxSileroModel(path, force_cpu=force_cpu),
      threshold=threshold,
      sampling_rate=sample_rate,
      min_silence_duration_ms=min_silence_duration_ms,
      speech_pad_ms=speech_pad_ms,
      end_threshold=end_threshold,
    )
    self._pending = np.zeros(0, dtype=np.float32)
    self._lock = threading.Lock()
    assist_cfg = dict(energy_assist or {})
    self._assist: _EnergyAssist | None = None
    if assist_cfg.pop("enabled", False):
      self._assist = _EnergyAssist(
        self._window / sample_rate, hang_ms=float(min_silence_duration_ms), **assist_cfg
      )
    # Switched off by the pipeline while the robot's own voice is in the room.
    self.energy_assist = True
    near_cfg = dict(near_talker or {})
    near_on = bool(near_cfg.pop("enabled", False))
    # Always built, so that the HMI can switch it on and off while running.
    self._near_guard = _NearTalker(self._window / sample_rate, **near_cfg)
    self._near: _NearTalker | None = self._near_guard if near_on else None
    self._told_open = False  # the last start / end handed out

  def feed(self, samples: np.ndarray) -> list[VadEvent]:
    if samples.size == 0:
      return []
    with self._lock:
      self._pending = np.concatenate((self._pending, samples.astype(np.float32, copy=False)))
      events: list[VadEvent] = []
      while self._pending.size >= self._window:
        raw = self._pending[: self._window]
        self._pending = self._pending[self._window :]
        window = raw if self.input_gain == 1.0 else np.clip(raw * self.input_gain, -1.0, 1.0)
        self._iterator.process(window)
        was_open = self._told_open
        speech = self._iterator.triggered
        if self._assist is not None:
          speech = self._assist.step(raw, speech, self.energy_assist, self.last_prob)
        now_open = speech
        if self._near is not None:
          now_open = self._near.step(raw, speech, self.energy_assist)
          if was_open and not now_open and self._near.closed_far:
            logger.info(
              "Only background speech left (mic far below the talker for a while) — the turn is over"
            )
        if now_open != was_open:
          events.append(VadEvent(kind="start" if now_open else "end"))
        self._told_open = now_open
        if self._assist is not None and self._assist.unheard is not None:
          seconds, peak, prob = self._assist.unheard
          self._assist.unheard = None
          # Speech the model did not recognise shows up here: tune vad.threshold with these.
          logger.info(
            "Loud sound not taken for speech: %.1fs, rms up to %.4f, speech probability max %.2f",
            seconds,
            peak,
            prob,
          )
      return events

  @property
  def threshold(self) -> float:
    return float(self._iterator._threshold)

  @threshold.setter
  def threshold(self, value: float) -> None:
    self._iterator._threshold = float(value)

  @property
  def near_talker(self) -> bool:
    return self._near is not None

  @near_talker.setter
  def near_talker(self, on: bool) -> None:
    with self._lock:
      if bool(on) == (self._near is not None):
        return
      self._near_guard.reset()
      self._near_guard.open = self._told_open  # go on from what the pipeline was last told
      self._near = self._near_guard if on else None

  @property
  def is_speech(self) -> bool:
    if self._near is not None:
      return self._near.open
    return self._assist.open if self._assist is not None else self._iterator.triggered

  @property
  def last_prob(self) -> float:
    return float(getattr(self._iterator, "_speech_prob", 0.0))

  def reset(self) -> None:
    with self._lock:
      self._pending = np.zeros(0, dtype=np.float32)
      self._iterator.reset_states()
      if self._assist is not None:
        self._assist.reset()
      self._near_guard.reset()
      self._told_open = False


def create_vad(config: dict[str, Any]) -> VoiceActivityDetector:
  vad_cfg = config.get("vad", {})
  if not vad_cfg.get("enabled", True):
    return PassthroughVad()

  backend = vad_cfg.get("backend", "silero")
  if backend != "silero":
    raise ValueError(f"Unsupported VAD backend: {backend}")

  audio_rate = int(config.get("audio", {}).get("sample_rate", 16000))
  model_path = vad_cfg.get("model_path", "models/vad/silero_vad.onnx")
  return SileroVad(
    model_path=model_path,
    sample_rate=audio_rate,
    threshold=float(vad_cfg.get("threshold", 0.5)),
    min_silence_duration_ms=int(vad_cfg.get("min_silence_duration_ms", 300)),
    speech_pad_ms=int(vad_cfg.get("speech_pad_ms", 30)),
    force_cpu=bool(vad_cfg.get("force_cpu", True)),
    input_gain=float(vad_cfg.get("input_gain", 1.0)),
    end_threshold=(
      float(vad_cfg["end_threshold"]) if vad_cfg.get("end_threshold") is not None else None
    ),
    energy_assist=vad_cfg.get("energy_assist"),
    near_talker=vad_cfg.get("near_talker"),
  )
