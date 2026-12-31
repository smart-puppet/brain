import numpy as np
import pytest

from puppet.core.audio.vad import (
  PassthroughVad,
  VadEvent,
  _StreamingVadIterator,
  _window_size,
)


def test_passthrough_vad_always_speech() -> None:
  vad = PassthroughVad()
  assert vad.is_speech is True
  assert vad.last_prob == 1.0
  assert vad.feed(np.zeros(320, dtype=np.float32)) == []


def test_window_size() -> None:
  assert _window_size(16000) == 512
  assert _window_size(8000) == 256


class _MockOnnxModel:
  def __init__(self, probs: list[float]) -> None:
    self._probs = probs
    self._idx = 0
    self.resets = 0

  def reset_states(self, batch_size: int = 1) -> None:
    self.resets += 1

  def predict(self, x: np.ndarray, sr: int) -> float:
    if self._idx >= len(self._probs):
      return 0.0
    prob = self._probs[self._idx]
    self._idx += 1
    return prob


def test_streaming_iterator_detects_start_end() -> None:
  model = _MockOnnxModel([0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.1])
  it = _StreamingVadIterator(
    model,  # type: ignore[arg-type]
    threshold=0.5,
    sampling_rate=16000,
    min_silence_duration_ms=32,
    speech_pad_ms=0,
  )
  window = np.zeros(512, dtype=np.float32)

  assert it.process(window) is None
  assert it._speech_prob == 0.1
  assert it.process(window) == VadEvent(kind="start")
  assert it.triggered is True
  assert it._speech_prob == 0.9
  assert it.process(window) is None
  assert it.process(window) is None
  assert it.process(window) == VadEvent(kind="end")
  assert it.triggered is False


def test_silero_vad_input_gain_boosts_only_the_detector_copy(tmp_path, monkeypatch) -> None:
  from puppet.core.audio import vad as vad_mod

  seen: list[float] = []

  class _PeakModel:
    def __init__(self, path, *, force_cpu: bool = True) -> None:
      pass

    def reset_states(self, batch_size: int = 1) -> None:
      pass

    def predict(self, x: np.ndarray, sr: int) -> float:
      seen.append(float(np.abs(x).max()))
      return 0.0

  model = tmp_path / "silero_vad.onnx"
  model.write_bytes(b"x")
  monkeypatch.setattr(vad_mod, "_OnnxSileroModel", _PeakModel)
  detector = vad_mod.SileroVad(model, input_gain=4.0)
  quiet = np.full(512, 0.05, dtype=np.float32)

  detector.feed(quiet)
  detector.input_gain = 1.0
  detector.feed(quiet)
  detector.input_gain = 40.0
  detector.feed(quiet)

  assert seen == pytest.approx([0.2, 0.05, 1.0])
  assert float(quiet.max()) == pytest.approx(0.05)  # caller's audio untouched


def test_streaming_iterator_end_threshold_is_independent_of_start() -> None:
  # Start at 0.2; with Silero's default hysteresis the end level would be 0.05.
  model = _MockOnnxModel([0.25, 0.08, 0.08, 0.3, 0.08, 0.08])
  it = _StreamingVadIterator(
    model,  # type: ignore[arg-type]
    threshold=0.2,
    end_threshold=0.1,
    sampling_rate=16000,
    min_silence_duration_ms=32,
    speech_pad_ms=0,
  )
  window = np.zeros(512, dtype=np.float32)
  kinds = [getattr(it.process(window), "kind", None) for _ in range(6)]
  assert kinds == ["start", None, "end", "start", None, "end"]


def _assist():
  from puppet.core.audio.vad import _EnergyAssist

  return _EnergyAssist(0.032, hang_ms=450.0, reopen_s=3.0, max_unconfirmed_s=4.0)


def _run(assist, windows):
  """windows: (rms, confirmed) pairs, one per 32 ms. Returns the open/closed trace."""
  return [
    assist.step(np.full(512, rms, dtype=np.float32), confirmed, True) for rms, confirmed in windows
  ]


def test_energy_assist_never_opens_on_loudness_from_cold() -> None:
  trace = _run(_assist(), [(0.001, False)] * 30 + [(0.08, False)] * 60)
  assert not any(trace)


def test_energy_assist_reopens_and_holds_after_confirmed_speech() -> None:
  quiet, loud = (0.001, False), (0.05, False)
  # Silero hears the first word only; the sentence goes on after a pause.
  trace = _run(_assist(), [quiet] * 10 + [(0.05, True)] * 15 + [quiet] * 20 + [loud] * 60 + [quiet] * 30)
  assert trace[24] is True  # confirmed speech
  assert trace[44] is False  # closed in the pause
  assert all(trace[55:105])  # re-opened on loudness and held through the sentence
  assert trace[-1] is False  # closed again after the hang time


def test_energy_assist_gives_up_on_noise_that_never_ends() -> None:
  trace = _run(_assist(), [(0.001, False)] * 10 + [(0.05, True)] * 10 + [(0.05, False)] * 200)
  held_s = (sum(trace) - 10) * 0.032
  assert 3.5 <= held_s <= 4.5  # max_unconfirmed_s, then the utterance ends


def test_energy_assist_ignores_steady_background_noise() -> None:
  # A fan that was running before the child spoke is part of the noise floor.
  trace = _run(_assist(), [(0.02, False)] * 100 + [(0.2, True)] * 15 + [(0.02, False)] * 60)
  assert trace[114] is True
  assert not any(trace[135:])


def test_energy_assist_reports_loud_sound_the_detector_ignored() -> None:
  assist = _assist()
  quiet, loud = (0.001, False), (0.05, False)
  for rms, confirmed in [quiet] * 20 + [loud] * 20 + [quiet] * 10:
    assist.step(np.full(512, rms, dtype=np.float32), confirmed, True, prob=0.09)
  assert assist.unheard is not None
  seconds, peak, prob = assist.unheard
  assert 0.5 <= seconds <= 0.8
  assert peak == pytest.approx(0.05, rel=0.05)
  assert prob == pytest.approx(0.09)


def test_energy_assist_does_not_report_speech_that_was_heard() -> None:
  assist = _assist()
  for rms, confirmed in [(0.001, False)] * 20 + [(0.05, True)] * 20 + [(0.001, False)] * 30:
    assist.step(np.full(512, rms, dtype=np.float32), confirmed, True, prob=0.8)
  assert assist.unheard is None


def test_model_state_is_reset_after_each_utterance() -> None:
  model = _MockOnnxModel([0.9, 0.9, 0.0, 0.0, 0.9, 0.0, 0.0])
  it = _StreamingVadIterator(
    model,  # type: ignore[arg-type]
    threshold=0.5,
    sampling_rate=16000,
    min_silence_duration_ms=32,
    speech_pad_ms=0,
  )
  window = np.zeros(512, dtype=np.float32)
  kinds = [getattr(it.process(window), "kind", None) for _ in range(7)]
  assert kinds.count("end") == 2
  assert model.resets == 2  # the next speaker is scored from a clean state


def test_energy_assist_opens_on_a_loud_sound_with_weak_speech_evidence() -> None:
  from puppet.core.audio.vad import _EnergyAssist

  assist = _EnergyAssist(0.032, hang_ms=450.0, reopen_s=0.0, max_unconfirmed_s=1.5, open_prob=0.07)
  quiet = np.full(512, 0.001, dtype=np.float32)
  loud = np.full(512, 0.05, dtype=np.float32)
  for _ in range(20):
    assist.step(quiet, False, True, prob=0.0)
  trace = [assist.step(loud, False, True, prob=0.09) for _ in range(25)]  # "Hallo Elmo!", 0.8 s
  trace += [assist.step(quiet, False, True, prob=0.0) for _ in range(20)]
  assert trace[10] is True  # opened although the model never reached its threshold
  assert trace[-1] is False

  # The same loudness with no speech evidence at all stays closed.
  assist = _EnergyAssist(0.032, hang_ms=450.0, reopen_s=0.0, max_unconfirmed_s=1.5, open_prob=0.07)
  for _ in range(20):
    assist.step(quiet, False, True, prob=0.0)
  assert not any(assist.step(loud, False, True, prob=0.01) for _ in range(25))


# --- A television in the background -------------------------------------------------

_DT = 0.032


def _near(**kwargs):
  from puppet.core.audio.vad import _NearTalker

  return _NearTalker(_DT, **kwargs)


def _feed(near, seconds: float, level: float, *, speech: bool = True, track: bool = True) -> list[tuple[float, bool]]:
  """Feed a steady level; returns (time into this stretch, open) at every change."""
  changes = []
  was = near.open
  for i in range(int(round(seconds / _DT))):
    now = near.step(np.full(512, level, dtype=np.float32), speech, track)
    if now != was:
      changes.append((round((i + 1) * _DT, 2), now))
      was = now
  return changes


def test_the_turn_ends_when_only_the_television_is_left() -> None:
  near = _near()
  assert _feed(near, 3.0, 0.006) == [(0.03, True)]  # the television alone opens it, as before
  assert _feed(near, 2.0, 0.2) == []  # the child, next to the robot
  changes = _feed(near, 10.0, 0.006)  # the child has stopped, the programme goes on
  assert changes == [(0.77, False)] and near.closed_far  # 0.7 s later the turn is over, and stays over


def test_the_television_does_not_reopen_but_the_child_does() -> None:
  near = _near()
  _feed(near, 2.0, 0.2)
  _feed(near, 1.0, 0.006)
  assert not near.open
  assert _feed(near, 4.0, 0.006) == []  # the puppet thinks and answers: the television is not "speech resumed"
  assert _feed(near, 1.0, 0.1) == [(0.03, True)]  # the child, a little quieter than before
  assert not near.closed_far


def test_the_memory_of_the_talker_fades_and_stands_still_while_the_puppet_speaks() -> None:
  near = _near(halflife_s=6.0)
  _feed(near, 2.0, 0.2)
  _feed(near, 1.0, 0.006)
  gate = near.gate
  assert 0.02 < gate < 0.03  # 15 % of the child's level
  _feed(near, 20.0, 0.004, track=False)  # a story: the puppet itself is talking
  assert near.gate == gate
  _feed(near, 12.0, 0.004, speech=False)
  assert near.gate == pytest.approx(gate / 4, rel=0.05)
  # Half a minute after the conversation the television opens an utterance again, as without the guard.
  _feed(near, 20.0, 0.004, speech=False)
  assert _feed(near, 1.0, 0.006) == [(0.03, True)]


def test_a_shouted_greeting_does_not_cut_the_normal_words_after_it() -> None:
  near = _near()
  _feed(near, 0.5, 0.6)  # "HALLO!"
  assert _feed(near, 1.5, 0.12) == []  # the sentence goes on at a normal level
  assert _feed(near, 2.0, 0.05) == []  # and trails off quietly
  assert near.open
  # Afterwards the gate is that of the normal voice, not of the shout.
  _feed(near, 0.6, 0.05, speech=False)
  assert near.gate < 0.03


def test_without_a_louder_talker_nothing_changes() -> None:
  near = _near()
  assert _feed(near, 5.0, 0.006) == [(0.03, True)]
  assert _feed(near, 1.0, 0.006, speech=False) == [(0.03, False)] and not near.closed_far
  assert _feed(near, 5.0, 0.004) == [(0.03, True)]  # quieter still: no gate to speak of


def test_silero_vad_reports_the_near_talkers_turn(tmp_path, monkeypatch) -> None:
  import puppet.core.audio.vad as vad_module

  class _AlwaysSpeech:
    def __init__(self, path, *, force_cpu: bool = True) -> None:
      pass

    def reset_states(self, batch_size: int = 1) -> None:
      pass

    def predict(self, x, sr) -> float:
      return 0.9  # a television never stops talking

  monkeypatch.setattr(vad_module, "_OnnxSileroModel", _AlwaysSpeech)
  model = tmp_path / "silero.onnx"
  model.write_bytes(b"x")
  vad = vad_module.SileroVad(model, threshold=0.15, near_talker={"enabled": True})
  events = []
  for level, seconds in ((0.006, 2.0), (0.2, 2.0), (0.006, 6.0)):
    for _ in range(int(seconds / _DT)):
      events += [event.kind for event in vad.feed(np.full(512, level, dtype=np.float32))]
  assert events == ["start", "end"] and not vad.is_speech
  vad.reset()  # the pipeline resets the detector after every reply: the gate must survive that
  for _ in range(int(3.0 / _DT)):
    events += [event.kind for event in vad.feed(np.full(512, 0.006, dtype=np.float32))]
  assert events == ["start", "end"]
