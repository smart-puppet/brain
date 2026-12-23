from __future__ import annotations

import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

from puppet.stt.parakeet import create_stt
from puppet.stt.whisper import (
  SAMPLE_RATE,
  WhisperStt,
  clean_whisper_text,
  foreign_language,
  normalize_whisper_language,
)


def test_normalize_whisper_language() -> None:
  assert normalize_whisper_language("de-DE") == "de"
  assert normalize_whisper_language("fr-FR") == "fr"
  assert normalize_whisper_language("en-US") == "en"
  assert normalize_whisper_language("auto") == "auto"
  assert normalize_whisper_language("") == "auto"


@pytest.mark.parametrize(
  ("raw", "expected"),
  [
    (" Hallo Elmo! ", "Hallo Elmo!"),
    ("[Musik] Hallo!", "Hallo!"),
    ("(Lachen)", ""),
    ("...", ""),
    ("Untertitel im Auftrag des ZDF, 2020", ""),
    ("SWR 2020", ""),
    ("Thank you for watching.", ""),
    ("Merci d'avoir regardé !", ""),
    ("www.example.org", ""),
  ],
)
def test_clean_whisper_text(raw: str, expected: str) -> None:
  assert clean_whisper_text(raw) == expected


def _install_fake_whisper(
  monkeypatch: pytest.MonkeyPatch,
  return_text: str = "Hallo Elmo!",
  lang_probs: dict[str, float] | None = None,
  avg_logprob: float = -0.1,
):
  calls: list[dict] = []

  class FakeContext:
    def __init__(self, path: str, use_gpu: bool = True, flash_attn: bool = True) -> None:
      self.path = path
      self.use_gpu = use_gpu
      self.flash_attn = flash_attn
      self.closed = False

    def transcribe(
      self,
      pcm: np.ndarray,
      *,
      language: str,
      initial_prompt: str,
      n_threads: int,
      no_speech_thold: float,
      logprob_thold: float,
      lang_probs_for: list[str] | None = None,
    ) -> tuple:
      calls.append(
        {
          "len": len(pcm),
          "language": language,
          "initial_prompt": initial_prompt,
          "n_threads": n_threads,
          "lang_probs_for": lang_probs_for,
        }
      )
      if lang_probs_for:
        return return_text, 0.02, dict(lang_probs or {}), avg_logprob
      return return_text, 0.02, {}, avg_logprob

    def close(self) -> None:
      self.closed = True

  fake_mod = types.SimpleNamespace(
    Context=FakeContext,
    load=lambda path, use_gpu=True, flash_attn=True: FakeContext(path, use_gpu, flash_attn),
  )
  monkeypatch.setitem(sys.modules, "puppet_whisper", fake_mod)
  return calls


def test_whisper_stt_buffers_and_finalizes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  calls = _install_fake_whisper(monkeypatch, "Hallo Elmo!")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")

  stt = WhisperStt(str(model), language="de-DE", n_threads=4)
  assert stt.is_streaming is False

  # Feed 250 ms of speech-level audio in two chunks; feed() buffers without calling GPU.
  chunk = np.full(SAMPLE_RATE // 8, 0.08, dtype=np.float32)
  assert stt.feed(chunk, SAMPLE_RATE) is None
  assert stt.feed(chunk, SAMPLE_RATE) is None
  assert calls == []

  seg = stt.finalize()
  assert seg is not None
  assert seg.text == "Hallo Elmo!"
  assert seg.is_final is True
  assert seg.end_of_utterance is True
  assert len(calls) == 1
  assert calls[0]["language"] == "de"
  assert calls[0]["initial_prompt"] == "Hallo Elmo!"
  assert calls[0]["len"] == SAMPLE_RATE // 4


def test_whisper_stt_skips_silence_and_short_buffers(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  calls = _install_fake_whisper(monkeypatch, "Untertitel im Auftrag des ZDF, 2020")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")

  stt = WhisperStt(str(model), language="de-DE", min_audio_ms=180, min_rms=0.004)
  # Too short
  stt.feed(np.full(1000, 0.1, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is None
  # Silent
  stt.feed(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is None
  assert calls == []


def test_create_stt_whisper_dispatch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  calls = _install_fake_whisper(monkeypatch, "Salut Elmo !")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")

  stt = create_stt(
    {
      "stt": {
        "backend": "whisper",
        "model_path": str(model),
        "language": "fr-FR",
        "n_threads": 4,
        "warmup": True,
        "warmup_ms": 500,
        "whisper": {"use_gpu": True, "flash_attn": True},
      }
    }
  )
  assert isinstance(stt, WhisperStt)
  assert len(calls) == 1  # warmup ran
  assert calls[0]["language"] == "fr"
  assert calls[0]["initial_prompt"] == "Salut Elmo !"


def test_foreign_language_needs_strong_evidence() -> None:
  assert foreign_language({"de": 0.02, "fr": 0.95, "en": 0.01}, active="de") == "fr"
  # The active language is still plausible: keep the utterance.
  assert foreign_language({"de": 0.30, "fr": 0.65, "en": 0.01}, active="de") is None
  # Nothing confident (typical for a one-word child answer): keep it.
  assert foreign_language({"de": 0.05, "fr": 0.40, "en": 0.35}, active="de") is None
  assert foreign_language({}, active="de") is None
  assert foreign_language({"fr": 0.99}, active="de") is None


def _gated_stt(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, probs: dict[str, float]):
  calls = _install_fake_whisper(monkeypatch, "Qu'est-ce que tu fais ?", lang_probs=probs)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(
    str(model),
    language="de-DE",
    gate_languages=["de", "fr", "en"],
    gate_min_speech_s=1.6,
  )
  return stt, calls


def test_whisper_stt_drops_confident_other_language(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  stt, calls = _gated_stt(monkeypatch, tmp_path, {"de": 0.01, "fr": 0.97, "en": 0.01})
  stt.feed(np.full(SAMPLE_RATE * 3, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is None
  assert stt.last_rejected_language == "fr"
  assert calls[0]["lang_probs_for"] == ["de", "fr", "en"]


def test_whisper_stt_keeps_short_utterance_despite_language_id(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  stt, _calls = _gated_stt(monkeypatch, tmp_path, {"de": 0.01, "fr": 0.97, "en": 0.01})
  stt.feed(np.full(SAMPLE_RATE, 0.08, dtype=np.float32), SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None
  assert stt.last_rejected_language is None


def test_whisper_stt_keeps_active_language(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  stt, _calls = _gated_stt(monkeypatch, tmp_path, {"de": 0.93, "fr": 0.03, "en": 0.02})
  stt.feed(np.full(SAMPLE_RATE * 3, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is not None


def test_language_gate_is_off_without_other_languages(
  monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
  calls = _install_fake_whisper(monkeypatch, "Hallo Elmo!", lang_probs={"de": 0.0, "fr": 1.0})
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE")
  stt.feed(np.full(SAMPLE_RATE * 3, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is not None
  assert calls[0]["lang_probs_for"] is None


class _FakeSecondOpinion:
  below_logprob = -0.4

  def __init__(self, text: str, *, fail: bool = False) -> None:
    self.text = text
    self.fail = fail
    self.calls = 0

  def wanted(self, avg_logprob: float | None, audio_s: float) -> bool:
    return avg_logprob is not None and avg_logprob < self.below_logprob and audio_s >= 1.0

  def transcribe(self, audio: np.ndarray, language: str) -> str:
    self.calls += 1
    if self.fail:
      raise RuntimeError("boom")
    return self.text

  def close(self) -> None:
    pass


def _stt_with_second(monkeypatch, tmp_path, *, whisper_text, logprob, second):
  _install_fake_whisper(monkeypatch, whisper_text, avg_logprob=logprob)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", second_opinion=second)
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  return stt


def test_second_opinion_replaces_unsure_whisper_transcript(monkeypatch, tmp_path: Path) -> None:
  second = _FakeSecondOpinion("Wie alt bist du?")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Wir sind hier!", logprob=-0.9, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie alt bist du?"
  assert second.calls == 1
  assert stt.last_alternative == "Wir sind hier!"  # Whisper's version stays available


def test_second_opinion_is_not_asked_when_whisper_is_confident(monkeypatch, tmp_path: Path) -> None:
  second = _FakeSecondOpinion("etwas anderes")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Ich hab dich lieb.", logprob=-0.1, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Ich hab dich lieb."
  assert second.calls == 0


def test_second_opinion_empty_or_failing_keeps_whisper(monkeypatch, tmp_path: Path) -> None:
  for second in (_FakeSecondOpinion(""), _FakeSecondOpinion("x", fail=True)):
    stt = _stt_with_second(monkeypatch, tmp_path, whisper_text="Ja!", logprob=-0.9, second=second)
    seg = stt.finalize()
    assert seg is not None and seg.text == "Ja!"


def test_create_second_opinion_disabled_or_broken_returns_none(tmp_path: Path) -> None:
  from puppet.stt.second_opinion import create_second_opinion

  assert create_second_opinion({}) is None
  assert create_second_opinion({"second_opinion": {"enabled": False}}) is None
  # Enabled but the model file is missing: STT must still come up.
  assert (
    create_second_opinion(
      {"second_opinion": {"enabled": True, "model_path": str(tmp_path / "missing.gguf")}}
    )
    is None
  )


def test_whisper_stt_drops_transcript_it_scores_as_a_guess(monkeypatch, tmp_path: Path) -> None:
  _install_fake_whisper(monkeypatch, "Passt Max zu Garde!", avg_logprob=-1.8)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", min_avg_logprob=-1.5)
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is None

  # Unsure but not hopeless: keep it.
  _install_fake_whisper(monkeypatch, "Wie alt bist du?", avg_logprob=-0.9)
  stt = WhisperStt(str(model), language="de-DE", min_avg_logprob=-1.5)
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie alt bist du?"


def test_second_opinion_can_rescue_a_guess(monkeypatch, tmp_path: Path) -> None:
  second = _FakeSecondOpinion("Was machst du gerade?")
  _install_fake_whisper(monkeypatch, "Passt Max zu Garde!", avg_logprob=-1.8)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", min_avg_logprob=-1.5, second_opinion=second)
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None and seg.text == "Was machst du gerade?"


def test_old_binding_without_language_probs_still_transcribes(monkeypatch, tmp_path: Path) -> None:
  class OldContext:
    def __init__(self) -> None:
      self.calls = 0

    def transcribe(self, pcm, *, language, initial_prompt, n_threads, no_speech_thold, logprob_thold):
      self.calls += 1
      return "Hallo Elmo!", 0.02

    def close(self) -> None:
      pass

  ctx = OldContext()
  monkeypatch.setitem(
    sys.modules,
    "puppet_whisper",
    types.SimpleNamespace(load=lambda path, use_gpu=True, flash_attn=True: ctx),
  )
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", gate_languages=["de", "fr", "en"])
  stt.feed(np.full(SAMPLE_RATE * 3, 0.08, dtype=np.float32), SAMPLE_RATE)

  seg = stt.finalize()

  assert seg is not None and seg.text == "Hallo Elmo!"
  assert ctx.calls == 1


def _fake_worker_script(tmp_path: Path, body: str) -> Path:
  pkg = tmp_path / "puppet_fake" / "puppet" / "stt"
  pkg.mkdir(parents=True)
  (pkg.parent / "__init__.py").write_text("")
  (pkg / "__init__.py").write_text("")
  (pkg / "second_opinion_worker.py").write_text(body)
  return tmp_path / "puppet_fake"


_ECHO_WORKER = '''
import json, sys
out = sys.stdout.buffer
out.write(b'{"ready": true}\\n'); out.flush()
while True:
    header = sys.stdin.buffer.readline()
    if not header:
        break
    req = json.loads(header)
    sys.stdin.buffer.read(req["n"] * 4)
    out.write((json.dumps({"text": "Wie alt bist du? [" + str(req["language"]) + "]"}) + "\\n").encode()); out.flush()
'''

_SILENT_WORKER = '''
import sys, time
sys.stdout.buffer.write(b'{"ready": true}\\n'); sys.stdout.buffer.flush()
time.sleep(30)
'''


def _second_opinion_with_worker(monkeypatch, tmp_path: Path, body: str, **kwargs):
  from puppet.stt import second_opinion as mod

  fake_root = _fake_worker_script(tmp_path, body)
  monkeypatch.setenv("PYTHONPATH", str(fake_root))
  model = tmp_path / "second.gguf"
  model.write_bytes(b"fake")
  return mod.SecondOpinion(str(model), **kwargs)


def test_second_opinion_talks_to_its_worker_process(monkeypatch, tmp_path: Path) -> None:
  second = _second_opinion_with_worker(monkeypatch, tmp_path, _ECHO_WORKER)
  try:
    audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
    assert second.wanted(-0.9, 2.0) is True
    assert second.wanted(-0.1, 2.0) is False
    assert second.transcribe(audio, "de") == "Wie alt bist du? [de]"
    assert second.transcribe(audio, "fr") == "Wie alt bist du? [fr]"
  finally:
    second.close()
  assert second.wanted(-0.9, 2.0) is False


def test_second_opinion_gives_up_on_a_slow_worker_without_blocking(monkeypatch, tmp_path: Path) -> None:
  second = _second_opinion_with_worker(monkeypatch, tmp_path, _SILENT_WORKER, timeout_s=0.2)
  try:
    started = time.monotonic()
    assert second.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), "de") == ""
    assert time.monotonic() - started < 1.5
  finally:
    second.close()


def _short_gate_stt(monkeypatch, tmp_path: Path, *, text: str, logprob: float, probs: dict[str, float]):
  _install_fake_whisper(monkeypatch, text, lang_probs=probs, avg_logprob=logprob)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(
    str(model), language="de-DE", gate_languages=["de", "fr", "en"], gate_unsure_logprob=-1.0
  )
  stt.feed(np.full(SAMPLE_RATE, 0.08, dtype=np.float32), SAMPLE_RATE)  # 1 s: below min_speech_s
  return stt


def test_short_guessed_speech_without_the_active_language_is_dropped(monkeypatch, tmp_path: Path) -> None:
  stt = _short_gate_stt(
    monkeypatch, tmp_path, text="So kann everybody ...", logprob=-1.24,
    probs={"de": 0.01, "fr": 0.10, "en": 0.46},
  )
  assert stt.finalize() is None
  assert stt.last_rejected_language == "other"


def test_short_confident_answer_survives_wrong_language_id(monkeypatch, tmp_path: Path) -> None:
  # A child's "Ja!" is routinely labelled English by language ID; the decode is confident.
  stt = _short_gate_stt(
    monkeypatch, tmp_path, text="Ja!", logprob=-0.38, probs={"de": 0.01, "fr": 0.00, "en": 0.87}
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Ja!"


def test_short_unsure_speech_in_the_active_language_is_kept(monkeypatch, tmp_path: Path) -> None:
  stt = _short_gate_stt(
    monkeypatch, tmp_path, text="Wie haltest du?", logprob=-1.1, probs={"de": 0.35, "fr": 0.01, "en": 0.2}
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie haltest du?"


def _strict_gate_stt(monkeypatch, tmp_path: Path, *, text: str, probs: dict[str, float], seconds: float):
  _install_fake_whisper(monkeypatch, text, lang_probs=probs, avg_logprob=-0.25)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(
    str(model),
    language="de-DE",
    gate_languages=["de", "fr", "en"],
    gate_min_speech_s=2.5,
    gate_strict_min_speech_s=1.2,
  )
  stt.feed(np.full(int(SAMPLE_RATE * seconds), 0.08, dtype=np.float32), SAMPLE_RATE)
  return stt


def test_short_sentence_in_a_near_certain_other_language_is_dropped(monkeypatch, tmp_path: Path) -> None:
  stt = _strict_gate_stt(
    monkeypatch, tmp_path, text="On y va dans cinq minutes.",
    probs={"de": 0.00, "fr": 0.99, "en": 0.01}, seconds=2.2,
  )
  assert stt.finalize() is None
  assert stt.last_rejected_language == "fr"


def test_short_answer_with_a_merely_likely_other_language_passes(monkeypatch, tmp_path: Path) -> None:
  # Typical for a child's "Ja!": language ID says English at 0.87, which is not near-certain.
  stt = _strict_gate_stt(
    monkeypatch, tmp_path, text="Ja!", probs={"de": 0.01, "fr": 0.00, "en": 0.87}, seconds=2.0
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Ja!"


def test_very_short_segment_is_never_language_gated(monkeypatch, tmp_path: Path) -> None:
  stt = _strict_gate_stt(
    monkeypatch, tmp_path, text="Oui!", probs={"de": 0.00, "fr": 0.99, "en": 0.00}, seconds=1.0
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Oui!"


_SLOW_FIRST_WORKER = '''
import json, sys, time
out = sys.stdout.buffer
out.write(b'{"ready": true}\\n'); out.flush()
count = 0
while True:
    header = sys.stdin.buffer.readline()
    if not header:
        break
    req = json.loads(header)
    sys.stdin.buffer.read(req["n"] * 4)
    count += 1
    if count == 1:
        time.sleep(0.5)
    out.write((json.dumps({"text": "answer %d" % count}) + "\\n").encode()); out.flush()
'''


def test_second_opinion_slow_answer_is_discarded_and_worker_keeps_serving(monkeypatch, tmp_path: Path) -> None:
  second = _second_opinion_with_worker(monkeypatch, tmp_path, _SLOW_FIRST_WORKER, timeout_s=0.15)
  audio = np.zeros(SAMPLE_RATE, dtype=np.float32)
  try:
    assert second.transcribe(audio, "de") == ""  # too slow: Whisper's transcript is kept
    started = time.monotonic()
    assert second.transcribe(audio, "de") == ""  # still busy: do not queue behind it
    assert time.monotonic() - started < 0.1
    time.sleep(0.6)
    # The late "answer 1" must not be mistaken for the reply to this request.
    assert second.transcribe(audio, "de") == "answer 2"
    assert second.wanted(-0.9, 2.0) is True
  finally:
    second.close()


def test_second_opinion_started_alongside_whisper_is_collected_afterwards(monkeypatch, tmp_path: Path) -> None:
  second = _second_opinion_with_worker(monkeypatch, tmp_path, _ECHO_WORKER)
  try:
    pending = second.start(np.zeros(SAMPLE_RATE * 2, dtype=np.float32), "de")
    assert pending is not None
    assert pending.result(2.0) == "Wie alt bist du? [de]"
    assert second.start(np.zeros(SAMPLE_RATE // 2, dtype=np.float32), "de") is None  # too short to ask
    assert second.start(np.zeros(SAMPLE_RATE * 8, dtype=np.float32), "de") is None  # long: Whisper alone
    assert second.wanted(-0.9, 8.0) is False
  finally:
    second.close()


class _SpeculativeSecondOpinion(_FakeSecondOpinion):
  speculative = True
  timeout_s = 1.0

  def __init__(self, text: str) -> None:
    super().__init__(text)
    self.started = 0

  def start(self, audio: np.ndarray, language: str):
    from puppet.stt.second_opinion import PendingOpinion

    self.started += 1
    pending = PendingOpinion()
    pending.thread = threading.Thread(target=lambda: pending.set(self.text))
    pending.thread.start()
    return pending


def test_whisper_uses_the_answer_that_was_started_in_parallel(monkeypatch, tmp_path: Path) -> None:
  second = _SpeculativeSecondOpinion("Wie alt bist du?")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Wir sind hier!", logprob=-0.9, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie alt bist du?"
  assert second.started == 1
  assert second.calls == 0  # no second, serial request


def test_parallel_answer_is_ignored_when_whisper_is_confident(monkeypatch, tmp_path: Path) -> None:
  second = _SpeculativeSecondOpinion("etwas anderes")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Ich hab dich lieb.", logprob=-0.1, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Ich hab dich lieb."


def test_second_opinion_outranks_the_unsure_language_rule(monkeypatch, tmp_path: Path) -> None:
  # Child speech: Whisper guesses and its language ID drifts, the second model hears it right.
  _install_fake_whisper(
    monkeypatch, "Wir hatten es doch!", lang_probs={"de": 0.03, "fr": 0.0, "en": 0.15}, avg_logprob=-1.37
  )
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  second = _FakeSecondOpinion("Wie alt bist du?")
  stt = WhisperStt(
    str(model), language="de-DE", gate_languages=["de", "fr", "en"],
    gate_unsure_logprob=-1.0, second_opinion=second,
  )
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie alt bist du?"


def test_unsure_language_rule_applies_when_second_opinion_is_silent(monkeypatch, tmp_path: Path) -> None:
  _install_fake_whisper(
    monkeypatch, "Wir hatten es doch!", lang_probs={"de": 0.03, "fr": 0.0, "en": 0.15}, avg_logprob=-1.37
  )
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(
    str(model), language="de-DE", gate_languages=["de", "fr", "en"],
    gate_unsure_logprob=-1.0, second_opinion=_FakeSecondOpinion(""),
  )
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is None


def test_second_opinion_agreeing_with_whisper_keeps_a_low_confidence_transcript(monkeypatch, tmp_path: Path) -> None:
  _install_fake_whisper(monkeypatch, "Guck mal!", avg_logprob=-1.7)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(
    str(model), language="de-DE", min_avg_logprob=-1.5, second_opinion=_FakeSecondOpinion("Guck mal!")
  )
  stt.feed(np.full(SAMPLE_RATE * 2, 0.08, dtype=np.float32), SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None and seg.text == "Guck mal!"


def test_quiet_short_answer_inside_a_long_silent_buffer_is_transcribed(monkeypatch, tmp_path: Path) -> None:
  # Real case: pre-roll + "Ja" + trailing silence. Buffer RMS 0.003, the word itself 0.012.
  calls = _install_fake_whisper(monkeypatch, "Ja.")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", min_rms=0.004)
  audio = np.full(SAMPLE_RATE * 3, 0.0008, dtype=np.float32)
  audio[SAMPLE_RATE : SAMPLE_RATE + SAMPLE_RATE // 5] = 0.012  # 200 ms of speech
  stt.feed(audio, SAMPLE_RATE)
  seg = stt.finalize()
  assert seg is not None and seg.text == "Ja."
  assert len(calls) == 1


def test_room_noise_and_a_click_are_not_transcribed(monkeypatch, tmp_path: Path) -> None:
  calls = _install_fake_whisper(monkeypatch, "Untertitel im Auftrag des ZDF")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  stt = WhisperStt(str(model), language="de-DE", min_rms=0.004)
  audio = np.full(SAMPLE_RATE * 2, 0.001, dtype=np.float32)
  audio[8000:8640] = 0.3  # one 40 ms click
  stt.feed(audio, SAMPLE_RATE)
  assert stt.finalize() is None
  assert calls == []


def test_second_opinion_does_not_rename_the_robot(monkeypatch, tmp_path: Path) -> None:
  second = _FakeSecondOpinion("Was machst du, Emma?")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Was machst du Elmo?", logprob=-0.51, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Was machst du Elmo?"


def test_second_opinion_still_wins_when_more_than_the_name_differs(monkeypatch, tmp_path: Path) -> None:
  second = _FakeSecondOpinion("Wie alt bist du, Almo?")
  stt = _stt_with_second(
    monkeypatch, tmp_path, whisper_text="Wir haben bis Elmo", logprob=-1.2, second=second
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Wie alt bist du, Almo?"


def test_dump_dir_keeps_audio_and_transcript(monkeypatch, tmp_path: Path) -> None:
  _install_fake_whisper(monkeypatch, "Hallo Elmo!")
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  dump = tmp_path / "heard"
  stt = WhisperStt(str(model), language="de-DE", dump_dir=str(dump))
  stt.feed(np.full(SAMPLE_RATE, 0.08, dtype=np.float32), SAMPLE_RATE)
  assert stt.finalize() is not None

  wavs = list(dump.glob("*.wav"))
  assert len(wavs) == 1
  assert "Hallo Elmo!" in (dump / "index.tsv").read_text(encoding="utf-8")


def _accent_stt(monkeypatch, tmp_path: Path, *, whisper_text: str, second_text: str, probs, logprob=-1.2):
  _install_fake_whisper(monkeypatch, whisper_text, lang_probs=probs, avg_logprob=logprob)
  model = tmp_path / "ggml-small-q5_1.bin"
  model.write_bytes(b"fake")
  second = _FakeSecondOpinion(second_text)
  stt = WhisperStt(
    str(model), language="de-DE", gate_languages=["de", "fr", "en"], second_opinion=second
  )
  stt.feed(np.full(SAMPLE_RATE * 3, 0.08, dtype=np.float32), SAMPLE_RATE)
  return stt


def test_accented_german_tagged_french_is_kept_when_the_second_transcript_is_german(monkeypatch, tmp_path: Path) -> None:
  stt = _accent_stt(
    monkeypatch, tmp_path,
    whisper_text="Was kann es denn so für mich machen, Elmo?",
    second_text="Was kannst du für mich machen, Elmo?",
    probs={"de": 0.05, "fr": 0.90, "en": 0.01},
  )
  seg = stt.finalize()
  assert seg is not None and seg.text == "Was kannst du für mich machen, Elmo?"
  assert stt.last_rejected_language is None


def test_real_french_is_still_ignored_when_the_second_transcript_is_french(monkeypatch, tmp_path: Path) -> None:
  stt = _accent_stt(
    monkeypatch, tmp_path,
    whisper_text="Hallo Elmo, ist das du kalt bist?",
    second_text="Bonjour Elmo, est-ce que tu parles français ?",
    probs={"de": 0.01, "fr": 0.87, "en": 0.04},
  )
  assert stt.finalize() is None
  assert stt.last_rejected_language == "fr"


def test_french_below_the_language_id_threshold_is_caught_by_the_second_transcript(monkeypatch, tmp_path: Path) -> None:
  stt = _accent_stt(
    monkeypatch, tmp_path,
    whisper_text="Er geht da in fünf Minuten.",
    second_text="On y va dans cinq minutes.",
    probs={"de": 0.20, "fr": 0.60, "en": 0.01},
  )
  assert stt.finalize() is None
  assert stt.last_rejected_language == "fr"


def test_language_gate_without_second_transcript_behaves_as_before(monkeypatch, tmp_path: Path) -> None:
  stt = _accent_stt(
    monkeypatch, tmp_path, whisper_text="Hallo Elmo!", second_text="",
    probs={"de": 0.02, "fr": 0.90, "en": 0.01},
  )
  assert stt.finalize() is None
  assert stt.last_rejected_language == "fr"
