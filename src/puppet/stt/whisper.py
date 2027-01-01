from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

from puppet.core.audio.pcm import loud_ms, rms_energy
from puppet.core.types import TranscriptSegment
from puppet.stt.base import SttBackend
from puppet.stt.textlang import text_language

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000

_DEFAULT_PROMPTS: dict[str, str] = {
  "de": "Hallo Elmo!",
  "fr": "Salut Elmo !",
  "en": "Hi Elmo!",
}

_BRACKET_TAG_RE = re.compile(r"[\[\(\*][^\]\)\*]{1,40}[\]\)\*]")
_HALLUCINATION_RE = re.compile(
  r"(?i)("
  r"untertitel\s+im\s+auftrag|"
  r"untertitel\s+von|"
  r"\bswr\s*\d{4}\b|"
  r"\bzdf\s*\d{4}\b|"
  r"vielen\s+dank\s+f[üu]rs\s+zuschauen|"
  r"thank\s+you\s+for\s+watching|"
  r"thanks\s+for\s+watching|"
  r"merci\s+d['’]avoir\s+regard[ée]|"
  r"sous-?titres?\s+r[ée]alis[ée]|"
  r"www\.\S+"
  r")"
)


def normalize_whisper_language(language: str) -> str:
  """Convert locale tags like ``de-DE`` or ``fr-FR`` to whisper 2-letter codes."""
  code = (language or "").strip().lower()
  if not code or code == "auto":
    return "auto"
  return code.split("-", 1)[0].split("_", 1)[0]


def foreign_language(
  lang_probs: dict[str, float],
  *,
  active: str,
  min_other_prob: float = 0.80,
  max_active_prob: float = 0.10,
) -> str | None:
  """Another household language the audio is confidently in, else None.

  Rejects only on strong evidence: a child's short or unclear utterance must
  never be dropped because language ID wobbled.
  """
  if not lang_probs or active not in lang_probs:
    return None
  if float(lang_probs[active]) > max_active_prob:
    return None
  others = {code: float(p) for code, p in lang_probs.items() if code != active}
  if not others:
    return None
  best = max(others, key=others.get)
  return best if others[best] >= min_other_prob else None


def clean_whisper_text(text: str) -> str:
  """Strip non-speech tags and reject classic Whisper silence hallucinations."""
  if not text:
    return ""
  cleaned = _BRACKET_TAG_RE.sub(" ", text)
  cleaned = " ".join(cleaned.split()).strip()
  if not cleaned:
    return ""
  if _HALLUCINATION_RE.search(cleaned):
    return ""
  if not any(ch.isalnum() for ch in cleaned):
    return ""
  return cleaned


def _plain_words(text: str) -> list[str]:
  return re.findall(r"[^\W\d_]+", (text or "").lower(), flags=re.UNICODE)


class WhisperStt(SttBackend):
  """Full-utterance GPU/CPU STT via whisper.cpp pybind11 binding."""

  is_streaming: bool = False

  def __init__(
    self,
    model_path: str,
    language: str = "en-US",
    *,
    initial_prompt: str | None = None,
    use_gpu: bool = True,
    flash_attn: bool = True,
    n_threads: int = 4,
    no_speech_thold: float = 0.6,
    logprob_thold: float = -1.0,
    min_audio_ms: int = 180,
    min_rms: float = 0.004,
    min_loud_ms: float = 120.0,
    max_utterance_s: float = 20.0,
    gate_languages: list[str] | tuple[str, ...] | None = None,
    gate_min_other_prob: float = 0.80,
    gate_max_active_prob: float = 0.10,
    gate_min_speech_s: float = 1.6,
    gate_strict_min_speech_s: float | None = None,
    gate_strict_min_other_prob: float = 0.95,
    gate_strict_max_active_prob: float = 0.02,
    gate_unsure_logprob: float | None = None,
    gate_unsure_max_active_prob: float = 0.05,
    second_opinion: Any = None,
    min_avg_logprob: float | None = None,
    dump_dir: str | None = None,
    dump_max_files: int = 400,
  ) -> None:
    self._model_path = model_path
    self._language = normalize_whisper_language(language)
    if initial_prompt is None:
      self._initial_prompt = _DEFAULT_PROMPTS.get(self._language, "Elmo.")
    else:
      self._initial_prompt = initial_prompt
    self._use_gpu = bool(use_gpu)
    self._flash_attn = bool(flash_attn)
    self._n_threads = max(1, int(n_threads))
    self._no_speech_thold = float(no_speech_thold)
    self._logprob_thold = float(logprob_thold)
    self._min_samples = max(1, int(SAMPLE_RATE * max(0, int(min_audio_ms)) / 1000))
    self._min_rms = float(min_rms)
    self._min_loud_ms = float(min_loud_ms)
    self._max_samples = max(self._min_samples, int(SAMPLE_RATE * float(max_utterance_s)))
    # Other languages spoken at home: audio confidently in one of them is not
    # meant for the active persona and is dropped instead of being decoded.
    gate = [normalize_whisper_language(code) for code in (gate_languages or [])]
    gate = [code for code in dict.fromkeys(gate) if code and code != "auto"]
    if self._language == "auto" or self._language not in gate or len(gate) < 2:
      gate = []
    self._gate_languages = gate
    self._gate_min_other_prob = float(gate_min_other_prob)
    self._gate_max_active_prob = float(gate_max_active_prob)
    # Lengths are seconds of actual speech (loud frames), not of the padded buffer.
    self._gate_min_speech_s = max(0.0, float(gate_min_speech_s))
    # Shorter utterances need a near-certain language ID before they are dropped.
    self._gate_strict_min_speech_s = (
      None if gate_strict_min_speech_s is None else float(gate_strict_min_speech_s)
    )
    self._gate_strict_min_other_prob = float(gate_strict_min_other_prob)
    self._gate_strict_max_active_prob = float(gate_strict_max_active_prob)
    self._gate_unsure_logprob = None if gate_unsure_logprob is None else float(gate_unsure_logprob)
    self._gate_unsure_max_active_prob = float(gate_unsure_max_active_prob)
    self.last_rejected_language: str | None = None
    # Whisper's own transcript of the last utterance when the second model's was used.
    self.last_alternative = ""
    self.last_avg_logprob: float | None = None
    self.last_rms: float | None = None
    # Called with each utterance (16 kHz mono) when its transcription starts; must return at once.
    self.on_audio: Any = None
    self._second_opinion = second_opinion
    self._min_avg_logprob = None if min_avg_logprob is None else float(min_avg_logprob)
    # Diagnostics: keep what was heard (audio + what Whisper made of it).
    self._dump_dir = Path(dump_dir) if dump_dir else None
    self._dump_max_files = int(dump_max_files)
    self._ctx: Any = None
    self._chunks: list[np.ndarray] = []
    self._buffered_samples = 0
    self._load()

  def _load(self) -> None:
    try:
      import puppet_whisper as pw  # type: ignore[import-not-found]
    except ImportError as exc:
      raise RuntimeError(
        "puppet_whisper binding not installed. Run ./scripts/build_whisper.sh"
      ) from exc

    path = Path(self._model_path)
    if not path.is_file():
      raise FileNotFoundError(f"STT model not found: {path}")

    self._ctx = pw.load(str(path), use_gpu=self._use_gpu, flash_attn=self._flash_attn)
    self._chunks.clear()
    self._buffered_samples = 0
    logger.info(
      "Loaded whisper model: %s (lang=%s, prompt=%r, gpu=%s, flash_attn=%s, n_threads=%d, "
      "language_gate=%s)",
      path,
      self._language,
      self._initial_prompt,
      self._use_gpu,
      self._flash_attn,
      self._n_threads,
      "/".join(self._gate_languages) if self._gate_languages else "off",
    )

  def _prepare_pcm(self, pcm: np.ndarray, sample_rate: int) -> np.ndarray:
    if pcm.ndim != 1:
      pcm = pcm.reshape(-1)
    if sample_rate != SAMPLE_RATE:
      from puppet.core.audio.pcm import resample_linear

      pcm = resample_linear(pcm.astype(np.float32, copy=False), sample_rate, SAMPLE_RATE)
    return np.clip(pcm.astype(np.float32, copy=False), -1.0, 1.0)

  def _run_whisper(self, audio: np.ndarray) -> tuple:
    assert self._ctx is not None
    kwargs: dict[str, Any] = {
      "language": self._language,
      "initial_prompt": self._initial_prompt,
      "n_threads": self._n_threads,
      "no_speech_thold": self._no_speech_thold,
      "logprob_thold": self._logprob_thold,
    }
    if self._gate_languages:
      try:
        return self._ctx.transcribe(audio, lang_probs_for=self._gate_languages, **kwargs)
      except TypeError:
        # Python updated without rebuilding the binding: keep hearing, lose the gate.
        logger.warning(
          "puppet_whisper is older than this code — language gate disabled. "
          "Run ./scripts/build_whisper.sh"
        )
        self._gate_languages = []
    return self._ctx.transcribe(audio, **kwargs)

  def feed(self, pcm: np.ndarray, sample_rate: int) -> TranscriptSegment | None:
    prepared = self._prepare_pcm(pcm, sample_rate)
    if prepared.size == 0:
      return None
    self._chunks.append(prepared.copy())
    self._buffered_samples += prepared.size
    while self._buffered_samples > self._max_samples and len(self._chunks) > 1:
      dropped = self._chunks.pop(0)
      self._buffered_samples -= dropped.size
    return None

  def finalize(self) -> TranscriptSegment | None:
    if not self._chunks:
      return None
    audio = np.concatenate(self._chunks) if len(self._chunks) > 1 else self._chunks[0]
    self._chunks.clear()
    self._buffered_samples = 0

    if audio.size < self._min_samples:
      return None
    energy = rms_energy(audio)
    loud = loud_ms(audio, SAMPLE_RATE, self._min_rms)
    if loud < self._min_loud_ms:
      logger.debug(
        "WhisperStt skipped quiet buffer (%.0f ms at rms >= %.4f, buffer rms=%.5f)",
        loud,
        self._min_rms,
        energy,
      )
      return None

    if self._ctx is None:
      self._load()
    assert self._ctx is not None

    self.last_rms = float(energy)
    if self.on_audio is not None:
      try:
        self.on_audio(audio)
      except Exception:  # noqa: BLE001 - a listener must not cost the transcript
        logger.exception("on_audio failed")
    started = time.monotonic()
    pending = self._start_second_opinion(audio)
    result = self._run_whisper(np.ascontiguousarray(audio, dtype=np.float32))
    raw_text = result[0]
    lang_probs = dict(result[2]) if len(result) > 2 and result[2] else {}
    self.last_avg_logprob = float(result[3]) if len(result) > 3 else None
    elapsed_ms = (time.monotonic() - started) * 1000.0
    text = clean_whisper_text(raw_text)
    logger.debug(
      "WhisperStt transcribed %.2fs audio in %.0f ms -> %r (raw=%r, logprob=%s, rms=%.4f, lang=%s)",
      audio.size / SAMPLE_RATE,
      elapsed_ms,
      text,
      raw_text,
      "-" if self.last_avg_logprob is None else f"{self.last_avg_logprob:.2f}",
      energy,
      " ".join(f"{code}={p:.2f}" for code, p in lang_probs.items()) or "-",
    )
    self._dump(audio, raw_text, lang_probs)
    self.last_rejected_language = None
    self.last_alternative = ""
    gate_thresholds = self._gate_thresholds(loud / 1000.0)
    if gate_thresholds is not None:
      foreign = foreign_language(
        lang_probs,
        active=self._language,
        min_other_prob=gate_thresholds[0],
        max_active_prob=gate_thresholds[1],
      )
      if foreign:
        # Accented speech fools the audio language ID. The second model writes
        # what it hears in whatever language that is: its words settle it.
        written = self._second_transcript(audio, pending)
        if written and text_language(written, self._gate_languages) == self._language:
          logger.info(
            "Language ID heard %s, but the second transcript is %s: %r (Whisper: %r)",
            foreign,
            self._language,
            written,
            text,
          )
          return TranscriptSegment(text=written, is_final=True, end_of_utterance=True)
        self.last_rejected_language = foreign
        logger.info(
          "Ignoring %.1fs of %s speech (persona language is %s): %r",
          audio.size / SAMPLE_RATE,
          foreign,
          self._language,
          written or text,
        )
        return None
    # A second model's transcript outranks Whisper's doubts about its own.
    other = self._second_opinion_text(audio, text, pending)
    if other:
      written_in = text_language(other, self._gate_languages) if self._gate_languages else None
      if written_in and written_in != self._language:
        self.last_rejected_language = written_in
        logger.info(
          "Ignoring %.1fs of %s speech (persona language is %s): %r",
          audio.size / SAMPLE_RATE,
          written_in,
          self._language,
          other,
        )
        return None
      if other != text:
        self.last_alternative = text  # what Whisper heard, should the other model be the one that is wrong
      return TranscriptSegment(text=other, is_final=True, end_of_utterance=True)
    if self._unsure_and_not_active_language(lang_probs):
      self.last_rejected_language = "other"
      logger.info(
        "Ignoring %.1fs of speech that is neither clear nor %s (logprob %.2f, %s=%.2f): %r",
        audio.size / SAMPLE_RATE,
        self._language,
        self.last_avg_logprob,
        self._language,
        lang_probs.get(self._language, 0.0),
        text,
      )
      return None
    text = self._drop_if_guessing(text)
    if not text:
      return None
    return TranscriptSegment(text=text, is_final=True, end_of_utterance=True)

  def _dump(self, audio: np.ndarray, raw_text: str, lang_probs: dict[str, float]) -> None:
    """Save the utterance as a wav plus one index line (stt.dump_dir; off by default)."""
    if self._dump_dir is None:
      return
    try:
      import wave

      self._dump_dir.mkdir(parents=True, exist_ok=True)
      stamp = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}"
      with wave.open(str(self._dump_dir / f"{stamp}.wav"), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes((np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes())
      with (self._dump_dir / "index.tsv").open("a", encoding="utf-8") as index:
        probs = " ".join(f"{code}={p:.2f}" for code, p in lang_probs.items())
        index.write(f"{stamp}.wav\t{self.last_avg_logprob}\t{probs}\t{raw_text.strip()}\n")
      wavs = sorted(self._dump_dir.glob("*.wav"))
      for old in wavs[: max(0, len(wavs) - self._dump_max_files)]:
        old.unlink(missing_ok=True)
    except OSError:
      logger.debug("STT dump failed", exc_info=True)

  def _gate_thresholds(self, speech_s: float) -> tuple[float, float] | None:
    """(min other-language prob, max active-language prob) for this much speech."""
    if not self._gate_languages:
      return None
    if speech_s >= self._gate_min_speech_s:
      return self._gate_min_other_prob, self._gate_max_active_prob
    if self._gate_strict_min_speech_s is not None and speech_s >= self._gate_strict_min_speech_s:
      return self._gate_strict_min_other_prob, self._gate_strict_max_active_prob
    return None

  def _unsure_and_not_active_language(self, lang_probs: dict[str, float]) -> bool:
    """Short foreign speech: language ID alone is too shaky on a second of audio,
    but a guessed transcript *and* no sign of the active language is other-language talk."""
    if (
      not self._gate_languages
      or self._gate_unsure_logprob is None
      or self.last_avg_logprob is None
      or self._language not in lang_probs
    ):
      return False
    return (
      self.last_avg_logprob < self._gate_unsure_logprob
      and float(lang_probs[self._language]) <= self._gate_unsure_max_active_prob
    )

  def _drop_if_guessing(self, text: str) -> str:
    """Discard a transcript Whisper itself scores as a guess (noise, mumbling)."""
    if (
      text
      and self._min_avg_logprob is not None
      and self.last_avg_logprob is not None
      and self.last_avg_logprob < self._min_avg_logprob
    ):
      logger.info(
        "Dropping low-confidence transcript (logprob %.2f < %.2f): %r",
        self.last_avg_logprob,
        self._min_avg_logprob,
        text,
      )
      return ""
    return text

  def _start_second_opinion(self, audio: np.ndarray) -> Any:
    """Let the second model work on the utterance while Whisper does (no added latency)."""
    second = self._second_opinion
    if second is None or not getattr(second, "speculative", False):
      return None
    try:
      return second.start(audio, self._language)
    except Exception:  # noqa: BLE001
      logger.exception("Second-opinion STT could not be started")
      return None

  def _second_transcript(self, audio: np.ndarray, pending: Any = None) -> str:
    """What the second model wrote for this utterance ("" if it has nothing in time)."""
    second = self._second_opinion
    if second is None:
      return ""
    try:
      if pending is not None:
        raw = pending.result(second.timeout_s)
      elif getattr(second, "speculative", False):
        return ""  # it declined this utterance when Whisper started (too short or too long)
      else:
        raw = second.transcribe(audio, self._language)
      return clean_whisper_text(raw)
    except Exception:  # noqa: BLE001
      logger.exception("Second-opinion STT failed; keeping Whisper's transcript")
      return ""

  def _differs_only_in_prompted_words(self, text: str, other: str) -> bool:
    """Same sentence, except where Whisper wrote a word from its initial prompt."""
    mine, theirs = _plain_words(text), _plain_words(other)
    if not mine or len(mine) != len(theirs):
      return False
    prompted = {w for w in _plain_words(self._initial_prompt) if len(w) >= 3}
    diffs = [a for a, b in zip(mine, theirs) if a != b]
    return bool(diffs) and all(word in prompted for word in diffs)

  def _second_opinion_text(self, audio: np.ndarray, text: str, pending: Any = None) -> str:
    """The second model's transcript when Whisper is unsure of its own, else ""."""
    second = self._second_opinion
    if second is None or not second.wanted(self.last_avg_logprob, audio.size / SAMPLE_RATE):
      return ""
    other = self._second_transcript(audio, pending)
    if not other:
      return ""
    if other == text or self._differs_only_in_prompted_words(text, other):
      # Whisper was primed with the robot's name; the second model was not ("Elmo" -> "Emma").
      logger.debug("Second opinion confirms %r (Whisper logprob %.2f)", text, self.last_avg_logprob)
      return text
    else:
      logger.info(
        "Whisper unsure (logprob %.2f): %r -> second opinion %r",
        self.last_avg_logprob,
        text,
        other,
      )
    return other

  def reset(self) -> None:
    self._chunks.clear()
    self._buffered_samples = 0

  def warmup(self, *, duration_ms: int = 1000, sample_rate: int = SAMPLE_RATE) -> None:
    if self._ctx is None:
      self._load()
    assert self._ctx is not None
    started = time.monotonic()
    n_samples = max(SAMPLE_RATE // 2, int(sample_rate * duration_ms / 1000))
    silence = np.zeros(n_samples, dtype=np.float32)
    self._run_whisper(silence)
    elapsed_ms = (time.monotonic() - started) * 1000.0
    logger.info("Whisper STT warmup complete (%.0f ms)", elapsed_ms)

  def suspend(self) -> None:
    self.reset()
    if self._ctx is not None:
      self._ctx.close()
      self._ctx = None
      logger.debug("Whisper STT model unloaded from GPU for LLM decode")

  def resume(self) -> None:
    if self._ctx is not None:
      return
    self._load()
    logger.debug("Whisper STT model reloaded after LLM decode")

  def close(self) -> None:
    self.reset()
    if self._ctx is not None:
      self._ctx.close()
      self._ctx = None
    if self._second_opinion is not None:
      self._second_opinion.close()
      self._second_opinion = None
