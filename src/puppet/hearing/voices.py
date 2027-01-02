"""Whose voice is that? The people the puppet knows, against a television.

Optional, and switched from the HMI. A voice model (see voiceprint.py) runs on
its own thread while the recogniser transcribes, so a turn does not wait for
it: if the answer is not there when the transcript is, the turn goes on
without it.

What it can do, measured on 142 children aged 5 to 9 with adult speech as the
television (elmo-audio/voices/eval_voices.py): of a known child's turns of one
second it calls 95 % known, and 0.3 % of the television. It cannot keep other
children out: every second one passes for a known child.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
_MAX_CLIPS = 40  # per person


@dataclass(frozen=True)
class Verdict:
  """``known``: True one of the enrolled voices, False clearly none of them, None cannot tell."""

  known: bool | None
  who: str = ""
  score: float = 0.0


UNDECIDED = Verdict(None)


@dataclass(frozen=True)
class Person:
  """Whom a persona talks with: the key the voice is stored under, the name, and whether it is a child."""

  key: str
  name: str
  child: bool


def person_of(profile: dict[str, Any] | None) -> Person | None:
  """The person of a language profile, or None for a persona that is for nobody in particular.

  A child's profile has ``memory_namespace`` (the key, shared by the child's profiles in every language)
  and ``child_age``; any profile may name its person in brackets at the end of its label
  ("English · Marvin (Cedric)"). The Eye HMI derives the same key (eyes: debug_web/hearing.py).
  """
  profile = profile or {}
  named = re.search(r"\(([^)]+)\)\s*$", str(profile.get("label", "")))
  namespace = str(profile.get("memory_namespace") or "").strip()
  name = named.group(1).strip() if named else namespace.capitalize()
  key = namespace or re.sub(r"[^\w-]+", "_", name.lower())
  if not key:
    return None
  return Person(key, name, "child_age" in profile)


def loudest_part(samples: np.ndarray, seconds: float) -> np.ndarray:
  """The ``seconds`` of an utterance with the most energy: the talker next to the robot, not the lead-in."""
  n = int(seconds * SAMPLE_RATE)
  if samples.size <= n:
    return samples
  step = SAMPLE_RATE // 4
  power = np.square(samples.astype(np.float64))
  total = np.concatenate(([0.0], np.cumsum(power)))
  starts = np.arange(0, samples.size - n + 1, step)
  best = int(starts[np.argmax(total[starts + n] - total[starts])])
  return samples[best : best + n]


class VoiceStore:
  """The enrolled voices: ``{key: {"name", "model", "clips": [[...], ...]}}`` in one JSON file.

  ``key`` is the child's memory namespace ("zoe"), so a child keeps one voice
  across the language profiles. Clips of another model are not used.
  """

  def __init__(self, path: str | Path) -> None:
    self._path = Path(path)
    self._lock = threading.Lock()
    self._data: dict[str, dict[str, Any]] = {}
    self.load()

  def load(self) -> None:
    try:
      data = json.loads(self._path.read_text(encoding="utf-8"))
      voices = data.get("voices", {}) if isinstance(data, dict) else {}
    except (OSError, ValueError):
      voices = {}
    with self._lock:
      self._data = {str(k): v for k, v in voices.items() if isinstance(v, dict)}

  def _save(self) -> None:
    self._path.parent.mkdir(parents=True, exist_ok=True)
    tmp = self._path.with_name(self._path.name + ".tmp")
    tmp.write_text(json.dumps({"version": 1, "voices": self._data}), encoding="utf-8")
    tmp.replace(self._path)

  def add(self, key: str, name: str, model: str, clips: list[np.ndarray], *, child: bool = False) -> int:
    """Add clips to a voice (replacing those of another model); returns how many it has now."""
    with self._lock:
      entry = self._data.get(key) or {}
      kept = entry.get("clips", []) if entry.get("model") == model else []
      kept = (kept + [[round(float(x), 5) for x in clip] for clip in clips])[-_MAX_CLIPS:]
      self._data[key] = {"name": name, "model": model, "child": bool(child), "clips": kept, "learned": time.time()}
      self._save()
      return len(kept)

  def forget(self, key: str) -> bool:
    with self._lock:
      if key not in self._data:
        return False
      del self._data[key]
      self._save()
      return True

  def prints(self, model: str, listener: Person | None = None) -> dict[str, np.ndarray]:
    """One unit vector per enrolled voice of this model that counts as known for this persona.

    Children are known to every child's persona; a grown-up only to their own. Otherwise two parents who
    have both enrolled would be answered by the children's puppet when they talk to each other next to
    it. A persona for nobody in particular (``listener`` None) knows everybody.
    """
    out: dict[str, np.ndarray] = {}
    with self._lock:
      for key, entry in self._data.items():
        if entry.get("model") != model or not entry.get("clips"):
          continue
        if listener is not None and key != listener.key and not (listener.child and entry.get("child")):
          continue
        mean = np.asarray(entry["clips"], dtype=np.float32).mean(axis=0)
        norm = float(np.linalg.norm(mean))
        if norm > 0:
          out[key] = mean / norm
    return out

  def summary(self) -> dict[str, dict[str, Any]]:
    with self._lock:
      return {
        key: {
          "name": entry.get("name", key),
          "child": bool(entry.get("child")),
          "clips": len(entry.get("clips", [])),
          "learned": entry.get("learned"),
        }
        for key, entry in self._data.items()
      }


class KnownVoices:
  """Scores each utterance against the enrolled voices, beside the recogniser.

  ``hear`` is called with the utterance when transcription starts and returns
  at once; ``verdict`` is asked when the transcript is there and waits at most
  ``wait_ms`` more.
  """

  def __init__(
    self,
    model_path: str | Path,
    store: VoiceStore,
    *,
    known: float = 0.30,
    stranger: float = 0.15,
    wait_ms: float = 60.0,
    max_seconds: float = 3.0,
    min_seconds: float = 0.6,
    learn_clips: int = 8,
    learn_min_seconds: float = 1.2,
    learn_min_rms: float = 0.03,
    learn_timeout_s: float = 90.0,
    embed: Callable[[np.ndarray], np.ndarray | None] | None = None,
    model_name: str | None = None,
    listener: Person | None = None,
  ) -> None:
    self._listener = listener  # the person of the active persona: decides whose voices count as known
    self._model_path = Path(model_path)
    self._store = store
    self._known = float(known)
    self._stranger = float(stranger)
    self._wait_s = float(wait_ms) / 1000.0
    self._max_seconds = float(max_seconds)
    self._min_samples = int(float(min_seconds) * SAMPLE_RATE)
    self._learn_clips = int(learn_clips)
    self._learn_min_samples = int(float(learn_min_seconds) * SAMPLE_RATE)
    self._learn_min_rms = float(learn_min_rms)
    self._last_vector: np.ndarray | None = None
    self._last_samples = 0
    self._learn_timeout_s = float(learn_timeout_s)
    self._embed = embed  # tests pass their own; the model is loaded on first use otherwise
    self._model_name = model_name or self._model_path.stem
    self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="voice")
    self._pending: Future | None = None
    self._prints: dict[str, np.ndarray] | None = None
    self._learning: dict[str, Any] | None = None
    self._lock = threading.Lock()
    self.enabled = False
    self.on_learned: Callable[[str, int], None] | None = None
    self.last_ms = 0.0

  # ------------------------------------------------------------------ switches

  def set_enabled(self, on: bool) -> None:
    self.enabled = bool(on)
    if self.enabled:
      self._pool.submit(self._load)  # not on the first child's turn

  @property
  def available(self) -> bool:
    return self._embed is not None or self._model_path.is_file()

  def enrolled(self) -> dict[str, dict[str, Any]]:
    return self._store.summary()

  def learn(self, key: str, name: str, *, child: bool = False) -> None:
    """From now on the utterances the puppet answers are taken for this voice, until there are enough."""
    with self._lock:
      self._learning = {
        "key": key, "name": name, "child": child, "clips": [], "until": time.monotonic() + self._learn_timeout_s,
      }
    self._pool.submit(self._load)
    logger.info("Learning the voice of %s: the next %d utterances", name, self._learn_clips)

  @property
  def learning(self) -> str | None:
    with self._lock:
      if self._learning is not None and time.monotonic() > self._learning["until"]:
        self._finish_learning()
      return self._learning["name"] if self._learning is not None else None

  def forget(self, key: str) -> bool:
    gone = self._store.forget(key)
    self._prints = None
    if gone:
      logger.info("Voice of %s forgotten", key)
    return gone

  # ------------------------------------------------------------------ per utterance

  def hear(self, samples: np.ndarray) -> None:
    """Start on this utterance (16 kHz mono). Returns at once."""
    self._pending = None
    if not (self.enabled or self._learning is not None) or samples.size < self._min_samples:
      return
    clip = loudest_part(np.asarray(samples, dtype=np.float32), self._max_seconds).copy()
    self._last_samples = clip.size
    self._pending = self._pool.submit(self._score, clip)

  def verdict(self) -> Verdict:
    """Whose voice the last utterance was; waits a few milliseconds at most."""
    pending, self._pending = self._pending, None
    if pending is None:
      return UNDECIDED
    try:
      vector, verdict = pending.result(timeout=self._wait_s)
    except Exception:  # noqa: BLE001 - not ready in time, or the model failed: go on without
      return UNDECIDED
    self._last_vector = vector
    return verdict if self.enabled else UNDECIDED

  def answered(self, rms: float | None = None) -> None:
    """The puppet took the last utterance as meant for it: while learning, it is a clip of the voice."""
    vector, self._last_vector = self._last_vector, None
    with self._lock:
      learning = self._learning
      if learning is None or vector is None or self._last_samples < self._learn_min_samples:
        return  # a "Ja!" is too short to learn a voice from
      if rms is not None and rms < self._learn_min_rms:
        return  # not next to the puppet: that may be the television
      learning["clips"].append(vector)
      if len(learning["clips"]) >= self._learn_clips:
        self._finish_learning()

  def _finish_learning(self) -> None:
    learning, self._learning = self._learning, None
    if learning is None:
      return
    clips = learning["clips"]
    if len(clips) < 3:
      logger.info("Voice of %s not learnt: only %d utterances", learning["name"], len(clips))
      count = 0
    else:
      count = self._store.add(learning["key"], learning["name"], self._model_name, clips, child=learning["child"])
      self._prints = None
      logger.info("Voice of %s learnt from %d utterances (%d kept)", learning["name"], len(clips), count)
    if self.on_learned is not None:
      try:
        self.on_learned(learning["name"], count)
      except Exception:  # noqa: BLE001
        logger.exception("on_learned failed")

  # ------------------------------------------------------------------ the voice thread

  def _load(self) -> None:
    if self._embed is not None:
      return
    try:
      from puppet.hearing.voiceprint import VoiceModel

      started = time.monotonic()
      self._embed = VoiceModel(self._model_path).embed
      logger.info("Voice model %s loaded in %.0f ms", self._model_name, (time.monotonic() - started) * 1000.0)
    except Exception as exc:  # noqa: BLE001 - no model file, no onnxruntime
      logger.warning("Known voices off: %s", exc)
      self._embed = lambda samples: None

  def _score(self, clip: np.ndarray) -> tuple[np.ndarray | None, Verdict]:
    self._load()
    assert self._embed is not None
    started = time.monotonic()
    vector = self._embed(clip)
    self.last_ms = (time.monotonic() - started) * 1000.0
    if vector is None:
      return None, UNDECIDED
    if self._prints is None:
      self._prints = self._store.prints(self._model_name, self._listener)
    if not self._prints:
      return vector, UNDECIDED  # nobody this persona knows: everybody is a stranger, which helps nobody
    who, score = max(((key, float(np.dot(p, vector))) for key, p in self._prints.items()), key=lambda kv: kv[1])
    known = True if score >= self._known else False if score < self._stranger else None
    logger.debug("Voice: %s %.2f (%s, %.0f ms)", who, score, {True: "known", False: "stranger", None: "unsure"}[known], self.last_ms)
    return vector, Verdict(known, who if known else "", score)

  def close(self) -> None:
    self._pool.shutdown(wait=False, cancel_futures=True)


def create_known_voices(config: dict[str, Any]) -> KnownVoices:
  cfg = (config.get("hearing", {}) or {}).get("voices", {}) or {}
  store = VoiceStore(cfg.get("store", "brain/voices.json"))
  language = config.get("language", {}) or {}
  profile = (language.get("profiles", {}) or {}).get(str(language.get("active"))) or {}
  return KnownVoices(
    cfg.get("model_path", "models/voice/3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"),
    store,
    known=float(cfg.get("known", 0.30)),
    stranger=float(cfg.get("stranger", 0.15)),
    wait_ms=float(cfg.get("wait_ms", 60.0)),
    max_seconds=float(cfg.get("max_seconds", 3.0)),
    learn_clips=int(cfg.get("learn_clips", 8)),
    listener=person_of(profile),
  )
