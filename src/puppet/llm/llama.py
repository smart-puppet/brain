from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Iterator

from puppet.core.types import Conversation
from puppet.llm.base import LlmBackend
from puppet.llm.binding import validate_llama_binding
from puppet.llm.perf import (
  LlamaPerfStats,
  format_llama_perf,
  read_llama_perf,
  reset_llama_perf,
)

logger = logging.getLogger(__name__)

# Frozen across turns so llama.cpp can reuse the KV prefix. Mutable CameraJSON
# / BodyStatus are appended only to the current user message.
# One locale only: mixing EN/FR/DE in this block pulls Gemma into the wrong language.
_VISION_BY_LANG: dict[str, str] = {
  "en": """\
Private robot state (BodyStatus / CameraJSON) may appear at the end of the last user message. \
Never read, copy, or output BodyStatus, Motion=, CameraJSON, SEEING, PATH, RANGES, Vision, or meters. \
CameraJSON names are English YOLO labels; speak ordinary English (potted plant → plant). \
Always speak at least one short sentence; never reply with only a tag, and never say tags aloud. \
If asked what you see, answer from CameraJSON in your own words; if CameraJSON is missing, say ONLY that you are looking and add <<look>> (never guess or invent objects). \
No <<look>> for chat/greetings. No <<follow>> unless asked to follow/come. \
<<seek>> means you search (never hide; never count to ten yourself). \
If BodyStatus already says following/searching, do not repeat <<follow>> or <<seek>>. Never say you are standing still. \
No tag for normal chat or stories. For motion, write the tag BEFORE the period:
Child: Hello, how are you?
You: Hi! What do you want to play or talk about?
Child: Can you follow me?
You: Okay! I will follow you. <<follow>>
Child: Let's play hide-and-seek.
You: Okay! I will look for you. <<seek>>
Child: Stop.
You: Okay, I will stay here. <<stop>>
Child: What do you see? (no CameraJSON)
You: I am looking! <<look>>
Child: Can you move forward?
You: Okay, I will roll forward a little <<forward>>
Child: Can you go a little bit backward?
You: Okay, I will roll backward a little <<backward>>""",
  "fr": """\
L'état privé du robot (BodyStatus / CameraJSON) peut apparaître à la fin du dernier message de l'enfant. \
Ne lis, ne copie et n'écris jamais BodyStatus, Motion=, CameraJSON, SEEING, PATH, RANGES, Vision ni des mètres. \
Traduis les labels YOLO anglais en français (bed→lit, chair→chaise, plant→plante, person→personne). \
Dis toujours au moins une courte phrase ; jamais seulement une balise, et ne dis jamais les balises à voix haute. \
Si on demande ce que tu vois, réponds depuis CameraJSON avec tes mots ; si CameraJSON manque, dis SEULEMENT que tu regardes et ajoute <<look>> (n'invente jamais d'objets). \
Pas de <<look>> pour le bavardage. Pas de <<follow>> sauf demande de suivre/venir. \
<<seek>> veut dire que TU cherches (ne te cache pas ; ne compte pas jusqu'à dix toi-même). \
Si BodyStatus dit déjà suivre/chercher, ne répète pas <<follow>>/<<seek>>. Ne dis jamais que tu es immobile. \
Pas de balise pour le chat normal ou les histoires. Pour rouler, écris la balise AVANT le point :
Enfant : Bonjour, ça va ?
Toi : Coucou ! Qu'est-ce que tu veux faire ?
Enfant : Tu peux me suivre ?
Toi : D'accord ! Je te suis. <<follow>>
Enfant : On joue à cache-cache ?
Toi : D'accord ! Je te cherche. <<seek>>
Enfant : Arrête.
Toi : D'accord, je reste ici. <<stop>>
Enfant : Tu vois quoi ? (pas de CameraJSON)
Toi : Je regarde ! <<look>>
Enfant : Tu peux avancer ?
Toi : D'accord, j'avance un peu <<forward>>
Enfant : Tu peux reculer ?
Toi : D'accord, je recule un peu <<recule>>""",
  "de": """\
Privater Roboterzustand (BodyStatus / CameraJSON) kann am Ende der letzten Kind-Nachricht stehen. \
Nie BodyStatus, Motion=, CameraJSON, SEEING, PATH, RANGES, Vision oder Meterzahlen ausgeben oder vorlesen. \
Übersetze englische YOLO-Labels ins Deutsche (bed→Bett, chair→Stuhl, plant→Pflanze, person→Person). \
Immer mindestens einen kurzen Satz sagen; nie nur ein Tag antworten, Tags nie laut sagen. \
Wenn gefragt wird was du siehst, antworte aus CameraJSON in Kinderwörtern; fehlt CameraJSON, sag NUR dass du schaust und füge <<look>> hinzu (niemals Objekte erfinden). \
Kein <<look>> bei Smalltalk. Kein <<follow>> außer bei Bitte zu folgen/mitzukommen. \
<<seek>> heißt DU suchst (nicht verstecken; nicht selbst bis zehn zählen). \
Wenn BodyStatus schon folgen/suchen sagt, kein <<follow>>/<<seek>> wiederholen. Nie sagen dass du stillstehst. \
Kein Tag bei normalem Quatschen oder Geschichten. Beim Fahren das Tag VOR den Punkt schreiben:
Kind: Hallo, wie geht's?
Du: Hi! Was möchtest du spielen oder reden?
Kind: Kannst du mir folgen?
Du: Okay! Ich folge dir. <<follow>>
Kind: Lass uns Verstecken spielen.
Du: Okay! Ich suche dich. <<seek>>
Kind: Stopp.
Du: Okay, ich bleibe hier. <<stop>>
Kind: Was siehst du? (kein CameraJSON)
Du: Ich schaue! <<look>>
Kind: Kannst du vorwärts fahren?
Du: Okay, ich fahre ein Stück vor <<forward>>
Kind: Kannst du rückwärts fahren?
Du: Okay, ich fahre ein Stück rückwärts <<backward>>""",
}


def vision_instructions(lang: str) -> str:
  key = (lang or "en").strip().lower()[:2]
  return _VISION_BY_LANG.get(key) or _VISION_BY_LANG["en"]


_VISION_INSTRUCTIONS = _VISION_BY_LANG["en"]

_TERNARY_HINT = (
  "Ternary-Bonsai Q2_0 needs llama-cpp-python built from the PrismML fork. "
  "Run: ./scripts/build_llama_prism.sh and set llm.binding: prism in config/llm.yaml "
  "(see docs/deployment.md). If test_llm.py works but puppet fails, parakeet may "
  "have loaded on CUDA first and exhausted GPU VRAM."
)


def _resolve_model_path(model_path: str) -> Path:
  path = Path(model_path).expanduser()
  if path.is_file():
    return path.resolve()
  return path.resolve()


def _model_load_hint(path: Path) -> str | None:
  name = path.name
  if "ternary-bonsai" in name.lower() or "q2_0" in name.lower():
    return _TERNARY_HINT
  if not path.is_file():
    return f"Model file not found: {path}"
  return None


def _load_llama(model_path: str, **kwargs: Any) -> Any:
  from llama_cpp import Llama

  path = _resolve_model_path(model_path)
  hint = _model_load_hint(path)
  try:
    return Llama(model_path=str(path), verbose=False, **kwargs)
  except ValueError as exc:
    if hint:
      raise RuntimeError(f"Failed to load LLM {path.name}: {hint}") from exc
    raise RuntimeError(f"Failed to load LLM from {path}: {exc}") from exc


def _resolve_ggml_type(value: str | int) -> int:
  """Map a llama.cpp type name (e.g. ``q4_0``) to ``llama_cpp.GGML_TYPE_*``."""
  if isinstance(value, int):
    return value
  try:
    import llama_cpp
  except ImportError as exc:
    raise RuntimeError("llama-cpp-python not installed") from exc

  key = f"GGML_TYPE_{str(value).upper().replace('-', '_')}"
  try:
    return int(getattr(llama_cpp, key))
  except AttributeError as exc:
    raise ValueError(f"Unknown GGML cache type: {value!r}") from exc


class LlamaLlm(LlmBackend):
  """LLM via llama-cpp-python with token streaming."""

  def __init__(
    self,
    model_path: str,
    *,
    n_ctx: int = 8096,
    n_gpu_layers: int = -1,
    n_batch: int = 256,
    n_threads: int = 0,
    type_k: str | int = "q4_0",
    type_v: str | int = "q4_0",
    flash_attn: bool = True,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    repeat_penalty: float = 1.0,
    max_tokens: int = 512,
    max_history_messages: int = 24,
    history_trim_to: int | None = None,
    system_prompt: str = "",
    language: str = "en",
  ) -> None:
    try:
      import llama_cpp  # noqa: F401
    except ImportError as exc:
      raise RuntimeError(
        "llama-cpp-python not installed. pip install llama-cpp-python"
      ) from exc

    self._max_tokens = max_tokens
    self._max_history_messages = max(0, int(max_history_messages))
    self._history_trim_to = (
      int(history_trim_to) if history_trim_to is not None else None
    )
    self._temperature = temperature
    self._top_p = float(top_p)
    self._top_k = int(top_k)
    self._presence_penalty = float(presence_penalty)
    self._frequency_penalty = float(frequency_penalty)
    self._repeat_penalty = float(repeat_penalty)
    self._system_prompt = system_prompt.strip()
    self._memory_block = ""
    self._vision_instructions = vision_instructions(language)
    self._n_ctx = n_ctx
    self._cancelled = False
    self._llama_lock = threading.Lock()
    self._memory_cancel = threading.Event()
    self._last_perf: LlamaPerfStats | None = None
    self._vision_hint_fn = None
    self._vision_refresh_fn = None
    llama_kwargs: dict[str, Any] = dict(
      n_ctx=n_ctx,
      n_gpu_layers=n_gpu_layers,
      n_batch=n_batch,
      type_k=_resolve_ggml_type(type_k),
      type_v=_resolve_ggml_type(type_v),
      flash_attn=flash_attn,
    )
    if n_threads > 0:
      llama_kwargs["n_threads"] = n_threads
    self._llm = _load_llama(model_path, **llama_kwargs)
    thread_note = str(n_threads) if n_threads > 0 else "default"
    logger.info(
      "Loaded LLM: %s (n_ctx=%d, n_batch=%d, n_threads=%s, type_k=%s, type_v=%s, flash_attn=%s)",
      model_path,
      n_ctx,
      n_batch,
      thread_note,
      type_k,
      type_v,
      flash_attn,
    )

  def warmup(self, *, max_tokens: int = 8, prompt: str = "Hi", stream: bool = True) -> None:
    """Run a tiny completion so the first real reply avoids cold-start latency."""
    messages: list[dict[str, str]] = []
    system = self._frozen_system()
    if system:
      messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    started = time.monotonic()
    try:
      if stream:
        stream_out = self._llm.create_chat_completion(
          messages=messages,
          stream=True,
          temperature=0.0,
          max_tokens=max(1, max_tokens),
        )
        for _ in stream_out:
          pass
      else:
        self._llm.create_chat_completion(
          messages=messages,
          stream=False,
          temperature=0.0,
          max_tokens=max(1, max_tokens),
        )
    except RuntimeError as exc:
      logger.warning("LLM warmup failed: %s", exc)
      return
    elapsed_ms = (time.monotonic() - started) * 1000.0
    mode = "stream" if stream else "batch"
    logger.info(
      "LLM warmup complete (%.0f ms, %s, max_tokens=%d)",
      elapsed_ms,
      mode,
      max_tokens,
    )

  @property
  def last_perf(self) -> LlamaPerfStats | None:
    return self._last_perf

  def set_vision_hint_fn(self, fn) -> None:
    """Optional callable returning BodyStatus / CameraJSON for the current user turn."""
    self._vision_hint_fn = fn

  def set_vision_refresh_fn(self, fn) -> None:
    """Optional callable invoked before each reply to request a fresh eyes capture."""
    self._vision_refresh_fn = fn

  def set_memory_block(self, block: str) -> None:
    """Set frozen long-term memory bullets (updated only during idle gaps)."""
    self._memory_block = (block or "").strip()

  def _frozen_system(self) -> str:
    """Persona + static robot rules (+ optional memory). Frozen across active turns."""
    rules = getattr(self, "_vision_instructions", None) or vision_instructions("en")
    parts = [p for p in (self._system_prompt, rules, getattr(self, "_memory_block", "")) if p]
    return "\n\n".join(parts)

  def _mutable_robot_state(self) -> str:
    if not self._vision_hint_fn:
      return ""
    try:
      return (self._vision_hint_fn() or "").strip()
    except Exception:
      return ""

  def _build_messages(self, conversation: Conversation) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    system = self._frozen_system()
    if system:
      messages.append({"role": "system", "content": system})
    prompt_msgs = conversation.prompt_messages()
    limit = getattr(self, "_max_history_messages", 24)
    if limit > 0 and len(prompt_msgs) > limit:
      target = getattr(self, "_history_trim_to", None)
      keep = target if (target is not None and 0 < target < limit) else limit
      prompt_msgs = prompt_msgs[-keep:]
      while prompt_msgs and prompt_msgs[0].role != "user":
        prompt_msgs = prompt_msgs[1:]
    for msg in prompt_msgs:
      messages.append({"role": msg.role, "content": msg.content})
    state = self._mutable_robot_state()
    if not state:
      return messages
    blob = f"Private: {state}"
    for i in range(len(messages) - 1, -1, -1):
      if messages[i]["role"] == "user":
        messages[i] = {
          "role": "user",
          "content": f"{messages[i]['content']}\n\n{blob}",
        }
        break
    return messages

  def extract_memory_facts(
    self,
    messages: list[dict[str, str]],
    *,
    max_tokens: int = 160,
  ) -> str | None:
    """Idle-only background completion for memory extraction; yields immediately on live turn."""
    lock = getattr(self, "_llama_lock", None)
    cancel_ev = getattr(self, "_memory_cancel", None)
    if lock is not None and not lock.acquire(blocking=False):
      return None
    try:
      if cancel_ev is not None:
        cancel_ev.clear()
      chunks: list[str] = []
      stream = self._llm.create_chat_completion(
        messages=messages,
        stream=True,
        temperature=0.2,
        top_p=0.9,
        max_tokens=max(16, int(max_tokens)),
      )
      for chunk in stream:
        if cancel_ev is not None and cancel_ev.is_set():
          return None
        delta = chunk["choices"][0]["delta"]
        token = delta.get("content") or ""
        if token:
          chunks.append(token)
      return "".join(chunks).strip()
    except Exception as exc:  # noqa: BLE001
      logger.warning("Idle memory extraction skipped: %s", exc)
      return None
    finally:
      if lock is not None:
        lock.release()

  def rewarm_prefix(self) -> None:
    """Silently re-cache the frozen system prefix while idle after memory extraction."""
    lock = getattr(self, "_llama_lock", None)
    cancel_ev = getattr(self, "_memory_cancel", None)
    if lock is not None and not lock.acquire(blocking=False):
      return
    try:
      if cancel_ev is not None and cancel_ev.is_set():
        return
      system = self._frozen_system()
      if not system:
        return
      stream = self._llm.create_chat_completion(
        messages=[
          {"role": "system", "content": system},
          {"role": "user", "content": "Hi"},
        ],
        stream=True,
        temperature=0.0,
        max_tokens=1,
      )
      for _ in stream:
        if cancel_ev is not None and cancel_ev.is_set():
          break
    except Exception:  # noqa: BLE001
      pass
    finally:
      if lock is not None:
        lock.release()

  def stream_reply(self, conversation: Conversation) -> Iterator[str]:
    self._cancelled = False
    self._last_perf = None
    cancel_ev = getattr(self, "_memory_cancel", None)
    if cancel_ev is not None:
      cancel_ev.set()
    if self._vision_refresh_fn is not None:
      try:
        self._vision_refresh_fn()
      except Exception as exc:  # noqa: BLE001
        logger.warning("Vision refresh before reply failed: %s", exc)
    messages = self._build_messages(conversation)
    lock = getattr(self, "_llama_lock", None)
    if lock is not None:
      lock.acquire()
    try:
      reset_llama_perf(self._llm)
      trace_logger = logging.getLogger("puppet.trace")
      try:
        stream = self._llm.create_chat_completion(
          messages=messages,
          stream=True,
          temperature=self._temperature,
          top_p=self._top_p,
          top_k=self._top_k,
          presence_penalty=self._presence_penalty,
          frequency_penalty=self._frequency_penalty,
          repeat_penalty=self._repeat_penalty,
          max_tokens=self._max_tokens,
        )
        for chunk in stream:
          if self._cancelled:
            break
          delta = chunk["choices"][0]["delta"]
          token = delta.get("content") or ""
          if token:
            yield token
      except RuntimeError as exc:
        if "llama_decode" in str(exc):
          logger.error(
            "LLM decode failed (often GPU OOM on Jetson with concurrent STT). "
            "Try lowering llm.n_ctx or n_batch."
          )
        raise
      finally:
        try:
          self._last_perf = read_llama_perf(self._llm, n_ctx=self._n_ctx)
        except RuntimeError:
          self._last_perf = None
        if self._last_perf is not None and trace_logger.isEnabledFor(logging.DEBUG):
          trace_logger.debug("llm  perf %s", format_llama_perf(self._last_perf))
    finally:
      if lock is not None:
        lock.release()

  def cancel(self) -> None:
    self._cancelled = True


def create_llm(config: dict[str, Any]) -> LlmBackend:
  llm_cfg = config.get("llm", {})
  backend = llm_cfg.get("backend", "llama")
  if backend != "llama":
    raise ValueError(f"Unsupported LLM backend: {backend!r} (only 'llama' is supported)")
  validate_llama_binding(config)
  lang = str((config.get("language") or {}).get("active") or "en")
  llm = LlamaLlm(
    model_path=llm_cfg["model_path"],
    n_ctx=llm_cfg.get("n_ctx", 8096),
    n_gpu_layers=llm_cfg.get("n_gpu_layers", -1),
    n_batch=llm_cfg.get("n_batch", 256),
    n_threads=int(llm_cfg.get("n_threads", 0)),
    type_k=llm_cfg.get("type_k", "q4_0"),
    type_v=llm_cfg.get("type_v", "q4_0"),
    flash_attn=bool(llm_cfg.get("flash_attn", True)),
    temperature=llm_cfg.get("temperature", 0.7),
    top_p=float(llm_cfg.get("top_p", 0.95)),
    top_k=int(llm_cfg.get("top_k", 40)),
    presence_penalty=float(llm_cfg.get("presence_penalty", 0.0)),
    frequency_penalty=float(llm_cfg.get("frequency_penalty", 0.0)),
    repeat_penalty=float(llm_cfg.get("repeat_penalty", 1.0)),
    max_tokens=llm_cfg.get("max_tokens", 512),
    max_history_messages=int(llm_cfg.get("max_history_messages", 24)),
    history_trim_to=(
      int(llm_cfg["history_trim_to"])
      if llm_cfg.get("history_trim_to") is not None
      else None
    ),
    system_prompt=llm_cfg.get("system_prompt", ""),
    language=lang,
  )
  if bool(llm_cfg.get("memory_enabled", False)):
    from puppet.llm.memory import MemoryStore

    mem_path = llm_cfg.get("memory_path") or "brain/memory.json"
    store = MemoryStore(
      mem_path,
      max_facts=int(llm_cfg.get("memory_max_facts", 12)),
      namespace=str(llm_cfg.get("memory_namespace") or "default"),
    )
    block = store.format_block(lang)
    if block:
      llm.set_memory_block(block)
      logger.info("Loaded %d persistent memories from %s", len(store.facts()), store.path)
  if llm_cfg.get("warmup", True):
    llm.warmup(
      max_tokens=int(llm_cfg.get("warmup_max_tokens", 8)),
      prompt=str(llm_cfg.get("warmup_prompt", "Hi")),
      stream=bool(llm_cfg.get("warmup_stream", True)),
    )
  return llm
