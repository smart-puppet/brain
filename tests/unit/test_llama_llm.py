from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from puppet.llm.llama import LlamaLlm, _resolve_ggml_type


def test_resolve_ggml_type_q4_0() -> None:
  pytest.importorskip("llama_cpp")
  assert _resolve_ggml_type("q4_0") == 2
  assert _resolve_ggml_type(2) == 2


def test_resolve_ggml_type_unknown() -> None:
  pytest.importorskip("llama_cpp")
  with pytest.raises(ValueError, match="Unknown GGML cache type"):
    _resolve_ggml_type("not_a_real_type")


def test_llm_warmup_runs_minimal_completion() -> None:
  from puppet.llm.llama import _VISION_INSTRUCTIONS

  llm = LlamaLlm.__new__(LlamaLlm)
  llm._system_prompt = "You are Kace."
  llm._vision_instructions = _VISION_INSTRUCTIONS
  llm._vision_hint_fn = None
  llm._llm = MagicMock()
  llm.warmup(max_tokens=1, prompt="Hi", stream=False)
  llm._llm.create_chat_completion.assert_called_once_with(
    messages=[
      {"role": "system", "content": f"You are Kace.\n\n{_VISION_INSTRUCTIONS}"},
      {"role": "user", "content": "Hi"},
    ],
    stream=False,
    temperature=0.0,
    max_tokens=1,
  )


def test_build_messages_keeps_system_frozen_and_appends_camera_to_user() -> None:
  from puppet.core.types import Conversation
  from puppet.llm.llama import _VISION_INSTRUCTIONS

  llm = LlamaLlm.__new__(LlamaLlm)
  llm._system_prompt = "You are Kace."
  llm._vision_instructions = _VISION_INSTRUCTIONS
  llm._vision_hint_fn = lambda: "BodyStatus: standing still.\nCameraJSON: {\"objects\":[]}"
  conversation = Conversation()
  conversation.add_user("Hello")
  conversation.add_assistant("Hi!")
  conversation.append_draft("What do you see?")
  messages = llm._build_messages(conversation)
  assert messages[0] == {
    "role": "system",
    "content": f"You are Kace.\n\n{_VISION_INSTRUCTIONS}",
  }
  assert messages[1] == {"role": "user", "content": "Hello"}
  assert messages[2] == {"role": "assistant", "content": "Hi!"}
  assert messages[3]["role"] == "user"
  assert messages[3]["content"].startswith("What do you see?")
  assert "Private: BodyStatus" in messages[3]["content"]
  assert '{"objects":[]}' in messages[3]["content"]
  assert '{"objects":[]}' not in messages[0]["content"]


def test_vision_instructions_stay_in_one_language() -> None:
  from puppet.llm.llama import vision_instructions

  en = vision_instructions("en")
  fr = vision_instructions("fr")
  de = vision_instructions("de")
  assert "encore" not in en
  assert "Bett" not in en
  assert "chaise" not in en
  assert "hide-and-seek" not in fr
  assert "Stuhl" not in fr
  assert "cache-cache" not in de
  assert "chaise" not in de
  assert vision_instructions("fr-FR").startswith("L'état")


def test_vision_instructions_include_command_examples() -> None:
  from puppet.llm.llama import vision_instructions

  en = vision_instructions("en")
  assert "Child: Hello, how are you?" in en
  assert "Child: Can you follow me?" in en
  assert "Child: Can you move forward?" in en
  assert "Child: Can you go a little bit backward?" in en
  assert "little <<forward>>" in en
  assert "little <<backward>>" in en
  for tag in ("<<follow>>", "<<forward>>", "<<backward>>", "<<seek>>", "<<stop>>", "<<look>>"):
    assert tag in en
  fr = vision_instructions("fr")
  assert "Enfant : Bonjour, ça va ?" in fr
  assert "Enfant : Tu peux avancer ?" in fr
  assert "<<forward>>" in fr
  assert "<<recule>>" in fr
  de = vision_instructions("de")
  assert "Kind: Kannst du vorwärts fahren?" in de
  assert "<<backward>>" in de


def test_frozen_system_uses_active_language() -> None:
  from puppet.llm.llama import LlamaLlm, vision_instructions

  llm = LlamaLlm.__new__(LlamaLlm)
  llm._system_prompt = "Tu es Kace."
  llm._vision_instructions = vision_instructions("fr")
  frozen = llm._frozen_system()
  assert frozen.startswith("Tu es Kace.")
  assert "cache-cache" in frozen
  assert "hide-and-seek" not in frozen


def test_conversation_trims_rolling_history_preserving_user_start() -> None:
  from puppet.core.types import Conversation

  conv = Conversation(max_history_messages=4)
  for i in range(5):
    conv.add_user(f"u{i}")
    conv.add_assistant(f"a{i}")
  assert len(conv.messages) == 4
  assert conv.messages[0].role == "user"
  assert [m.content for m in conv.messages] == ["u3", "a3", "u4", "a4"]


def test_build_messages_caps_history_window() -> None:
  from puppet.core.types import Conversation
  from puppet.llm.llama import _VISION_INSTRUCTIONS

  llm = LlamaLlm.__new__(LlamaLlm)
  llm._system_prompt = "You are Kace."
  llm._vision_instructions = _VISION_INSTRUCTIONS
  llm._vision_hint_fn = None
  llm._max_history_messages = 4

  conv = Conversation(max_history_messages=0)
  for i in range(5):
    conv.add_user(f"u{i}")
    conv.add_assistant(f"a{i}")
  conv.append_draft("latest")
  messages = llm._build_messages(conv)
  # system + last 3 or 4 messages ending with latest user prompt
  assert messages[0]["role"] == "system"
  assert messages[1]["role"] == "user"
  assert messages[-1] == {"role": "user", "content": "latest"}
  assert len(messages) <= 5


def test_conversation_block_trimming_preserves_kv_prefix_between_trims() -> None:
  from puppet.core.types import Conversation

  conv = Conversation(max_history_messages=6, history_trim_to=4)
  for i in range(3):
    conv.add_user(f"u{i}")
    conv.add_assistant(f"a{i}")
  assert len(conv.messages) == 6
  assert [m.content for m in conv.messages] == ["u0", "a0", "u1", "a1", "u2", "a2"]
  # Exceeding 6 jumps down to 4 (keeping valid user-first alternation).
  conv.add_user("u3")
  assert len(conv.messages) == 3 or len(conv.messages) == 4
  assert conv.messages[0].role == "user"
  assert conv.messages[-1].content == "u3"
  prefix_after_trim = [m.content for m in conv.messages]
  conv.add_assistant("a3")
  assert [m.content for m in conv.messages[: len(prefix_after_trim)]] == prefix_after_trim


def test_memory_store_roundtrip_and_parse_facts(tmp_path) -> None:
  from puppet.core.types import LlmMessage
  from puppet.llm.memory import MemoryStore, parse_memory_facts

  raw = """
  - Likes drawing dragons <<follow>>
  - Favorite story was about a puppy
  - likes drawing dragons
  - NONE
  Not a bullet line
  """
  facts = parse_memory_facts(raw, max_facts=5)
  assert facts == ["Likes drawing dragons", "Favorite story was about a puppy"]
  assert parse_memory_facts("- KEINE\n- AUCUN") == []

  store = MemoryStore(tmp_path / "memory.json", max_facts=5)
  assert store.facts() == []
  assert store.format_block("de") == ""
  assert store.set_facts(facts) is True
  assert store.set_facts(facts) is False

  reloaded = MemoryStore(tmp_path / "memory.json", max_facts=5)
  assert reloaded.facts() == facts
  assert reloaded.format_block("de").startswith("Erinnerungen")
  assert reloaded.format_block("fr").startswith("Souvenirs")
  assert reloaded.format_block("en").startswith("Memories")

  msgs = reloaded.build_extraction_messages(
    "en",
    [LlmMessage("user", "I love painting"), LlmMessage("assistant", "Yay! <<follow>>")],
  )
  assert msgs[0]["role"] == "system"
  assert "I love painting" in msgs[1]["content"]
  assert "<<follow>>" not in msgs[1]["content"]


def test_extract_memory_facts_yields_on_cancel_and_injects_into_frozen_system() -> None:
  import threading

  llm = LlamaLlm.__new__(LlamaLlm)
  llm._system_prompt = "You are Elmo."
  llm._vision_instructions = "Rules."
  llm._memory_block = ""
  llm._llama_lock = threading.Lock()
  llm._memory_cancel = threading.Event()
  llm._llm = MagicMock()
  llm._llm.create_chat_completion.return_value = iter(
    [
      {"choices": [{"delta": {"content": "- Loves puzzles\n"}}]},
      {"choices": [{"delta": {"content": "- Has a red bike"}}]},
    ]
  )
  out = llm.extract_memory_facts([{"role": "user", "content": "hi"}])
  assert out == "- Loves puzzles\n- Has a red bike"

  llm.set_memory_block("Memories:\n- Loves puzzles")
  assert "Loves puzzles" in llm._frozen_system()

  # Busy lock → immediate None without blocking live turn.
  llm._llama_lock.acquire()
  try:
    assert llm.extract_memory_facts([{"role": "user", "content": "hi"}]) is None
  finally:
    llm._llama_lock.release()
