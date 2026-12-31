#!/usr/bin/env python3
"""What a persona answers: run a list of things a child says through the LLM and print the replies.

For tuning the system prompts in config/language/ and ../brain/ without the
robot: the same model, sampling, robot rules and memory block as the brain.

    PYTHONPATH=src python scripts/try_persona.py --profile ../brain/de_2.yaml --model models/llm/x.gguf
    ... --say "Hallo!" --say "Warum ist der Himmel blau?"      # your own lines instead of the built-in ones
    ... --memory "Mag Pizza." --runs 2 --gpu-layers 0

A line with " | " in it is one conversation of several turns.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import yaml

from puppet.core.types import Conversation
from puppet.llm.llama import LlamaLlm
from puppet.llm.memory import _MEMORY_HEADER_BY_LANG, _lang_key
from puppet.play.actions import strip_robot_actions

LINES = {
  "de": [
    "Hallo, wie geht es dir?",
    "Wer bist du?",
    "Was machst du gerade?",
    "Ich war heute im Kindergarten.",
    "Warum ist der Himmel blau?",
    "Ich bin traurig.",
    "Erzähl mir einen Witz.",
    "Was ist dein Lieblingsessen?",
    "Ich habe einen Hund gemalt.",
    "Mir ist langweilig.",
    "Ich hab dich lieb.",
    "Wie viel ist drei plus vier?",
    "Ich will nicht ins Bett.",
    "Was siehst du?",
    "Tschüss, bis morgen!",
    "Ich habe heute Geburtstag! | Ich habe ein Fahrrad bekommen. | Es ist blau.",
    "Was fressen Igel? | Und wo schlafen die?",
  ],
  "fr": [
    "Coucou, ça va ?",
    "Tu es qui ?",
    "Tu fais quoi ?",
    "Je suis allée à l'école aujourd'hui.",
    "Pourquoi le ciel est bleu ?",
    "Je suis triste.",
    "Raconte-moi une blague.",
    "C'est quoi ton plat préféré ?",
    "J'ai dessiné un chien.",
    "Je m'ennuie.",
    "Je t'aime.",
    "Combien font trois plus quatre ?",
    "Je ne veux pas aller au lit.",
    "Tu vois quoi ?",
    "Au revoir, à demain !",
    "C'est mon anniversaire ! | J'ai eu un vélo. | Il est bleu.",
  ],
  "en": [
    "Hello, how are you?",
    "Who are you?",
    "Why is the sky blue?",
    "I am sad.",
    "Tell me a joke.",
    "I am bored.",
    "What do you see?",
  ],
}


def main() -> int:
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--profile", required=True, help="language profile yaml (system_prompt, stt_language)")
  parser.add_argument("--model", help="gguf file (default: llm.model_path of config/llm.yaml)")
  parser.add_argument("--config", default="config", help="config directory, for the sampling settings")
  parser.add_argument("--say", action="append", help="a line the child says (repeatable)")
  parser.add_argument("--memory", action="append", default=[], help="a remembered fact (repeatable)")
  parser.add_argument("--runs", type=int, default=1, help="answers per line (they differ: sampling)")
  parser.add_argument("--gpu-layers", type=int, default=-1)
  args = parser.parse_args()

  profile = yaml.safe_load(Path(args.profile).read_text(encoding="utf-8")) or {}
  llm_cfg = (yaml.safe_load((Path(args.config) / "llm.yaml").read_text(encoding="utf-8")) or {})["llm"]
  language = str(profile.get("stt_language", "de")).split("-")[0].lower()
  llm = LlamaLlm(
    args.model or llm_cfg["model_path"],
    n_ctx=int(llm_cfg.get("n_ctx", 3072)),
    n_gpu_layers=args.gpu_layers,
    n_batch=int(llm_cfg.get("n_batch", 128)),
    type_k=llm_cfg.get("type_k", "q4_0"),
    type_v=llm_cfg.get("type_v", "q4_0"),
    flash_attn=bool(llm_cfg.get("flash_attn", True)),
    temperature=float(llm_cfg.get("temperature", 0.8)),
    top_p=float(llm_cfg.get("top_p", 0.9)),
    top_k=int(llm_cfg.get("top_k", 40)),
    presence_penalty=float(llm_cfg.get("presence_penalty", 0.0)),
    frequency_penalty=float(llm_cfg.get("frequency_penalty", 0.0)),
    repeat_penalty=float(llm_cfg.get("repeat_penalty", 1.0)),
    max_tokens=int(llm_cfg.get("max_tokens", 320)),
    system_prompt=str(profile.get("system_prompt", "")),
    language=language,
  )
  if args.memory:
    header = _MEMORY_HEADER_BY_LANG[_lang_key(language)]
    llm.set_memory_block(header + "\n" + "\n".join(f"- {fact}" for fact in args.memory))
  system = llm._frozen_system()
  print(f"# {args.profile}: system prompt {len(system)} characters, {len(llm._llm.tokenize(system.encode()))} tokens")
  llm.warmup()

  lengths: list[int] = []
  first_ms: list[float] = []
  for line in args.say or LINES.get(language, LINES["en"]):
    for _ in range(max(1, args.runs)):
      conversation = Conversation()
      for turn in (part.strip() for part in line.split(" | ")):
        conversation.draft_user = turn
        started = time.monotonic()
        first = None
        reply = ""
        for token in llm.stream_reply(conversation):
          reply += token
          if first is None and re.search(r"[.?!,;:]", reply):
            first = (time.monotonic() - started) * 1000.0  # the first phrase can go to the voice
        spoken = strip_robot_actions(reply).strip()
        tags = " ".join(re.findall(r"<<\w+>>", reply))
        print(f"\nKind:   {turn}\nPuppe:  {spoken}" + (f"   [{tags}]" if tags else ""))
        lengths.append(len(spoken))
        first_ms.append(first if first is not None else (time.monotonic() - started) * 1000.0)
        conversation.commit_draft()
        conversation.add_assistant(reply.strip())
  lengths.sort()
  first_ms.sort()
  print(
    f"\n# {len(lengths)} replies: median {lengths[len(lengths) // 2]} characters, longest {lengths[-1]}; "
    f"first phrase after {first_ms[len(first_ms) // 2]:.0f} ms (median, on this machine)"
  )
  return 0


if __name__ == "__main__":
  sys.exit(main())
