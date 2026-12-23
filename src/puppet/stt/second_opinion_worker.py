"""Child process that owns the second-opinion ASR model.

transcribe.cpp ships its own ggml shared libraries under the same SONAMEs as
whisper.cpp's, so loading both in one process would bind one of them to the
other's ggml build. A separate process keeps the two apart and means a crash
here can never take the main pipeline down.

Protocol (stdin/stdout, binary): the parent sends one JSON header line
(``{"n": <samples>, "language": "de"}``) followed by ``n`` float32 samples; the
worker answers with one JSON line (``{"text": ...}`` or ``{"error": ...}``).
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np


def main() -> int:
  model_path, backend = sys.argv[1], sys.argv[2]
  library = sys.argv[3] if len(sys.argv) > 3 else ""
  n_threads = int(sys.argv[4]) if len(sys.argv) > 4 else 0
  if library:
    os.environ["TRANSCRIBE_LIBRARY"] = library
  # Speculative work: use idle cores only, never slow the LLM or TTS of the same turn.
  try:
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
  except (AttributeError, OSError):
    try:
      os.nice(10)
    except OSError:
      pass
  # Native libraries log to fd 1; keep the protocol channel clean.
  proto_fd = os.dup(1)
  os.dup2(2, 1)
  out = os.fdopen(proto_fd, "wb", buffering=0)

  def reply(payload: dict) -> None:
    out.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))

  try:
    import transcribe_cpp  # type: ignore[import-not-found]

    model = transcribe_cpp.Model(model_path, backend=backend)
    session = model.session(n_threads=n_threads)
    session.run(np.zeros(16000, dtype=np.float32))  # warm the graphs
  except Exception as exc:  # noqa: BLE001
    reply({"ready": False, "error": f"{type(exc).__name__}: {exc}"})
    return 1
  reply({"ready": True})

  stdin = sys.stdin.buffer
  while True:
    header = stdin.readline()
    if not header:
      return 0
    try:
      request = json.loads(header)
      n = int(request["n"])
      raw = stdin.read(n * 4)
      if len(raw) != n * 4:
        return 0
      language = request.get("language") or None
      result = session.run(np.frombuffer(raw, dtype=np.float32), language=language)
      reply({"text": str(result.text or "")})
    except Exception as exc:  # noqa: BLE001
      reply({"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
  raise SystemExit(main())
