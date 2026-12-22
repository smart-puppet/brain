from __future__ import annotations

import numpy as np
import pytest

from puppet.core.audio.pcm import StreamingSpeechGain, rms_energy
from puppet.stt.parakeet import (
  ParakeetStt,
  STREAMING_CHUNK_MS_TO_ATT_CONTEXT,
  att_context_for_chunk_ms,
  strip_lang_tags,
)


@pytest.mark.parametrize(
  ("chunk_ms", "att_context"),
  sorted(STREAMING_CHUNK_MS_TO_ATT_CONTEXT.items()),
)
def test_att_context_for_chunk_ms(chunk_ms: int, att_context: tuple[int, int]) -> None:
  assert att_context_for_chunk_ms(chunk_ms) == att_context


def test_att_context_for_chunk_ms_rejects_unknown() -> None:
  with pytest.raises(ValueError, match="chunk_ms=99"):
    att_context_for_chunk_ms(99)


def test_strip_lang_tags() -> None:
  text = "Hello world. <en-US> How are you?"
  assert strip_lang_tags(text) == "Hello world. How are you?"
  assert strip_lang_tags(" my partial") == " my partial"


def test_parakeet_stt_applies_and_resets_input_gain() -> None:
  fed_blocks: list[np.ndarray] = []

  class FakeStream:
    def feed(self, pcm: np.ndarray, sr: int) -> tuple[str, bool]:
      del sr
      fed_blocks.append(pcm.copy())
      return ("Hallo", False)

    def finalize(self) -> str:
      return " Elmo"

    def close(self) -> None:
      pass

  class FakeCtx:
    def stream_begin_lang(self, lang: str) -> FakeStream:
      del lang
      return FakeStream()

    def close(self) -> None:
      pass

  stt = ParakeetStt.__new__(ParakeetStt)
  stt._language = "de-DE"
  stt._strip_lang_tags = True
  stt._feed_samples = 1280
  stt._ctx = FakeCtx()
  stt._stream = None
  stt._pending = np.zeros(0, dtype=np.float32)
  stt._input_gain = StreamingSpeechGain(target_rms=0.10, max_gain=4.5, noise_floor_rms=0.006)

  t = np.linspace(0.0, 0.08, 1280, endpoint=False, dtype=np.float32)
  quiet = 0.025 * np.sin(2.0 * np.pi * 300.0 * t)
  seg = stt.feed(quiet, 16000)
  assert seg is not None and seg.text == "Hallo"
  assert len(fed_blocks) == 1
  assert rms_energy(fed_blocks[0]) > rms_energy(quiet) * 2.0

  final = stt.finalize()
  assert final is not None and final.text == "Elmo"
  assert stt._input_gain.gain == 1.0
