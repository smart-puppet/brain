"""Whom the puppet answers: the "meant for me" decision, known voices, the HMI switches."""

from __future__ import annotations

import time

import numpy as np
import pytest

from puppet.core.types import PipelineState, TranscriptSegment
from puppet.hearing.addressed import Heard, meant_for_me
from puppet.hearing.settings import normalize_switches, read_switches, write_switches
from puppet.hearing.voiceprint import fbank
from puppet.hearing.voices import KnownVoices, VoiceStore, loudest_part
from puppet.orchestrator.pipeline import Orchestrator
from test_orchestrator import FakeLlm, FakeStt, FakeTts, _base_cfg

HASE = ("Hase",)


def heard(text: str, **kwargs) -> Heard:
  return Heard(text=text, language="de", names=HASE, **kwargs)


# What the robot logged on 31.12. with a television on, and whether it was meant for the puppet
# (judged from the words and from what came before; the robot answered every one of them).
# (text, seconds since its last words or None, it had asked, recogniser sure, rms, for the puppet)
LOGGED = [
  ("Hey!", None, False, False, 0.085, True),
  ("Hallo Hase, wie heißt du?", None, False, True, 0.153, True),
  ("Wie alt bist du?", 9.0, False, True, 0.043, True),
  ("Was ist dein Lieblingsfarbe?", 18.0, False, True, 0.139, True),
  ("Wie heißt du?", 8.0, False, True, 0.071, True),
  ("Hast du einen anderen Namen?", 3.0, False, True, 0.094, True),
  ("Welche Farbe bist du?", 3.0, False, True, 0.070, True),
  ("Wo wohnst du?", 2.0, False, True, 0.053, True),
  ("Danke.", 0.5, False, False, 0.009, False),
  ("Wenn das vorbei ist, könnten wir den nächsten Schritt starten, okay?", 2.0, False, False, 0.014, False),
  ("Kannst du eine Geschichte erzählen?", 5.0, False, False, 0.136, True),
  ("Okay.", 0.5, True, True, 0.003, False),
  ("Ja.", 5.0, False, False, 0.080, True),
  ("Bis dann. Tschüss. Auf dem nächsten.", 20.0, False, False, 0.054, False),
  ("Hier von Ischmüttel, der Analogie-Tümmis.", 1.0, False, False, 0.080, False),
  ("Dann schneide ich das Teil hier auf.", 130.0, False, True, 0.057, False),
  ("Hallo, wie geht es dir?", None, False, True, 0.074, True),
  ("Ja, hallo!", 14.0, False, True, 0.06, True),
]


def _logged(row) -> Heard:
  text, since, asked, sure, rms, _for_me = row
  request = "Geschichte" in text
  return heard(text, since_reply_s=since, asked=asked, sure=sure, rms=rms, request=request)


@pytest.mark.parametrize("row", LOGGED, ids=[row[0][:28] for row in LOGGED])
def test_the_turns_of_the_evening_with_the_television(row) -> None:
  assert meant_for_me(_logged(row))[0] == row[-1], meant_for_me(_logged(row))


def test_what_the_rules_cannot_tell() -> None:
  # Right after the story's "Hat dir die Geschichte gefallen?" the television went on talking:
  # anything is an answer then. Only a voice that is clearly a stranger's gives it away.
  tv = heard("Wir haben hier ein Kino gegessen, oder? Richtig!", since_reply_s=4.0, asked=True, sure=False, rms=0.053)
  assert meant_for_me(tv) == (True, "in conversation")
  assert meant_for_me(Heard(**{**tv.__dict__, "voice": False})) == (False, "a stranger's voice")


def test_stop_and_the_name_always_get_through() -> None:
  assert meant_for_me(heard("Stopp!", request=True, voice=False, rms=0.004))[0]
  assert meant_for_me(heard("Hase, komm her", voice=False, sure=False))[0]
  assert not meant_for_me(heard("Der Osterhase kommt bald", since_reply_s=None))[0]


def test_nobody_has_talked_to_the_puppet_for_a_while() -> None:
  idle = dict(since_reply_s=60.0)
  assert meant_for_me(heard("Ich habe einen Hund gemalt.", **idle)) == (False, "not for me")
  assert meant_for_me(heard("Ich habe einen Hund gemalt.", voice=True, **idle)) == (True, "a known voice")
  assert meant_for_me(heard("Kannst du mir helfen?", **idle))[0]
  # A small child next to the puppet is often out of the camera's view: nobody in the picture refuses nothing.
  assert meant_for_me(heard("Kannst du mir helfen?", person_ahead=False, **idle))[0]
  assert not meant_for_me(heard("Kannst du mir helfen?", sure=False, rms=0.02, **idle))[0]  # guessed words
  assert meant_for_me(heard("Hallo!", person_ahead=False, **idle))[0]


def test_in_a_conversation_nearly_everything_is_an_answer() -> None:
  assert meant_for_me(heard("Ich habe einen Hund gemalt.", since_reply_s=3.0))[0]
  assert meant_for_me(heard("Ein Pferd.", since_reply_s=15.0, asked=True, sure=False, rms=0.05))[0]
  assert not meant_for_me(heard("Ein Pferd.", since_reply_s=15.0, asked=False, rms=0.05))[0]  # too long ago
  assert meant_for_me(heard("und dann sind wir gerutscht", since_reply_s=90.0, continuing=True))[0]


# (language, sentence, answered when nobody has talked to the puppet for a while and it is said next to it)
IDLE = [
  ("fr", "Coucou !", True),
  ("fr", "Tu fais quoi ?", True),
  ("fr", "Comment tu t'appelles ?", True),
  ("fr", "Raconte-moi une histoire.", True),
  ("fr", "Pourquoi le ciel est bleu ?", True),
  ("fr", "Elle est où, maman ?", True),
  ("fr", "Encore une histoire, s'il te plaît.", True),
  ("fr", "Bonne nuit !", True),
  ("fr", "J'ai dessiné un chien.", False),  # a statement out of nowhere: only a known voice or a greeting opens
  ("fr", "Et maintenant, la météo de demain.", False),
  ("fr", "On se retrouve après la pause, ne bougez pas.", False),
  ("fr", "Les voyageurs peuvent parfois faire des économies considérables.", False),
  ("en", "Hello!", True),
  ("en", "Who are you?", True),
  ("en", "What's your name?", True),
  ("en", "Tell me a joke.", True),
  ("en", "Why is the sky blue?", True),
  ("en", "One more story, please.", True),
  ("en", "Let's dance!", True),
  ("en", "I love you.", True),
  ("en", "I painted a dog.", False),
  ("en", "The match ended two to one.", False),
  ("en", "Thank you for watching, see you next week.", False),
  ("en", "If you only go ashore using shipboard excursions you will not need a separate visa.", False),
  ("en", "Do not deface the site by marking or scratching graffiti into structures.", False),
  ("de", "Warum ist der Himmel blau?", True),
  ("de", "Bitte noch eine Geschichte.", True),
  ("de", "Sing ein Lied!", True),
  ("de", "Wie alle Nationalparks erhebt der Park tägliche Eintrittsgebühren.", False),
  ("de", "Die Polizei meldet keine besonderen Vorkommnisse.", False),
]


@pytest.mark.parametrize("language, text, answered", IDLE, ids=[f"{row[0]}: {row[1][:30]}" for row in IDLE])
def test_openings_in_three_languages(language, text, answered) -> None:
  assert meant_for_me(Heard(text, language, since_reply_s=120.0, rms=0.1))[0] == answered


def test_a_question_or_a_command_opens_only_next_to_the_puppet() -> None:
  # People across the room ask each other questions too: "du" / "tu" / "you" is needed from there.
  far = dict(since_reply_s=120.0, rms=0.02)
  assert not meant_for_me(Heard("Why is the sky blue?", "en", **far))[0]
  assert not meant_for_me(Heard("Raconte une histoire.", "fr", **far))[0]
  assert meant_for_me(Heard("Can you tell me a story?", "en", **far))[0]
  assert meant_for_me(Heard("Tu peux me raconter une histoire ?", "fr", **far))[0]
  assert not meant_for_me(Heard("Tu peux me raconter une histoire ?", "fr", since_reply_s=120.0, rms=0.005))[0]  # the television


def test_in_a_conversation_the_language_does_not_matter() -> None:
  assert meant_for_me(Heard("J'ai dessiné un chien.", "fr", since_reply_s=3.0, rms=0.1))[0]
  assert meant_for_me(Heard("I painted a dog.", "en", since_reply_s=3.0, rms=0.1))[0]


# --- the voice model's features -----------------------------------------------------


def test_fbank_has_the_shape_the_models_want() -> None:
  t = np.arange(16000) / 16000.0
  features = fbank(0.1 * np.sin(2 * np.pi * 440 * t).astype(np.float32))
  assert features.shape == (98, 80) and features.dtype == np.float32
  assert 10 < int(features.mean(axis=0).argmax()) < 18  # 440 Hz sits in the low mel bands
  assert fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80)


def test_fbank_matches_kaldi() -> None:
  knf = pytest.importorskip("kaldi_native_fbank")
  rng = np.random.default_rng(0)
  x = (0.1 * np.sin(2 * np.pi * 220 * np.arange(32000) / 16000.0) + 0.02 * rng.normal(size=32000)).astype(np.float32)
  opts = knf.FbankOptions()
  opts.frame_opts.dither = 0
  opts.mel_opts.num_bins = 80
  kaldi = knf.OnlineFbank(opts)
  kaldi.accept_waveform(16000, (x * 32768).tolist())
  kaldi.input_finished()
  reference = np.stack([kaldi.get_frame(i) for i in range(kaldi.num_frames_ready)])
  assert np.abs(reference - fbank(x)).max() < 1e-2


def test_the_loudest_part_is_the_child_not_the_lead_in() -> None:
  audio = np.concatenate([np.full(16000 * 5, 0.005), np.full(16000 * 2, 0.2), np.full(16000 * 3, 0.005)]).astype(np.float32)
  part = loudest_part(audio, 3.0)
  assert part.size == 48000 and float(np.abs(part).mean()) > 0.1
  assert loudest_part(audio[:16000], 3.0).size == 16000


# --- known voices -------------------------------------------------------------------


def _vec(*values: float) -> np.ndarray:
  v = np.array(values, dtype=np.float32)
  return v / np.linalg.norm(v)


ZOE, MAELIE, TV = _vec(1, 0.1, 0), _vec(0.1, 1, 0), _vec(0, 0.1, 1)


def _voices(tmp_path, embed, **kwargs) -> KnownVoices:
  store = VoiceStore(tmp_path / "voices.json")
  return KnownVoices(tmp_path / "none.onnx", store, embed=embed, model_name="test", **kwargs)


def _clip(seconds: float = 2.0) -> np.ndarray:
  return np.full(int(16000 * seconds), 0.1, dtype=np.float32)


def test_known_stranger_and_in_between(tmp_path) -> None:
  now = {"voice": ZOE}
  voices = _voices(tmp_path, lambda samples: now["voice"])
  voices._store.add("zoe", "Zoé", "test", [ZOE, ZOE])
  voices._store.add("maelie", "Maélie", "test", [MAELIE])
  voices.set_enabled(True)
  for voice, known, who in ((ZOE, True, "zoe"), (MAELIE, True, "maelie"), (TV, False, ""), (_vec(1, 0.1, 4), None, "")):
    now["voice"] = voice
    voices.hear(_clip())
    verdict = voices.verdict()
    assert (verdict.known, verdict.who) == (known, who), verdict
  assert voices.verdict().known is None  # asked twice: the second answer is "don't know"
  voices.close()


def test_nobody_enrolled_or_switched_off_never_refuses(tmp_path) -> None:
  voices = _voices(tmp_path, lambda samples: TV)
  voices.set_enabled(True)
  voices.hear(_clip())
  assert voices.verdict().known is None
  voices._store.add("zoe", "Zoé", "test", [ZOE])
  voices._prints = None
  voices.set_enabled(False)
  voices.hear(_clip())
  assert voices.verdict().known is None
  voices.close()


def test_a_slow_model_does_not_hold_the_turn(tmp_path) -> None:
  def slow(samples):
    time.sleep(0.5)
    return ZOE

  voices = _voices(tmp_path, slow, wait_ms=30)
  voices._store.add("zoe", "Zoé", "test", [ZOE])
  voices.set_enabled(True)
  started = time.monotonic()
  voices.hear(_clip())
  assert time.monotonic() - started < 0.02
  assert voices.verdict().known is None
  assert time.monotonic() - started < 0.1
  voices.close()


def test_learning_a_voice_from_the_turns_the_puppet_answers(tmp_path) -> None:
  learned = []
  voices = _voices(tmp_path, lambda samples: ZOE, learn_clips=3)
  voices.on_learned = lambda name, clips: learned.append((name, clips))
  voices.learn("zoe", "Zoé")  # works with the check itself switched off
  assert voices.learning == "Zoé"
  for seconds, rms in ((0.7, 0.1), (2.0, 0.005), (2.0, 0.1), (2.0, 0.1), (2.0, 0.1)):
    voices.hear(_clip(seconds))
    voices.verdict()
    voices.answered(rms)  # a "Ja!" and a quiet sentence (the television) are not learnt from
  assert learned == [("Zoé", 3)] and voices.learning is None
  assert voices.enrolled()["zoe"]["clips"] == 3
  assert VoiceStore(tmp_path / "voices.json").prints("test")["zoe"] @ ZOE > 0.99  # kept across restarts
  assert VoiceStore(tmp_path / "voices.json").prints("another-model") == {}
  assert voices.forget("zoe") and voices.enrolled() == {}
  voices.close()


def test_learning_gives_up_when_the_child_says_too_little(tmp_path) -> None:
  learned = []
  voices = _voices(tmp_path, lambda samples: ZOE, learn_clips=8, learn_timeout_s=0.05)
  voices.on_learned = lambda name, clips: learned.append((name, clips))
  voices.learn("zoe", "Zoé")
  voices.hear(_clip())
  voices.verdict()
  voices.answered(0.1)
  time.sleep(0.08)
  assert voices.learning is None and learned == [("Zoé", 0)] and voices.enrolled() == {}
  voices.close()


# --- the switches -------------------------------------------------------------------


def test_switches_file(tmp_path) -> None:
  assert read_switches(tmp_path) == {"tv_guard": True, "addressed": False, "known_voices": False}
  assert read_switches(tmp_path, {"addressed": True})["addressed"] is True
  _path, written = write_switches(tmp_path, {"known_voices": 1, "tv_guard": False, "junk": 3})
  assert written == {"tv_guard": False, "addressed": False, "known_voices": True}
  assert read_switches(tmp_path, {"addressed": True}) == written  # the file wins over the yaml
  assert normalize_switches({"tv_guard": False}, written)["known_voices"] is True  # a partial update keeps the rest


# --- in the pipeline ----------------------------------------------------------------


class _Stt(FakeStt):
  """Hands out one utterance per finalize, as the whole-utterance recogniser does."""

  last_avg_logprob = -0.2
  last_alternative = ""
  last_rms = 0.1

  def __init__(self) -> None:
    super().__init__()
    self.on_audio = None
    self.said = ""

  def finalize(self):
    if self.on_audio is not None:
      self.on_audio(_clip())
    text, self.said = self.said, ""
    return TranscriptSegment(text=text, is_final=True, end_of_utterance=True) if text else None


def _orch(tmp_path, monkeypatch, **hearing) -> Orchestrator:
  monkeypatch.setenv("PUPPET_CONFIG", str(tmp_path))
  cfg = _base_cfg()
  cfg["stt"]["language"] = "de-DE"
  cfg["language"] = {"active": "de_2", "profiles": {"de_2": {"persona_name": "Hase"}}}
  voices = {"store": str(tmp_path / "voices.json"), "model_path": str(tmp_path / "no-model.onnx")}
  cfg["hearing"] = {"addressed": True, "voices": voices, **hearing}
  orch = Orchestrator(cfg, stt=_Stt(), llm=FakeLlm(), tts=FakeTts())
  orch._set_state(PipelineState.LISTENING)
  return orch


def _say(orch: Orchestrator, text: str):
  orch.stt.said = text
  segment = orch._stt_finalize()
  return segment.text if segment else None


def test_pipeline_answers_the_child_and_not_the_television(tmp_path, monkeypatch) -> None:
  orch = _orch(tmp_path, monkeypatch)
  ignored = []
  orch.bus.on("not_for_me", lambda text, why: ignored.append(why))
  assert _say(orch, "Dann schneide ich das Teil hier auf.") is None
  assert _say(orch, "Hallo Hase!") == "Hallo Hase!"
  assert _say(orch, "Stopp!") == "Stopp!"
  orch._tts_playback_ended_at = time.monotonic() - 2.0  # the puppet has just said something
  orch._utterance_started_at = time.monotonic()
  assert _say(orch, "Dann schneide ich das Papier aus.") == "Dann schneide ich das Papier aus."
  assert ignored == ["not for me"]
  orch.close()


def test_pipeline_with_the_switch_off_takes_everything(tmp_path, monkeypatch) -> None:
  orch = _orch(tmp_path, monkeypatch, addressed=False)
  assert _say(orch, "Dann schneide ich das Teil hier auf.") == "Dann schneide ich das Teil hier auf."
  orch._apply_hearing(normalize_switches({"addressed": True}, orch._hearing))  # from the HMI, live
  assert _say(orch, "Dann schneide ich das Teil hier auf.") is None
  orch.close()


def test_pipeline_the_saved_switches_win_over_the_yaml(tmp_path, monkeypatch) -> None:
  write_switches(tmp_path, {"tv_guard": True, "addressed": False, "known_voices": False})
  orch = _orch(tmp_path, monkeypatch)
  assert orch._hearing["addressed"] is False
  orch.close()


def test_pipeline_known_voices(tmp_path, monkeypatch) -> None:
  orch = _orch(tmp_path, monkeypatch)
  voice = {"now": TV}
  orch._voices._embed = lambda samples: voice["now"]
  orch._voices._model_name = "test"
  orch._voices._store.add("maelie", "Maélie", "test", [MAELIE])
  orch._apply_hearing(normalize_switches({"known_voices": True}, orch._hearing))
  orch._tts_playback_ended_at = time.monotonic() - 2.0
  orch._utterance_started_at = time.monotonic()
  assert _say(orch, "Wir sehen uns nach der Werbung wieder.") is None  # in a conversation, but not her voice
  voice["now"] = MAELIE
  orch._tts_playback_ended_at = float("-inf")
  assert _say(orch, "Ich habe einen Hund gemalt.") == "Ich habe einen Hund gemalt."  # idle, but her voice
  orch.close()


def test_the_television_guard_can_be_switched_while_running(tmp_path, monkeypatch) -> None:
  import puppet.core.audio.vad as vad_module

  class _AlwaysSpeech:
    def __init__(self, path, *, force_cpu: bool = True) -> None:
      pass

    def reset_states(self, batch_size: int = 1) -> None:
      pass

    def predict(self, x, sr) -> float:
      return 0.9

  monkeypatch.setattr(vad_module, "_OnnxSileroModel", _AlwaysSpeech)
  model = tmp_path / "silero.onnx"
  model.write_bytes(b"x")
  vad = vad_module.SileroVad(model, threshold=0.15, near_talker={"enabled": False})
  assert vad.near_talker is False

  def feed(level: float, seconds: float) -> list[str]:
    return [e.kind for _ in range(int(seconds / 0.032)) for e in vad.feed(np.full(512, level, dtype=np.float32))]

  assert feed(0.2, 1.0) == ["start"] and feed(0.006, 3.0) == []  # without the guard the television holds it open
  vad.near_talker = True
  assert feed(0.2, 1.0) == [] and feed(0.006, 3.0) == ["end"]
  vad.near_talker = False
  assert feed(0.006, 1.0) == ["start"]  # the detector itself still hears speech


def test_learn_this_voice_from_the_hmi(tmp_path, monkeypatch) -> None:
  from test_orchestrator import _with_fake_playback

  orch = _with_fake_playback(_orch(tmp_path, monkeypatch))
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  orch._voices._embed = lambda samples: MAELIE
  orch._voices._model_name = "test"
  orch._voices._learn_clips = 3
  orch._on_voice_command({"cmd": "learn", "key": "maelie", "name": "Maélie"})
  assert spoken and "Stimme" in spoken[0]  # the puppet asks the child to talk
  assert orch._voices.learning == "Maélie"
  orch._set_state(PipelineState.LISTENING)
  for text in ("Ich war heute im Kindergarten.", "Wir haben draußen gespielt.", "Und dann gab es Nudeln."):
    assert _say(orch, text) == text  # while learning, what the child says is taken
  deadline = time.monotonic() + 3.0
  while len(spoken) < 2 and time.monotonic() < deadline:
    time.sleep(0.02)
  assert "kenne ich deine Stimme" in spoken[-1]
  assert orch._voices.enrolled()["maelie"]["clips"] == 3
  orch._on_voice_command({"cmd": "forget", "key": "maelie"})
  assert orch._voices.enrolled() == {}
  orch.close()


def test_the_person_of_a_persona() -> None:
  from puppet.hearing.voices import Person, person_of

  assert person_of({"label": "Deutsch · Hase (Maélie)", "memory_namespace": "maelie", "child_age": 4}) == Person("maelie", "Maélie", True)
  assert person_of({"label": "Français · Elmo (Zoé)", "memory_namespace": "zoe", "child_age": 7}).key == "zoe"  # one voice per child
  assert person_of({"label": "English · Marvin (Cedric)", "memory_enabled": False}) == Person("cedric", "Cedric", False)
  assert person_of({"label": "Deutsch · Kace"}) is None and person_of(None) is None


def test_children_are_known_to_the_childrens_personas_a_grown_up_only_to_their_own(tmp_path) -> None:
  from puppet.hearing.voices import Person

  store = VoiceStore(tmp_path / "voices.json")
  store.add("zoe", "Zoé", "test", [ZOE], child=True)
  store.add("maelie", "Maélie", "test", [MAELIE], child=True)
  store.add("cedric", "Cedric", "test", [TV])
  store.add("tine", "Tine", "test", [_vec(1, 1, 1)])
  assert set(store.prints("test", Person("maelie", "Maélie", True))) == {"zoe", "maelie"}  # her sister too
  assert set(store.prints("test", Person("cedric", "Cedric", False))) == {"cedric"}  # not Tine: they talk to each other
  assert set(store.prints("test", None)) == {"zoe", "maelie", "cedric", "tine"}  # a persona for nobody in particular
  assert store.summary()["zoe"]["child"] is True and store.summary()["cedric"]["child"] is False

  # In Hase's persona a parent's voice is no reason to answer, although it is enrolled.
  voices = KnownVoices(tmp_path / "none.onnx", store, embed=lambda samples: TV, model_name="test", listener=Person("maelie", "Maélie", True))
  voices.set_enabled(True)
  voices.hear(_clip())
  assert voices.verdict().known is False
  voices.close()


def test_a_grown_up_learns_a_voice_in_their_own_persona(tmp_path, monkeypatch) -> None:
  from test_orchestrator import _with_fake_playback

  monkeypatch.setenv("PUPPET_CONFIG", str(tmp_path))
  cfg = _base_cfg()
  cfg["stt"]["language"] = "en-US"
  cfg["language"] = {"active": "en_1", "profiles": {"en_1": {"label": "English · Marvin (Cedric)", "persona_name": "Marvin"}}}
  cfg["hearing"] = {
    "addressed": True,
    "known_voices": True,
    "voices": {"store": str(tmp_path / "voices.json"), "model_path": str(tmp_path / "no-model.onnx")},
  }
  orch = _with_fake_playback(Orchestrator(cfg, stt=_Stt(), llm=FakeLlm(), tts=FakeTts()))
  assert orch._voices.enabled is False  # switched on, but there is no model file: it does nothing
  spoken: list[str] = []
  orch._tts_pipeline.submit = spoken.append  # type: ignore[method-assign]
  voice = {"now": ZOE}
  orch._voices._embed = lambda samples: voice["now"]
  orch._voices._model_name = "test"
  orch._voices._learn_clips = 3
  orch._voices.set_enabled(True)
  orch._on_voice_command({"cmd": "learn", "key": "cedric", "name": "Cedric", "child": False})
  orch._set_state(PipelineState.LISTENING)
  for text in ("I have been thinking about the weather.", "It rained the whole day.", "Nothing works in this house."):
    assert _say(orch, text) == text
  deadline = time.monotonic() + 3.0
  while "Now I know your voice!" not in spoken and time.monotonic() < deadline:
    time.sleep(0.02)  # the puppet says so once it is free
  time.sleep(0.05)
  learnt = orch._voices.enrolled()["cedric"]
  assert (learnt["name"], learnt["child"], learnt["clips"]) == ("Cedric", False, 3)
  orch._set_state(PipelineState.LISTENING)
  orch._tts_playback_ended_at = float("-inf")
  assert _say(orch, "I have been thinking about the weather.") == "I have been thinking about the weather."  # his voice opens
  voice["now"] = TV
  assert _say(orch, "Who are you?") is None  # a strange voice, even with a question to "you"
  assert _say(orch, "Marvin, who are you?") == "Marvin, who are you?"  # the name always gets through
  orch.close()


# From a morning of the children playing with the puppet (2.1.): what the recogniser
# was not sure of, and what the puppet therefore did not answer on the first day.
def test_a_command_or_a_question_in_a_conversation_is_taken_as_heard() -> None:
  for text, rms in (("Komm!", 0.025), ("Zeig mal!", 0.026), ("Was ist das?", 0.039), ("Komm rein! Komm rein!", 0.033)):
    assert meant_for_me(heard(text, since_reply_s=3.0, sure=False, rms=rms))[0], text
  # guessed words that ask for nothing are still not answered
  for text in ("Voll, klar, voll, klar.", "Das Haus seid ihr doch fast.", "Okay, Karl, Fragner, Karl, Fragner."):
    assert not meant_for_me(heard(text, since_reply_s=3.0, sure=False, rms=0.05))[0], text


def test_next_to_a_silent_puppet_a_command_counts_without_sure_words() -> None:
  assert meant_for_me(heard("Komm jetzt!", since_reply_s=60.0, sure=False, rms=0.027))[0]
  assert not meant_for_me(heard("Komm jetzt!", since_reply_s=60.0, sure=False, rms=0.015))[0]   # from across the room
  assert not meant_for_me(heard("Mit meinem Leben ist immer noch unfair.", since_reply_s=60.0, sure=False, rms=0.055))[0]


def test_one_sentence_spelt_two_ways_is_not_two_sentences() -> None:
  from puppet.hearing.addressed import differs_much

  assert not differs_much("Ich bin nicht Meili, ich bin Soe!", "Ich bin nicht Miley, ich bin Zoe.")
  assert differs_much("Type mal!", "Zeig mal!")
  assert not differs_much("", "Hallo!")
