from __future__ import annotations

import logging
import os
import re
import threading
import time
from typing import Any

import numpy as np

from puppet.core.audio.capture import (
  AudioCapture,
  AudioPlayback,
)
from puppet.core.audio.buffer import RingBuffer
from puppet.core.audio.pcm import (
  condition_tts_chunk,
  edge_silence_ms,
  prepend_lead_in_silence,
  rms_energy,
)
from puppet.core.audio.vad import VoiceActivityDetector, create_vad
from puppet.core.audio.respeaker import RespeakerDoaMonitor, maybe_reset_respeaker_on_start
from puppet.core.audio.alsa_latency import configure_low_latency_alsa_output, ensure_mic_volume_floor
from puppet.core.config import get_ready_listen_prompt, language_locale
from puppet.core.events import EventBus
from puppet.core.types import Conversation, PipelineState, TranscriptSegment
from puppet.expression import ExpressionDirector, EyeDisplays, create_eye_displays
from puppet.hearing.addressed import Heard, differs_much, meant_for_me
from puppet.hearing.settings import normalize_switches, read_switches
from puppet.hearing.voices import create_known_voices
from puppet.llm.base import LlmBackend
from puppet.llm import create_llm
from puppet.orchestrator.face import (
  doa_estimate,
  person_bearing_deg,
  plan_face_turn,
  search_headings,
)
from puppet.orchestrator.generation import GenerationWorker
from puppet.orchestrator.tts_pipeline import PhraseTtsPipeline
from puppet.orchestrator.turns import looks_incomplete
from puppet.play.dance import (
  button_request,
  create_dancer,
  dance_lines,
  says_it_dances,
  wants_dance,
)
from puppet.play.actions import user_asked_to_stop
from puppet.play.intents import blocked_line, motion_intent, seek_start_line, wants_more
from puppet.play.phrases import play_phrase
from puppet.songs import CLIP_MARK, create_song_library
from puppet.stories import create_story_library, split_sentences
from puppet.tts.exclamations import create_exclamations
from puppet.llm.perf import format_llama_perf, format_llama_perf_cli
from puppet.orchestrator.latency import TurnLatencyTracker, format_turn_latency_line
from puppet.orchestrator.trace import PipelineTracer
from puppet.stt.base import SttBackend
from puppet.stt import create_stt
from puppet.tts.base import TtsBackend
from puppet.tts import create_tts
from puppet.tts.types import MouthEvent, TtsChunk
from puppet.tts.alignments import (
  fallback_fixed_flip_holds_ms,
  holds_ms_to_timeline,
  resolve_mouth_granularity,
  resolve_mouth_mode,
  shift_timeline,
)
from puppet.hardware.mouth import MouthController, create_mouth

logger = logging.getLogger(__name__)

# Speech must pause this long before a barge-in attempt is abandoned.
_BARGE_IN_GAP_S = 0.25


class Orchestrator:
  """Low-latency streaming pipeline: STT partials → gap-triggered LLM → phrase TTS."""

  def __init__(
    self,
    config: dict[str, Any],
    bus: EventBus | None = None,
    *,
    stt: SttBackend | None = None,
    llm: LlmBackend | None = None,
    tts: TtsBackend | None = None,
    vad: VoiceActivityDetector | None = None,
    eyes: EyeDisplays | None = None,
  ) -> None:
    self.config = config
    self.bus = bus or EventBus()
    self._state_lock = threading.RLock()
    self._stt_lock = threading.RLock()
    self.state = PipelineState.IDLE
    llm_cfg = config.get("llm", {}) or {}
    self.conversation = Conversation(
      max_history_messages=int(llm_cfg.get("max_history_messages", 24)),
      history_trim_to=(
        int(llm_cfg["history_trim_to"])
        if llm_cfg.get("history_trim_to") is not None
        else None
      ),
    )

    audio_cfg = config.get("audio", {})
    puppet_cfg = config.get("puppet", {})
    vad_cfg = config.get("vad", {})

    # The eye displays show how far loading is, then what the puppet feels.
    wink_cfg = config.get("wink", {}) or {}
    language_active = str((config.get("language") or {}).get("active") or "en")
    self._eyes = eyes or create_eye_displays(config)
    self._expression = ExpressionDirector(
      self.bus,
      self._eyes,
      language=language_active,
      drowsy_after_s=float(wink_cfg.get("drowsy_after_s", 180.0)),
      asleep_after_s=float(wink_cfg.get("asleep_after_s", 600.0)),
    )
    profile = ((config.get("language") or {}).get("profiles") or {}).get(language_active) or {}
    self._persona_name = str(profile.get("persona_name") or "").strip()

    self._eyes.loading(0.1, "voice")
    self.tts = tts or create_tts(config)
    # Load LLM before STT: parakeet on CUDA leaves too little VRAM for Ternary-Bonsai.
    self._eyes.loading(0.3, "brain")
    self.llm = llm or create_llm(config)
    self._eyes.loading(0.7, "ears")
    self.stt = stt or create_stt(config)
    self._vad = vad or create_vad(config)
    self._eyes.loading(0.9, "sound")

    # Whom to answer: switches from the HMI (television guard, "meant for me", known voices).
    self._hearing_cfg = config.get("hearing", {}) or {}
    self._voices = create_known_voices(config)
    self._voices.on_learned = self._on_voice_learned
    if hasattr(self.stt, "on_audio"):
      self.stt.on_audio = self._voices.hear
    self._utterance_started_at = 0.0
    self._hearing: dict[str, bool] = {}
    self._hearing_link = None
    hearing_defaults = {k: v for k, v in self._hearing_cfg.items() if isinstance(v, bool)}
    hearing_defaults.setdefault("tv_guard", bool(getattr(self._vad, "near_talker", False)))
    self._apply_hearing(
      read_switches(os.environ.get("PUPPET_CONFIG") or os.environ.get("PUPPET_CONFIG_DIR") or "config", hearing_defaults)
    )
    hearing_mqtt = config.get("mqtt", {}) or {}
    if hearing_mqtt and bool(self._hearing_cfg.get("live", True)):
      try:
        from puppet.mqtt.hearing import HearingLink

        self._hearing_link = HearingLink(
          broker=str(hearing_mqtt.get("broker", "127.0.0.1")),
          port=int(hearing_mqtt.get("port", 1883)),
          on_settings=lambda payload: self._apply_hearing(normalize_switches(payload, self._hearing)),
          on_voice=self._on_voice_command,
        )
        self._hearing_link.start()
      except Exception as exc:  # noqa: BLE001
        logger.warning("Listening switches are not live: %s", exc)

    self._memory_store = None
    self._memory_idle_s = float(llm_cfg.get("memory_idle_s", 30.0))
    self._memory_min_turns = max(1, int(llm_cfg.get("memory_min_turns", 2)))
    self._memory_unsaved_turns = 0
    self._last_turn_finished_at = 0.0
    self._memory_thread: threading.Thread | None = None
    self._memory_lock = threading.Lock()
    if bool(llm_cfg.get("memory_enabled", False)):
      from puppet.llm.memory import MemoryStore

      lang_active = str((config.get("language") or {}).get("active") or "en")
      self._memory_store = MemoryStore(
        llm_cfg.get("memory_path") or "brain/memory.json",
        max_facts=int(llm_cfg.get("memory_max_facts", 12)),
        namespace=str(llm_cfg.get("memory_namespace") or "default"),
      )
      set_mem = getattr(self.llm, "set_memory_block", None)
      if callable(set_mem):
        set_mem(self._memory_store.format_block(lang_active))

    self._scene_ingest = None
    self._log_pub = None
    mqtt_cfg = config.get("mqtt", {}) or {}
    if mqtt_cfg:
      try:
        from puppet.mqtt.logpub import MqttLogPublisher

        self._log_pub = MqttLogPublisher(
          broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
          port=int(mqtt_cfg.get("port", 1883)),
          topic=str(mqtt_cfg.get("log_topic", "robot/log/brain")),
          source="brain",
        )
        self._log_pub.start()
      except Exception as exc:  # noqa: BLE001
        logger.warning("MQTT log publisher disabled: %s", exc)
        self._log_pub = None
    if bool(mqtt_cfg.get("vision_enabled", False)):
      try:
        from puppet.mqtt.scene import SceneIngest

        self._scene_ingest = SceneIngest(
          broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
          port=int(mqtt_cfg.get("port", 1883)),
          topic=str(mqtt_cfg.get("scene_topic", "robot/nav/scene")),
          capture_topic=str(mqtt_cfg.get("capture_topic", "robot/nav/capture")),
          min_interval_s=float(mqtt_cfg.get("vision_min_interval_s", 1.0)),
          capture_timeout_s=float(mqtt_cfg.get("capture_timeout_s", 60.0)),
          capture_view=str(mqtt_cfg.get("capture_view", "traverse")),
          name="vision",
        )
        self._scene_ingest.start()
        # capture_before_reply=true captures on the LLM thread before every reply.
        # Otherwise the model uses a cached scene and may emit <<look>> for a fresh one.
        self._capture_every_reply = bool(mqtt_cfg.get("capture_before_reply", False))
      except Exception as exc:  # noqa: BLE001
        logger.warning("Vision MQTT ingest disabled: %s", exc)

    from puppet.mqtt.scene import (
      looks_like_looking_bridge,
      looks_like_vision_dump,
      looks_like_vision_followup,
      needs_vision_capture,
      should_force_object_glimpse,
    )

    self._looks_like_looking_bridge = looks_like_looking_bridge
    self._looks_like_vision_dump = looks_like_vision_dump
    self._looks_like_vision_followup = looks_like_vision_followup
    self._needs_vision_capture = needs_vision_capture
    self._should_force_object_glimpse = should_force_object_glimpse
    if not hasattr(self, "_capture_every_reply"):
      self._capture_every_reply = False

    self._stt_rate = int(audio_cfg.get("sample_rate", 16000))
    self._barge_in = bool(puppet_cfg.get("barge_in_enabled", False))
    self._gate_stt = bool(vad_cfg.get("gate_stt", True))
    self._vad_enabled = bool(vad_cfg.get("enabled", True))
    self._speech_active = False
    pre_roll_ms = int(vad_cfg.get("pre_roll_ms", 400))
    self._stt_pre_roll = RingBuffer(self._stt_rate * pre_roll_ms // 1000)

    self._phrase_delimiters = puppet_cfg.get("phrase_delimiters", ".?!\n,")
    self._min_phrase_chars = int(puppet_cfg.get("min_phrase_chars", 8))
    self._min_first_phrase_chars = int(puppet_cfg.get("min_first_phrase_chars", puppet_cfg.get("min_phrase_chars", 8)))
    self._first_phrase_max_wait_ms = int(puppet_cfg.get("first_phrase_max_wait_ms", 0))
    self._min_user_chars = int(puppet_cfg.get("min_user_chars", 3))
    self._stt_is_streaming = bool(getattr(self.stt, "is_streaming", True))
    self._stt_gap_s = int(puppet_cfg.get("stt_gap_ms", 400)) / 1000.0
    self._stt_tail_s = (
      int(puppet_cfg.get("stt_tail_ms", puppet_cfg.get("stt_gap_ms", 500))) / 1000.0
      if self._stt_is_streaming
      else 0.0
    )
    self._stt_tail_until = 0.0
    self._pending_stt_eou = False
    # A transcript that trails off ("und dann ...") waits this long for the child to go on.
    self._incomplete_hold_s = int(puppet_cfg.get("incomplete_hold_ms", 0)) / 1000.0
    self._incomplete_hold_until = 0.0
    self._incomplete_holds = 0
    # Speech that resumes before the reply is audible belongs to the same turn.
    self._yield_to_continuing_speech_enabled = bool(
      puppet_cfg.get("yield_to_continuing_speech", False)
    )
    self._stories = create_story_library(config)
    self._story_being_told = None
    self._last_reply_was_story = False
    self._songs = create_song_library(config)
    self._exclamations = create_exclamations(config, self.tts.sample_rate())
    self._song_being_sung = None
    self._last_reply_was_song = False
    self._song_barge_in = bool((config.get("songs") or {}).get("barge_in", False))
    self._dancer = None  # built once the drive exists, see _dance_ready
    self._dance_turn = False
    self._last_reply_was_dance = False
    dance_cfg = config.get("dance") or {}
    self._dance_start_delay_s = int(dance_cfg.get("start_delay_ms", 400)) / 1000.0
    self._dance_seconds_without_song = float(dance_cfg.get("seconds_without_song", 8))
    self._dance_with_songs = bool(dance_cfg.get("with_songs", True))
    self._last_roll_intent: str | None = None
    self._last_roll_at = 0.0
    self._story_barge_in_hold_s = (
      int((config.get("stories") or {}).get("barge_in_hold_ms", 1000)) / 1000.0
    )
    self._continuation_yields = 0
    self._continuation_max_wait_s = int(puppet_cfg.get("continuation_max_wait_ms", 6000)) / 1000.0
    self._stt_language = str((config.get("stt", {}) or {}).get("language", "de"))
    self._restart_on_partial = bool(puppet_cfg.get("restart_on_partial", True))
    self._barge_in_cooldown_s = int(puppet_cfg.get("barge_in_cooldown_ms", 2500)) / 1000.0
    self._barge_in_grace_s = int(puppet_cfg.get("barge_in_grace_ms", 1200)) / 1000.0
    self._barge_in_clean_s = int(puppet_cfg.get("barge_in_clean_ms", 500)) / 1000.0
    self._barge_in_clean_rms = float(puppet_cfg.get("barge_in_clean_rms", 0.022))
    self._mic_speech_rms = float(audio_cfg.get("speech_rms_threshold", puppet_cfg.get("barge_in_clean_rms", 0.015)))
    self._last_mic_rms = 0.0
    # VAD input boost for quiet / children's speech, withheld while the robot's own
    # voice (or its room tail) could still be in the mic.
    self._vad_input_gain = float(vad_cfg.get("input_gain", 1.0))
    self._vad_threshold = float(vad_cfg.get("threshold", 0.5))
    self._vad_speaking_threshold = float(vad_cfg.get("speaking_threshold", self._vad_threshold))
    self._vad_boost_holdoff_s = int(vad_cfg.get("input_gain_holdoff_ms", 600)) / 1000.0
    self._tts_playback_ended_at = float("-inf")
    self._vad_stuck_quiet_rms = float(vad_cfg.get("stuck_quiet_rms", 0.005))
    self._vad_stuck_quiet_s = int(vad_cfg.get("stuck_quiet_ms", 0)) / 1000.0
    self._vad_last_loud_at = time.monotonic()
    self._mic_silent_since = 0.0
    self._mic_silent_warned_at = float("-inf")
    tts_cfg_pace = config.get("tts", {}) or {}
    self._tts_sentence_pause_ms = float(tts_cfg_pace.get("sentence_pause_ms", 0))
    self._tts_clause_pause_ms = float(tts_cfg_pace.get("clause_pause_ms", 0))
    self._tts_prev_end = ""
    self._tts_prev_trailing_ms = 0.0
    self._tts_prev_chunk_done_at = 0.0
    self._utterance_peak_rms = 0.0
    self._barge_clean_since = 0.0
    self._echo_quiet_s = int(puppet_cfg.get("echo_quiet_ms", 2000)) / 1000.0
    self._post_reply_echo_s = int(
      puppet_cfg.get("post_reply_echo_ms", min(int(puppet_cfg.get("echo_quiet_ms", 2000)), 800))
    ) / 1000.0
    self._tts_echo_word_overlap = float(puppet_cfg.get("tts_echo_word_overlap", 0.45))
    self._tts_echo_trigram_overlap = float(puppet_cfg.get("tts_echo_trigram_overlap", 0.35))
    self._barge_in_cooldown_until = 0.0
    self._speaking_since = 0.0
    self._playback_started_at = 0.0
    self._await_fresh_speech = False
    self._echo_unlock_after = 0.0
    self._echo_quiet_until = 0.0
    self._await_fresh_since = 0.0
    self._speech_during_guard = False
    fresh_ms = int(puppet_cfg.get("fresh_speech_timeout_ms", 2500))
    # 0 = disabled (ReSpeaker AEC). Otherwise keep a small floor so the gate can expire.
    self._fresh_speech_timeout_s = 0.0 if fresh_ms <= 0 else max(400, fresh_ms) / 1000.0
    self._reply_in_progress = False
    self._play_announce_active = False
    self._respeaker_cfg = audio_cfg.get("respeaker", {}) or {}
    self._trust_aec = bool(self._respeaker_cfg.get("trust_aec", False))
    self._aec_barge_in = bool(self._respeaker_cfg.get("aec_barge_in", False))
    self._aec_barge_in_hold_s = max(
      0, int(self._respeaker_cfg.get("aec_barge_in_hold_ms", 400))
    ) / 1000.0
    self._aec_barge_in_min_rms = float(
      self._respeaker_cfg.get("aec_barge_in_min_rms", 0.015)
    )
    self._aec_barge_in_since = 0.0
    self._aec_barge_in_last_speech = 0.0
    self._barge_in_audio_kept_at = 0.0
    barge_roll_ms = max(
      pre_roll_ms,
      int(max(self._aec_barge_in_hold_s, self._story_barge_in_hold_s) * 1000) + 400,
    )
    self._barge_in_pre_roll = RingBuffer(self._stt_rate * barge_roll_ms // 1000)
    self._pause_tts_on_speech = bool(self._respeaker_cfg.get("pause_tts_on_speech", False))
    # Pause/probe barge-in is for bleed without hardware AEC. With trust_aec,
    # half-duplex is default (aec_barge_in=false) to prevent self-interruptions.
    self._respeaker_interrupt_enabled = bool(
      self._respeaker_cfg.get("interrupt_while_speaking", not self._trust_aec)
    ) and not self._trust_aec
    default_cooldown_ms = 250 if self._trust_aec else 0
    self._post_reply_cooldown_s = max(
      0, int(puppet_cfg.get("post_reply_cooldown_ms", default_cooldown_ms))
    ) / 1000.0
    self._post_reply_cooldown_until = 0.0
    if self._trust_aec:
      self._echo_quiet_s = 0.0
      self._post_reply_echo_s = 0.0
      self._fresh_speech_timeout_s = 0.0
    self._respeaker_interrupt_timeout_s = (
      max(100, int(self._respeaker_cfg.get("interrupt_timeout_ms", 1800))) / 1000.0
    )
    self._respeaker_interrupt_holdoff_s = (
      max(0, int(self._respeaker_cfg.get("interrupt_holdoff_ms", 400))) / 1000.0
    )
    self._respeaker_interrupt_min_chars = int(puppet_cfg.get("interrupt_min_chars", 4))
    self._respeaker_interrupt_active = False
    self._respeaker_interrupt_heard_text = False
    self._respeaker_interrupt_started_at = 0.0
    self._interrupt_holdoff_since = 0.0
    self._current_reply_text = ""

    stt_cfg = config.get("stt", {})
    self._stt_suspend_during_llm = bool(stt_cfg.get("suspend_during_llm", True))
    self._stt_suspended = False
    self._tts_playback_active = False

    mouth_cfg = puppet_cfg.get("mouth", {})
    audio_cfg = config.get("audio", {})
    delay_ms = mouth_cfg.get("playback_delay_ms")
    if delay_ms is None:
      device_frames = int(audio_cfg.get("output_frames_per_buffer", 512))
      write_frames = int(audio_cfg.get("output_write_chunk_frames", 256))
      self._mouth_playback_delay_samples = device_frames + write_frames
    else:
      self._mouth_playback_delay_samples = max(
        0,
        int(self.tts.sample_rate() * int(delay_ms) / 1000),
      )
    mouth_enabled = bool(mouth_cfg.get("enabled", False))
    self._mouth_mode = resolve_mouth_mode(config) if mouth_enabled else "word"
    self._mouth_granularity = resolve_mouth_granularity(config) if mouth_enabled else "word"
    if mouth_enabled and self._mouth_mode == "word":
      delay_ms_effective = int(
        round(self._mouth_playback_delay_samples * 1000 / max(1, self.tts.sample_rate()))
      )
      logger.info(
        "Mouth playback delay: %dms (%d samples) for %s/%s sync",
        delay_ms_effective,
        self._mouth_playback_delay_samples,
        self._mouth_mode,
        self._mouth_granularity,
      )

    self._capture: AudioCapture | None = None
    self._playback: AudioPlayback | None = None
    self._audio_devices_prepared = False
    self._playback_warmed = False
    self._last_stt_at = 0.0
    self._latency = TurnLatencyTracker()
    self._trace = PipelineTracer(self._latency)
    self._tts_logged_current = False
    self._mouth_reply_samples = 0
    self._mouth_sync_active = False
    self._recent_tts_phrases: list[str] = []
    self._spoken_reply_corpus = ""

    self._mouth: MouthController = create_mouth(
      config,
      sample_rate=self.tts.sample_rate(),
    )
    self._respeaker_doa = RespeakerDoaMonitor(config)
    if self._respeaker_doa.enabled:
      logger.info(
        "ReSpeaker DoA tracking enabled (debug=%s)",
        self._respeaker_doa.debug,
      )

    self._drive = None
    rs_cfg = audio_cfg.get("respeaker", {}) or {}
    face_speaker = bool(rs_cfg.get("face_speaker", False))
    if face_speaker:
      try:
        from puppet.mqtt.drive import DriveClient

        self._drive = DriveClient(
          broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
          port=int(mqtt_cfg.get("port", 1883)),
          cmd_topic=str(mqtt_cfg.get("drive_cmd_topic", "robot/drive/cmd")),
          stop_topic=str(mqtt_cfg.get("drive_stop_topic", "robot/drive/stop")),
          front_deg=float(rs_cfg.get("doa_front_deg", 60)),
          deadband_deg=float(rs_cfg.get("doa_deadband_deg", 25)),
          max_turn_deg=float(rs_cfg.get("doa_max_turn_deg", 120)),
          ms_per_deg=float(rs_cfg.get("doa_ms_per_deg", 8)),
          turn_speed=int(rs_cfg.get("doa_turn_speed", 120)),
          ttl_ms=int(rs_cfg.get("doa_turn_ttl_ms", 300)),
          invert=bool(rs_cfg.get("doa_invert", False)),
        )
        self._drive.start()
        logger.info(
          "Face-speaker enabled (front≈%s°, deadband=%s°)",
          rs_cfg.get("doa_front_deg", 60),
          rs_cfg.get("doa_deadband_deg", 25),
        )
      except Exception as exc:  # noqa: BLE001
        logger.warning("Face-speaker drive disabled: %s", exc)
        self._drive = None

    # Voice DoA is only trusted in a front sector; a camera-detected person wins.
    self._face_front_sector_deg = float(rs_cfg.get("doa_front_sector_deg", 110))
    self._face_min_doa_samples = int(rs_cfg.get("doa_min_samples", 2))
    self._face_min_doa_concentration = float(rs_cfg.get("doa_min_concentration", 0.5))
    self._face_vision_max_age_s = float(rs_cfg.get("face_vision_max_age_s", 2.5))
    self._face_vision_timeout_s = float(rs_cfg.get("face_vision_capture_timeout_s", 2.5))
    self._face_vision_deadband_deg = float(rs_cfg.get("face_vision_deadband_deg", 8))
    self._face_camera_hfov_deg = float(
      (config.get("play", {}) or {}).get("follow", {}).get("camera_hfov_deg", 62.0)
    )
    self._face_scene = None
    self._face_glimpse_thread: threading.Thread | None = None
    self._face_search_thread: threading.Thread | None = None
    self._face_search_cancel = threading.Event()
    self._face_moving_until = 0.0
    self._motion_noise_tail_s = int(rs_cfg.get("motion_noise_tail_ms", 400)) / 1000.0
    self._face_search_step_deg = float(rs_cfg.get("face_search_step_deg", 45))
    self._face_search_looks = int(rs_cfg.get("face_search_looks", 0))
    self._face_search_limit_deg = float(rs_cfg.get("face_search_limit_deg", 140))
    self._face_search_return = bool(rs_cfg.get("face_search_return", False))
    if self._drive is not None and bool(rs_cfg.get("face_use_vision", False)) and mqtt_cfg:
      try:
        from puppet.mqtt.scene import SceneIngest

        self._face_scene = SceneIngest(
          broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
          port=int(mqtt_cfg.get("port", 1883)),
          topic=str(mqtt_cfg.get("scene_topic", "robot/nav/scene")),
          capture_topic=str(mqtt_cfg.get("capture_topic", "robot/nav/capture")),
          capture_timeout_s=self._face_vision_timeout_s,
          capture_view="traverse",  # the only eyes view that publishes its detections
          name="face",
        )
        self._face_scene.start()
      except Exception as exc:  # noqa: BLE001
        logger.warning("Face-speaker vision disabled: %s", exc)
        self._face_scene = None

    self._play = None
    self._play_scene = None
    self._join_enabled = False
    self._join_cooldown_s = 20.0
    self._join_sector_deg = 110.0
    self._join_near_m = 1.6
    self._join_last_at = 0.0
    play_cfg = config.get("play", {}) or {}
    if bool(play_cfg.get("enabled", False)):
      try:
        from puppet.mqtt.drive import DriveClient
        from puppet.mqtt.scene import SceneIngest
        from puppet.play.odometry import OdomTracker
        from puppet.play.policy import PlayConfig
        from puppet.play.supervisor import PlaySupervisor

        if self._drive is None:
          self._drive = DriveClient(
            broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
            port=int(mqtt_cfg.get("port", 1883)),
            cmd_topic=str(mqtt_cfg.get("drive_cmd_topic", "robot/drive/cmd")),
            stop_topic=str(mqtt_cfg.get("drive_stop_topic", "robot/drive/stop")),
          )
          self._drive.start()
        play_scene = SceneIngest(
          broker=str(mqtt_cfg.get("broker", "127.0.0.1")),
          port=int(mqtt_cfg.get("port", 1883)),
          topic=str(mqtt_cfg.get("scene_topic", "robot/nav/scene")),
          capture_topic=str(mqtt_cfg.get("capture_topic", "robot/nav/capture")),
          min_interval_s=float(mqtt_cfg.get("vision_min_interval_s", 1.0)),
          capture_timeout_s=float(play_cfg.get("capture_timeout_s", 8.0)),
          capture_view="traverse",
          name="play",
        )
        play_scene.start()
        follow = play_cfg.get("follow", {}) or {}
        from puppet.play.speeds import play_speeds_path, resolve_play_speeds

        config_dir = (
          os.environ.get("PUPPET_CONFIG")
          or os.environ.get("PUPPET_CONFIG_DIR")
          or "config"
        )
        speeds = resolve_play_speeds(follow, config_dir)
        speeds_file = play_speeds_path(config_dir)
        if self._drive is not None:
          self._drive.turn_speed = speeds["follow_turn"]
        self._play_scene = play_scene
        odom_cfg = play_cfg.get("odom", {}) or {}
        odom_tracker = OdomTracker(
          meters_per_count=float(odom_cfg.get("meters_per_count", 0.0000813)),
          wheel_base_m=float(odom_cfg.get("wheel_base_m", 0.116)),
          gyro_deg_per_s_per_lsb=float(odom_cfg.get("gyro_deg_per_s_per_lsb", 0.035)),
          gyro_z_sign=float(odom_cfg.get("gyro_z_sign", 1.0)),
          gyro_deadband_lsb=int(odom_cfg.get("gyro_deadband_lsb", 8)),
          forward_count_sign=float(odom_cfg.get("forward_count_sign", -1.0)),
        )
        from dataclasses import fields as _dc_fields

        from puppet.play.nav import NavConfig

        nav_cfg_in = play_cfg.get("nav", {}) or {}
        nav_known = {f.name for f in _dc_fields(NavConfig)}
        nav_config = NavConfig(**{k: v for k, v in nav_cfg_in.items() if k in nav_known})
        nav_config.meters_per_count = float(odom_cfg.get("meters_per_count", 0.0000813))
        join_cfg = play_cfg.get("join", {}) or {}
        self._join_enabled = bool(join_cfg.get("enabled", False))
        self._join_cooldown_s = float(join_cfg.get("cooldown_s", 20.0))
        self._join_sector_deg = float(join_cfg.get("sector_deg", 110.0))
        self._join_near_m = float(join_cfg.get("near_m", 1.6))
        self._play = PlaySupervisor(
          scene=play_scene,
          drive=self._drive,
          config=PlayConfig(
            follow_stop_m=float(follow.get("stop_m", 1.5)),
            obstacle_m=float(follow.get("obstacle_m", 0.8)),
            sector_block_m=float(follow.get("sector_block_m", 0.7)),
            forward_speed=speeds["forward"],
            forward_dur_ms=int(follow.get("forward_dur_ms", 450)),
            backward_speed=int(follow.get("backward_speed", follow.get("forward_speed", 105))),
            backward_dur_ms=int(follow.get("backward_dur_ms", follow.get("forward_dur_ms", 500))),
            turn_speed=speeds["follow_turn"],
            seek_turn_speed=speeds["seek_turn"],
            turn_dur_ms=int(follow.get("turn_dur_ms", 280)),
            search_turn_dur_ms=int(follow.get("search_turn_dur_ms", 420)),
            search_turn_ticks=int(follow.get("search_turn_ticks", 1)),
            search_forward_ticks=int(follow.get("search_forward_ticks", 12)),
            search_forward_dur_ms=int(follow.get("search_forward_dur_ms", 650)),
            lost_ticks_max=int(follow.get("lost_ticks", 2)),
            found_m=float(follow.get("found_m", 2.0)),
            seek_giveup_ticks=int(follow.get("seek_giveup_ticks", 240)),
            seek_giveup_s=float(follow.get("seek_giveup_s", 180)),
            seek_map=bool(follow.get("seek_map", True)),
            forward_m_per_s=float(follow.get("forward_m_per_s", 0.30)),
            map_res_m=float(follow.get("map_res_m", 0.1)),
            map_size_m=float(follow.get("map_size_m", 12.0)),
            turn_ms_per_deg=int(follow.get("turn_ms_per_deg", 16)),
            search_turn_deg=int(follow.get("search_turn_deg", 40)),
            follow_chase_m=float(follow.get("follow_chase_m", 2.0)),
            seek_strategy=str(follow.get("seek_strategy", "stations")),
            seek_stop_m=float(follow.get("seek_stop_m", 0.9)),
            seek_side_m=float(follow.get("seek_side_m", 0.5)),
            follow_spin_deg=int(follow.get("follow_spin_deg", 360)),
            follow_recover_deg=int(follow.get("follow_recover_deg", 180)),
            seek_scan_deg=int(follow.get("seek_scan_deg", 180)),
            seek_look_deg=int(follow.get("seek_look_deg", 100)),
            seek_face_deg=int(follow.get("seek_face_deg", 45)),
            seek_station_m=float(follow.get("seek_station_m", 1.2)),
            seek_view_m=float(follow.get("seek_view_m", 2.6)),
            seek_open_m=float(follow.get("seek_open_m", 1.4)),
            robot_radius_m=float(follow.get("robot_radius_m", 0.35)),
            seek_clearance_m=float(follow.get("seek_clearance_m", 1.15)),
            camera_hfov_deg=float(follow.get("camera_hfov_deg", 62.0)),
            follow_center_deadband=float(follow.get("follow_center_deadband", 0.18)),
            follow_turn_gain=float(follow.get("follow_turn_gain", 0.85)),
            follow_min_turn_ms=int(follow.get("follow_min_turn_ms", 100)),
            follow_use_doa=bool(follow.get("follow_use_doa", True)),
            alive_jitter=float(follow.get("alive_jitter", 0.25)),
            floor_block_pct=float(follow.get("floor_block_pct", 0.12)),
            unstick_after=int(follow.get("unstick_after", 2)),
            uturn_after=int(follow.get("uturn_after", 3)),
            uturn_ticks=int(follow.get("uturn_ticks", 2)),
            uturn_dur_ms=int(follow.get("uturn_dur_ms", 900)),
            min_pulse_ms=int(follow.get("min_pulse_ms", 320)),
          ),
          allow_motion=bool(play_cfg.get("allow_motion", False)),
          tick_s=float(play_cfg.get("tick_s", 0.15)),
          cmd_topic=str(mqtt_cfg.get("play_cmd_topic", "robot/play/cmd")),
          status_topic=str(mqtt_cfg.get("play_status_topic", "robot/play/status")),
          speeds_topic=str(mqtt_cfg.get("play_speeds_topic", "robot/play/speeds")),
          drive_odo_topic=str(mqtt_cfg.get("drive_odo_topic", "robot/drive/odo")),
          drive_status_topic=str(mqtt_cfg.get("drive_status_topic", "robot/drive/status")),
          odom=odom_tracker,
          odom_period_ms=int(odom_cfg.get("period_ms", 50)),
          busy_fn=self._is_voice_busy,
          heading_fn=self._play_heading_error,
          announce_fn=self._announce_play_event,
          settle_roll_ms=int(play_cfg.get("settle_roll_ms", 450)),
          settle_turn_ms=int(play_cfg.get("settle_turn_ms", 200)),
          navigator=str(play_cfg.get("navigator", "smooth")),
          nav_config=nav_config,
          hold_fn=self._nav_hold,
          stream_hz=float(play_cfg.get("stream_hz", 10.0)),
          scene_latency_ms=int(play_cfg.get("scene_latency_ms", 120)),
        )
        self._play.start()
        logger.info(
          "Play enabled (motion=%s) follow_turn=%s seek_turn=%s forward=%s from %s",
          "on" if play_cfg.get("allow_motion") else "off",
          speeds["follow_turn"],
          speeds["seek_turn"],
          speeds["forward"],
          speeds_file if speeds_file.is_file() else "yaml defaults",
        )
      except Exception as exc:  # noqa: BLE001
        logger.warning("Play supervisor disabled: %s", exc)
        self._play = None
    self._mouth_fallback_flip_ms = int(
      mouth_cfg.get("fallback_flip_ms", mouth_cfg.get("stupid_flip_ms", 200))
    )

    self._tts_pipeline = PhraseTtsPipeline(
      self.tts,
      play_chunk=self._play_tts_chunk,
      on_phrase_begin=self._on_tts_phrase_begin,
      on_phrase_end=self._on_tts_phrase_end,
      clip_source=self._recorded_audio,
    )
    self._vision_lang = language_locale(
      str((config.get("language") or {}).get("active") or "en")
    )
    self._block_vision_tts = False
    self._block_private_tts = False
    self._defer_vision_tts = False
    self._vision_fresh_this_turn = False

    if hasattr(self.llm, "set_vision_hint_fn"):
      self.llm.set_vision_hint_fn(self._llm_body_context)
    if hasattr(self.llm, "set_vision_refresh_fn"):
      self.llm.set_vision_refresh_fn(self._maybe_refresh_vision_before_llm)
    self._worker = GenerationWorker(
      self.llm,
      phrase_delimiters=self._phrase_delimiters,
      min_phrase_chars=self._min_phrase_chars,
      min_first_phrase_chars=self._min_first_phrase_chars,
      first_phrase_max_wait_ms=self._first_phrase_max_wait_ms,
      phrase_playback=self._tts_pipeline,
      phrase_filter=self._allow_tts_phrase,
      phrase_clean=self._clean_tts_phrase,
      defer_tts=lambda: self._defer_vision_tts,
    )

  @staticmethod
  def _normalize_echo_text(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower(), flags=re.UNICODE)

  @staticmethod
  def _echo_words(text: str) -> list[str]:
    return [w for w in re.findall(r"\w+", text.lower()) if len(w) > 1]

  @staticmethod
  def _words_fuzzy_match(a: str, b: str) -> bool:
    if a == b:
      return True
    short, long = (a, b) if len(a) <= len(b) else (b, a)
    return len(short) >= 4 and long.startswith(short)

  def _word_overlap_ratio(self, text: str, phrase: str) -> float:
    needle = self._echo_words(text)
    if not needle:
      return 1.0
    hay = self._echo_words(phrase)
    hits = sum(
      1 for w in needle if any(self._words_fuzzy_match(w, h) for h in hay)
    )
    return hits / len(needle)

  @staticmethod
  def _trigram_overlap(text: str, phrase: str) -> float:
    a = re.sub(r"[\W_]+", "", text.lower(), flags=re.UNICODE)
    b = re.sub(r"[\W_]+", "", phrase.lower(), flags=re.UNICODE)
    if len(a) < 3:
      return 0.0
    grams_a = {a[i : i + 3] for i in range(len(a) - 2)}
    grams_b = {b[i : i + 3] for i in range(len(b) - 2)}
    if not grams_a:
      return 0.0
    return len(grams_a & grams_b) / len(grams_a)

  def _matches_tts_phrase(self, text: str, phrase: str) -> bool:
    needle = self._normalize_echo_text(text)
    hay = self._normalize_echo_text(phrase)
    if not needle:
      return True
    if needle in hay or hay in needle:
      return True
    if self._word_overlap_ratio(text, phrase) >= self._tts_echo_word_overlap:
      return True
    if self._trigram_overlap(text, phrase) >= self._tts_echo_trigram_overlap:
      return True
    return False

  def _text_looks_like_tts_echo(self, text: str) -> bool:
    if self._spoken_reply_corpus and self._matches_tts_phrase(
      text, self._spoken_reply_corpus
    ):
      return True
    for phrase in self._recent_tts_phrases:
      if self._matches_tts_phrase(text, phrase):
        return True
    return False

  def _draft_looks_like_tts_echo(self, draft: str) -> bool:
    if not self._echo_suppresses_stt_draft():
      return False
    return self._text_looks_like_tts_echo(draft)

  def _stt_feed(self, pcm: np.ndarray, sample_rate: int) -> TranscriptSegment | None:
    with self._stt_lock:
      return self.stt.feed(pcm, sample_rate)

  def _stt_finalize(self) -> TranscriptSegment | None:
    with self._stt_lock:
      segment = self.stt.finalize()
    return self._only_if_meant_for_me(segment)

  def _apply_hearing(self, switches: dict[str, bool]) -> None:
    """The listening switches of the HMI (at start from the file, then live)."""
    changed = {k: v for k, v in switches.items() if self._hearing.get(k) != v}
    self._hearing = dict(switches)
    if hasattr(self._vad, "near_talker"):
      self._vad.near_talker = switches["tv_guard"]
    self._voices.set_enabled(switches["known_voices"] and self._voices.available)
    if switches["known_voices"] and not self._voices.available:
      logger.warning("Known voices switched on, but the voice model is missing (see docs/deployment.md)")
    if changed:
      logger.info("Listening: %s", ", ".join(f"{k} {'on' if v else 'off'}" for k, v in switches.items()))

  def _on_voice_command(self, payload: dict[str, Any]) -> None:
    """"Learn this voice" / "forget this voice" from the HMI."""
    command = str(payload.get("cmd", "")).lower()
    key = str(payload.get("key", "")).strip()
    if not key:
      return
    if command == "forget":
      self._voices.forget(key)
    elif command == "learn":
      if not self._voices.available:
        logger.warning("Cannot learn a voice: the voice model is missing")
        return
      self._eyes.icon("mic", 2.0)
      self._announce_play_event("voice_learn")  # asks the child to talk
      self._voices.learn(key, str(payload.get("name") or key), child=bool(payload.get("child", False)))

  def _on_voice_learned(self, name: str, clips: int) -> None:
    self._eyes.icon("check" if clips else "question", 2.0)

    def _say() -> None:
      deadline = time.monotonic() + 20.0
      while (self._reply_in_progress or self._worker.active) and time.monotonic() < deadline:
        time.sleep(0.1)  # let the answer to the child's last sentence finish
      self._announce_play_event("voice_learned" if clips else "voice_failed")

    threading.Thread(target=_say, name="voice-learned", daemon=True).start()

  def _heard(self, text: str, voice: bool | None) -> Heard:
    language = str((self.config.get("stt") or {}).get("language", "de"))
    asked_for = self._as_elmo(text)
    request = (
      user_asked_to_stop(text)
      or motion_intent(asked_for, language) is not None
      or wants_dance(asked_for, language)
      or (self._songs is not None and self._songs.wants_song(asked_for))
      or (self._stories is not None and self._stories.wants_story(asked_for))
    )
    playing = self._play is not None and self._play.mode != "idle"
    ended = self._tts_playback_ended_at
    since = None if ended == float("-inf") else max(0.0, self._utterance_started_at - ended)
    logprob = getattr(self.stt, "last_avg_logprob", None)
    other = str(getattr(self.stt, "last_alternative", "") or "")
    sure = (
      logprob is None or logprob >= float(self._hearing_cfg.get("sure_logprob", -0.8))
    ) and not differs_much(other, text)
    return Heard(
      text=text,
      language=language,
      names=(self._persona_name,) if self._persona_name else (),
      since_reply_s=0.0 if playing or self._voices.learning else since,
      asked=self._spoken_reply_corpus.rstrip(" \"'»“”)").endswith("?"),
      continuing=bool(self.conversation.draft_user.strip()),
      request=bool(request),
      voice=voice,
      person_ahead=(self._face_person_bearing() is not None) if self._face_front_was_seen() else None,
      sure=sure,
      rms=getattr(self.stt, "last_rms", None),
    )

  def _only_if_meant_for_me(self, segment: TranscriptSegment | None) -> TranscriptSegment | None:
    """Drop what was not said to the puppet: a television, adults talking to each other."""
    verdict = self._voices.verdict()  # always collected: the next utterance must not get this one's
    if segment is None or not segment.text.strip():
      return segment
    checking = self._hearing.get("addressed") or self._voices.enabled
    if not checking or self.state != PipelineState.LISTENING or self._respeaker_interrupt_active:
      self._voices.answered(getattr(self.stt, "last_rms", None))
      return segment
    heard = self._heard(segment.text, verdict.known)
    if self._hearing.get("addressed"):
      yes, why = meant_for_me(
        heard,
        engaged_s=float(self._hearing_cfg.get("engaged_s", 10.0)),
        engaged_asked_s=float(self._hearing_cfg.get("engaged_asked_s", 20.0)),
        quiet_rms=float(self._hearing_cfg.get("quiet_rms", 0.012)),
        loud_rms=float(self._hearing_cfg.get("loud_rms", 0.03)),
      )
    else:
      # Only the voices are checked: a clearly strange voice is not answered, unless it calls the puppet.
      stranger = verdict.known is False and not (heard.request or heard.continuing)
      stranger = stranger and not any(n.lower() in segment.text.lower() for n in heard.names)
      yes, why = (not stranger), ("a stranger's voice" if stranger else "voice")
    if not yes:
      logger.info("Not answered (%s): %r", why, segment.text)
      self.bus.emit("not_for_me", text=segment.text, why=why)
      return None
    logger.debug("Meant for me (%s)%s", why, f", voice {verdict.who} {verdict.score:.2f}" if verdict.who else "")
    self._voices.answered(heard.rms)
    return segment

  def _stt_reset(self) -> None:
    with self._stt_lock:
      self.stt.reset()

  def _is_voice_busy(self) -> bool:
    with self._state_lock:
      return (
        self._reply_in_progress
        or self.state != PipelineState.LISTENING
        or self._user_speaking_now()
      )

  def _nav_hold(self) -> str:
    """Why the smooth navigator should stand still right now, or "".

    "listen": somebody is talking; with the motors off the microphone hears
    them properly. "think": speech recognition and the LLM are running and
    want the GPU, so the camera pipeline pauses too. While the puppet itself
    speaks it keeps rolling.
    """
    if self._play_announce_active:
      return "listen"
    if self.state in (PipelineState.THINKING, PipelineState.INTERRUPT_CAPTURE):
      return "think"
    if self._user_speaking_now():
      return "listen"
    return ""

  def _reply_still_active(self) -> bool:
    with self._state_lock:
      return (
        self._reply_in_progress
        or self._worker.active
        or self._tts_pipeline.is_busy()
      )

  def _user_speaking_now(self) -> bool:
    if self._speech_active:
      return True
    if not self._vad_enabled:
      return self._mic_has_speech_energy()
    return self._vad.is_speech

  def _mic_has_speech_energy(self) -> bool:
    return self._last_mic_rms >= self._mic_speech_rms

  def _clear_fresh_speech_gate(self) -> None:
    """Open the mic after post-reply echo guard without clipping an active utterance."""
    with self._state_lock:
      self._await_fresh_speech = False
      self._speech_during_guard = False
      self.conversation.draft_user = ""
      self._latency.clear_speech_window()
      if time.monotonic() >= self._echo_quiet_until:
        self._recent_tts_phrases.clear()
        self._spoken_reply_corpus = ""
    self._stt_reset()

  def _begin_clean_stt_utterance(self) -> None:
    """New user turn: drop TTS leftover in the streaming decoder, keep pre-roll."""
    with self._state_lock:
      self.conversation.draft_user = ""
      self._last_stt_at = 0.0
      self._incomplete_hold_until = 0.0
      self._incomplete_holds = 0
      self._continuation_yields = 0
    self._stt_reset()
    self._flush_stt_pre_roll()

  def _resume_open_listen(
    self,
    *,
    skip_cooldown: bool = False,
    reset_vad: bool = True,
  ) -> None:
    """Reopen the mic after a reply (short acoustic cooldown, clean VAD/STT/pre-roll)."""
    with self._state_lock:
      self._await_fresh_speech = False
      self._speech_during_guard = False
      self._echo_quiet_until = 0.0
      self._echo_unlock_after = 0.0
      self._await_fresh_since = 0.0
      if reset_vad:
        self._speech_active = False
      self.conversation.draft_user = ""
      self._last_stt_at = 0.0
      self._stt_tail_until = 0.0
      self._pending_stt_eou = False
      self._incomplete_hold_until = 0.0
      self._incomplete_holds = 0
      self._continuation_yields = 0
      self._aec_barge_in_since = 0.0
      self._post_reply_cooldown_until = (
        time.monotonic() + self._post_reply_cooldown_s
        if not skip_cooldown and self._post_reply_cooldown_s > 0
        else 0.0
      )
      self._stt_pre_roll.clear()
      self._latency.clear_speech_window()
    if reset_vad:
      self._vad.reset()
    self._stt_reset()

  def _enter_post_reply_listen(self) -> None:
    """After a reply: either open immediately (AEC) or gate bleed (regular mic)."""
    if self._trust_aec or (self._post_reply_echo_s <= 0 and self._echo_quiet_s <= 0):
      self._resume_open_listen()
      return
    with self._state_lock:
      held = self._speech_during_guard or self._user_speaking_now()
      self._mark_echo_risk(duration_s=self._post_reply_echo_s)
      self._await_fresh_speech = True
      self._await_fresh_since = time.monotonic()
      self._echo_unlock_after = time.monotonic() + 0.4
      self.conversation.draft_user = ""
      self._last_stt_at = 0.0
      self._stt_tail_until = 0.0
      if held:
        # Keep overlapping speech (bonjour over "found you") for the next unlock.
        self._speech_during_guard = True
      else:
        self._speech_during_guard = False
        self._stt_pre_roll.clear()
      self._latency.clear_speech_window()
    self._stt_reset()

  def _speak_ready_prompt(self) -> None:
    """Say the localized ready-to-listen line once at streaming startup."""
    text = get_ready_listen_prompt(self.config)
    if not text:
      return
    logger.info("Speaking ready prompt")
    self._reply_in_progress = True
    self._recent_tts_phrases.append(text)
    self._spoken_reply_corpus = text
    self._tts_pipeline.submit(text)
    self._tts_pipeline.wait_done(timeout=12.0)
    if self._tts_pipeline.is_busy():
      logger.warning("Ready prompt still playing after 12s — continuing to listen")
      self._tts_pipeline.stop()
      self._abort_playback()
    else:
      self._drain_playback()
    self._reply_in_progress = False
    self._stop_tts_playback()
    self._set_state(PipelineState.LISTENING)
    self._enter_post_reply_listen()

  def _drain_playback(self) -> None:
    if self._playback is None:
      return
    drain = getattr(self._playback, "drain", None)
    if callable(drain):
      drain()

  def _cancel_reply(self, *, keep_barge_in_audio: bool = False) -> None:
    """Hard-stop LLM + TTS playback and return to open listening."""
    if not self._reply_still_active():
      return
    logger.info("Barge-in — cancelling playback")
    self._reply_in_progress = False
    self._story_interrupted()
    self._abort_playback()
    self._tts_pipeline.stop()
    self._worker.stop()
    self._stop_tts_playback()
    self._unmute_playback()
    self._resume_stt_after_llm()
    self._playback_started_at = 0.0
    self._barge_clean_since = 0.0
    self._aec_barge_in_since = 0.0
    self._set_state(PipelineState.LISTENING)
    if self._trust_aec:
      self._resume_open_listen(
        skip_cooldown=keep_barge_in_audio,
        reset_vad=not keep_barge_in_audio,
      )
      if keep_barge_in_audio and self._barge_in_pre_roll.filled > 0:
        barge_pcm = self._barge_in_pre_roll.read_latest(self._barge_in_pre_roll.filled)
        self._barge_in_pre_roll.clear()
        # The detector reports a new start right after the cancel; that must not
        # throw away the start of the sentence that interrupted.
        self._barge_in_audio_kept_at = time.monotonic()
        segment = self._stt_feed(barge_pcm, self._stt_rate)
        if segment:
          self._on_transcript(segment)
      else:
        self._barge_in_pre_roll.clear()
    else:
      self._barge_in_pre_roll.clear()
      self._enter_post_reply_listen()
      self._vad.reset()
    self._latency.reset()
    self._trace.reset()
    self.bus.emit("playback_cancelled")

  def _pause_reply_for_interrupt_probe(self) -> None:
    if self._respeaker_interrupt_active or not self._reply_still_active():
      return
    self._respeaker_interrupt_active = True
    self._respeaker_interrupt_heard_text = False
    self._respeaker_interrupt_started_at = time.monotonic()
    self._abort_playback()
    self._tts_pipeline.pause()
    self._tts_playback_active = False
    if self.state == PipelineState.SPEAKING:
      self._set_state(PipelineState.THINKING)
    self._interrupt_holdoff_since = 0.0
    self._begin_clean_stt_utterance()
    logger.info("Speech during TTS — paused playback, decoding barge-in")

  def _resume_reply_after_noise_probe(self) -> None:
    if not self._respeaker_interrupt_active:
      return
    self._respeaker_interrupt_active = False
    self._respeaker_interrupt_heard_text = False
    self._respeaker_interrupt_started_at = 0.0
    self._interrupt_holdoff_since = 0.0
    self._tts_pipeline.resume()
    if self._playback is not None:
      self._playback.resume()
    self.conversation.draft_user = ""
    self._stt_reset()
    # TTS bleed is still in the mic; do not immediately pause again.
    self._barge_in_cooldown_until = time.monotonic() + self._barge_in_cooldown_s
    logger.info("Interrupt probe classified as noise — resuming reply playback")

  def _cancel_reply_for_user_interrupt(self) -> None:
    if not self._reply_still_active():
      self._resume_reply_after_noise_probe()
      return
    logger.info("User interruption confirmed — cancelling current generation")
    story = self._story_being_told
    prefix = (
      self._stories.summary(story)  # not the whole text: it would fill the LLM context
      if story is not None and self._stories is not None
      else self._current_reply_text.strip()
    )
    if prefix:
      self.conversation.add_assistant(prefix)
    self._reply_in_progress = False
    self._story_interrupted()
    self._worker.stop()
    self._tts_pipeline.stop()
    self._stop_tts_playback()
    self._unmute_playback()
    self._resume_stt_after_llm()
    self._playback_started_at = 0.0
    self._barge_clean_since = 0.0
    self._respeaker_interrupt_active = False
    self._respeaker_interrupt_heard_text = False
    self._respeaker_interrupt_started_at = 0.0
    self._interrupt_holdoff_since = 0.0
    self._set_state(PipelineState.LISTENING)
    self.bus.emit("playback_cancelled")

  def _set_state(self, state: PipelineState) -> None:
    with self._state_lock:
      prev = self.state
      self.state = state
    if state == PipelineState.LISTENING and prev != PipelineState.LISTENING:
      self._mouth.clear_sync()
      # Keep the startup open pose until after the first reply.
      if prev != PipelineState.IDLE:
        self._mouth.close_for_listen()
    self.bus.emit("state_changed", state=state)

  def _prepare_audio_devices(self) -> None:
    if self._audio_devices_prepared:
      return
    audio_cfg = self.config.get("audio", {})
    device_index = audio_cfg.get("input_device")
    maybe_reset_respeaker_on_start(self.config, device_index=device_index)
    # Pulse opens the ReSpeaker speaker with a 1s ALSA period unless we reload it.
    configure_low_latency_alsa_output(audio_cfg)
    ensure_mic_volume_floor(audio_cfg)
    self._audio_devices_prepared = True

  def _open_capture(self) -> None:
    audio_cfg = self.config.get("audio", {})
    if self._capture is None:
      self._prepare_audio_devices()
      self._capture = AudioCapture(
        sample_rate=self._stt_rate,
        channels=int(audio_cfg.get("channels", 1)),
        input_channel=audio_cfg.get("input_channel"),
        chunk_ms=int(audio_cfg.get("chunk_ms", 20)),
        device_index=audio_cfg.get("input_device"),
      )

  def _open_playback(self) -> None:
    audio_cfg = self.config.get("audio", {})
    if self._playback is None:
      self._prepare_audio_devices()
      self._playback = AudioPlayback(
        sample_rate=self.tts.sample_rate(),
        channels=int(audio_cfg.get("output_channels", 1)),
        device_index=audio_cfg.get("output_device"),
        device_rate=audio_cfg.get("output_rate"),
        frames_per_buffer=int(audio_cfg.get("output_frames_per_buffer", 512)),
        write_chunk_frames=int(audio_cfg.get("output_write_chunk_frames", 256)),
        target_latency_ms=audio_cfg.get("output_target_latency_ms"),
        on_samples_committed=self._pump_mouth_timeline,
      )

  def _pump_mouth_timeline(self) -> None:
    if self._playback is not None:
      self._mouth.pump_timeline(self._playback)

  def _open_audio(self) -> None:
    self._open_capture()
    self._open_playback()

  def _warmup_playback(self) -> None:
    if self._playback is None or self._playback_warmed:
      return
    audio_cfg = self.config.get("audio", {})
    silence_ms = int(audio_cfg.get("playback_warmup_ms", 150))
    self._playback.warmup(silence_ms=silence_ms)
    self._playback_warmed = True

  def _abort_playback(self) -> None:
    if self._playback is not None:
      self._playback.abort()

  def _unmute_playback(self) -> None:
    """Clear barge-in mute so the next reply can actually play."""
    self._tts_pipeline.resume()
    if self._playback is not None:
      self._playback.resume()

  def _stop_tts_playback(self) -> None:
    if self._tts_playback_active:
      self._tts_playback_ended_at = time.monotonic()
    self._tts_playback_active = False
    self._mouth_sync_active = False
    self._mouth.clear_sync()

  def _flush_stt_pre_roll(self) -> None:
    """Feed buffered pre-speech audio to STT so the decoder sees the onset."""
    if self._stt_pre_roll.filled == 0:
      return
    pre = self._stt_pre_roll.read_latest(self._stt_pre_roll.filled)
    self._stt_pre_roll.clear()
    segment = self._stt_feed(pre, self._stt_rate)
    if segment:
      self._on_transcript(segment)

  def _process_mic_chunk(self, mic: np.ndarray, sample_rate: int) -> TranscriptSegment | None:
    return self._stt_feed(mic, sample_rate)

  def _generation_active(self) -> bool:
    return self._worker.active or self.state in (PipelineState.THINKING, PipelineState.SPEAKING)

  def _barge_in_grace_active(self) -> bool:
    """Reply-level grace from first TTS playback (covers inter-phrase gaps)."""
    if not self._reply_still_active() or self._playback_started_at <= 0:
      return False
    return time.monotonic() - self._playback_started_at < self._barge_in_grace_s

  def _barge_in_allowed(self) -> bool:
    if self._play_announce_active:
      return False
    if time.monotonic() < self._barge_in_cooldown_until:
      return False
    if self._barge_in_grace_active():
      return False
    if self._chassis_moving():
      return False  # motor noise must not cancel the reply
    if self._song_being_sung is not None and not self._song_barge_in:
      return False  # singing along is not an interruption
    return True

  def _looks_like_barge_in(self, mic: np.ndarray) -> bool:
    """Detect user speech over playback without running STT."""
    threshold = self._barge_in_clean_rms
    mic_rms = rms_energy(mic)

    if self._tts_playback_active:
      return mic_rms >= threshold

    if self._reply_still_active():
      if self._user_speaking_now() and mic_rms >= threshold:
        return True
      return False

    if self.state == PipelineState.THINKING:
      vad_speech = self._vad_enabled and (self._speech_active or self._vad.is_speech)
      if vad_speech and mic_rms >= threshold * 0.5:
        return True
      return mic_rms >= threshold

    return mic_rms >= threshold

  def _tick_aec_barge_in(self, mic: np.ndarray) -> bool:
    """Cancel an active AEC reply only after sustained user speech (e.g. interrupting a story)."""
    if (
      not self._trust_aec
      or not self._aec_barge_in
      or not self._tts_playback_active
      or not self._reply_still_active()
      or self._play_announce_active
      or not self._barge_in_allowed()
    ):
      if self._aec_barge_in_since > 0:
        self._aec_barge_in_since = 0.0
        self._barge_in_pre_roll.clear()
      return False

    speaking = self._user_speaking_now() and self._last_mic_rms >= self._aec_barge_in_min_rms
    now = time.monotonic()
    if not speaking:
      # The gaps between syllables do not end the interruption.
      if self._aec_barge_in_since > 0:
        if now - self._aec_barge_in_last_speech <= _BARGE_IN_GAP_S:
          self._barge_in_pre_roll.write(mic)
        else:
          self._aec_barge_in_since = 0.0
          self._barge_in_pre_roll.clear()
      return False

    self._barge_in_pre_roll.write(mic)
    self._aec_barge_in_last_speech = now
    if self._aec_barge_in_since <= 0:
      self._aec_barge_in_since = now
      if self._aec_barge_in_hold_s > 0:
        return False
    held_s = now - self._aec_barge_in_since
    # A story is not stopped by a giggle or a short comment.
    hold_s = (
      max(self._aec_barge_in_hold_s, self._story_barge_in_hold_s)
      if self._story_being_told is not None
      else self._aec_barge_in_hold_s
    )
    if held_s < hold_s:
      return False

    logger.info(
      "Sustained speech during TTS (AEC, %.0fms, rms=%.3f) — cancelling reply",
      held_s * 1000.0,
      self._last_mic_rms,
    )
    self._barge_in_cooldown_until = now + self._barge_in_cooldown_s
    self._cancel_reply(keep_barge_in_audio=True)
    return True

  def _tick_barge_in_cancel(self, mic: np.ndarray) -> bool:
    """Cancel playback when sustained user speech is seen on the mic."""
    if not self._barge_in or not self._reply_still_active():
      self._barge_clean_since = 0.0
      return False
    if self.state not in (PipelineState.SPEAKING, PipelineState.THINKING):
      self._barge_clean_since = 0.0
      return False
    if not self._barge_in_allowed():
      self._barge_clean_since = 0.0
      return False

    if not self._looks_like_barge_in(mic):
      self._barge_clean_since = 0.0
      return False

    now = time.monotonic()
    if self._barge_clean_since <= 0:
      self._barge_clean_since = now
      return False
    if now - self._barge_clean_since < self._barge_in_clean_s:
      return False

    self._barge_clean_since = 0.0
    self._barge_in_cooldown_until = now + self._barge_in_cooldown_s
    self._cancel_reply()
    return True

  def _mark_echo_risk(self, duration_s: float | None = None) -> None:
    quiet_s = self._echo_quiet_s if duration_s is None else duration_s
    until = time.monotonic() + quiet_s
    if until > self._echo_quiet_until:
      self._echo_quiet_until = until

  def _echo_suppresses_stt_draft(self) -> bool:
    if self.state != PipelineState.LISTENING:
      return False
    if self._await_fresh_speech:
      return True
    if self._tts_playback_active:
      return True
    return time.monotonic() < self._echo_quiet_until

  def _unlock_fresh_speech(self) -> None:
    """Resume STT after post-reply echo guard once VAD sees new speech."""
    if self._trust_aec:
      if self._await_fresh_speech:
        self._resume_open_listen()
      return
    if not self._await_fresh_speech or self.state != PipelineState.LISTENING:
      return
    if self._tts_playback_active:
      return
    now = time.monotonic()
    if now < self._echo_unlock_after:
      return
    timed_out = (
      self._fresh_speech_timeout_s > 0
      and self._await_fresh_since > 0
      and now - self._await_fresh_since > self._fresh_speech_timeout_s
    )
    speaking = self._user_speaking_now()
    heard = self._speech_during_guard or speaking
    if not self._vad_enabled:
      if not heard and now < self._echo_quiet_until and not timed_out:
        return
      self._clear_fresh_speech_gate()
      if speaking:
        self._flush_stt_pre_roll()
      return
    if heard:
      self._clear_fresh_speech_gate()
      if speaking:
        self._flush_stt_pre_roll()
      logger.info("Listening again — speak your request")
      return
    if not timed_out:
      return
    self._clear_fresh_speech_gate()
    logger.warning("Fresh-speech wait timed out — resuming capture")

  def _in_post_reply_cooldown(self) -> bool:
    return self._post_reply_cooldown_until > 0 and time.monotonic() < self._post_reply_cooldown_until

  def _handle_vad_events(self, mic: np.ndarray) -> bool:
    if hasattr(self._vad, "input_gain") and (
      self._vad_input_gain != 1.0 or self._vad_speaking_threshold != self._vad_threshold
    ):
      # While Elmo is audible the detector is plain and stricter: only a real
      # interruption should register, not the residue of his own voice.
      own_voice = (
        self._tts_playback_active
        or time.monotonic() - self._tts_playback_ended_at < self._vad_boost_holdoff_s
        or self._chassis_moving()  # the motors are as loud in the mic as a voice
      )
      self._vad.input_gain = 1.0 if own_voice else self._vad_input_gain
      self._vad.threshold = self._vad_speaking_threshold if own_voice else self._vad_threshold
      self._vad.energy_assist = not own_voice
    events = self._vad.feed(mic)
    for event in events:
      logger.debug("VAD speech %s (prob=%.2f)", event.kind, self._vad.last_prob)
      if event.kind == "start":
        self._speech_active = True
        self._utterance_peak_rms = max(self._utterance_peak_rms, self._last_mic_rms)
        self._respeaker_doa.clear_utterance()
        if (
          self._await_fresh_speech
          or self._tts_playback_active
          or self._reply_still_active()
        ):
          self._speech_during_guard = True
        if (
          self.state in (PipelineState.THINKING, PipelineState.SPEAKING)
          and self._yield_to_continuing_speech()
        ):
          self._flush_stt_pre_roll()
          self.bus.emit("vad_start")
          continue
        if self.state == PipelineState.LISTENING:
          if self._in_post_reply_cooldown():
            continue
          if self._await_fresh_speech:
            if self._tts_playback_active or time.monotonic() < self._echo_unlock_after:
              continue
            self._clear_fresh_speech_gate()
          now = time.monotonic()
          interrupting = now - self._barge_in_audio_kept_at < 1.0
          self._barge_in_audio_kept_at = 0.0
          continuing_turn = (
            interrupting
            or self._stt_tail_until > 0
            or (
              bool(self.conversation.draft_user.strip())
              and self._last_stt_at > 0
              and (
                now - self._last_stt_at < max(self._stt_tail_s, self._stt_gap_s) + 0.5
                or now < self._incomplete_hold_until
              )
            )
          )
          if continuing_turn:
            # Child paused briefly mid-sentence: keep accumulating into the live draft.
            self._stt_tail_until = 0.0
            self._pending_stt_eou = False
            self._incomplete_hold_until = 0.0
            # The words spoken before the VAD re-triggered are only in the pre-roll.
            self._flush_stt_pre_roll()
          else:
            # New user turn only — do not reset during THINKING/SPEAKING (echo triggers VAD).
            self._latency.reset()
            self._trace.reset()
            self._begin_clean_stt_utterance()
            self._utterance_started_at = now
            self._request_face_glimpse()
        if self.state != PipelineState.LISTENING and (
          self._respeaker_interrupt_active or self.state == PipelineState.THINKING
        ):
          self._flush_stt_pre_roll()
        self.bus.emit("vad_start")
      elif event.kind == "end":
        self._on_vad_end()

    self._close_vad_held_open_by_noise()
    return False

  def _on_vad_end(self) -> None:
    self._speech_active = False
    if self.state == PipelineState.LISTENING and not self._in_post_reply_cooldown():
      self._stt_tail_until = time.monotonic() + self._stt_tail_s
      self._latency.mark_vad_end()
    self.bus.emit("vad_end")

  def _close_vad_held_open_by_noise(self) -> None:
    """End the utterance when the detector stays open but the mic has gone quiet.

    Whole-utterance STT only transcribes once the VAD closes, so a detector kept
    open by steady noise (fan, TV murmur) would leave the robot deaf.
    """
    if self._vad_stuck_quiet_s <= 0 or not self._vad_enabled:
      return
    now = time.monotonic()
    if not self._speech_active or self._last_mic_rms >= self._vad_stuck_quiet_rms:
      self._vad_last_loud_at = now
      return
    if self.state != PipelineState.LISTENING or now - self._vad_last_loud_at < self._vad_stuck_quiet_s:
      return
    logger.info(
      "VAD still open after %.1fs of quiet mic (rms < %.3f) — closing the utterance",
      now - self._vad_last_loud_at,
      self._vad_stuck_quiet_rms,
    )
    self._vad_last_loud_at = now
    self._vad.reset()
    self._on_vad_end()

  def _should_feed_stt(self) -> bool:
    if self._respeaker_interrupt_active:
      return True
    if self._await_fresh_speech:
      return False
    # Never transcribe during playback unless we have paused for a barge-in probe.
    if self.state == PipelineState.SPEAKING:
      return False
    if self.state == PipelineState.LISTENING and (
      self._echo_suppresses_stt_draft() or self._in_post_reply_cooldown()
    ):
      return False
    if not self._gate_stt:
      return True
    if self._stt_tail_until and time.monotonic() < self._stt_tail_until:
      return True
    # Silero only — XVF3800 firmware speech bit is too noisy for STT gating.
    return self._speech_active or self._vad.is_speech

  def _maybe_confirm_user_interrupt(self, text: str) -> bool:
    """True if STT during a reply is the child, not Piper echoing into the mic."""
    if not self._respeaker_interrupt_enabled or not self._reply_still_active():
      return False
    if not text.strip():
      return False
    if self._text_looks_like_tts_echo(text):
      logger.debug("Ignoring interrupt STT that matches TTS: %r", text)
      return False
    draft = self.conversation.draft_user.strip()
    if self._text_looks_like_tts_echo(draft):
      logger.debug("Ignoring interrupt draft that matches TTS: %r", draft)
      return False
    if len(draft) < self._respeaker_interrupt_min_chars:
      return False
    self._cancel_reply_for_user_interrupt()
    return True

  def _on_stt_partial(self, text: str) -> None:
    if self._echo_suppresses_stt_draft():
      return

    if self._respeaker_interrupt_enabled and self._reply_still_active() and text.strip():
      if self._text_looks_like_tts_echo(text):
        logger.debug("Ignoring interrupt STT that matches TTS: %r", text)
        return

    if text.strip():
      self._latency.mark_stt_partial()
    draft = self.conversation.draft_user
    if not self._stt_is_streaming and draft and not draft[-1].isspace() and not text[:1].isspace():
      # Whole-utterance STT returns bare text; streaming tokens carry their own spaces.
      text = f" {text}"
    self.conversation.append_draft(text)
    self._last_stt_at = time.monotonic()
    self._trace.stt_partial(text, self.conversation.draft_user)
    self.bus.emit("transcript_partial", text=text, draft=self.conversation.draft_user)

    if self._maybe_confirm_user_interrupt(text):
      return
    if self._respeaker_interrupt_active and text.strip():
      self._respeaker_interrupt_heard_text = True
      return
    if self._respeaker_interrupt_enabled and self._reply_still_active():
      return

    if self._restart_on_partial and self._generation_active():
      if self.state == PipelineState.SPEAKING:
        return
      logger.info("STT still updating draft — restarting LLM")
      self._restart_generation()

  def _user_speaking(self) -> bool:
    if self._speech_active:
      return True
    if not self._vad_enabled:
      return self._mic_has_speech_energy()
    return self._vad.is_speech

  def _stt_tail_blocking(self) -> bool:
    """True while post-VAD tail audio is still being fed to STT."""
    return self._stt_tail_until > 0 and time.monotonic() < self._stt_tail_until

  def _can_start_generation(self) -> bool:
    draft = self.conversation.draft_user.strip()
    if len(draft) < self._min_user_chars:
      return False
    if self._draft_looks_like_tts_echo(draft):
      logger.info("Ignoring STT draft that matches recent TTS: %r", draft)
      self.conversation.draft_user = ""
      self._last_stt_at = 0.0
      self._stt_reset()
      return False
    if time.monotonic() < self._incomplete_hold_until:
      return False
    if self._user_speaking():
      # Streaming STT going quiet means the VAD is stuck on noise. Whole-utterance
      # STT is always quiet until the VAD closes, so only a very long open VAD counts.
      quiet_s = max(self._stt_gap_s, self._stt_tail_s, 0.8) if self._stt_is_streaming else 12.0
      if self._continuation_yields > 0:
        # Already put a reply on hold for this speech (a TV keeps talking): bounded wait.
        quiet_s = min(quiet_s, self._continuation_max_wait_s)
      if self._last_stt_at <= 0 or time.monotonic() - self._last_stt_at < quiet_s:
        return False
    return True

  def _on_stt_eou(self) -> None:
    if self._await_fresh_speech or self._echo_suppresses_stt_draft():
      return
    if self._stt_tail_blocking():
      self._pending_stt_eou = True
      return
    if self._can_start_generation():
      self._start_generation()

  def _yield_to_continuing_speech(self) -> bool:
    """The child went on talking before the reply became audible: wait for the rest.

    The VAD closes a turn after a short silence, which is shorter than many of a
    child's mid-sentence pauses. Nothing has been said yet, so the reply is
    dropped, the draft is kept and the next transcript is appended to it.
    """
    blockers = {
      "disabled": not self._yield_to_continuing_speech_enabled,
      "streaming_stt": self._stt_is_streaming,
      # SPEAKING starts at the first LLM token; what matters is whether any audio went out.
      "reply_audible": self._tts_playback_active or self._playback_started_at > 0,
      "barge_in_probe": self._respeaker_interrupt_active,
      "no_reply": not self._reply_in_progress,
      "announce": self._play_announce_active,
      "yield_cap": self._continuation_yields >= 2,
      "no_draft": not self.conversation.draft_user.strip(),
      # Turning toward the speaker is loud: that is not the child talking on.
      "moving": self._chassis_moving(),
    }
    if any(blockers.values()):
      logger.debug(
        "Speech during reply not treated as continuation: %s",
        ",".join(name for name, hit in blockers.items() if hit),
      )
      return False
    self._continuation_yields += 1
    logger.info("Speech resumed before the reply started — waiting for the rest of the sentence")
    self._reply_in_progress = False
    self._worker.stop()
    self._tts_pipeline.stop()
    self._stop_tts_playback()
    self._unmute_playback()
    self._resume_stt_after_llm()
    self._current_reply_text = ""
    self._incomplete_hold_until = 0.0
    self._stt_tail_until = 0.0
    self._last_stt_at = time.monotonic()
    self._set_state(PipelineState.LISTENING)
    return True

  def _hold_incomplete_utterance(self, text: str) -> bool:
    """Give a child who trailed off a moment to finish before answering."""
    if self._incomplete_hold_s <= 0 or self.state != PipelineState.LISTENING:
      return False
    if self._incomplete_holds >= 2 or not looks_incomplete(text, self._stt_language):
      return False
    self._incomplete_holds += 1
    self._incomplete_hold_until = time.monotonic() + self._incomplete_hold_s
    logger.info("Utterance trails off (%r) — waiting %.1fs for the rest", text, self._incomplete_hold_s)
    return True

  def _on_transcript(self, segment: TranscriptSegment) -> None:
    if segment.text:
      self._on_stt_partial(segment.text)
    if segment.end_of_utterance:
      if segment.text and self._hold_incomplete_utterance(segment.text):
        return
      self._on_stt_eou()

  def _tick_stt_tail(self) -> None:
    if self._stt_tail_until <= 0:
      return
    if time.monotonic() < self._stt_tail_until:
      return
    self._stt_tail_until = 0.0
    # Do not tear down the STT stream mid-reply; barge-in still needs it.
    if self._generation_active():
      return
    final = self._stt_finalize()
    if final and final.text:
      self._on_transcript(final)
    elif final and final.end_of_utterance:
      self._on_stt_eou()
    if self._pending_stt_eou:
      self._pending_stt_eou = False
      self._on_stt_eou()
    elif (
      self.state == PipelineState.LISTENING
      and not self._generation_active()
      and not self._await_fresh_speech
      and not self._echo_suppresses_stt_draft()
      and not self._in_post_reply_cooldown()
      and not self._user_speaking()
      and self._can_start_generation()
    ):
      # Stream is already finalized; start LLM immediately without extra stt_gap_s wait.
      self._start_generation()
    else:
      if (
        self.state == PipelineState.LISTENING
        and not self.conversation.draft_user.strip()
        and self._utterance_peak_rms > 0.0
      ):
        logger.debug("VAD utterance yielded empty STT (peak_rms=%.4f)", self._utterance_peak_rms)
      self._tick_gap()
    self._utterance_peak_rms = 0.0

  def _tick_gap(self) -> None:
    if self.state != PipelineState.LISTENING:
      return
    if self._await_fresh_speech or self._echo_suppresses_stt_draft() or self._in_post_reply_cooldown():
      return
    if self._stt_tail_until > 0:
      return
    if self._generation_active():
      return
    if not self._can_start_generation():
      return
    if self._last_stt_at <= 0:
      return
    if time.monotonic() - self._last_stt_at < self._stt_gap_s:
      return
    if self._user_speaking():
      logger.info("STT quiet while VAD still open — starting reply")
    final = self._stt_finalize()
    if final and final.text:
      self._on_stt_partial(final.text)
    if self._can_start_generation():
      self._start_generation()

  def _suspend_stt_for_llm(self) -> None:
    # Barge-in uses Silero + a paused STT probe; keep weights loaded.
    if self._respeaker_interrupt_enabled:
      return
    if not self._stt_suspend_during_llm or self._stt_suspended:
      return
    suspend = getattr(self.stt, "suspend", None)
    if suspend is None:
      return
    with self._stt_lock:
      suspend()
    self._stt_suspended = True

  def _resume_stt_after_llm(self) -> None:
    if not self._stt_suspended:
      return
    resume = getattr(self.stt, "resume", None)
    if resume is not None:
      with self._stt_lock:
        resume()
    self._stt_suspended = False

  def _start_generation(self) -> None:
    if self._await_fresh_speech:
      return
    if not self._can_start_generation():
      return
    # Trailing-audio feed after VAD end is only needed until generation starts.
    self._stt_tail_until = 0.0
    self._incomplete_hold_until = 0.0
    self._incomplete_holds = 0
    self._tts_prev_end = ""
    self._recent_tts_phrases.clear()
    self._spoken_reply_corpus = ""
    self._current_reply_text = ""
    self._block_vision_tts = False
    self._block_private_tts = False
    self._bridge_phrase_spoken = False
    prompt = self.conversation.draft_user.strip()
    # See-questions capture before reply when CameraJSON is missing; otherwise
    # Gemma <<look>> / "I am looking" still drives a fresh look after the reply.
    self._defer_vision_tts = False
    self._vision_fresh_this_turn = False
    self._unmute_playback()
    self._reply_in_progress = True
    self._suspend_stt_for_llm()
    self._trace.llm_prompt(prompt)
    self._latency.mark_generation_start()
    self._set_state(PipelineState.THINKING)
    self._speaking_since = 0.0
    self._playback_started_at = 0.0

    # Stop is safety: idle immediately if already rolling. Do not wait for <<stop>>
    # or turn toward the voice first.
    from puppet.play.actions import user_asked_to_stop

    if (
      self._play is not None
      and self._play.mode != "idle"
      and user_asked_to_stop(prompt)
    ):
      logger.info("Play → idle (user asked to stop)")
      self._play.set_mode("idle")
    elif self._play is not None and self._play.mode != "idle":
      # The play supervisor has the wheels (and uses the voice direction to
      # search); a second turn toward the speaker fights it.
      logger.debug("Face skip: %s mode is driving", self._play.mode)
    elif self._face_search_running() and user_asked_to_stop(prompt):
      self._cancel_face_search("asked to stop")
      if self._drive is not None:
        self._drive.idle()
    elif self._dancer is not None and self._dancer.active:
      # Dancing without a song goes on after the spoken line: any word ends it.
      logger.info("Dance stopped: the child is talking")
      self._dancer.stop()
    else:
      self._maybe_face_speaker()
    self._prepare_llm_scene_cache()
    if self._user_asked_to_see(prompt) and not self._have_fresh_look_scene():
      self._defer_vision_tts = True
      logger.info("See-question with no fresh CameraJSON — capture before reply")

    self._story_being_told = None
    self._song_being_sung = None
    self._dance_turn = False
    prompt = self._as_elmo(prompt)  # the request patterns below know the puppet as "Elmo"
    previous_reply = self._last_assistant_text()
    scripted: str | list[str] | None = None
    language = str((self.config.get("stt") or {}).get("language", "de"))
    intent = None
    if self._play is not None and self._play.allow_motion:
      intent = motion_intent(prompt, language)
      if intent is None:
        # Two recognisers disagreed and the second was taken: if only the first
        # one heard a request to move, it was a request to move.
        heard_also = str(getattr(self.stt, "last_alternative", "") or "")
        intent = motion_intent(heard_also, language) if heard_also else None
        if intent is not None:
          logger.info("Motion request heard by the first recogniser: %r", heard_also)
      if intent in ("follow", "seek") and self._play.mode == intent:
        intent = None  # already doing it: let the puppet just answer
      if (
        intent is None
        and self._last_roll_intent is not None
        and time.monotonic() - self._last_roll_at < 30.0
        and wants_more(prompt, language)
      ):
        intent = self._last_roll_intent  # "ein bisschen mehr" after a roll
    if intent in ("forward", "back"):
      self._last_roll_intent, self._last_roll_at = intent, time.monotonic()
    if intent is not None:
      # A clear request to move is acted on directly: the LLM tags it too rarely.
      logger.info("Motion request %r: %s", prompt, intent)
      line = seek_start_line(language) if intent == "seek" else play_phrase(intent, language)
      scripted = [*split_sentences(line), f"<<{intent}>>"]
    elif self._dance_ready() and wants_dance(
      prompt, language, after_dance=self._last_reply_was_dance
    ):
      self._dance_turn = True
      self._song_being_sung = self._songs.pick(prompt) if self._songs is not None else None
    elif self._songs is not None and self._songs.wants_song(
      prompt, previous_reply=previous_reply, after_song=self._last_reply_was_song
    ):
      self._song_being_sung = self._songs.pick(prompt)
    elif self._stories is not None and self._stories.wants_story(
      prompt, previous_reply=previous_reply, after_story=self._last_reply_was_story
    ):
      self._story_being_told = self._stories.next_story()
    song, story = self._song_being_sung, self._story_being_told
    self._last_reply_was_dance = self._dance_turn
    self._last_reply_was_song = song is not None and not self._dance_turn
    self._last_reply_was_story = story is not None
    if self._dance_turn:
      intro, outro = dance_lines(language, song.title if song is not None else None)
      logger.info("Dance for %r%s", prompt, f" to {song.title} ({song.id})" if song else "")
      if self._play is not None and self._play.mode != "idle":
        self._play.set_mode("idle", announce=False)
      self._cancel_face_search("dancing")
      if song is not None:
        scripted = self._songs.phrases(song, intro=intro, outro=outro)  # dancing starts with the song
      else:
        scripted = intro
        self._dancer.start(
          bpm=110, duration_s=self._dance_seconds_without_song, delay_s=self._dance_start_delay_s
        )
    elif song is not None:
      logger.info("Song for %r: %s (%s)", prompt, song.title, song.id)
      scripted = self._songs.phrases(song)
    elif story is not None:
      logger.info("Story for %r: %s (%s)", prompt, story.title, story.id)
      scripted = self._stories.spoken(story)
    epoch = self._worker.start(
      self.conversation,
      on_token=self._on_llm_token,
      on_done=self._on_generation_done,
      scripted=scripted,
    )
    self.bus.emit("generation_started", draft=self.conversation.draft_user, epoch=epoch)

  def _as_elmo(self, text: str) -> str:
    """The text with this persona's name ("Hase") replaced by the one the request patterns were written for."""
    name = self._persona_name
    if not name or name.lower() == "elmo":
      return text
    return re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", "Elmo", text or "", flags=re.IGNORECASE)

  def _dance_ready(self) -> bool:
    """True when the puppet may dance (drive connected, motion allowed, dance enabled)."""
    if self._dancer is None and self._drive is not None:
      self._dancer = create_dancer(self.config, self._drive)
    return self._dancer is not None

  def _dances_to(self, song) -> bool:
    """Elmo dances to every song he sings, unless the wheels are busy or not allowed."""
    del song
    if not (self._dance_turn or self._dance_with_songs) or not self._dance_ready():
      return False
    if self._play is not None and self._play.mode != "idle":
      return False  # following or seeking: the wheels have a job
    self._cancel_face_search("dancing")
    return True

  def _dance_because_it_said_so(self, spoken: str) -> None:
    """The LLM answered "Elmo tanzt mit dir!": dance, or the puppet is fibbing.

    The song is queued behind the reply that is being spoken; dancing starts
    and stops with it like in a requested dance.
    """
    language = str((self.config.get("stt") or {}).get("language", "de"))
    if self._dance_turn or not self._dance_ready() or not says_it_dances(self._as_elmo(spoken), language):
      return
    if self._play is not None and self._play.mode != "idle":
      return  # following or seeking: the wheels are busy
    asked = self.conversation.draft_user
    song = self._songs.pick(asked) if self._songs is not None else None
    logger.info("Dance: the reply says so%s", f" — {song.title} ({song.id})" if song else "")
    self._cancel_face_search("dancing")
    self._last_reply_was_dance = True
    if song is None:
      self._dancer.start(
        bpm=110, duration_s=self._dance_seconds_without_song, delay_s=self._dance_start_delay_s
      )
      return
    self._dance_turn = True
    self._song_being_sung = song
    try:
      self._tts_pipeline.submit(CLIP_MARK + song.id)
      self._tts_pipeline.wait_done()
    finally:
      interrupted = self._song_being_sung is None
      self._song_being_sung = None
      self._dance_turn = False
      if self._dancer is not None and self._dancer.active:
        self._dancer.stop(recentre=True)
    if not interrupted:
      self._songs.mark_sung(song)

  def _dance_from_button(self) -> None:
    """The HMI's Dance button: as if the child had asked."""
    if not self._dance_ready():
      logger.info("Dance button ignored: dancing is off (no drive, or motion not allowed)")
      return
    with self._state_lock:
      idle = self.state == PipelineState.LISTENING and not self._reply_in_progress
    if not idle or self._user_speaking_now():
      logger.info("Dance button ignored: Elmo is busy")
      return
    language = str((self.config.get("stt") or {}).get("language", "de"))
    self.conversation.draft_user = button_request(language)
    self._await_fresh_speech = False
    self._start_generation()

  def _song_clip(self, phrase: str):
    """Audio of a "♪<id>" phrase (a song recording), or None for text the voice speaks."""
    if self._songs is None:
      return None
    return self._songs.clip(phrase, self.tts.sample_rate())

  def _recorded_audio(self, phrase: str):
    """Recordings that replace synthesis: a song, or the exclamation that opens a phrase."""
    clip = self._song_clip(phrase)
    if clip is None and self._exclamations is not None:
      clip = self._exclamations.chunks(phrase, self.tts.synthesize_stream)
    return clip

  def _last_assistant_text(self) -> str:
    for message in reversed(self.conversation.messages):
      if message.role == "assistant":
        return message.content
    return ""

  def _story_interrupted(self) -> None:
    """A story cut short counts as told once the child has heard most of it."""
    if self._dancer is not None and self._dancer.active and self._song_being_sung is not None:
      self._dancer.stop()
    if self._song_being_sung is not None:
      logger.info("Song %s interrupted — it may come up again", self._song_being_sung.id)
      self._song_being_sung = None
    story, self._story_being_told = self._story_being_told, None
    if story is None or self._stories is None:
      return
    heard = len(self._spoken_reply_corpus) / max(1, len(self._stories.spoken(story)))
    if heard >= 0.5:
      self._stories.mark_read(story)
    logger.info(
      "Story %s interrupted after %.0f%% — %s",
      story.id,
      100 * min(heard, 1.0),
      "counted as told" if heard >= 0.5 else "it may come up again",
    )

  def _body_status_line(self) -> str:
    # Nothing, in every mode. Idle "standing still" is English Gemma copies as
    # the whole reply. "BodyStatus: follow." while rolling made it answer "Ich
    # folge dir." to whatever the child said, a whole game long; with the same
    # conversation on the PC, 21 of 36 replies with the line and 7 without.
    # A second <<follow>> / <<seek>> needs no guarding: the mode is already set.
    return ""

  def _user_asked_to_see(self, text: str) -> bool:
    """True when the child asked what is in front of the camera."""
    return self._needs_vision_capture(text) or self._looks_like_vision_followup(text)

  def _have_fresh_look_scene(self, *, max_age_s: float = 8.0) -> bool:
    ingest = self._scene_ingest or self._play_scene
    if ingest is None:
      return False
    return bool(ingest.from_look()) and ingest.scene_age_s() <= max_age_s

  def _llm_body_context(self) -> str:
    """Mutable robot state for the current user turn (not the frozen system prompt)."""
    parts = [line for line in (self._body_status_line(),) if line]
    for ingest in (self._scene_ingest, self._play_scene):
      if ingest is None or not ingest.inject_context:
        continue
      line = ingest.context_line()
      if line:
        parts.append(line)
        break
    return "\n".join(parts)

  def _prepare_llm_scene_cache(self) -> None:
    """Inject CameraJSON. Play/drive frames do not count as 'what I see now'."""
    for ingest in (self._scene_ingest, self._play_scene):
      if ingest is not None:
        ingest.set_inject_context(False)
    target = self._scene_ingest or self._play_scene
    if target is None:
      return
    target.set_inject_context(True)
    logger.info(
      "Vision cache objects=%s from_look=%s age=%.1fs",
      len(target.latest_scene().get("objects") or []),
      target.from_look(),
      target.scene_age_s(),
    )

  def _maybe_refresh_vision_before_llm(self) -> None:
    """Capture on the LLM thread for 'what do you see' (or every reply if configured)."""
    if self._capture_every_reply or self._defer_vision_tts:
      self._refresh_vision_before_llm()

  def _refresh_vision_before_llm(self) -> None:
    """Fresh capture on the generation thread, then inject CameraJSON."""
    ingest = self._scene_ingest or self._play_scene
    if ingest is None:
      return
    for item in (self._scene_ingest, self._play_scene):
      if item is not None:
        item.set_inject_context(False)
    result = ingest.request_capture(timeout_s=min(float(ingest.capture_timeout_s), 8.0))
    if result.get("ok"):
      ingest.apply_scene(result, age_s=0.0, from_look=True)
      ingest.set_inject_context(True)
      self._vision_fresh_this_turn = True
      logger.info(
        "Vision refresh objects=%s hint=%r",
        len(result.get("objects") or []),
        result.get("hint"),
      )
    else:
      logger.warning("Vision refresh failed: %s", result.get("error"))

  def _play_announce_should_abort(self, reason: str) -> bool:
    if self._play is None:
      return False
    if reason == "seek":
      return self._play.mode != "seek"
    return False

  def _announce_play_event(self, reason: str) -> None:
    """Speak a canned line for play start/stop/found (Piper; no LLM)."""
    if reason == "dance":
      self._dance_from_button()
      return
    if reason == "stop_dance":
      if self._dancer is not None and self._dancer.active:
        logger.info("Dance stopped from the HMI")
        self._dancer.stop()
      return
    if reason not in ("found", "giveup", "seek", "nofollow", "stuck", "voice_learn", "voice_learned", "voice_failed"):
      return
    from puppet.play.phrases import play_phrase

    text = play_phrase(reason, self._vision_lang)
    if not text:
      return
    # Seek/follow from Eye must not wait for an in-flight chat reply to finish.
    if (
      (self._reply_in_progress or self._worker.active)
      and not self._play_announce_active
    ):
      logger.info("Play announce %s — stopping current reply first", reason)
      self._reply_in_progress = False
      self._abort_playback()
      self._worker.stop()
      self._tts_pipeline.stop()
      self._stop_tts_playback()
      self._unmute_playback()
      self._resume_stt_after_llm()
    logger.info("Play announce %s: %s", reason, text)
    self._play_announce_active = True
    self._reply_in_progress = True
    self._recent_tts_phrases.append(text)
    self._spoken_reply_corpus = text
    self._set_state(PipelineState.SPEAKING)
    aborted = False
    try:
      self._tts_pipeline.submit(text)
      while self._tts_pipeline.is_busy():
        if self._play_announce_should_abort(reason):
          logger.info(
            "Play announce %s aborted (mode=%s)",
            reason,
            getattr(self._play, "mode", "?"),
          )
          self._tts_pipeline.stop()
          self._stop_tts_playback()
          aborted = True
          break
        self._tts_pipeline.wait_done(timeout=0.2)
    except Exception:
      logger.exception("Play announce TTS failed")
    finally:
      self._play_announce_active = False
      self._reply_in_progress = False
    if text and not aborted:
      self._drain_playback()
      self.conversation.add_assistant(text)
      self.bus.emit("assistant_reply", text=text)
      logger.info("Assistant: %s", text)
    self._stop_tts_playback()
    self._end_stt_turn()
    self._enter_post_reply_listen()
    self._set_state(PipelineState.LISTENING)

  def _speak_if_llm_silent(
    self,
    spoken: str,
    *,
    motion: str | None,
    looked: bool,
  ) -> str:
    """Gemma sometimes emits only a tag. Speak a canned line so the child is not ignored."""
    if (spoken or "").strip():
      return spoken
    from puppet.play.phrases import play_phrase

    # Seek already has a 1-10 announce from the play supervisor. Filling silence
    # with the same phrase makes Piper count twice.
    if motion == "seek":
      return spoken
    if motion in ("follow", "back", "idle", "forward"):
      kind = motion
    elif looked:
      return spoken
    else:
      kind = "ack"
    text = play_phrase(kind, self._vision_lang)
    if not text:
      return spoken
    logger.info("Empty LLM speech — saying canned %s", kind)
    self._tts_pipeline.submit(text)
    self._tts_pipeline.wait_done()
    return text

  def _apply_llm_play_mode(self, mode: str) -> None:
    if self._play is None:
      logger.warning("LLM asked for %s but play supervisor is off", mode)
      return
    self._play.set_mode(mode)

  def _apply_llm_backup(self) -> None:
    """One-shot reverse after the child asked to back up."""
    self._apply_llm_nudge("backward")

  def _apply_llm_forward(self) -> None:
    """One-shot forward roll after the child asked to move forward."""
    self._apply_llm_nudge("forward")

  def _apply_llm_nudge(self, direction: str) -> None:
    if direction not in ("forward", "backward"):
      return
    if self._play is not None:
      if direction == "backward":
        self._play.backup_once()
      elif self._play.path_ahead_clear():
        self._play.forward_once()
      else:
        language = str((self.config.get("stt") or {}).get("language", "de"))
        self._tts_pipeline.submit(blocked_line(language))
      return
    if self._drive is None:
      logger.warning("LLM %s but no drive client", direction)
      return
    play_cfg = self.config.get("play", {}) or {}
    follow = play_cfg.get("follow", {}) or {}
    if direction == "backward":
      speed = int(follow.get("backward_speed", follow.get("forward_speed", 105)))
      dur_ms = int(follow.get("backward_dur_ms", follow.get("forward_dur_ms", 500)))
    else:
      speed = int(follow.get("forward_speed", 105))
      dur_ms = int(follow.get("forward_dur_ms", 700))
    result = self._drive.nudge(direction, dur_ms=dur_ms, speed=speed)
    if result.get("ok"):
      logger.info("Drive %s speed=%s dur=%sms reason=voice_%s", direction, speed, dur_ms, direction)
    else:
      logger.warning("Drive %s failed: %s", direction, result.get("error"))

  def _look_capture_after_reply(self) -> bool:
    """Fresh eyes capture after <<look>>. True if a scene landed."""
    ingest = self._scene_ingest or self._play_scene
    if ingest is None:
      logger.warning("LLM <<look>> but no scene ingest")
      return False
    result = ingest.request_capture(timeout_s=min(float(ingest.capture_timeout_s), 8.0))
    if not result.get("ok"):
      logger.warning("LLM <<look>> capture failed: %s", result.get("error"))
      return False
    ingest.apply_scene(result, age_s=0.0, from_look=True)
    if self._scene_ingest is not None and ingest is not self._scene_ingest:
      self._scene_ingest.apply_scene(result, age_s=0.0, from_look=True)
    logger.info("LLM <<look>> objects=%s", len(result.get("objects") or []))
    return True

  def _describe_look_scene(self) -> str:
    """Second LLM pass with the fresh CameraJSON so they hear objects this turn."""
    ingest = self._scene_ingest or self._play_scene
    if ingest is None:
      return ""
    ingest.set_inject_context(True)
    logger.info(
      "Look describe pass objects=%s age=%.1fs",
      len(ingest.latest_scene().get("objects") or []),
      ingest.scene_age_s(),
    )
    self._block_vision_tts = False
    chunks: list[str] = []
    try:
      for token in self.llm.stream_reply(self.conversation):
        if not self._reply_in_progress:
          logger.info("Look describe pass interrupted")
          return ""
        chunks.append(token)
        self._on_llm_token(token)
    except Exception:
      logger.exception("Look describe pass failed")
      return ""
    from puppet.play.actions import parse_robot_actions

    spoken, actions = parse_robot_actions("".join(chunks))
    if "look" in actions:
      logger.info("Look describe pass ignored extra <<look>>")
    if not (spoken or "").strip() or self._looks_like_looking_bridge(spoken):
      spoken = ingest.spoken_glimpse(self._vision_lang)
    elif self._looks_like_vision_dump(spoken):
      spoken = ingest.spoken_glimpse(self._vision_lang)
    spoken = (spoken or "").strip()
    if not spoken:
      return ""
    logger.info("Look describe: %s", spoken)
    self._tts_pipeline.submit(spoken)
    self._tts_pipeline.wait_done()
    return spoken

  def _play_heading_error(self) -> float | None:
    """Signed DoA error for play (positive = speaker to the robot's right).

    Only the *current* utterance latch — last_azimuth is frozen after speech
    ends, and chasing it makes follow/seek spin in place.
    """
    az = self._respeaker_doa.peek_utterance_azimuth()
    if az is None or self._drive is None:
      return None
    from puppet.core.audio.respeaker import signed_heading_error_deg

    err = signed_heading_error_deg(az, front_deg=self._drive.front_deg)
    if self._drive.invert:
      err = -err
    return err

  def _request_face_glimpse(self) -> None:
    """Ask eyes for a quick person check while the child is still talking."""
    ingest = self._face_scene
    if ingest is None or self._drive is None:
      return
    if self._play is not None and self._play.mode != "idle":
      return  # scenes are streaming for the play mode; a second request would collide
    if self._face_search_running():
      return
    if ingest.scene_age_s() <= self._face_vision_max_age_s:
      return
    thread = self._face_glimpse_thread
    if thread is not None and thread.is_alive():
      return

    def _capture() -> None:
      result = ingest.request_capture(timeout_s=self._face_vision_timeout_s)
      if not result.get("ok"):
        logger.debug("Face glimpse failed: %s", result.get("error"))

    self._face_glimpse_thread = threading.Thread(
      target=_capture, daemon=True, name="puppet-face-glimpse"
    )
    self._face_glimpse_thread.start()

  def _chassis_moving(self) -> bool:
    """True while the wheels turn (and just after): the mic hears the motors, not the room."""
    drive = self._drive
    if drive is None:
      return False
    return time.monotonic() < float(getattr(drive, "moving_until", 0.0)) + self._motion_noise_tail_s

  def _face_turn(self, deg: float, *, source: str, limit_deg: float | None = None) -> dict:
    """Turn the chassis and remember until when pictures show the old direction."""
    assert self._drive is not None
    result = self._drive.turn_by(deg, source=source, limit_deg=limit_deg)
    if result.get("ok"):
      self._face_moving_until = time.monotonic() + float(result.get("dur", 0)) / 1000.0
    return result

  def _face_scene_is_current(self, ingest) -> bool:
    """Taken recently, and after the chassis last turned."""
    age = ingest.scene_age_s()
    return age <= self._face_vision_max_age_s and time.monotonic() - age >= self._face_moving_until

  def _face_search_running(self) -> bool:
    thread = self._face_search_thread
    return thread is not None and thread.is_alive()

  def _cancel_face_search(self, reason: str) -> None:
    if self._face_search_running():
      logger.info("Face search stopped: %s", reason)
      self._face_search_cancel.set()

  def _look_for_speaker(self, voice_deg: float, turn_ms: int, *, front_seen: bool) -> None:
    """After turning to where the voice came from: is the speaker there?

    The microphone array only gives a rough direction. The camera looks there;
    if it sees nobody it looks one step further out and one step back toward
    the front. A person found is centred. If nobody is found, the robot turns
    back to where it stood: better than staring at a wall.
    """
    ingest = self._face_scene
    drive = self._drive
    if ingest is None or drive is None or self._face_search_running():
      return
    headings = search_headings(
      voice_deg,
      step_deg=self._face_search_step_deg,
      extra_looks=self._face_search_looks,
      limit_deg=self._face_search_limit_deg,
      camera_hfov_deg=self._face_camera_hfov_deg,
      front_seen=front_seen,
    )
    cancel = self._face_search_cancel
    cancel.clear()

    def _stopped() -> bool:
      play = self._play
      return cancel.is_set() or (play is not None and play.mode != "idle")

    def _search() -> None:
      heading = voice_deg  # commanded so far, relative to where the robot stood
      wait_s = turn_ms / 1000.0
      for look in headings:
        if abs(look - heading) > 1e-6:
          if _stopped():
            return
          moved = self._face_turn(look - heading, source="search", limit_deg=360.0)
          if not moved.get("ok"):
            return
          wait_s = float(moved.get("dur", 0)) / 1000.0
          heading = look
        # Chassis at rest before the picture: no motion blur.
        if cancel.wait(wait_s + 0.25) or _stopped():
          return
        result = ingest.request_capture(timeout_s=self._face_vision_timeout_s)
        if not result.get("ok"):
          logger.info("Face search: no picture at %+.0f° (%s)", look, result.get("error"))
          continue
        bearing = person_bearing_deg(result, camera_hfov_deg=self._face_camera_hfov_deg)
        if bearing is None:
          logger.info("Face search: nobody at %+.0f°", look)
          continue
        if abs(bearing) >= self._face_vision_deadband_deg and not _stopped():
          self._face_turn(bearing, source="vision")
        logger.info("Face search: person found at %+.0f° (looked at %+.0f°)", look + bearing, look)
        return
      if _stopped():
        return
      if self._face_search_return and abs(heading) > 1e-6:
        logger.info("Face search: nobody found — turning back %+.0f° to where Elmo stood", -heading)
        self._face_turn(-heading, source="return", limit_deg=360.0)
      else:
        logger.info("Face search: nobody found")

    self._face_search_thread = threading.Thread(
      target=_search, daemon=True, name="puppet-face-search"
    )
    self._face_search_thread.start()

  def _face_front_was_seen(self) -> bool:
    """True when the camera looked straight ahead during this utterance (and so saw nobody)."""
    candidates = [i for i in (self._face_scene, self._play_scene) if i is not None]
    return any(self._face_scene_is_current(i) for i in candidates)

  def _face_person_bearing(self) -> float | None:
    """Bearing of a person the camera saw during this utterance, if any."""
    candidates = [i for i in (self._face_scene, self._play_scene) if i is not None]
    if not candidates:
      return None
    ingest = min(candidates, key=lambda item: item.scene_age_s())
    if not self._face_scene_is_current(ingest):
      return None
    return person_bearing_deg(ingest.latest_scene(), camera_hfov_deg=self._face_camera_hfov_deg)

  def _maybe_face_speaker(self) -> None:
    """Turn the chassis toward the speaker: camera person first, front-sector DoA second."""
    if self._drive is None or not self._respeaker_doa.enabled:
      if self._respeaker_doa.enabled:
        self._respeaker_doa.clear_utterance()
      return
    if self._face_search_running():
      # Voice directions measured while the chassis turns are meaningless.
      self._respeaker_doa.clear_utterance()
      logger.info("Face skip: still looking for the speaker")
      return
    doa = doa_estimate(
      self._respeaker_doa.take_utterance_samples(),
      front_deg=self._drive.front_deg,
      invert=self._drive.invert,
    )
    person_bearing = self._face_person_bearing()
    front_seen = self._face_front_was_seen()
    if self._maybe_join_voice(doa):
      return
    decision = plan_face_turn(
      doa=doa,
      person_bearing=person_bearing,
      front_sector_deg=self._face_front_sector_deg,
      deadband_deg=self._drive.deadband_deg,
      max_turn_deg=self._drive.max_turn_deg,
      vision_deadband_deg=self._face_vision_deadband_deg,
      min_doa_samples=self._face_min_doa_samples,
      min_doa_concentration=self._face_min_doa_concentration,
    )
    if decision.turn_deg == 0.0:
      logger.info("Face skip (%s): %s", decision.source, decision.reason)
      return
    logger.info("Face %s: %s", decision.source, decision.reason)
    result = self._face_turn(decision.turn_deg, source=decision.source)
    if decision.source == "doa" and result.get("ok"):
      self._look_for_speaker(
        decision.turn_deg, int(result.get("dur", 0)), front_seen=front_seen
      )

  def _maybe_join_voice(self, doa) -> bool:
    """Somebody is talking away from the puppet: roll over to them instead of only turning.

    Not when a person stands right in front of the camera already, and not
    more often than every ``join.cooldown_s`` seconds.
    """
    play = self._play
    if not self._join_enabled or play is None or not play.allow_motion or play.mode != "idle":
      return False
    if self._dancer is not None and self._dancer.active:
      return False
    now = time.monotonic()
    if now - self._join_last_at < self._join_cooldown_s:
      return False
    if (
      doa is None
      or doa.samples < self._face_min_doa_samples
      or doa.concentration < self._face_min_doa_concentration
      or abs(doa.error_deg) > self._join_sector_deg
    ):
      return False
    ingest = self._face_scene
    if ingest is not None and ingest.scene_age_s() <= self._face_vision_max_age_s:
      for obj in ingest.latest_scene().get("objects") or []:
        if isinstance(obj, dict) and str(obj.get("label") or "").lower() == "person":
          dist = obj.get("dist_m")
          if isinstance(dist, (int, float)) and dist <= self._join_near_m:
            return False  # they are right here: turning toward them is enough
    if not play.start_join(-float(doa.error_deg)):
      return False
    self._join_last_at = now
    self._cancel_face_search("rolling toward the voice")
    return True

  def _best_scene_ingest(self):
    """Prefer the ingest with the newest robot/nav/scene (play or voice)."""
    candidates = [i for i in (self._play_scene, self._scene_ingest) if i is not None]
    if not candidates:
      return None
    return min(candidates, key=lambda ingest: ingest.scene_age_s())

  def _scene_for_reply(self, *, max_age_s: float = 6.0, capture_timeout_s: float = 2.0) -> dict:
    """Use a cached scene if fresh; never wait long (audio thread)."""
    ingest = self._best_scene_ingest()
    if ingest is None:
      return {"ok": False, "error": "no scene ingest"}
    age = ingest.scene_age_s()
    scene = ingest.latest_scene()
    if scene and age <= max_age_s:
      out = {"ok": True, **scene, "_age_s": age, "_cached": True}
      return out
    if capture_timeout_s <= 0:
      return {"ok": False, "error": "no fresh cached scene"}
    # Short wait only — a long capture here freezes the mic/STT loop.
    result = ingest.request_capture(timeout_s=capture_timeout_s)
    if result.get("ok"):
      result["_age_s"] = 0.0
      result["_cached"] = False
      return result
    if scene:
      logger.warning("Capture slow; using stale scene age=%.1fs", age)
      return {"ok": True, **scene, "_age_s": age, "_cached": True, "stale": True}
    return result

  def _finish_spoken_turn(self, spoken: str, *, user_text: str, tag: str = "") -> None:
    if spoken:
      self._drain_playback()
      self.conversation.add_assistant(spoken)
      self.bus.emit("assistant_reply", text=spoken)
    if user_text:
      logger.info("User: %s", user_text)
    if spoken:
      logger.info("Assistant%s: %s", tag, spoken)
    if user_text and spoken:
      self._memory_unsaved_turns += 1
      self._last_turn_finished_at = time.monotonic()
    self._reply_in_progress = False
    self._current_reply_text = ""
    self._stop_tts_playback()
    self._end_stt_turn()
    self._enter_post_reply_listen()
    self._set_state(PipelineState.LISTENING)
    self.bus.emit("generation_done", epoch=self._worker.epoch)

  def _log_turn_summary(self) -> None:
    report = self._latency.report()
    if report is None:
      return
    perf = getattr(self.llm, "last_perf", None)
    llm_line = format_llama_perf_cli(perf) if perf is not None else None
    llm_wall_ms = None
    if perf is not None and (perf.prompt_ms or perf.generation_ms):
      llm_wall_ms = perf.prompt_ms + perf.generation_ms
    logger.info(
      "%s",
      format_turn_latency_line(report, llm_perf=llm_line, llm_wall_ms=llm_wall_ms),
    )
    if perf is not None:
      logger.debug("perf: %s", format_llama_perf(perf))

  def _on_llm_token(self, token: str) -> None:
    self._current_reply_text += token
    self._latency.mark_llm_token()
    self._trace.llm_generating()
    self._set_state(PipelineState.SPEAKING)

  def _restart_generation(self) -> None:
    if not self._can_start_generation():
      return
    self._start_generation()

  def _clean_tts_phrase(self, text: str) -> str:
    """Drop robot tags and leaked BodyStatus without counting as a vision dump."""
    from puppet.play.actions import looks_like_private_state, strip_robot_actions

    if self._block_private_tts:
      return ""
    cleaned = strip_robot_actions(text)
    if looks_like_private_state(cleaned):
      self._block_private_tts = True
      return ""
    if not cleaned and looks_like_private_state(text):
      # BodyStatus / Motion= often arrive as later phrases in the same turn.
      if re.search(r"(?i)\b(?:BodyStatus|CameraJSON|Motion\s*=)", text):
        self._block_private_tts = True
    return cleaned

  def _allow_tts_phrase(self, text: str) -> bool:
    """Block camera-note dumps from being spoken by Piper."""
    if self._block_vision_tts:
      return False
    if self._looks_like_vision_dump(text):
      self._block_vision_tts = True
      return False
    lowered = text.lower()
    if any(tok in lowered for tok in ("<<follow", "<<seek", "<<stop", "<<look", "<<idle", "<<back", "<<reverse", "<<backward", "<<forward", "<<recule")):
      return False
    if any(tok in lowered for tok in ("| path", "| ranges", "camerajson", "~1.", "~2.")):
      self._block_vision_tts = True
      return False
    # If the model says "I am looking" without a fresh scene yet, allow only that
    # short bridge phrase and block any following phrases so it cannot hallucinate
    # fake objects before the real capture + describe pass speaks.
    if (
      not getattr(self, "_vision_fresh_this_turn", False)
      and not self._have_fresh_look_scene()
      and self._looks_like_looking_bridge(text)
    ):
      if getattr(self, "_bridge_phrase_spoken", False):
        return False
      self._bridge_phrase_spoken = True
      self._block_vision_tts = True
      return True
    return True

  def _on_generation_done(self, reply: str, epoch: int) -> None:
    if epoch != self._worker.epoch:
      return

    self._latency.mark_turn_end()
    self._log_turn_summary()
    self._resume_stt_after_llm()

    song = self._song_being_sung
    if song is not None and self._songs is not None:
      self._song_being_sung = None
      self._songs.mark_sung(song)
      self._finish_spoken_turn(
        self._songs.summary(song),
        user_text=self.conversation.commit_draft(),
        tag=" (song)",
      )
      return

    story = self._story_being_told
    if story is not None and self._stories is not None:
      # Told to the end: it will not come up again. The history keeps a short
      # note instead of the full text so the LLM can talk about it afterwards.
      self._story_being_told = None
      self._stories.mark_read(story)
      self._finish_spoken_turn(
        self._stories.summary(story),
        user_text=self.conversation.commit_draft(),
        tag=" (story)",
      )
      return

    from puppet.play.actions import parse_robot_actions

    spoken, actions = parse_robot_actions(reply or "")
    self._dance_because_it_said_so(spoken)
    if getattr(self, "_bridge_phrase_spoken", False) and not self._vision_fresh_this_turn:
      spoken = " ".join(self._recent_tts_phrases).strip() or spoken
    if actions:
      if any(a in ("forward", "back", "idle", "seek") for a in actions) and not re.search(
        r"<<\s*(forward|back|backward|recule|avance|vorwaerts|stop|idle|seek)\s*>>",
        reply or "",
        re.IGNORECASE,
      ):
        logger.info("LLM omitted motion tag; inferred %s from spoken reply", actions)
      logger.info("LLM robot actions=%s", actions)
    motion = next(
      (a for a in reversed(actions) if a in ("follow", "seek", "idle", "back", "forward")),
      None,
    )
    user_prompt = self.conversation.draft_user.strip()
    rolling = self._play is not None and self._play.mode != "idle"
    if motion == "idle" and not rolling:
      logger.info("Ignoring <<idle>> (not following/seeking)")
      motion = None
    if motion == "back":
      self._apply_llm_backup()
    elif motion == "forward":
      self._apply_llm_forward()
    elif motion is not None:
      self._apply_llm_play_mode(motion)
    looked = False
    ingest = self._scene_ingest or self._play_scene
    asked_see = self._user_asked_to_see(user_prompt)
    looking_bridge = self._looks_like_looking_bridge(spoken)
    want_look = "look" in actions or looking_bridge or asked_see
    if want_look:
      if self._vision_fresh_this_turn:
        looked = True
        logger.info("LLM <<look>> skipped; already captured before this reply")
      else:
        looked = self._look_capture_after_reply()
      if looked and "look" not in actions:
        logger.info(
          "LLM omitted <<look>>; captured after %s",
          "see-question" if asked_see and not looking_bridge else "looking-bridge",
        )

    mentions_objects = ingest is not None and ingest.reply_mentions_objects(
      spoken, self._vision_lang
    )
    replaced = False
    need_glimpse = False
    if ingest is not None:
      need_glimpse = self._should_force_object_glimpse(
        looked=looked,
        inject_context=bool(ingest.inject_context),
        has_objects=ingest.has_objects(),
        mentions_objects=mentions_objects,
        vision_dump=(
          self._worker.suppressed_phrases > 0
          or self._block_vision_tts
          or self._looks_like_vision_dump(spoken)
        ),
        suppressed_phrases=self._worker.suppressed_phrases > 0,
        vision_question=asked_see or looked or "look" in actions,
        motion=motion in ("follow", "seek", "idle", "back", "forward"),
      )
      if need_glimpse and ingest.has_objects() and not mentions_objects:
        logger.warning("LLM ignored detected objects; forcing glimpse")

    speak_held = (
      self._defer_vision_tts
      and (spoken or "").strip()
      and (looking_bridge or mentions_objects or not asked_see)
    )
    if need_glimpse and ingest is not None:
      glimpse = ingest.spoken_glimpse(self._vision_lang)
      logger.info("Replacing reply with glimpse. Was: %s", spoken[:200])
      self._tts_pipeline.stop()
      self._stop_tts_playback()
      spoken = glimpse
      replaced = True
      self._tts_pipeline.submit(spoken)
      self._tts_pipeline.wait_done()
    elif speak_held:
      logger.info("Speaking held vision reply")
      self._tts_pipeline.submit(spoken)
      self._tts_pipeline.wait_done()
    elif self._defer_vision_tts and asked_see and (spoken or "").strip():
      if looked:
        logger.info("Holding invented see-reply for look describe. Was: %s", spoken[:200])
      else:
        logger.info("Speaking held see-reply; look capture missed")
        self._tts_pipeline.submit(spoken)
        self._tts_pipeline.wait_done()
    self._defer_vision_tts = False

    if not replaced:
      spoken = self._speak_if_llm_silent(
        spoken,
        motion=motion,
        looked=looked or "look" in actions,
      )

    if looked and not replaced and self._reply_in_progress:
      mentions = ingest is not None and ingest.reply_mentions_objects(
        spoken, self._vision_lang
      )
      if not mentions:
        # Echo of "I am looking" often trips the barge-in probe and would
        # otherwise skip the object sentence.
        if self._respeaker_interrupt_active:
          self._resume_reply_after_noise_probe()
        described = self._describe_look_scene()
        if described:
          spoken = f"{spoken} {described}".strip() if spoken else described
        elif ingest is not None:
          glimpse = ingest.spoken_glimpse(self._vision_lang)
          if glimpse:
            logger.info("Look describe empty; speaking glimpse")
            self._tts_pipeline.submit(glimpse)
            self._tts_pipeline.wait_done()
            spoken = f"{spoken} {glimpse}".strip() if spoken else glimpse

    for item in (self._scene_ingest, self._play_scene):
      if item is not None:
        item.set_inject_context(False)

    user_text = self.conversation.commit_draft()
    self._finish_spoken_turn(
      spoken,
      user_text=user_text,
      tag=" (glimpse)" if replaced else "",
    )

  @staticmethod
  def _is_stt_noise_tail(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
      return True
    return len(stripped) <= 2 and all(c in ".,?!…\"'«»" for c in stripped)

  def _end_stt_turn(self) -> None:
    """Flush and close the streaming STT session after a completed reply."""
    if not self._stt_is_streaming:
      # Whole-utterance STT has no session to flush; transcribing leftover audio
      # here would only block the mic loop for a result that is thrown away.
      self._stt_reset()
      return
    try:
      final = self._stt_finalize()
      if final and final.text.strip() and not self._is_stt_noise_tail(final.text):
        logger.debug("STT tail after turn (ignored): %r", final.text)
    except Exception:
      logger.exception("STT finalize failed after generation; forcing reset")
      self._stt_reset()
      return
    self._stt_reset()

  def _on_tts_phrase_begin(self, text: str) -> None:
    if not self._reply_in_progress:
      if self._playback is not None and self._respeaker_interrupt_active:
        self._playback.abort()
      return
    self._recent_tts_phrases.append(text)
    self._spoken_reply_corpus = f"{self._spoken_reply_corpus} {text}".strip()
    self.bus.emit("tts_phrase", text=text)
    song = self._song_being_sung
    if song is not None and text.startswith(CLIP_MARK) and self._dances_to(song):
      self._dancer.start(bpm=song.bpm, duration_s=song.seconds, delay_s=self._dance_start_delay_s)
    self._open_playback()
    self._warmup_playback()
    self._latency.mark_tts_phrase(text)
    if self._playback is not None:
      if self._respeaker_interrupt_active:
        # Keep hard-muted while probing whether detected speech is real user input.
        self._playback.abort()
      else:
        self._playback.resume()
      if not self._mouth_sync_active:
        self._playback.reset_sample_clock()
        self._mouth.clear_sync()
        self._mouth_reply_samples = 0
        self._mouth_sync_active = True
        self._mouth.on_reply_sync_start()
    self._tts_logged_current = False

  def _tts_lead_in_ms(self, phrase: str) -> int:
    tts_cfg = self.config.get("tts", {})
    lead_in_ms = int(tts_cfg.get("lead_in_ms", 80))
    max_words = int(tts_cfg.get("short_phrase_max_words", 2))
    short_ms = int(tts_cfg.get("short_phrase_lead_in_ms", 160))
    if len(phrase.split()) <= max_words:
      lead_in_ms = max(lead_in_ms, short_ms)
    return lead_in_ms

  def _tts_pause_before_chunk(self, samples: np.ndarray) -> int:
    """Silence to insert so consecutive sentences are not butted together.

    Some voices are trained on tightly trimmed clips and emit no edge silence,
    which makes multi-sentence replies sound rushed. Tops the gap up to the
    configured pause; never delays the first audio of a reply.
    """
    if not self._tts_prev_end or self._tts_prev_chunk_done_at <= 0:
      return 0
    target = (
      self._tts_sentence_pause_ms if self._tts_prev_end == "sentence" else self._tts_clause_pause_ms
    )
    if target <= 0:
      return 0
    waited_ms = (time.monotonic() - self._tts_prev_chunk_done_at) * 1000.0
    if waited_ms > 800.0:
      return 0
    lead_ms = edge_silence_ms(samples, self.tts.sample_rate())[0]
    return max(0, int(round(target - self._tts_prev_trailing_ms - lead_ms - waited_ms)))

  def _play_tts_chunk(self, phrase: str, chunk: TtsChunk) -> None:
    if not self._reply_in_progress:
      return
    assert self._playback is not None
    first_chunk = not self._tts_logged_current
    samples = chunk.samples
    lead_in_ms = self._tts_lead_in_ms(phrase) if first_chunk else 0
    # A recording is one unbroken piece: no pause is inserted between its chunks.
    inside_recording = chunk.continuous and not first_chunk
    pad_ms = max(lead_in_ms, 0 if inside_recording else self._tts_pause_before_chunk(samples))
    lead_in_samples = int(self.tts.sample_rate() * pad_ms / 1000)
    if pad_ms > 0:
      samples = prepend_lead_in_silence(
        samples,
        self.tts.sample_rate(),
        pad_ms,
      )
    if chunk.mouth_timeline and self._mouth_mode == "word" and int(samples.size) > 0:
      timeline = shift_timeline(
        chunk.mouth_timeline,
        self._mouth_reply_samples + lead_in_samples,
      )
      self._mouth.append_timeline(
        timeline,
        self._playback,
        playback_delay_samples=self._mouth_playback_delay_samples,
        source=self._mouth_granularity,
      )
    elif chunk.continuous:
      pass  # a held note or a rest: the jaw stays as the last event left it
    elif self.tts.has_mouth_timeline and self._mouth_mode == "word" and int(samples.size) > 0:
      fallback = shift_timeline(
        [
          MouthEvent(0, True),
          MouthEvent(int(samples.size), False),
        ],
        self._mouth_reply_samples + lead_in_samples,
      )
      self._mouth.append_timeline(
        fallback,
        self._playback,
        playback_delay_samples=self._mouth_playback_delay_samples,
        source="whole-chunk",
      )
    elif self._mouth_mode == "fallback" and int(samples.size) > 0:
      holds = chunk.phoneme_hold_ms if self.tts.has_mouth_timeline else None
      hold_source = "phoneme"
      if not holds:
        holds = fallback_fixed_flip_holds_ms(
          int(samples.size),
          self.tts.sample_rate(),
          flip_ms=self._mouth_fallback_flip_ms,
        )
        hold_source = "fixed"
      timeline = shift_timeline(
        holds_ms_to_timeline(holds, self.tts.sample_rate()),
        self._mouth_reply_samples + lead_in_samples,
      )
      self._mouth.append_timeline(
        timeline,
        self._playback,
        playback_delay_samples=self._mouth_playback_delay_samples,
        source=hold_source,
      )
    if first_chunk:
      self._tts_playback_active = True
      now = time.monotonic()
      self._speaking_since = now
      if self._playback_started_at <= 0:
        self._playback_started_at = now
      self._mark_echo_risk()
      if self.state != PipelineState.SPEAKING:
        self._set_state(PipelineState.SPEAKING)
      output_ms = 0.0
      latency_fn = getattr(self._playback, "device_latency_ms", None)
      if callable(latency_fn):
        output_ms = float(latency_fn())
      self._latency.mark_speaker(lead_in_ms=lead_in_ms, output_latency_ms=output_ms)
      self._trace.tts_playing(phrase)
      self._tts_logged_current = True
    # Fade the speech itself, then pad: fading the padded buffer would leave the onset unfaded.
    conditioned = prepend_lead_in_silence(
      condition_tts_chunk(
        chunk.samples, self.tts.sample_rate(), fade_ms=0.0 if chunk.continuous else 6.0
      ),
      self.tts.sample_rate(),
      pad_ms,
    )
    pcm = np.clip(conditioned * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    self._playback.play_int16(pcm)
    self._mouth.pump_timeline(self._playback)
    self._mouth_reply_samples += int(samples.size)
    # Piper yields one chunk per sentence, so another chunk of this phrase follows a full stop.
    self._tts_prev_end = chunk.end
    self._tts_prev_trailing_ms = edge_silence_ms(chunk.samples, self.tts.sample_rate())[1]
    self._tts_prev_chunk_done_at = time.monotonic()

  def _on_tts_phrase_end(self, _phrase: str) -> None:
    if _phrase.startswith(CLIP_MARK) and self._dancer is not None and self._dancer.active:
      self._dancer.stop(recentre=True)  # the song is over: face the child again
    self._tts_prev_end = "clause" if _phrase.rstrip().endswith((",", ";", ":")) else "sentence"
    self._mouth.on_phrase_end()
    if self._playback is not None:
      self._playback.flush()
      self._mouth.pump_timeline(self._playback)
    if self._reply_still_active():
      return
    if not self._tts_pipeline.is_busy():
      self._stop_tts_playback()
      self._mark_echo_risk()

  def _should_process_stt(self) -> bool:
    if self._stt_suspended:
      if not self._respeaker_interrupt_active:
        return False
      self._resume_stt_after_llm()
    if self._respeaker_interrupt_active:
      return True
    if self.state in (PipelineState.LISTENING, PipelineState.THINKING):
      return self._should_feed_stt()
    return False

  def _watch_mic_silence(self) -> None:
    """Warn when the mic delivers pure digital zeros (Pulse source at 0% / muted)."""
    if self._last_mic_rms > 0.0:
      self._mic_silent_since = 0.0
      return
    now = time.monotonic()
    if self._mic_silent_since <= 0:
      self._mic_silent_since = now
      return
    if now - self._mic_silent_since >= 5.0 and now - self._mic_silent_warned_at >= 120.0:
      self._mic_silent_warned_at = now
      logger.warning(
        "Microphone has delivered digital silence for %.0fs — muted "
        "(Eye HMI mic slider at 0%%)? The robot hears nothing until it is raised.",
        now - self._mic_silent_since,
      )

  def _handle_audio_chunk(self, mic: np.ndarray, sample_rate: int) -> None:
    self._last_mic_rms = rms_energy(mic)
    self._watch_mic_silence()
    if self._speech_active and self._last_mic_rms > self._utterance_peak_rms:
      self._utterance_peak_rms = self._last_mic_rms
    self._handle_vad_events(mic)
    # A direction measured while the motors run is the direction of the motors.
    self._respeaker_doa.poll(
      speech_active=self._user_speaking_now() and not self._chassis_moving()
    )
    self._unlock_fresh_speech()
    if (
      self._respeaker_interrupt_enabled
      and self._reply_still_active()
      and not self._respeaker_interrupt_active
      and self._user_speaking_now()
      and self._barge_in_allowed()
    ):
      now = time.monotonic()
      if self._interrupt_holdoff_since <= 0:
        self._interrupt_holdoff_since = now
      if now - self._interrupt_holdoff_since >= self._respeaker_interrupt_holdoff_s:
        self._interrupt_holdoff_since = 0.0
        self._pause_reply_for_interrupt_probe()
    else:
      if not self._respeaker_interrupt_active:
        self._interrupt_holdoff_since = 0.0
    if self._respeaker_interrupt_active:
      if self._reply_still_active() and self._user_speaking_now():
        self._respeaker_interrupt_started_at = time.monotonic()
      elif not self._respeaker_interrupt_heard_text:
        if not self._stt_is_streaming:
          probe_seg = self._stt_finalize()
          if probe_seg and probe_seg.text:
            self._on_transcript(probe_seg)
        if (
          self._respeaker_interrupt_active
          and not self._respeaker_interrupt_heard_text
          and time.monotonic() - self._respeaker_interrupt_started_at >= self._respeaker_interrupt_timeout_s
        ):
          self._resume_reply_after_noise_probe()

    if self._tick_aec_barge_in(mic):
      return
    if self._tick_barge_in_cancel(mic):
      return

    if self._should_process_stt():
      segment = self._process_mic_chunk(mic, sample_rate)
      if segment:
        self._on_transcript(segment)
    elif (
      (
        self.state == PipelineState.LISTENING
        # A reply being prepared, nothing audible yet (SPEAKING starts at the first LLM token).
        or (
          self.state in (PipelineState.THINKING, PipelineState.SPEAKING)
          and self._playback_started_at <= 0
        )
      )
      and not self._tts_playback_active
      and not self._in_post_reply_cooldown()
    ):
      # Also while a reply is being prepared: speech that resumes then needs its onset too.
      self._stt_pre_roll.write(mic)

    self._tick_stt_tail()
    self._tick_gap()
    self._tick_idle_memory()

  def _tick_idle_memory(self) -> None:
    """Summarize recent chat into persistent memory only after sustained quiet."""
    if self._memory_store is None or self._memory_unsaved_turns < self._memory_min_turns:
      return
    if self._last_turn_finished_at <= 0:
      return
    if time.monotonic() - self._last_turn_finished_at < self._memory_idle_s:
      return
    if (
      self.state != PipelineState.LISTENING
      or self._reply_still_active()
      or self._user_speaking_now()
      or bool(self.conversation.draft_user.strip())
    ):
      return
    if self._play is not None and self._play.mode != "idle":
      return
    extract_fn = getattr(self.llm, "extract_memory_facts", None)
    if not callable(extract_fn):
      return
    with self._memory_lock:
      if self._memory_thread is not None and self._memory_thread.is_alive():
        return
      recent = list(self.conversation.messages[-12:])
      if len(recent) < 2:
        self._memory_unsaved_turns = 0
        return
      # Avoid retrying every 20 ms tick if extraction yields no changes or is aborted.
      self._last_turn_finished_at = time.monotonic()
      self._memory_thread = threading.Thread(
        target=self._run_idle_memory_update,
        args=(recent,),
        daemon=True,
        name="puppet-memory",
      )
      self._memory_thread.start()

  def _run_idle_memory_update(self, recent: list) -> None:
    from puppet.llm.memory import parse_memory_facts

    store = self._memory_store
    if store is None:
      return
    lang = str((self.config.get("language") or {}).get("active") or "en")
    messages = store.build_extraction_messages(lang, recent)
    raw = self.llm.extract_memory_facts(messages, max_tokens=160)
    if raw is None:
      return
    facts = parse_memory_facts(raw, max_facts=int((self.config.get("llm") or {}).get("memory_max_facts", 12)))
    if facts:
      changed = store.set_facts(facts)
      if changed:
        set_mem = getattr(self.llm, "set_memory_block", None)
        if callable(set_mem):
          set_mem(store.format_block(lang))
        logger.info("Updated persistent memory (%d facts)", len(store.facts()))
    # Re-warm system KV prefix after idle extraction so the next turn stays fast.
    rewarm = getattr(self.llm, "rewarm_prefix", None)
    if callable(rewarm):
      rewarm()
    self._memory_unsaved_turns = 0

  def listen_once(self, duration_s: float = 5.0) -> None:
    self._open_capture()
    assert self._capture is not None
    self._set_state(PipelineState.LISTENING)
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
      chunk = self._capture.read()
      self._handle_audio_chunk(chunk.samples, chunk.sample_rate)
    final = self._stt_finalize()
    if final:
      self._on_transcript(final)
    self._tick_gap()
    deadline = time.monotonic() + self._stt_gap_s + 0.5
    while self._worker.active and time.monotonic() < deadline:
      time.sleep(0.02)

  def run(self) -> None:
    self._open_capture()
    assert self._capture is not None
    self._set_state(PipelineState.LISTENING)
    logger.info("Puppet listening (streaming mode)")
    self._eyes.ready()
    self._speak_ready_prompt()
    try:
      while True:
        chunk = self._capture.read()
        self._handle_audio_chunk(chunk.samples, chunk.sample_rate)
    except KeyboardInterrupt:
      logger.info("Shutting down")
    finally:
      self.close()

  def close(self) -> None:
    if getattr(self, "_closed", False):
      return
    self._closed = True
    self._worker.stop()
    self._tts_pipeline.stop()
    with self._stt_lock:
      self.stt.close()
    if hasattr(self.llm, "close"):
      self.llm.close()
    if self._capture:
      self._capture.close()
      self._capture = None
    if self._playback:
      self._playback.close()
      self._playback = None
    self._mouth.close()
    self._eyes.close()
    self._respeaker_doa.close()
    if self._play is not None:
      self._play.close()
      self._play = None
    if self._play_scene is not None:
      self._play_scene.stop()
      self._play_scene = None
    if self._drive is not None:
      self._drive.stop()
      self._drive = None
    if self._scene_ingest is not None:
      self._scene_ingest.stop()
      self._scene_ingest = None
    if self._face_scene is not None:
      self._face_scene.stop()
      self._face_scene = None
    if self._log_pub is not None:
      self._log_pub.stop()
      self._log_pub = None
    if self._hearing_link is not None:
      self._hearing_link.stop()
      self._hearing_link = None
    self._voices.close()
