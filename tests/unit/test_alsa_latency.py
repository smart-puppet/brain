from puppet.core.audio.alsa_latency import (
  _load_module_tokens,
  alsa_card_args_need_reload,
  fragment_bytes,
  parse_alsa_card_modules,
  parse_hw_params,
  parse_pulse_sinks,
  pick_respeaker_pulse_name,
  pulse_card_fragment_bytes,
  rewrite_alsa_card_args,
)

_HW_HUGE = """\
access: MMAP_INTERLEAVED
format: S16_LE
subformat: STD
channels: 2
rate: 16000 (16000/1)
period_size: 16000
buffer_size: 32000
"""

_SINKS = """\
Sink #1
	Name: alsa_output.platform-sound.analog-stereo
	Sample Specification: s16le 2ch 44100Hz
	Owner Module: 9
		alsa.device = "0"
		alsa.card = "2"

Sink #2
	Name: alsa_output.usb-Seeed_Studio_reSpeaker_XVF3800_4-Mic_Array_114993701261700006-00.analog-stereo
	Sample Specification: s16le 2ch 16000Hz
	Owner Module: 22
		alsa.device = "0"
		alsa.card = "0"
"""

_MODULES = """\
9	module-alsa-card	device_id="2" name="platform-sound" card_name="alsa_card.platform-sound" namereg_fail=false tsched=yes use_ucm=yes
22	module-alsa-card	device_id="0" name="usb-Seeed_Studio_reSpeaker_XVF3800_4-Mic_Array_114993701261700006-00" card_name="alsa_card.usb-Seeed" namereg_fail=false tsched=yes use_ucm=yes
"""


def test_parse_hw_params_one_second_period() -> None:
  params = parse_hw_params(_HW_HUGE)
  assert params is not None
  assert params.period_size == 16000
  assert params.buffer_size == 32000
  assert params.period_ms == 1000.0
  assert params.buffer_ms == 2000.0


def test_parse_hw_params_closed() -> None:
  assert parse_hw_params("closed\n") is None


def test_parse_pulse_respeaker_sink() -> None:
  sinks = parse_pulse_sinks(_SINKS)
  assert sinks[1].card == 0
  assert sinks[1].owner_module == 22
  assert sinks[1].rate == 16000
  assert sinks[1].channels == 2


def test_fragment_bytes_20ms_16k_stereo() -> None:
  assert fragment_bytes(rate=16000, channels=2, sample_format="s16le", period_ms=20) == 1280


def test_pulse_card_fragment_bytes_accounts_for_daemon_rate() -> None:
  # 25ms at 44.1 kHz stereo s16le = 4408 bytes -> yields ~25ms at 16 kHz on XVF3800.
  assert pulse_card_fragment_bytes(rate=16000, channels=2, sample_format="s16le", period_ms=25) == 4408
  assert alsa_card_args_need_reload(
    'device_id="0" tsched=no fragment_size=1280 fragments=3',
    fragment_size=4408,
    fragments=4,
  )


def test_rewrite_disables_tsched_and_sets_short_period() -> None:
  modules = parse_alsa_card_modules(_MODULES)
  args = rewrite_alsa_card_args(modules[22], fragment_size=1280, fragments=3)
  assert "tsched=no" in args
  assert "tsched=yes" not in args
  assert "fragment_size=1280" in args
  assert "fragments=3" in args
  assert "device_id=\"0\"" in args


def test_load_module_tokens_keep_embedded_equals() -> None:
  tokens = _load_module_tokens(
    'device_id="0" card_properties="module-udev-detect.discovered=1" tsched=no'
  )
  assert "device_id=0" in tokens
  assert 'card_properties="module-udev-detect.discovered=1"' in tokens
  assert "tsched=no" in tokens


def test_need_reload_when_tsched_yes() -> None:
  assert alsa_card_args_need_reload(
    'device_id="0" tsched=yes',
    fragment_size=1280,
    fragments=3,
  )
  assert not alsa_card_args_need_reload(
    'device_id="0" tsched=no fragment_size=1280 fragments=3',
    fragment_size=1280,
    fragments=3,
  )


def test_pick_respeaker_pulse_name() -> None:
  short = (
    "1\talsa_output.platform-sound.analog-stereo\tmodule-alsa-card.c\n"
    "7\talsa_output.usb-Seeed_Studio_reSpeaker_XVF3800_4-Mic_Array_x-00.analog-stereo"
    "\tmodule-alsa-card.c\n"
  )
  assert pick_respeaker_pulse_name(short).endswith("analog-stereo")
  assert "reSpeaker" in pick_respeaker_pulse_name(short)


def _fake_pactl(state: dict, calls: list):
  sources = (
    "6\talsa_output.usb-Seeed_Studio_reSpeaker_XVF3800-00.analog-stereo.monitor\tmodule-alsa-card.c\n"
    "7\talsa_input.usb-Seeed_Studio_reSpeaker_XVF3800-00.analog-stereo\tmodule-alsa-card.c\n"
  )

  def _pactl(*args: str) -> str:
    calls.append(args)
    if args[:3] == ("list", "sources", "short"):
      return sources
    if args[0] == "get-source-volume":
      return f"Volume: front-left: 0 / {state['percent']}% / -inf dB,   front-right: 0 / {state['percent']}% / -inf dB"
    if args[0] == "get-source-mute":
      return "Mute: yes" if state["muted"] else "Mute: no"
    if args[0] == "set-source-volume":
      state["percent"] = int(args[2].rstrip("%"))
    if args[0] == "set-source-mute":
      state["muted"] = args[2] == "1"
    return ""

  return _pactl


def test_mic_volume_floor_restores_zeroed_mic(monkeypatch) -> None:
  from puppet.core.audio import alsa_latency

  state = {"percent": 0, "muted": False}
  calls: list = []
  monkeypatch.setattr(alsa_latency, "_pactl", _fake_pactl(state, calls))

  assert alsa_latency.ensure_mic_volume_floor({"mic_volume_floor_percent": 30}) == 100
  assert state == {"percent": 100, "muted": False}
  # The capture source is targeted, never the speaker monitor.
  assert all(".monitor" not in " ".join(call) for call in calls if call[0].startswith("set-"))


def test_mic_volume_floor_leaves_healthy_mic_alone(monkeypatch) -> None:
  from puppet.core.audio import alsa_latency

  state = {"percent": 85, "muted": False}
  calls: list = []
  monkeypatch.setattr(alsa_latency, "_pactl", _fake_pactl(state, calls))

  assert alsa_latency.ensure_mic_volume_floor({"mic_volume_floor_percent": 30}) == 85
  assert not any(call[0].startswith("set-") for call in calls)


def test_mic_volume_floor_unmutes_and_can_be_disabled(monkeypatch) -> None:
  from puppet.core.audio import alsa_latency

  state = {"percent": 90, "muted": True}
  calls: list = []
  monkeypatch.setattr(alsa_latency, "_pactl", _fake_pactl(state, calls))

  assert alsa_latency.ensure_mic_volume_floor({}) is None  # default: a muted mic stays muted
  assert state["muted"] is True
  assert alsa_latency.ensure_mic_volume_floor({"mic_volume_floor_percent": 30}) == 100
  assert state["muted"] is False
