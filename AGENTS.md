# Working on elmo-brain

## Tests

The robot (`ssh puppet`, checkout at `~/Projects/01-Puppet/brain`) has the full
environment: `cd ~/Projects/01-Puppet/brain && .venv/bin/pytest tests/unit -q`.

The repository's local `.venv` has no pytest, pyaudio or paho-mqtt. For a local
run, create a throwaway environment and point `PYTHONPATH` at `src`:

```bash
uv venv --python 3.11 /tmp/elmo-test
uv pip install --python /tmp/elmo-test/bin/python numpy pyyaml piper-tts onnxruntime paho-mqtt pytest pyusb smbus2 pyaudio pybind11
PYTHONPATH=src /tmp/elmo-test/bin/python -m pytest tests/unit -q
```

A CPU build of the STT binding for local end-to-end checks:
`PYTHON=/tmp/elmo-test/bin/python WHISPER_CUDA=0 ./scripts/build_whisper.sh`.

## Deploying to the robot

`rsync` the changed files to `puppet:~/Projects/01-Puppet/brain/`, run the unit
tests there, then restart the brain with
`curl -X POST http://127.0.0.1/api/brain/restart` on the robot. A restart makes
the robot speak its ready prompt. Rebuild `puppet_whisper` on the robot
(`PYTHON=.venv/bin/python ./scripts/build_whisper.sh`) whenever
`bindings/whisper/` changes.

## Testing the voice pipeline on the robot without a person

`./scripts/inject_wavs.sh a.wav b.wav` plays 16 kHz wav files into the running
brain in place of the mic and prints the transcript, the turn latency and any
gate that fired. Nothing is audible. Latch the drive e-stop first when the robot
is on a cable (`curl -X POST http://127.0.0.1/api/stop`; release with
`/api/clear`): face-the-speaker still reads the real microphone array.

Per-utterance detail (`WhisperStt transcribed ...`, VAD start/end, second
opinion) is in `journalctl -u puppet-brain` at DEBUG.

## Optional second STT model

`PYTHON=.venv/bin/python ./scripts/build_transcribe.sh` builds the CPU
libtranscribe (about 5 minutes on the Jetson; the CUDA variant takes over an
hour and is not needed). The model file is listed in `docs/deployment.md`.

## Stories and songs

- Stories: `brain/stories/stories.<de|fr|en>.txt` (format in `src/puppet/stories.py`).
  The profile key `child_age` picks the age band; `brain/stories/read_<child>.json`
  holds what the child has heard.
- Songs: `brain/songs/songs.de.json` plus one wav per song (format in
  `src/puppet/songs.py`). They are recordings: the voice cannot sing live.
  To add or change one, on the PC in `elmo-audio/sing/` (not in git):
  `songs_de.py` (words and notes) → `sing.py` (first pass with the Piper voice)
  → `convert.sh` (trained singing voice, RVC model in `rvc/`) → `package.py`
  (loudness, jaw movements, writes `brain/songs/`), then copy `brain/songs/` to
  the robot. `check_pitch.py` compares a render with its score.
- Both live under `brain/`, which is not in git.
- Recorded exclamations ("Ooh,", "Juhu!", "Haha!", "Oh ja!"): `models/tts/clips/de/`
  (`clips.json` + wavs, not in git), used by `src/puppet/tts/exclamations.py`.
  Made on the PC with `elmo-audio/clips/make_interjections.py` (voice clone,
  several takes, checked automatically) and `package.py` (picks takes, loudness).
- Dancing (`src/puppet/play/dance.py`) plays one of the songs; the beat comes
  from `bpm` in `songs.de.json`.

## Follow, hide and seek, dancing, moving on request

- What the child may ask for with the wheels is read from the child's words in
  `src/puppet/play/intents.py` (follow, hide and seek, forward, back) and
  `src/puppet/play/dance.py`; the LLM's `<<follow>>` tags still work but it
  emits them too rarely to rely on.
- `tests/sim/play_sim.py` runs follow and hide and seek in simulated rooms:
  `PYTHONPATH=src python tests/sim/play_sim.py --runs 200 --show 2`. Change the
  policy (`src/puppet/play/policy.py`, `stations.py`) against it, then try on
  the robot; it is a model, not the living room.

## Camera, distance sensor, calibration

- A VL53L8CX time-of-flight sensor (8 x 8 zones, 45 degrees) sits under the
  camera on I2C bus 7, address 0x29, shared with the mouth board. It needs 5 V
  on VIN; on 3.3 V it never answers. Eyes owns it (`eyes/nav/tof.py`, native
  reader built from `eyes/tof/` with `make`), corrects the depth network's
  distances with it and puts both into `ranges` of `robot/nav/scene`; the
  sensor's own frames go out on `robot/nav/tof` (`ahead_m`, `cliff_m`).
- The Calibrate button of the HMI (`POST /api/calibrate`) needs the 200 mm
  ChArUco board flat on the floor about 1 m ahead and some light; the result
  is `eyes/calibration.json` (not in git). The inputs of the last run are in
  `/tmp/eyes_calibration/` on the robot.
- `play.nav` distances are true metres from the point between the wheels:
  the puppet is 22 cm wide, camera and sensor look out 10 cm ahead of it.
- The navigator simulation models the sensor too. Eyes tests:
  `cd ~/Projects/01-Puppet/eyes && python3 -m pytest tests debug_web -q`.
- Restart eyes with `kill -9 $(pgrep -f "^/usr/bin/python3 app.py")`
  (systemd brings it back; there is no sudo). Never `pkill -f` a pattern that
  the command line itself contains: it kills the shell that runs it.

## Open on the robot (31.12.2026: the wheels have not turned since 30.12.)

- Free roaming works with camera and distance sensor (4.3 m in 90 s in a
  cluttered room) but rolls slowly, 0.06 m/s in the middle. Both planned
  changes are in the code since 2.1. (`explore_open_weight` 25, `slow_m`
  0.65: 17 % more ground in the simulator) and have not driven.
- Play fixes of 2.1., from a logged morning of the children playing (branch
  `play-fixes`, on top of what the robot runs): follow keeps 0.55 m instead of
  0.9, hide and seek counts to twenty and looks round before it finds whoever
  still stands there, no `BodyStatus` line for the LLM, the jaw's servo keeps
  its signal 0.3 s after it is sent shut. None of it has run on the robot.
  Still open from that log: in follow the puppet stands for a third of the
  time because somebody is talking (`_nav_hold` "listen").
- The last navigator fix (no turn-rate smoothing coming out of a turn on the
  spot) is on the robot now but has never driven. Calibrate once before
  driving (`eyes/calibration.json` stays on the robot).
- Step-down detection has never met a real step.
- How a game went is in the journal: `Play <mode> → <reason> ... person=`
  every 2 s and at every change of reason. Sum the time per reason before
  changing anything ("close" and "listen" were 73 % of a game of following).
- The eye displays have only been checked from the log (moods at the right
  moments), not by looking at them during a conversation. The Hase profile
  (de_2, fr_2) has not been spoken with on the robot.
- Stories, songs and the voice are still Elmo's in every profile.
- wink has no GitHub repository yet: `git push -u origin main` in
  `~/Projects/01-Puppet/wink` once `smart-puppet/wink` exists.

## Eye displays and personas

- The eyes are two round displays on an ESP32 (the wink repository, checkout at
  `~/Projects/01-Puppet/wink`, installed into the brain's `.venv` with
  `pip install pyserial==3.5 && pip install -e ../wink`). `src/puppet/expression/`
  drives them: `moods.py` reads a feeling from the words, `director.py` listens
  on the pipeline's event bus, `displays.py` owns the serial port on its own
  thread. Nothing there may block: handlers run on the audio thread.
- The brain logs `Eye displays: connected on ...` when it starts listening and
  `Eyes: <mood>` at DEBUG for every change. Without the board it runs the same
  and connects when the board appears.
- The Jetson kernel has no CH340 driver: `wink/tools/jetson/build-ch341.sh`,
  then `sudo sh install-ch341.sh` once (also names the port `/dev/wink`).
- Only one program can talk to the eyes: `python -m wink ...` while the brain
  runs steals its answers (the brain reconnects by itself).
- The ESP32 is only looked for on an ESP32 board's USB chip (`known_only`):
  never let anything probe `/dev/ttyACM0`, that is the motor controller.
- Persona prompts: `config/language/*.yaml` (Kace, in git) and the overlays in
  `brain/*.yaml` on the robot (Elmo for Zoé, Hase for Maélie; not in git, the
  previous ones are `*.bak-v5`). `persona_name` is what the child calls the
  puppet: the recogniser is primed with it and "Hase, tanz!" is understood
  like "Elmo, tanz!". Spoken stock lines must not contain a name.
- Tune a prompt against the real model without the robot:
  `PYTHONPATH=src python scripts/try_persona.py --profile <profile.yaml> --model <gguf>`
  (CPU is fine: `--gpu-layers 0`). The replies should answer the child, not
  talk about the puppet.
- `puppet.min_first_phrase_chars` is 3 so that an opening "Hm," or "Oh!" (a
  recording) plays while the sentence behind it is still generated.
- While the LLM loads, llama.cpp silences stderr: log lines from other threads
  in those seconds never reach the journal.

## Slow replies: look at the end of the turn first

- The latency line in the log starts at the end of the child's speech as the
  detector sees it. When replies feel slow, compare `VAD speech start` / `end`
  and the seconds in `WhisperStt transcribed <n>s audio` with what was said: a
  television kept utterances open for 10 to 16 s while LLM and voice took 0.5 s.
- `vad.near_talker` ends a turn when only background speech is left and keeps
  it from reopening the turn (`Only background speech left` in the log). It
  works while the talker is several times louder at the mic than the
  background; a child far from the robot with a loud television is as before.
- `Speech resumed before the reply started` holds a reply for up to
  `puppet.continuation_max_wait_ms` (6 s).

## Things that bite

- Never change files under the robot's `.venv` or `build/` while the brain runs
  and leave it running: restart it right after (`/api/brain/restart`), or it
  crashes at the next utterance. `scripts/build_whisper.sh` only replaces
  libraries that changed, by rename, for this reason.
- `brain/` (persona overlays, memory) and `models/` are gitignored and hold
  personal data. Never commit them.
- The Eye HMI mic and speaker sliders write PulseAudio volumes that persist
  across reboots, and the owner parks both at 0% to mute the robot. Check
  `pactl get-source-volume @DEFAULT_SOURCE@` and `pactl get-sink-volume
  @DEFAULT_SINK@` before debugging "deaf" or "mute", and never change them:
  `scripts/inject_wavs.sh` works with both at 0%.
- The STT gates (`stt.whisper.min_rms`, the VAD gain) are tuned for the mic
  slider at 100%.
- Restarting the brain resets the ReSpeaker over USB and reloads its Pulse card,
  so streams attached before the restart (e.g. `parec` on the monitor) are moved
  to another device.
