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

## Open on the robot (30.12.2026, the battery ran out mid-test)

- Free roaming works with camera and distance sensor (4.3 m in 90 s in a
  cluttered room) but rolls slowly, 0.06 m/s in the middle. Two changes were
  planned and not tried: weigh open room more in the heading cost of `_steer`
  when exploring (the `10.0 * clear` term, try 25), and reach full speed with
  less room ahead (`play.nav.slow_m` 0.9, try 0.65).
- The last navigator fix (no turn-rate smoothing coming out of a turn on the
  spot) is committed but was never on the robot: deploy brain and eyes from
  git, then calibrate once (`eyes/calibration.json` stays on the robot).
- Not driven for real since the sensor: follow, hide and seek, going toward a
  voice. Step-down detection has never met a real step.
- The drive repository on the robot has the velocity-mode firmware and bridge
  uncommitted.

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
