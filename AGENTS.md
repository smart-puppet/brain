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
