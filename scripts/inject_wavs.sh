#!/usr/bin/env bash
# Silent end-to-end test on the robot: play wav files into the running brain
# instead of the real mic and print what it understood, one line per file.
# The brain's speaker stream is parked on a null sink meanwhile (nothing is
# audible; its output is recorded to /tmp/inject_out.raw, s16le 16 kHz mono).
#
#   ./scripts/inject_wavs.sh clip1.wav clip2.wav        # GAP=8 seconds between clips
#
# Latch the drive e-stop first if the robot must not move: curl -X POST http://127.0.0.1/api/stop
set -euo pipefail
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"

REAL_SRC=$(pactl get-default-source)
REAL_SINK=$(pactl get-default-sink)
IN_MOD=$(pactl load-module module-null-sink sink_name=puppet_test_in rate=16000 channels=2)
OUT_MOD=$(pactl load-module module-null-sink sink_name=puppet_test_out rate=16000 channels=2)
pactl set-default-sink "$REAL_SINK"
pactl set-default-source "$REAL_SRC"
SO=$(pactl list short source-outputs | awk '{print $1}' | head -n1)
SI=$(pactl list short sink-inputs | awk '{print $1}' | head -n1)
REC=""
NOISE=/tmp/puppet_test_room_noise.wav
NOISE_LOOP=""
restore() {
  if [[ -n "$NOISE_LOOP" ]]; then
    rm -f "$NOISE.on"  # the loop ends with the clip that is playing...
    pkill -P "$NOISE_LOOP" 2>/dev/null || true  # ...which stops now
    wait "$NOISE_LOOP" 2>/dev/null || true
  fi
  [[ -n "$REC" ]] && kill "$REC" 2>/dev/null || true
  [[ -n "$SO" ]] && pactl move-source-output "$SO" "$REAL_SRC" || true
  [[ -n "$SI" ]] && pactl move-sink-input "$SI" "$REAL_SINK" || true
  pactl unload-module "$IN_MOD" || true
  pactl unload-module "$OUT_MOD" || true
}
trap restore EXIT

if [[ -z "$SO" ]]; then
  echo "The brain has no open mic stream (is puppet-brain running?)" >&2
  exit 1
fi
pactl move-source-output "$SO" puppet_test_in.monitor
# A real room is never digitally silent, and the speech detector behaves
# differently on exact zeros: keep a room-level noise floor running.
python3 - "$NOISE" <<'PY'
import random, struct, sys, wave
rng = random.Random(7)
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
    w.writeframes(b"".join(struct.pack("<h", int(rng.gauss(0, 26))) for _ in range(16000 * 20)))
PY
touch "$NOISE.on"
( while [[ -e "$NOISE.on" ]] && paplay -d puppet_test_in "$NOISE" 2>/dev/null; do :; done ) &
NOISE_LOOP=$!
[[ -n "$SI" ]] && pactl move-sink-input "$SI" puppet_test_out
parec -d puppet_test_out.monitor --format=s16le --rate=16000 --channels=1 > /tmp/inject_out.raw &
REC=$!
sleep 1

for f in "$@"; do
  T0=$(date "+%Y-%m-%d %H:%M:%S")
  paplay -d puppet_test_in "$f"
  sleep "${GAP:-8}"
  LOG=$(journalctl -u puppet-brain --since "$T0" --no-pager)
  USER_LINE=$(grep -oE "User: .*" <<<"$LOG" | head -n1 || true)
  LATENCY=$(grep -oE "latency [0-9]+ms" <<<"$LOG" | head -n1 || true)
  NOTES=$(grep -oE "second opinion .*|Ignoring .*|Dropping .*|Speech resumed" <<<"$LOG" | tr '\n' ';' | cut -c1-90 || true)
  printf "%-32s | %-40s | %-14s | %s\n" "$(basename "$f" .wav | cut -c1-32)" "${USER_LINE:-(nothing)}" "${LATENCY:--}" "$NOTES"
done
