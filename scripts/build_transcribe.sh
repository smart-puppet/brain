#!/usr/bin/env bash
# Build transcribe.cpp (shared libtranscribe) and install its Python binding.
# Only needed for stt.second_opinion (a second ASR model asked when Whisper is unsure).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_FILE="$ROOT/vendor/native/transcribe.lock"
TRANSCRIBE_SRC="${TRANSCRIBE_SRC:-$ROOT/vendor/native/transcribe.cpp}"

# shellcheck disable=SC1090
source "$LOCK_FILE"
if [[ ! -d "$TRANSCRIBE_SRC/.git" ]]; then
  mkdir -p "$(dirname "$TRANSCRIBE_SRC")"
  git clone "$TRANSCRIBE_CPP_REPO" "$TRANSCRIBE_SRC"
  git -C "$TRANSCRIBE_SRC" checkout --quiet "$TRANSCRIBE_CPP_COMMIT"
fi

# CPU by default: the second model then runs next to Whisper (GPU) instead of
# queueing behind it, and the CUDA build takes over an hour on a Jetson.
TRANSCRIBE_CUDA="${TRANSCRIBE_CUDA:-0}"
TRANSCRIBE_CUDA_ARCH="${TRANSCRIBE_CUDA_ARCH:-87}"
CUDACXX="${CUDACXX:-/usr/local/cuda/bin/nvcc}"

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DTRANSCRIBE_BUILD_SHARED=ON
  -DTRANSCRIBE_BUILD_TESTS=OFF
  -DTRANSCRIBE_BUILD_EXAMPLES=OFF
  -DTRANSCRIBE_BUILD_TOOLS=OFF
  -DGGML_NATIVE=ON
)
if [[ "$TRANSCRIBE_CUDA" == "1" ]]; then
  TRANSCRIBE_BUILD="${TRANSCRIBE_BUILD:-$ROOT/build/native/transcribe-cuda}"
  echo "==> Building transcribe.cpp in $TRANSCRIBE_BUILD (CUDA arch=${TRANSCRIBE_CUDA_ARCH})"
  CMAKE_ARGS+=(
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_COMPILER="$CUDACXX"
    -DCMAKE_CUDA_ARCHITECTURES="$TRANSCRIBE_CUDA_ARCH"
  )
else
  TRANSCRIBE_BUILD="${TRANSCRIBE_BUILD:-$ROOT/build/native/transcribe-cpu}"
  echo "==> Building transcribe.cpp in $TRANSCRIBE_BUILD (CPU)"
fi

mkdir -p "$TRANSCRIBE_BUILD"
cmake -S "$TRANSCRIBE_SRC" -B "$TRANSCRIBE_BUILD" "${CMAKE_ARGS[@]}"
cmake --build "$TRANSCRIBE_BUILD" -j"${TRANSCRIBE_JOBS:-$(nproc)}"

echo "==> Installing the transcribe_cpp Python binding"
PYTHON="${PYTHON:-python}"
# --no-deps: the binding's native-provider wheel is replaced by the library built above.
"$PYTHON" -m pip install --no-deps "$TRANSCRIBE_SRC/bindings/python"

LIB="$TRANSCRIBE_BUILD/src/libtranscribe.so"
TRANSCRIBE_LIBRARY="$LIB" "$PYTHON" -c "import transcribe_cpp; print('transcribe_cpp', transcribe_cpp.__version__, 'OK')"
echo "Done. Set stt.second_opinion.library to: ${LIB#"$ROOT"/}"
