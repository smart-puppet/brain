#!/usr/bin/env bash
# Build whisper.cpp and the puppet_whisper Python binding.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BINDING_BUILD="$ROOT/build/whisper"
LOCK_FILE="$ROOT/vendor/native/whisper.lock"
WHISPER_SRC="${WHISPER_SRC:-$ROOT/vendor/native/whisper.cpp}"

if [[ -f "$LOCK_FILE" ]]; then
  # shellcheck disable=SC1090
  source "$LOCK_FILE"
  if [[ ! -d "$WHISPER_SRC/.git" ]]; then
    mkdir -p "$(dirname "$WHISPER_SRC")"
    git clone --depth 1 "$WHISPER_CPP_REPO" "$WHISPER_SRC"
  fi
fi

WHISPER_CUDA="${WHISPER_CUDA:-auto}"
WHISPER_CUDA_ARCH="${WHISPER_CUDA_ARCH:-87}"
CUDACXX="${CUDACXX:-/usr/local/cuda/bin/nvcc}"

if [[ "$WHISPER_CUDA" == "auto" ]]; then
  if [[ -x "$CUDACXX" ]]; then
    WHISPER_CUDA=1
  else
    WHISPER_CUDA=0
  fi
fi

if [[ "$WHISPER_CUDA" == "1" ]]; then
  WHISPER_BUILD="${WHISPER_BUILD:-$ROOT/build/native/whisper-cuda}"
else
  WHISPER_BUILD="${WHISPER_BUILD:-$ROOT/build/native/whisper-cpu}"
fi

echo "==> Building whisper.cpp in $WHISPER_BUILD"
mkdir -p "$WHISPER_BUILD"

CMAKE_ARGS=(
  -DCMAKE_BUILD_TYPE=Release
  -DBUILD_SHARED_LIBS=ON
  -DWHISPER_BUILD_EXAMPLES=OFF
  -DWHISPER_BUILD_TESTS=OFF
)

if [[ "$WHISPER_CUDA" == "1" ]]; then
  echo "    CUDA: ON (arch=${WHISPER_CUDA_ARCH}, compiler=${CUDACXX})"
  CMAKE_ARGS+=(
    -DGGML_CUDA=ON
    -DCMAKE_CUDA_COMPILER="$CUDACXX"
    -DCMAKE_CUDA_ARCHITECTURES="$WHISPER_CUDA_ARCH"
  )
else
  echo "    CUDA: OFF"
fi

cmake -S "$WHISPER_SRC" -B "$WHISPER_BUILD" "${CMAKE_ARGS[@]}"
cmake --build "$WHISPER_BUILD" -j"$(nproc)" --target whisper

echo "==> Building puppet_whisper pybind11 module"
PYTHON="${PYTHON:-python}"
if ! "$PYTHON" -c "import pybind11" 2>/dev/null; then
  "$PYTHON" -m pip install pybind11
fi
PYBIND11_DIR="$("$PYTHON" -m pybind11 --cmakedir)"
PYTHON_EXECUTABLE="$("$PYTHON" -c 'import sys; print(sys.executable)')"

mkdir -p "$BINDING_BUILD"
cmake -S "$ROOT/bindings/whisper" -B "$BINDING_BUILD" \
  -DWHISPER_ROOT="$WHISPER_BUILD" \
  -DWHISPER_SRC="$WHISPER_SRC" \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$PYTHON_EXECUTABLE" \
  -Dpybind11_DIR="$PYBIND11_DIR"
cmake --build "$BINDING_BUILD" -j"$(nproc)"

echo "==> Installing puppet_whisper into active Python environment"
SITE_PACKAGES="$("$PYTHON" -c 'import site; print(site.getsitepackages()[0])')"
LIB_DEST="$SITE_PACKAGES/puppet_whisper_libs"
mkdir -p "$LIB_DEST"

# A running brain has these libraries mapped. Copying over them in place crashes
# it at its next transcription (SIGSEGV), so: leave an identical file alone, and
# replace a changed one by renaming a fresh copy over it (the running process
# keeps the old file until it restarts).
install_lib() {
  local src="$1" dst="$2/$(basename "$1")"
  if [[ ! -L "$src" && -f "$dst" && ! -L "$dst" ]] && cmp -s "$src" "$dst"; then
    return 0
  fi
  if [[ -L "$src" && -L "$dst" && "$(readlink "$src")" == "$(readlink "$dst")" ]]; then
    return 0
  fi
  cp -a "$src" "$dst.new.$$"
  mv -f "$dst.new.$$" "$dst"
  echo "installed $(basename "$dst")"
}

for lib in "$WHISPER_BUILD"/bin/libwhisper.so* "$WHISPER_BUILD"/bin/libggml*.so*; do
  if [[ -e "$lib" ]]; then
    install_lib "$lib" "$LIB_DEST"
  fi
done

MODULE="$(find "$BINDING_BUILD" -maxdepth 1 -name 'puppet_whisper*.so' -print -quit)"
if [[ -z "$MODULE" ]]; then
  echo "puppet_whisper module not found in $BINDING_BUILD" >&2
  exit 1
fi
install_lib "$MODULE" "$SITE_PACKAGES"

"$PYTHON" -c "import puppet_whisper; print('puppet_whisper OK')"
echo "Done."
