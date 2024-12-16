#!/usr/bin/env bash
# Create compatibility symlinks for bundled OpenCV 4.10 (my_rk_demo).
# Run once after build, or automatically via fridge_run.sh

set -euo pipefail

BUILD_DIR="${1:-$(cd "$(dirname "$0")/../build" && pwd)}"
DEPS_DIR="${BUILD_DIR}/deps"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OPENCV_LIB="${OPENCV_LIB:-${ROOT}/../my_rk_demo/third_party/opencv4-1/lib}"
mkdir -p "${DEPS_DIR}"

link() {
  local name="$1"
  local target="$2"
  ln -sfn "${target}" "${DEPS_DIR}/${name}"
}

# IEEE1394: board has .so.25, OpenCV was linked against .so.22
if [[ -f /usr/lib/aarch64-linux-gnu/libdc1394.so.25 ]]; then
  link "libdc1394.so.22" "/usr/lib/aarch64-linux-gnu/libdc1394.so.25"
elif [[ -f /lib/aarch64-linux-gnu/libdc1394.so.25 ]]; then
  link "libdc1394.so.22" "/lib/aarch64-linux-gnu/libdc1394.so.25"
else
  echo "[setup_runtime_deps] install: sudo apt install libdc1394-25" >&2
fi

# Do NOT symlink libIlmImf-2_3 -> 2_5 (ABI mismatch). HTTP JPEG uses ffmpeg, not imgcodecs.
# Patched videoio: drop imgcodecs NEEDED so V4L2 capture works without OpenEXR 2.3 on board.
VIDEOIO_SRC="${OPENCV_LIB}/libopencv_videoio.so.410"
VIDEOIO_DST="${DEPS_DIR}/libopencv_videoio.so.410"
if [[ -f "${VIDEOIO_SRC}" ]]; then
  cp -f "${VIDEOIO_SRC}" "${VIDEOIO_DST}"
  if command -v patchelf >/dev/null 2>&1; then
    patchelf --remove-needed libopencv_imgcodecs.so.410 "${VIDEOIO_DST}" 2>/dev/null || true
  else
    echo "[setup_runtime_deps] install patchelf to strip imgcodecs from videoio" >&2
  fi
  link "libopencv_videoio.so" "${VIDEOIO_DST}"
fi

HIGHGUI_SRC="${OPENCV_LIB}/libopencv_highgui.so.410"
HIGHGUI_DST="${DEPS_DIR}/libopencv_highgui.so.410"
if [[ -f "${HIGHGUI_SRC}" ]]; then
  cp -f "${HIGHGUI_SRC}" "${HIGHGUI_DST}"
  if command -v patchelf >/dev/null 2>&1; then
    patchelf --remove-needed libopencv_imgcodecs.so.410 "${HIGHGUI_DST}" 2>/dev/null || true
  fi
  link "libopencv_highgui.so" "${HIGHGUI_DST}"
fi

# FFmpeg 4.4 (libav*58) required by bundled opencv_videoio
for lib in libavcodec.so.58 libavformat.so.58 libavutil.so.56 libswscale.so.5; do
  if [[ -f "/usr/lib/aarch64-linux-gnu/${lib}" ]]; then
    link "${lib}" "/usr/lib/aarch64-linux-gnu/${lib}"
  fi
done

echo "[setup_runtime_deps] OK -> ${DEPS_DIR}"
