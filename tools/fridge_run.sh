#!/usr/bin/env bash
# Wrapper: fix OpenCV runtime libs and launch fridge binaries.
# Usage: ./tools/fridge_run.sh [--rebuild] <fridge_camera_preview|fridge_gesture> [args...]

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build"
OPENCV="${ROOT}/../my_rk_demo/third_party/opencv4-1/lib"
RKNN="${ROOT}/../my_rk_demo/third_party/rknn/lib"

REBUILD=0
if [[ "${1:-}" == "--rebuild" ]]; then
  REBUILD=1
  shift
fi

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 [--rebuild] <fridge_camera_preview|fridge_gesture> [program args...]" >&2
  exit 1
fi

"${ROOT}/tools/setup_runtime_deps.sh" "${BUILD}"

TARGET="${1}"

# Rebuild only when explicitly requested (--clean-first avoids stale .o after config.hpp changes).
if [[ "${REBUILD}" == "1" && -f "${BUILD}/Makefile" ]]; then
  echo "[build] clean rebuild target=${TARGET}"
  cmake --build "${BUILD}" --target "${TARGET}" --clean-first -j"$(nproc 2>/dev/null || echo 4)"
fi

# Rebuild when app sources changed (stream/HUD fixes often touch these).
APP_SRC="${ROOT}/src/application/gesture_app.cpp"
SESSION_SRC="${ROOT}/src/session/session_controller.cpp"
BIN="${BUILD}/${TARGET}"
if [[ -f "${BIN}" && -f "${BUILD}/Makefile" ]]; then
  if [[ ( -f "${APP_SRC}" && "${APP_SRC}" -nt "${BIN}" ) ||
        ( -f "${SESSION_SRC}" && "${SESSION_SRC}" -nt "${BIN}" ) ]]; then
    echo "[build] app sources newer than ${TARGET} — rebuilding"
    cmake --build "${BUILD}" --target "${TARGET}" -j"$(nproc 2>/dev/null || echo 4)"
  fi
fi

# ABI safety: if core headers changed but binary is older, force one incremental rebuild.
ABI_HDR="${ROOT}/include/fridge/core/config.hpp"
if [[ -f "${BIN}" && -f "${ABI_HDR}" && "${ABI_HDR}" -nt "${BIN}" ]]; then
  echo "[build] ${ABI_HDR} newer than ${TARGET} — rebuilding"
  cmake --build "${BUILD}" --target "${TARGET}" --clean-first -j"$(nproc 2>/dev/null || echo 4)"
fi

export LD_LIBRARY_PATH="${BUILD}/deps:${OPENCV}:${RKNN}:${LD_LIBRARY_PATH:-}"
# 相对路径（config、models）以项目根目录为基准
cd "${ROOT}"
exec "${BUILD}/$1" "${@:2}"
