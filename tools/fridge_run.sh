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

# Rebuild only when explicitly requested.
if [[ "${REBUILD}" == "1" && -f "${BUILD}/Makefile" ]]; then
  cmake --build "${BUILD}" --target fridge_gesture -j"$(nproc 2>/dev/null || echo 4)" 2>&1 | tail -3
fi

export LD_LIBRARY_PATH="${BUILD}/deps:${OPENCV}:${RKNN}:${LD_LIBRARY_PATH:-}"
# 相对路径（config、models）以项目根目录为基准
cd "${ROOT}"
exec "${BUILD}/$1" "${@:2}"
