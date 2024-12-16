#!/usr/bin/env bash
# Wrapper: fix OpenCV runtime libs and launch fridge binaries.
# Usage: ./tools/fridge_run.sh fridge_camera_preview [args...]

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="${ROOT}/build"
OPENCV="${ROOT}/../my_rk_demo/third_party/opencv4-1/lib"
RKNN="${ROOT}/../my_rk_demo/third_party/rknn/lib"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <fridge_camera_preview|fridge_gesture> [program args...]" >&2
  exit 1
fi

"${ROOT}/tools/setup_runtime_deps.sh" "${BUILD}"

export LD_LIBRARY_PATH="${BUILD}/deps:${OPENCV}:${RKNN}:${LD_LIBRARY_PATH:-}"
# 相对路径（config、models）以项目根目录为基准
cd "${ROOT}"
exec "${BUILD}/$1" "${@:2}"
