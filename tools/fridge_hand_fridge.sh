#!/usr/bin/env bash
# hand_fridge 效果：本地窗口 + 手部框 + inside/outside + 放入/取出
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export DISPLAY="${DISPLAY:-:0}"
exec "${ROOT}/tools/fridge_run.sh" fridge_gesture \
  --config "${ROOT}/config/default.json" \
  "$@"
