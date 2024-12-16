#!/usr/bin/env bash
# HTTP 推流（浏览器观看），叠加与 hand_fridge 相同的检测标注
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
PORT="$(grep -E '"stream_http_port"' "${ROOT}/config/default.json" | grep -oE '[0-9]+' | head -1)"
PORT="${PORT:-8080}"

echo "============================================"
echo "  Stream: http://${IP:-<board-ip>}:${PORT}/"
echo "  (same overlays as hand_fridge window)"
echo "============================================"

exec "${ROOT}/tools/fridge_run.sh" fridge_gesture \
  --config "${ROOT}/config/default.json" \
  --stream \
  --no-display \
  "$@"
