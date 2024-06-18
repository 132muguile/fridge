#!/usr/bin/env bash
# HTTP 推流（浏览器观看），叠加与 hand_fridge 相同的检测标注
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
PORT="$(grep -E '"stream_http_port"' "${ROOT}/config/default.json" | grep -oE '[0-9]+' | head -1)"
PORT="${PORT:-8080}"

gpio_readable() {
  test -r /dev/gpiochip1 2>/dev/null
}

in_gpio_group() {
  getent group gpio 2>/dev/null | grep -qE '[,:]'"${USER}"'(,|$)'
}

run_app() {
  echo "============================================"
  echo "  完整页面（含侧栏）: http://${IP:-<board-ip>}:${PORT}/"
  echo "  勿直接打开 /stream — 那只是纯视频，没有侧栏"
  echo "  Door closed: continuous item detection; open: hand gesture"
  echo "============================================"
  exec "${ROOT}/tools/fridge_run.sh" fridge_gesture \
    --config "${ROOT}/config/default.json" \
    --stream \
    --no-display \
    "$@"
}

if gpio_readable; then
  run_app "$@"
fi

if in_gpio_group; then
  echo "[gpio] /dev/gpiochip1 not readable in this shell; activating group via sg gpio"
  QUOTED=( "$(printf '%q' "${ROOT}/tools/fridge_stream.sh")" )
  for a in "$@"; do QUOTED+=( "$(printf '%q' "$a")" ); done
  exec sg gpio -c "cd $(printf '%q' "$ROOT") && ${QUOTED[*]}"
fi

echo "[gpio] /dev/gpiochip1 not readable (door sensor needs GPIO access)"
echo "       Run once: sudo ${ROOT}/tools/setup_gpio_permissions.sh"
echo "       Then log out/in, or: newgrp gpio"
exit 1
