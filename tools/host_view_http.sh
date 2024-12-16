#!/usr/bin/env bash
# Open IMX415 HTTP MJPEG stream in default browser (host Linux).
# Usage: ./host_view_http.sh <board-ip> [port]

BOARD_IP="${1:?board IP required, e.g. 192.168.1.50}"
PORT="${2:-8080}"
URL="http://${BOARD_IP}:${PORT}/"

echo "Stream URL: ${URL}"
if command -v xdg-open >/dev/null 2>&1; then
  xdg-open "${URL}"
elif command -v firefox >/dev/null 2>&1; then
  firefox "${URL}" &
elif command -v chromium-browser >/dev/null 2>&1; then
  chromium-browser "${URL}" &
else
  echo "Open this URL manually in any browser."
fi
