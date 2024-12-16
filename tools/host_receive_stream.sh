#!/usr/bin/env bash
# Run on host Linux to view fridge camera stream.
#
# Recommended (no extra tools): HTTP MJPEG in browser
#   Board: stream_mode=http_mjpeg, stream_enabled=true
#   Host:  firefox http://<board-ip>:8080/
#
# UDP H.264 mode: try players in order (install any one)
#   sudo apt install vlc
#   sudo apt install ffmpeg
#   sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-libav

set -euo pipefail

PORT="${1:-5000}"
BIND="${2:-0.0.0.0}"

echo "UDP H.264 listen ${BIND}:${PORT}"
echo "If board uses http_mjpeg, open: http://<board-ip>:8080/ in a browser instead."
echo ""

if command -v vlc >/dev/null 2>&1; then
  echo "Using vlc..."
  exec vlc --intf dummy --extraintf http "udp://@${BIND}:${PORT}"
fi

if command -v mpv >/dev/null 2>&1; then
  echo "Using mpv..."
  exec mpv --no-cache --untimed --profile=low-latency \
    "udp://${BIND}:${PORT}?reuse=1"
fi

if command -v gst-launch-1.0 >/dev/null 2>&1; then
  echo "Using gstreamer..."
  exec gst-launch-1.0 -v \
    udpsrc port="${PORT}" caps="application/x-rtp,media=video,encoding-name=H264,payload=96" \
    ! rtph264depay ! avdec_h264 ! videoconvert ! autovideosink sync=false
fi

if command -v ffplay >/dev/null 2>&1; then
  echo "Using ffplay..."
  exec ffplay -fflags nobuffer -flags low_delay -framedrop \
    -f h264 "udp://${BIND}:${PORT}?overrun_nonfatal=1&fifo_size=50000000"
fi

if command -v ffmpeg >/dev/null 2>&1; then
  echo "Using ffmpeg + ffplay pipe..."
  exec bash -c "ffmpeg -loglevel quiet -i udp://${BIND}:${PORT} -f rawvideo -pix_fmt yuv420p - 2>/dev/null | ffplay -f rawvideo -pix_fmt yuv420p -"
fi

cat >&2 <<'EOF'
No player found. Install ONE of:
  sudo apt install vlc
  sudo apt install ffmpeg
  sudo apt install mpv
  sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-good gstreamer1.0-libav

Or use HTTP mode on board (no host tools):
  "stream_mode": "http_mjpeg"
  Host browser: http://<board-ip>:8080/
EOF
exit 1
