#!/usr/bin/env bash
# One-time: allow non-root access to /dev/gpiochip* for door sensor.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# When invoked via sudo, configure the login user — not root.
TARGET_USER="${SUDO_USER:-${1:-$(whoami)}}"
if [[ "${TARGET_USER}" == "root" ]]; then
  echo "[gpio] error: run as your normal user, e.g.: sudo ./tools/setup_gpio_permissions.sh"
  exit 1
fi

if id -nG "${TARGET_USER}" 2>/dev/null | tr ' ' '\n' | grep -qx gpio \
    && sudo -u "${TARGET_USER}" test -r /dev/gpiochip1 2>/dev/null; then
  echo "[gpio] ${TARGET_USER} already in gpio group and can read /dev/gpiochip1"
  exit 0
fi

echo "[gpio] configuring GPIO access for user: ${TARGET_USER}"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "[gpio] installing udev rule (needs sudo)..."
  exec sudo "$0" "${TARGET_USER}"
fi

groupadd -f gpio
cp "${ROOT}/tools/99-fridge-gpio.rules" /etc/udev/rules.d/99-fridge-gpio.rules
usermod -aG gpio "${TARGET_USER}"
udevadm control --reload-rules
udevadm trigger -c add -s gpio
chmod 660 /dev/gpiochip* 2>/dev/null || true
chgrp gpio /dev/gpiochip* 2>/dev/null || true

if sudo -u "${TARGET_USER}" test -r /dev/gpiochip1 2>/dev/null; then
  echo "[gpio] OK — ${TARGET_USER} can read /dev/gpiochip1"
  echo "[gpio] open a new login shell (log out/in) or run: newgrp gpio"
else
  echo "[gpio] rule installed for ${TARGET_USER}; log out/in, then run: newgrp gpio"
fi
