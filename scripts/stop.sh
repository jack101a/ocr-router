#!/usr/bin/env bash
# Temporary OCR router cleanup: stops server + cloudflared tunnel processes.
set -u
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

stop_pid() {
  local name="$1"
  local pidfile="$DIR/${name}.pid"
  [[ -f "$pidfile" ]] || return 0
  local pid
  pid="$(cat "$pidfile" 2>/dev/null || true)"
  if [[ -n "${pid:-}" ]] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 25); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.2
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pidfile"
}

stop_pid logs/tunnel_hold
stop_pid logs/bootstrap_tunnel
stop_pid server
stop_pid tunnel

# Stop transient user scope if it somehow lingers (never touches anything else).
if [[ -n "${XDG_RUNTIME_DIR:-}" && -S "${XDG_RUNTIME_DIR}/bus" ]]; then
  DBUS_SESSION_BUS_ADDRESS="unix:path=${XDG_RUNTIME_DIR}/bus" \
    systemctl --user stop ocr-router-server.scope >/dev/null 2>&1 || true
fi
exit 0
