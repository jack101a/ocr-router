#!/usr/bin/env bash
# Temporary helper: create a Cloudflare Quick Tunnel and wait until its public
# DNS record exists before the test suite touches the system resolver.
set -u
cd "$(dirname "$0")"

STATUS=logs/tunnel_bootstrap.log
: > "$STATUS"

dns_ok() {
  local host="$1"
  curl -sS -m 6 -H 'accept: application/dns-json' \
    "https://cloudflare-dns.com/dns-query?name=${host}&type=A" 2>/dev/null | \
    ./venv/bin/python -c 'import json,sys
try:
    d=json.load(sys.stdin)
except Exception:
    sys.exit(1)
sys.exit(0 if any(a.get("type") in (1,5) for a in d.get("Answer",[])) else 1)'
}

stop_tunnel() {
  local pid="${1:-}"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
    kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 20); do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.25
    done
    kill -KILL "$pid" 2>/dev/null || true
  fi
}

log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$STATUS" >&2; }

sleep "${FIRST_WAIT:-180}"
for attempt in $(seq 1 12); do
  old=""
  [ -f tunnel.pid ] && old=$(cat tunnel.pid 2>/dev/null || true)
  stop_tunnel "$old"
  : > logs/tunnel.log
  nohup ./bin/cloudflared tunnel --url http://127.0.0.1:8787 --no-autoupdate > logs/tunnel.log 2>&1 &
  pid=$!
  echo "$pid" > tunnel.pid
  URL=""
  for _ in $(seq 1 50); do
    URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' logs/tunnel.log | head -n 1)
    [ -n "$URL" ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  if [ -z "$URL" ]; then
    reason=$(grep -E '429|failed|error' logs/tunnel.log | tail -n 1)
    log "attempt=$attempt no URL pid=$pid reason=${reason:-process exited}"
    stop_tunnel "$pid"
    sleep 180
    continue
  fi
  host=${URL#https://}
  log "attempt=$attempt created $URL pid=$pid; waiting for public DNS"
  resolved=0
  for _ in $(seq 1 240); do
    if dns_ok "$host"; then resolved=1; break; fi
    sleep 0.5
  done
  if [ "$resolved" = "1" ]; then
    log "attempt=$attempt DNS_OK $URL pid=$pid"
    exit 0
  fi
  log "attempt=$attempt NXDOMAIN after 120s for $URL; rotating"
  stop_tunnel "$pid"
  sleep 180
done
log "FAILED all attempts"
exit 1
