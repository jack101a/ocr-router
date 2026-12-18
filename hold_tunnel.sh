#!/usr/bin/env bash
# Hold a single quick tunnel open until Cloudflare publishes its DNS record.
set -u
cd "$(dirname "$0")"
STATUS=logs/tunnel_hold.log
: > "$STATUS"
log() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$STATUS" >&2; }

if [ -f tunnel.pid ]; then
  old=$(cat tunnel.pid 2>/dev/null || true)
  [ -n "$old" ] && kill -TERM "$old" 2>/dev/null || true
  sleep 1
fi
URL=""
pid=""
for attempt in $(seq 1 20); do
  : > logs/tunnel.log
  nohup ./bin/cloudflared tunnel --url http://127.0.0.1:8787 --no-autoupdate > logs/tunnel.log 2>&1 &
  pid=$!
  echo "$pid" > tunnel.pid
  for _ in $(seq 1 60); do
    URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' logs/tunnel.log | head -n 1)
    [ -n "$URL" ] && break
    kill -0 "$pid" 2>/dev/null || break
    sleep 0.5
  done
  [ -n "$URL" ] && break
  reason=$(grep -E '429|failed|error' logs/tunnel.log | tail -n 1)
  log "attempt=$attempt no URL (${reason:-process exited}); backing off"
  kill -TERM "$pid" 2>/dev/null || true
  wait_s=$((attempt * 60))
  [ "$wait_s" -gt 600 ] && wait_s=600
  sleep "$wait_s"
done
if [ -z "$URL" ]; then
  log "gave up creating a tunnel after 20 attempts"
  exit 1
fi
host=${URL#https://}
log "created $URL pid=$pid; holding up to 45 min for authoritative DNS"
for i in $(seq 1 180); do
  if ! kill -0 "$pid" 2>/dev/null; then
    log "cloudflared died while waiting for DNS"
    exit 1
  fi
  for ns in kevin.ns.cloudflare.com marjory.ns.cloudflare.com; do
    if dig +short +time=3 +tries=1 "@$ns" "$host" A 2>/dev/null | grep -qE '^[0-9]+\.'; then
      log "DNS_OK via $ns: $(dig +short "@$ns" "$host" A | tr '\n' ' ')"
      exit 0
    fi
  done
  [ $((i % 4)) -eq 0 ] && log "still NXDOMAIN after $((i * 15))s"
  sleep 15
done
log "still NXDOMAIN after 45 min; leaving tunnel pid=$pid running"
exit 2
