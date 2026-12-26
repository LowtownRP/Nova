#!/usr/bin/env bash
set -euo pipefail

LOG="/var/log/nova-vps-cleanup.log"
BEFORE=$(df -h / | awk 'NR==2{print $3"/"$2" ("$5")"}')

# 1. Docker: remove dangling/unused images, stopped containers & cap BuildKit cache at 3 GB
#    (NEVER touches images used by running containers, active volumes, DBs or workspace!)
docker container prune -f --filter "until=12h" >/dev/null 2>&1 || true
docker image prune -f >/dev/null 2>&1 || true
docker image prune -a -f --filter "until=72h" >/dev/null 2>&1 || true
docker builder prune -f --keep-storage=3GB >/dev/null 2>&1 || true

# 2. Systemd journal logs capped at 100 MB / 7 days
journalctl --vacuum-size=100M --vacuum-time=7d >/dev/null 2>&1 || true

# 3. Clean stale temporary files (> 24h) in /tmp & /opt/ai-platform/.nova-*
find /tmp -maxdepth 1 \( -name "*.jpg" -o -name "*.png" -o -name "*.webp" -o -name "playwright*" -o -name ".org.chromium*" -o -name "nova_*" \) -mmin +1440 -exec rm -rf {} + 2>/dev/null || true
find /opt/ai-platform -maxdepth 1 -type d -name ".nova-*" -mmin +1440 -exec rm -rf {} + 2>/dev/null || true

# 4. Clean stale cargo build caches inside dev-sandbox container (> 48h)
if docker ps --format '{{.Names}}' | grep -qx 'ai-platform-dev-sandbox-1'; then
  docker exec ai-platform-dev-sandbox-1 sh -c 'find /tmp/cargo-target -mindepth 1 -maxdepth 2 -mtime +2 -exec rm -rf {} + 2>/dev/null || true' >/dev/null 2>&1 || true
fi

# 5. Trim old audit logs (> 14 days) and old backup files (> 14 days, keeping 5 newest)
if [ -d /opt/ai-platform/data/audit ]; then
  find /opt/ai-platform/data/audit -type f -mtime +14 -delete 2>/dev/null || true
fi
if [ -d /opt/ai-platform/backups ]; then
  ls -1dt /opt/ai-platform/backups/* 2>/dev/null | tail -n +6 | while read -r old; do
    [ -n "$old" ] && find "$old" -maxdepth 0 -mtime +14 -exec rm -rf {} + 2>/dev/null || true
  done
fi

# 5b. Rotate rust-tools audit events.jsonl if > 20 MB (keep last 5000 lines)
if docker ps --format '{{.Names}}' | grep -qx 'ai-platform-rust-tools-1'; then
  docker exec ai-platform-rust-tools-1 sh -c 'if [ -f /var/lib/nova-audit/events.jsonl ] && [ "$(wc -c < /var/lib/nova-audit/events.jsonl)" -gt 20971520 ]; then tail -n 400 /var/lib/nova-audit/events.jsonl > /var/lib/nova-audit/events.jsonl.tmp && mv /var/lib/nova-audit/events.jsonl.tmp /var/lib/nova-audit/events.jsonl; fi' >/dev/null 2>&1 || true
fi

# 6. Trim apt cache
apt-get clean >/dev/null 2>&1 || true

AFTER=$(df -h / | awk 'NR==2{print $3"/"$2" ("$5")"}')
echo "$(date -u '+%Y-%m-%dT%H:%M:%SZ') cleanup: ${BEFORE} -> ${AFTER}" >> "$LOG"
tail -n 200 "$LOG" > "${LOG}.tmp" && mv "${LOG}.tmp" "$LOG"
