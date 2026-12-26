#!/usr/bin/env bash
# Nova v2.3.0 — Gestionnaire sécurisé de cibles VPS Linux SSH pour l'agent Nova
# Usage:
#   nova-vps-target.sh list
#   nova-vps-target.sh add <alias> <user>@<host> [port] [--rw] [--desc "description"]
#   nova-vps-target.sh test <alias>
#   nova-vps-target.sh remove <alias>
set -euo pipefail

SSH_DIR="/opt/ai-platform/data/ssh_targets"
REG="$SSH_DIR/targets.json"
mkdir -p "$SSH_DIR"
chmod 700 "$SSH_DIR"
[ -f "$REG" ] || echo '{"targets":[]}' > "$REG"
chown -R aiops:aiops "$SSH_DIR"

cmd="${1:-list}"
shift || true

case "$cmd" in
  list)
    python3 - "$REG" << 'PY'
import json, sys
d = json.load(open(sys.argv[1]))
ts = d.get("targets", [])
if not ts:
    print("Aucune cible VPS enregistrée. Utilise : nova-vps-target.sh add <alias> <user>@<host> [port] [--rw]")
for t in ts:
    mode = "RW (écriture)" if t.get("allow_write") else "RO (lecture seule)"
    print(f"- {t['alias']:16s} {t['user']}@{t['host']}:{t.get('port',22)}  [{mode}]  key={t['key_file']}  {t.get('description','')}")
PY
    ;;
  add)
    alias="${1:?Alias requis (ex: prod-web)}"
    target="${2:?Cible user@host requise (ex: deploy@203.0.113.10)}"
    shift 2
    port="22"
    allow_write="false"
    desc=""
    while [ $# -gt 0 ]; do
      case "$1" in
        --rw) allow_write="true"; shift ;;
        --desc) desc="${2:-}"; shift 2 ;;
        [0-9]*) port="$1"; shift ;;
        *) echo "Option inconnue: $1" >&2; exit 1 ;;
      esac
    done
    user="${target%@*}"
    host="${target#*@}"
    if [ -z "$user" ] || [ -z "$host" ] || [ "$user" = "$target" ]; then
      echo "Format attendu: <user>@<host>" >&2; exit 1
    fi
    key_file="${alias}.ed25519"
    key_path="$SSH_DIR/$key_file"
    if [ ! -f "$key_path" ]; then
      ssh-keygen -t ed25519 -N "" -C "nova-agent-${alias}" -f "$key_path" >/dev/null
    fi
    chmod 600 "$key_path"
    chmod 644 "${key_path}.pub"
    python3 - "$REG" "$alias" "$user" "$host" "$port" "$key_file" "$allow_write" "$desc" << 'PY'
import json, sys
reg, alias, user, host, port, kf, rw, desc = sys.argv[1:9]
d = json.load(open(reg))
ts = [t for t in d.get("targets", []) if t.get("alias") != alias]
ts.append({
    "alias": alias,
    "host": host,
    "port": int(port),
    "user": user,
    "key_file": kf,
    "allow_write": rw == "true",
    "description": desc,
})
d["targets"] = ts
open(reg, "w").write(json.dumps(d, indent=2) + "\n")
PY
    chown -R aiops:aiops "$SSH_DIR"
    chmod 600 "$REG" "$key_path"
    echo "Cible '$alias' enregistrée (${user}@${host}:${port}, allow_write=${allow_write})."
    echo "Ajoute cette clé publique dans ~/.ssh/authorized_keys sur le VPS distant :"
    echo ""
    cat "${key_path}.pub"
    ;;
  test)
    alias="${1:?Alias requis}"
    python3 - "$REG" "$SSH_DIR" "$alias" << 'PY'
import json, subprocess, sys, os
reg, sdir, alias = sys.argv[1:4]
ts = json.load(open(reg)).get("targets", [])
t = next((x for x in ts if x["alias"] == alias), None)
if not t:
    print(f"Alias '{alias}' introuvable.", file=sys.stderr); sys.exit(1)
kp = os.path.join(sdir, t["key_file"])
p = subprocess.run([
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
    "-o", "StrictHostKeyChecking=accept-new", "-o", "IdentitiesOnly=yes",
    "-i", kp, "-p", str(t.get("port", 22)),
    f"{t['user']}@{t['host']}", "uname -a && uptime"
], text=True)
sys.exit(p.returncode)
PY
    ;;
  mode)
    alias="${1:?Alias requis}"
    new_mode="${2:?Mode requis: ro ou rw}"
    if [ "$new_mode" != "ro" ] && [ "$new_mode" != "rw" ]; then
      echo "Mode invalide: utiliser 'ro' (lecture seule) ou 'rw' (lecture/écriture sécurisée)." >&2
      exit 1
    fi
    python3 - "$REG" "$alias" "$new_mode" << 'PY'
import json, sys
reg, alias, mode = sys.argv[1:4]
d = json.load(open(reg))
found = False
for t in d.get("targets", []):
    if t.get("alias") == alias:
        t["allow_write"] = (mode == "rw")
        found = True
if not found:
    print(f"Alias '{alias}' introuvable.", file=sys.stderr); sys.exit(1)
open(reg, "w").write(json.dumps(d, indent=2) + "\n")
print(f"Cible '{alias}' basculée en mode {mode.upper()} (allow_write={mode=='rw'}).")
PY
    chown -R aiops:aiops "$SSH_DIR"
    ;;
  backups)
    alias="${1:?Alias requis}"
    python3 - "$REG" "$SSH_DIR" "$alias" << 'PY'
import json, subprocess, sys, os
reg, sdir, alias = sys.argv[1:4]
ts = json.load(open(reg)).get("targets", [])
t = next((x for x in ts if x["alias"] == alias), None)
if not t:
    print(f"Alias '{alias}' introuvable.", file=sys.stderr); sys.exit(1)
kp = os.path.join(sdir, t["key_file"])
p = subprocess.run([
    "ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
    "-o", "StrictHostKeyChecking=accept-new", "-o", "IdentitiesOnly=yes",
    "-i", kp, "-p", str(t.get("port", 22)),
    f"{t['user']}@{t['host']}", "ls -lht /var/tmp/nova-backups 2>/dev/null | head -n 30 || echo '(aucun backup Nova)'"
], text=True)
sys.exit(p.returncode)
PY
    ;;
  remove)
    alias="${1:?Alias requis}"
    python3 - "$REG" "$alias" << 'PY'
import json, sys
reg, alias = sys.argv[1:3]
d = json.load(open(reg))
d["targets"] = [t for t in d.get("targets", []) if t.get("alias") != alias]
open(reg, "w").write(json.dumps(d, indent=2) + "\n")
PY
    rm -f "$SSH_DIR/${alias}.ed25519" "$SSH_DIR/${alias}.ed25519.pub"
    chown -R aiops:aiops "$SSH_DIR"
    echo "Cible '$alias' supprimée."
    ;;
  *)
    echo "Usage: nova-vps-target.sh {list|add|mode|backups|test|remove}" >&2
    exit 1
    ;;
esac
