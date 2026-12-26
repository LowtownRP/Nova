"""Nova CyberShield v8.0 — Authorized Purple-Team, Network Mastery & Self-Hardening Engine.

Strict Ethical & Authorization Scope:
- Active adversarial testing / fuzzing / exploit validation is strictly confined to
  local workspace projects, isolated `dev-sandbox` containers (`127.0.0.1`), and the
  user's own authorized VPS.
- External hosts are inspected ONLY via passive, non-intrusive protocol analysis
  (DNS, TLS handshake, HTTP security headers, CSP, cookies, passive CORS check) with
  full SSRF protection against private/loopback/metadata IP ranges.
"""
from __future__ import annotations

import ast
import ipaddress
import json
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

# =============================================================================
# 1. AUTHORIZED SCOPE & SSRF GUARD
# =============================================================================

_LOCAL_HOSTNAMES = {
    "localhost", "localhost.localdomain", "ip6-localhost", "ip6-loopback",
    "metadata.google.internal", "metadata", "host.docker.internal",
    "redis", "postgres", "qdrant", "litellm", "ollama", "rust-tools",
    "rust-ui", "dev-sandbox", "crew-orchestrator",
}


def is_public_ip(ip_str: str) -> bool:
    """Return True strictly when ip_str is a globally routable public IP address."""
    try:
        ip = ipaddress.ip_address(ip_str.strip())
    except ValueError:
        return False
    return bool(
        ip.is_global
        and not ip.is_private
        and not ip.is_loopback
        and not ip.is_link_local
        and not ip.is_multicast
        and not ip.is_reserved
        and not ip.is_unspecified
    )


def validate_public_audit_target(raw_url: str) -> tuple[bool, str, dict[str, Any]]:
    """Validate that a target URL for passive network inspection is a safe public HTTP(S) host."""
    u = (raw_url or "").strip()
    if not u:
        return False, "URL/domaine vide.", {}
    if not re.match(r"^https?://", u, re.I):
        u = "https://" + u
    parsed = urllib.parse.urlparse(u)
    if parsed.scheme.lower() not in ("http", "https"):
        return False, f"Schéma interdit ({parsed.scheme}) : uniquement http/https autorisé.", {}
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host or len(host) > 253:
        return False, "Nom d'hôte invalide.", {}
    if host in _LOCAL_HOSTNAMES or host.endswith((".local", ".internal", ".localhost", ".lan", ".home.arpa")):
        return False, f"Cible interne bloquée par protection SSRF ({host}).", {}
    # Reject raw private/non-global IP literals immediately
    try:
        ipaddress.ip_address(host)
        if not is_public_ip(host):
            return False, f"Adresse IP non publique bloquée par protection SSRF ({host}).", {}
        ips = [host]
    except ValueError:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
            ips = sorted({str(info[4][0]) for info in infos})
        except socket.gaierror as exc:
            return False, f"Résolution DNS impossible pour {host}: {exc}", {}
        if not ips or not all(is_public_ip(ip) for ip in ips):
            return False, f"Résolution DNS vers IP privée/interne bloquée par SSRF ({host} -> {ips}).", {}
    port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
    if port not in (80, 443, 8080, 8443):
        return False, f"Port non standard refusé en audit passif public ({port}).", {}
    return True, "", {"url": u, "scheme": parsed.scheme.lower(), "host": host, "port": port, "ips": ips}


# =============================================================================
# 2. DEEP PURPLE-TEAM SAST + PYTHON AST VULNERABILITY ENGINE (CWE + OWASP)
# =============================================================================

# Tuple: (cwe, owasp, severity, title, regex, exts_or_none, attack_vector, remediation)
_PURPLE_RULES: list[tuple[str, str, str, str, re.Pattern[str], tuple[str, ...] | None, str, str]] = [
    (
        "CWE-89", "A03:Injection", "CRITICAL",
        "Injection SQL par interpolation/concaténation dynamique",
        re.compile(
            r"""(?:execute|executemany|executescript|raw|query)\s*\(\s*(?:f["']|["'][^"']*(?:SELECT|INSERT|UPDATE|DELETE|DROP|UNION)\b[^"']*["']\s*(?:%|\+|\.format\s*\())""",
            re.I,
        ),
        (".py", ".js", ".ts", ".mjs", ".php"),
        "Payload `' OR '1'='1' --` ou `UNION SELECT` permettant contournement d'authentification ou exfiltration de base.",
        "Utiliser exclusivement des requêtes paramétrées (`cursor.execute('... WHERE u = ?', (u,))` ou `$1`).",
    ),
    (
        "CWE-78", "A03:Injection", "CRITICAL",
        "Injection de commande OS (shell=True / os.system / exec)",
        re.compile(r"""\b(?:os\.system|os\.popen|commands\.getoutput|child_process\.exec\s*\(|shell_exec\s*\(|passthru\s*\()\b|subprocess\.[A-Za-z_]+\([^)]*shell\s*=\s*True""", re.I),
        (".py", ".js", ".ts", ".mjs", ".php"),
        "Payload `; id; cat /etc/passwd` ou `$(whoami)` exécutant des commandes arbitraires sur l'hôte.",
        "Remplacer par `subprocess.run([bin, arg1], shell=False)` / `execFile` avec allowlist stricte des arguments.",
    ),
    (
        "CWE-94", "A03:Injection", "CRITICAL",
        "Exécution dynamique de code (eval / exec / new Function)",
        re.compile(r"""(?<!\.)\b(?:eval|exec)\s*\(|new\s+Function\s*\(""", re.I),
        (".py", ".js", ".ts", ".mjs", ".html", ".php"),
        "Injection d'expression arbitraire menant à RCE (serveur) ou XSS critique (navigateur).",
        "Supprimer `eval`/`exec`/`new Function` et utiliser `json.loads` / `ast.literal_eval` / table de dispatch explicite.",
    ),
    (
        "CWE-1336", "A03:Injection", "CRITICAL",
        "Server-Side Template Injection (SSTI) ou autoescape désactivé",
        re.compile(r"""\brender_template_string\s*\(|autoescape\s*=\s*False\b""", re.I),
        (".py",),
        "Payload `{{7*7}}` / `{{config.__class__.__init__.__globals__}}` menant à exécution de code côté serveur.",
        "Utiliser des templates fichiers statiques avec `autoescape=True` et passer les données uniquement comme variables de contexte.",
    ),
    (
        "CWE-502", "A08:Integrity", "CRITICAL",
        "Désérialisation non sécurisée (pickle / yaml.load / unserialize)",
        re.compile(r"""\bpickle\.loads?\s*\(|\bmarshal\.loads?\s*\(|\byaml\.load\s*\((?![^)]*SafeLoader)|\bunserialize\s*\(""", re.I),
        (".py", ".php"),
        "Objet sérialisé forgé (`__reduce__` / gadget chain) provoquant une exécution de code arbitraire au chargement.",
        "Utiliser JSON strict ou `yaml.safe_load()` / schémas Pydantic validés.",
    ),
    (
        "CWE-347", "A07:Auth", "CRITICAL",
        "Vérification de signature JWT désactivée ou algorithme 'none'",
        re.compile(r"""verify_signature["']?\s*[:=]\s*False|\balgorithms\s*=\s*\[[^\]]*["']none["']|verify\s*=\s*False\s*\).*jwt|jwt\.decode\([^)]*verify\s*=\s*False""", re.I),
        (".py", ".js", ".ts", ".mjs"),
        "Forge d'un jeton JWT arbitraire (`{\"alg\":\"none\"}` + `{\"role\":\"admin\"}`) accepté sans vérification cryptographique.",
        "Forcer un algorithme explicite (`algorithms=['HS256']` ou `['EdDSA']`), vérifier `exp`/`iss`/`aud` et la signature.",
    ),
    (
        "CWE-798", "A07:Auth", "HIGH",
        "Secret, clé API ou clé privée codée en dur",
        re.compile(r"""(?:AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{30,}|sk-(?:live|proj|or-v1)-[A-Za-z0-9_-]{16,}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\b(?:JWT_SECRET|SECRET_KEY|API_SECRET|DB_PASSWORD|ADMIN_PASSWORD)\s*=\s*["'][^"']{4,}["'])"""),
        None,
        "Extraction des identifiants/clés depuis le dépôt permettant signature de jetons ou accès direct aux services.",
        "Charger tous les secrets depuis `os.environ` / gestionnaire de secrets avec rotation et fail-closed si absent.",
    ),
    (
        "CWE-79", "A03:Injection", "HIGH",
        "Injection XSS / DOM-XSS via sink HTML non échappé",
        re.compile(r"""\.(?:innerHTML|outerHTML)\s*(?:\+)?=\s*(?!\s*["']\s*["']\s*[;\n])|document\.write\s*\(|dangerouslySetInnerHTML|\bMarkup\s*\(|\|\s*safe\b"""),
        (".js", ".ts", ".mjs", ".html", ".htm", ".py", ".tsx", ".jsx"),
        "Payload `<img src=x onerror=fetch(...)>` ou `<svg onload=...>` volant jetons de session et exécutant du JS.",
        "Remplacer par `textContent` / `document.createElement` ou `html.escape(..., quote=True)` + CSP stricte.",
    ),
    (
        "CWE-918", "A10:SSRF", "HIGH",
        "Requête HTTP sortante potentiellement vulnérable au SSRF",
        re.compile(r"""\b(?:requests\.(?:get|post|put|request)|httpx\.(?:get|post|request)|urllib\.request\.urlopen)\s*\(\s*(?:url|target|req\.|request\.|body\[|params\[|args\[)""", re.I),
        (".py",),
        "URL interne `http://169.254.169.254/latest/meta-data/` ou `http://127.0.0.1:6379/` exfiltrant métadonnées cloud ou services internes.",
        "Valider schéma `http/https`, résoudre DNS et vérifier `ipaddress.ip_address(ip).is_global` avant toute connexion, et bloquer les redirections vers IPs privées.",
    ),
    (
        "CWE-22", "A01:AccessControl", "HIGH",
        "Traversée de répertoire (Path Traversal) sur accès fichier",
        re.compile(r"""\b(?:open|send_file|readFileSync|readFile)\s*\([^)]*(?:os\.path\.join|path\.join|f["'][^"']*\{|\+\s*(?:filename|file|path|name|req\.|request\.))""", re.I),
        (".py", ".js", ".ts", ".mjs"),
        "Payload `../../../../etc/passwd` lisant ou écrasant des fichiers hors du dossier autorisé.",
        "Résoudre le chemin canonique (`target = (BASE / rel).resolve()`) et vérifier `target.is_relative_to(BASE.resolve())`.",
    ),
    (
        "CWE-327", "A02:Crypto", "HIGH",
        "Hachage cryptographique faible (MD5 / SHA1) ou mode ECB",
        re.compile(r"""\b(?:hashlib\.(?:md5|sha1)|createHash\s*\(\s*["'](?:md5|sha1)["']|MODE_ECB|DES\.new)\b""", re.I),
        (".py", ".js", ".ts", ".mjs", ".php"),
        "Cassage rapide par tables arc-en-ciel/GPU des mots de passe ou collisions cryptographiques.",
        "Utiliser `hashlib.scrypt` / `argon2` / `bcrypt` avec sel aléatoire par utilisateur (`secrets.token_bytes(16)`) et AES-GCM.",
    ),
    (
        "CWE-208", "A02:Crypto", "MEDIUM",
        "Comparaison de secret vulnérable aux attaques temporelles (==)",
        re.compile(r"""\b(?:token|secret|signature|sig|api_key|expected_sig|password_hash|hmac_val)\s*(?:==|!=)\s*"""),
        (".py", ".js", ".ts", ".mjs"),
        "Mesure des temps de réponse permettant de deviner un secret/HMAC octet par octet (Timing Side-Channel).",
        "Utiliser `hmac.compare_digest(a, b)` (Python) ou `crypto.timingSafeEqual(bufA, bufB)` (Node.js).",
    ),
    (
        "CWE-330", "A02:Crypto", "MEDIUM",
        "Générateur pseudo-aléatoire non cryptographique pour jeton/session",
        re.compile(r"""\b(?:token|session|secret|nonce|otp|key|csrf|reset)\w*\s*=.*(?:\brandom\.(?:choice|randint|random|randrange)\b|\bMath\.random\s*\()""", re.I),
        (".py", ".js", ".ts", ".mjs"),
        "Prédiction de l'état PRNG (Mersenne Twister / xorshift) permettant de forger des sessions ou codes OTP.",
        "Utiliser `secrets.token_urlsafe(32)` (Python) ou `crypto.randomBytes(32).toString('hex')` (Node.js).",
    ),
    (
        "CWE-942", "A05:Misconfig", "HIGH",
        "Configuration CORS permissive (wildcard * ou réflexion Origin avec credentials)",
        re.compile(r"""Access-Control-Allow-Origin["']?\s*[:=,]\s*["']\*["']|allow_origins\s*=\s*\[\s*["']\*["']\s*\]""", re.I),
        (".py", ".js", ".ts", ".mjs", ".conf"),
        "Un site malveillant peut lire les réponses API authentifiées cross-origin si combiné avec credentials.",
        "Restreindre `Access-Control-Allow-Origin` à une allowlist exacte d'origines approuvées (jamais `*` avec credentials).",
    ),
    (
        "CWE-295", "A02:Crypto", "HIGH",
        "Validation de certificat TLS désactivée (verify=False / MITM)",
        re.compile(r"""\bverify\s*=\s*False\b|NODE_TLS_REJECT_UNAUTHORIZED\s*=\s*["']?0|InsecureSkipVerify\s*:\s*true|CERT_NONE""", re.I),
        (".py", ".js", ".ts", ".mjs", ".go"),
        "Attaque Man-in-the-Middle (MITM) interceptant le trafic HTTPS avec un certificat auto-signé.",
        "Activer la vérification stricte des certificats TLS et du hostname par défaut (`verify=True`).",
    ),
    (
        "CWE-489", "A05:Misconfig", "MEDIUM",
        "Mode debug activé ou fuite de stack-trace côté client",
        re.compile(r"""\b(?:app\.run\([^)]*debug\s*=\s*True|DEBUG\s*=\s*True\b|traceback\.format_exc\s*\()"""),
        (".py",),
        "Divulgation de chemins internes, variables d'environnement ou console interactive Werkzeug RCE.",
        "Désactiver `debug=True` en production, journaliser les erreurs sur `stderr` et renvoyer un message générique au client.",
    ),
    (
        "CWE-1321", "A03:Injection", "HIGH",
        "Risque de Prototype Pollution sur fusion/affectation dynamique d'objet JS",
        re.compile(r"""__proto__|constructor\s*\[\s*["']prototype["']\s*\]"""),
        (".js", ".ts", ".mjs"),
        "Payload `{\"__proto__\":{\"isAdmin\":true}}` polluant `Object.prototype` et contournant les contrôles d'accès.",
        "Rejeter les clés `__proto__`, `constructor`, `prototype` et utiliser `Object.create(null)` ou `Map`.",
    ),
    (
        "CWE-601", "A01:AccessControl", "MEDIUM",
        "Redirection ouverte potentielle (Open Redirect)",
        re.compile(r"""\b(?:redirect|RedirectResponse)\s*\([^)]*(?:request\.|req\.query|req\.params|next_url|return_url)""", re.I),
        (".py", ".js", ".ts", ".mjs"),
        "Redirection `https://app.tld/login?next=https://evil.tld` utilisée pour phishing et vol de jetons OAuth.",
        "Autoriser uniquement les chemins relatifs commençant par `/` (et non `//`) ou une allowlist stricte de domaines.",
    ),
    (
        "CWE-611", "A05:Misconfig", "HIGH",
        "Parseur XML potentiellement vulnérable aux entités externes (XXE)",
        re.compile(r"""resolve_entities\s*=\s*True|\bxml\.etree\.ElementTree\.fromstring\s*\(|\bxml\.dom\.minidom\.parseString\s*\("""),
        (".py",),
        "Payload `<!ENTITY xxe SYSTEM 'file:///etc/passwd'>` exfiltrant des fichiers locaux via parseur XML.",
        "Utiliser `defusedxml` ou désactiver explicitement `resolve_entities=False` et `no_network=True`.",
    ),
    (
        "CWE-250", "A05:Misconfig", "HIGH",
        "Privilèges excessifs Docker / Linux (USER root, privileged, chmod 777)",
        re.compile(r"""^\s*USER\s+root\b|privileged\s*:\s*true\b|\bchmod\s+(?:-R\s+)?777\b""", re.I),
        (".dockerfile", "dockerfile", ".yml", ".yaml", ".sh"),
        "Évasion de conteneur ou escalade de privilèges locale si un service applicatif est compromis.",
        "Exécuter en utilisateur non-root dédié, activer `cap_drop: [ALL]`, `no-new-privileges:true` et permissions `0600`/`0750`.",
    ),
    (
        "CWE-119", "A04:Design", "MEDIUM",
        "Bloc Rust `unsafe` sans justification d'invariant `// SAFETY:`",
        re.compile(r"""\bunsafe\s*\{"""),
        (".rs",),
        "Corruption mémoire potentielle (UB / use-after-free / out-of-bounds) sur pointeurs bruts FFI/WASM.",
        "Minimiser les blocs `unsafe`, valider longueurs/alignements et documenter l'invariant mémoire par `// SAFETY: ...`.",
    ),
]


def _scan_python_ast(rel: str, src: str) -> list[dict[str, Any]]:
    """Deep AST inspection for Python files (catches multi-line f-string SQLi & dangerous calls without comment noise)."""
    out: list[dict[str, Any]] = []
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return out
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            # Detect SQLi via JoinedStr (f-string) or BinOp inside execute/executemany/executescript
            if fn_name in ("execute", "executemany", "executescript") and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, (ast.JoinedStr, ast.BinOp)):
                    out.append({
                        "cwe": "CWE-89",
                        "owasp": "A03:Injection",
                        "severity": "CRITICAL",
                        "file": rel,
                        "line": getattr(node, "lineno", 1),
                        "title": "Injection SQL AST (f-string ou concaténation dans execute())",
                        "code": ast.get_source_segment(src, node)[:140] if ast.get_source_segment(src, node) else f"{fn_name}(...)",
                        "attacker_vector": "Injection SQL `' OR 1=1 --` contournant l'authentification ou extrayant toute la base.",
                        "remediation": "Passer la requête statique avec `?` / `%s` et les paramètres en tuple séparé.",
                    })
            # Detect subprocess(..., shell=True) even across multiple lines
            if fn_name in ("run", "Popen", "call", "check_output", "check_call"):
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        out.append({
                            "cwe": "CWE-78",
                            "owasp": "A03:Injection",
                            "severity": "CRITICAL",
                            "file": rel,
                            "line": getattr(node, "lineno", 1),
                            "title": f"Injection de commande AST (`{fn_name}(..., shell=True)`)",
                            "code": f"{fn_name}(..., shell=True)",
                            "attacker_vector": "Métacaractères shell (`;`, `&&`, `|`, `$()`) exécutant des commandes arbitraires.",
                            "remediation": "Passer `shell=False` avec une liste d'arguments validés par allowlist.",
                        })
    return out


def deep_purple_scan(files_map: dict[str, str]) -> dict[str, Any]:
    """Run Nova CyberShield v8.0 CWE/OWASP + Python AST security scan across workspace files."""
    findings: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, int, str]] = set()
    scanned = 0

    for rel, txt in sorted((files_map or {}).items()):
        if not txt or len(findings) >= 45:
            continue
        low_rel = rel.lower()
        base = os.path.basename(low_rel)
        if "/nova_tools/" in low_rel or "/tests/" in low_rel or base.startswith("test_"):
            continue
        scanned += 1
        lines = txt.splitlines()

        # 1. Python AST deep pass
        if low_rel.endswith(".py"):
            for f in _scan_python_ast(rel, txt):
                k = (f["file"], f["line"], f["cwe"])
                if k not in seen_keys:
                    seen_keys.add(k)
                    findings.append(f)

        # 2. Line-by-line precision rules (with Rust // SAFETY lookback)
        for idx, line in enumerate(lines, 1):
            if len(findings) >= 45:
                break
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*")):
                continue
            for cwe, owasp, sev, title, pat, exts, vec, fix in _PURPLE_RULES:
                if exts is not None:
                    if not (low_rel.endswith(exts) or base in exts):
                        continue
                if not pat.search(line):
                    continue
                if cwe == "CWE-119":
                    prev_ctx = "\n".join(lines[max(0, idx - 4):idx])
                    if "SAFETY:" in prev_ctx or "SAFETY :" in prev_ctx:
                        continue
                if cwe == "CWE-918" and ("is_global" in txt or "validate_url" in txt or "safe_url" in txt):
                    # Skip false positive if same file already enforces global IP check
                    pass
                k = (rel, idx, cwe)
                if k in seen_keys:
                    continue
                seen_keys.add(k)
                findings.append({
                    "cwe": cwe,
                    "owasp": owasp,
                    "severity": sev,
                    "file": rel,
                    "line": idx,
                    "title": title,
                    "code": stripped[:140],
                    "attacker_vector": vec,
                    "remediation": fix,
                })
                break

    counts = {
        "CRITICAL": sum(1 for f in findings if f["severity"] == "CRITICAL"),
        "HIGH": sum(1 for f in findings if f["severity"] == "HIGH"),
        "MEDIUM": sum(1 for f in findings if f["severity"] == "MEDIUM"),
        "LOW": sum(1 for f in findings if f["severity"] == "LOW"),
    }
    penalty = counts["CRITICAL"] * 25 + counts["HIGH"] * 14 + counts["MEDIUM"] * 6 + counts["LOW"] * 2
    score = max(0, 100 - penalty)
    grade = "A+" if score >= 95 else ("A" if score >= 85 else ("B" if score >= 75 else ("C" if score >= 60 else ("D" if score >= 40 else "F"))))
    cwes = sorted({f["cwe"] for f in findings})
    return {
        "engine": "Nova CyberShield v8.0",
        "scope": "authorized_local_workspace",
        "scanned_files": scanned,
        "security_score": score,
        "security_grade": grade,
        "counts": counts,
        "unique_cwes": cwes,
        "findings": findings,
    }


# =============================================================================
# 3. DEEP PASSIVE NETWORK, DNS, TLS & HTTP SECURITY INSPECTOR (SSRF-SAFE)
# =============================================================================

def _doh_query(name: str, rtype: str, timeout: float = 3.5) -> list[str]:
    """Passive DNS-over-HTTPS query (Cloudflare 1.1.1.1 JSON API) for MX/TXT/CAA/DMARC."""
    url = f"https://cloudflare-dns.com/dns-query?name={urllib.parse.quote(name)}&type={urllib.parse.quote(rtype)}"
    req = urllib.request.Request(url, headers={"Accept": "application/dns-json", "User-Agent": "Nova-CyberShield/8.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
        return [str(a.get("data") or "").strip('"') for a in (data.get("Answer") or []) if a.get("data")]
    except Exception:
        return []


def _inspect_tls(host: str, port: int = 443, timeout: float = 5.0) -> dict[str, Any]:
    """Perform a standard read-only TLS handshake to audit protocol version, cipher & certificate validity."""
    info: dict[str, Any] = {"ok": False}
    ctx = ssl.create_default_context()
    ctx.set_alpn_protocols(["h2", "http/1.1"])
    try:
        with socket.create_connection((host, port), timeout=timeout) as raw_sock:
            with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
                cert = tls_sock.getpeercert() or {}
                cipher = tls_sock.cipher() or ("", "", 0)
                not_after_str = str(cert.get("notAfter") or "")
                days_left = None
                if not_after_str:
                    try:
                        exp = datetime.strptime(not_after_str, "%b %d %H:%M:%S %Y %Z").replace(tzinfo=timezone.utc)
                        days_left = int((exp - datetime.now(timezone.utc)).total_seconds() // 86400)
                    except Exception:
                        pass
                issuer_parts = dict(x[0] for x in (cert.get("issuer") or []) if x and len(x[0]) == 2)
                subj_parts = dict(x[0] for x in (cert.get("subject") or []) if x and len(x[0]) == 2)
                sans = [v for k, v in (cert.get("subjectAltName") or []) if k == "DNS"]
                info = {
                    "ok": True,
                    "protocol": tls_sock.version() or "",
                    "cipher": cipher[0],
                    "cipher_bits": cipher[2],
                    "alpn": tls_sock.selected_alpn_protocol() or "http/1.1",
                    "subject_cn": subj_parts.get("commonName", ""),
                    "issuer_org": issuer_parts.get("organizationName", issuer_parts.get("commonName", "")),
                    "not_after": not_after_str,
                    "days_until_expiry": days_left,
                    "san_count": len(sans),
                }
    except Exception as exc:
        info = {"ok": False, "error": str(exc)[:200]}
    return info


class _SafeNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _analyze_csp(csp: str) -> list[str]:
    """Audit Content-Security-Policy directives for high-risk weaknesses."""
    if not csp:
        return ["CSP absente (protection XSS/injection non configurée)."]
    low = csp.lower()
    issues: list[str] = []
    if "'unsafe-eval'" in low:
        issues.append("CSP autorise `'unsafe-eval'` (risque XSS/code injection élevé).")
    if "'unsafe-inline'" in low and "nonce-" not in low and "sha256-" not in low:
        issues.append("CSP autorise `'unsafe-inline'` sans nonce/hash.")
    if "frame-ancestors" not in low:
        issues.append("CSP sans directive `frame-ancestors` (clickjacking).")
    if "object-src" not in low:
        issues.append("CSP sans `object-src 'none'`.")
    if re.search(r"(?:default-src|script-src)\s+[^;]*\*", low):
        issues.append("CSP utilise un wildcard `*` dans `default-src`/`script-src`.")
    return issues


def net_deep_audit(raw_url: str, timeout: float = 12.0) -> dict[str, Any]:
    """Run comprehensive passive network, DNS, TLS 1.3, HTTP header, CSP & CORS reflection audit (SSRF-safe)."""
    ok, err, meta = validate_public_audit_target(raw_url)
    if not ok:
        return {"ok": False, "error": err, "scope": "passive_public_only"}

    host = meta["host"]
    url = meta["url"]
    ips = meta["ips"]
    t0 = time.time()

    # 1. Passive DNS posture (A/AAAA/PTR/MX/SPF/DMARC/CAA)
    ipv4 = [ip for ip in ips if ":" not in ip]
    ipv6 = [ip for ip in ips if ":" in ip]
    ptr = ""
    if ipv4:
        try:
            ptr = socket.gethostbyaddr(ipv4[0])[0]
        except Exception:
            ptr = ""
    apex = ".".join(host.split(".")[-2:]) if host.count(".") >= 2 else host
    txt_recs = _doh_query(apex, "TXT")
    dmarc_recs = _doh_query(f"_dmarc.{apex}", "TXT")
    caa_recs = _doh_query(apex, "CAA")
    mx_recs = _doh_query(apex, "MX")
    spf_recs = [t for t in txt_recs if t.lower().startswith("v=spf1")]
    dmarc_ok = any("v=dmarc1" in d.lower() for d in dmarc_recs)
    dmarc_strict = any(re.search(r"\bp=(?:reject|quarantine)\b", d, re.I) for d in dmarc_recs)

    # 2. Passive TLS handshake on 443
    tls_info = _inspect_tls(host, meta["port"] if meta["scheme"] == "https" else 443, timeout=min(5.0, timeout))

    # 3. Safe HTTP/HTTPS fetch (manual redirect walk with SSRF re-check at every hop!)
    opener = urllib.request.build_opener(_SafeNoRedirectHandler())
    cur = url
    hops: list[dict[str, Any]] = []
    final_status = 0
    final_headers: dict[str, str] = {}
    set_cookies: list[str] = []
    ttfb_ms = 0

    for _ in range(5):
        hop_ok, hop_err, _ = validate_public_audit_target(cur)
        if not hop_ok:
            return {"ok": False, "error": f"Redirection bloquée par SSRF : {hop_err}", "hops": hops}
        req = urllib.request.Request(
            cur,
            headers={
                "User-Agent": "Nova-CyberShield/8.0 (+authorized-passive-audit)",
                "Origin": "https://untrusted-audit-check.invalid",
            },
            method="GET",
        )
        t_req = time.time()
        try:
            with opener.open(req, timeout=min(6.0, timeout)) as resp:
                ttfb_ms = int((time.time() - t_req) * 1000)
                final_status = int(resp.status)
                final_headers = {k.lower(): v for k, v in resp.headers.items()}
                set_cookies = resp.headers.get_all("Set-Cookie") or []
                hops.append({"url": cur, "status": final_status, "ttfb_ms": ttfb_ms})
                break
        except urllib.error.HTTPError as he:
            ttfb_ms = int((time.time() - t_req) * 1000)
            final_status = int(he.code)
            final_headers = {k.lower(): v for k, v in (he.headers.items() if he.headers else [])}
            set_cookies = (he.headers.get_all("Set-Cookie") or []) if he.headers else []
            hops.append({"url": cur, "status": final_status, "ttfb_ms": ttfb_ms})
            if final_status in (301, 302, 303, 307, 308) and final_headers.get("location"):
                cur = urllib.parse.urljoin(cur, final_headers["location"])
                continue
            break
        except Exception as exc:
            return {"ok": False, "error": f"Connexion HTTP impossible ({cur}): {exc}", "dns": {"ipv4": ipv4, "ipv6": ipv6}, "tls": tls_info}

    # 4. Compute holistic Network + TLS + HTTP Security Grade (0-100)
    score = 100
    findings: list[dict[str, str]] = []
    final_https = cur.lower().startswith("https://")
    if not final_https:
        score -= 25
        findings.append({"severity": "CRITICAL", "category": "TLS", "issue": "Endpoint final en HTTP clair (non chiffré).", "fix": "Activer TLS 1.3 + redirection 301 HTTP -> HTTPS + HSTS."})
    if tls_info.get("ok"):
        proto = str(tls_info.get("protocol") or "")
        if proto in ("TLSv1", "TLSv1.1", "SSLv3"):
            score -= 20
            findings.append({"severity": "CRITICAL", "category": "TLS", "issue": f"Protocole TLS obsolète ({proto}).", "fix": "Désactiver TLS 1.0/1.1 et n'autoriser que TLSv1.2 + TLSv1.3."})
        d_exp = tls_info.get("days_until_expiry")
        if isinstance(d_exp, int) and d_exp < 14:
            score -= 15
            findings.append({"severity": "HIGH", "category": "TLS", "issue": f"Certificat TLS expire dans {d_exp} jour(s).", "fix": "Renouveler immédiatement le certificat (ACME / Let's Encrypt auto-renew)."})
    else:
        score -= 15
        findings.append({"severity": "HIGH", "category": "TLS", "issue": f"Handshake TLS échoué : {tls_info.get('error', '')}", "fix": "Vérifier la chaîne de certificats TLS et le port 443."})

    # HTTP Headers
    hdr_specs = [
        ("strict-transport-security", "HSTS", 12, "Ajouter `Strict-Transport-Security: max-age=31536000; includeSubDomains; preload`."),
        ("content-security-policy", "CSP", 14, "Définir une `Content-Security-Policy` stricte (`default-src 'self'; object-src 'none'; frame-ancestors 'none'`)."),
        ("x-content-type-options", "X-Content-Type-Options", 8, "Ajouter `X-Content-Type-Options: nosniff`."),
        ("x-frame-options", "Clickjacking", 8, "Ajouter `X-Frame-Options: DENY` ou CSP `frame-ancestors 'none'`."),
        ("referrer-policy", "Referrer-Policy", 5, "Ajouter `Referrer-Policy: strict-origin-when-cross-origin`."),
        ("permissions-policy", "Permissions-Policy", 5, "Ajouter `Permissions-Policy: camera=(), microphone=(), geolocation=()`."),
        ("cross-origin-opener-policy", "COOP", 4, "Ajouter `Cross-Origin-Opener-Policy: same-origin`."),
    ]
    csp_val = final_headers.get("content-security-policy", "")
    for hkey, label, pen, fix in hdr_specs:
        val = final_headers.get(hkey, "")
        present = bool(val) or (hkey == "x-frame-options" and "frame-ancestors" in csp_val.lower())
        if not present:
            score -= pen
            findings.append({"severity": "HIGH" if pen >= 12 else "MEDIUM", "category": "HTTP", "issue": f"En-tête {label} absent.", "fix": fix})

    for csp_iss in _analyze_csp(csp_val):
        if "absente" not in csp_iss:
            score -= 4
            findings.append({"severity": "MEDIUM", "category": "CSP", "issue": csp_iss, "fix": "Durcir la directive CSP avec nonces/hashes et `object-src 'none'; frame-ancestors 'none'`."})

    # Passive CORS reflection check
    acao = final_headers.get("access-control-allow-origin", "")
    acac = final_headers.get("access-control-allow-credentials", "").lower()
    if acao == "https://untrusted-audit-check.invalid" and acac == "true":
        score -= 20
        findings.append({"severity": "CRITICAL", "category": "CORS", "issue": "CORS reflète une origine arbitraire avec `Access-Control-Allow-Credentials: true` !", "fix": "Remplacer la réflexion dynamique d'Origin par une allowlist stricte de domaines autorisés."})

    # Server version leak
    for lk in ("server", "x-powered-by"):
        lv = final_headers.get(lk, "")
        if lv and any(ch.isdigit() for ch in lv):
            score -= 4
            findings.append({"severity": "LOW", "category": "InfoLeak", "issue": f"En-tête `{lk}: {lv}` révèle une version logicielle.", "fix": "Masquer `server_tokens off;` / supprimer `X-Powered-By`."})

    # Cookie flags
    bad_cookies = 0
    for ck in set_cookies:
        low_c = ck.lower()
        if (final_https and "secure" not in low_c) or "httponly" not in low_c or "samesite" not in low_c:
            bad_cookies += 1
    if bad_cookies:
        score -= 8
        findings.append({"severity": "MEDIUM", "category": "Cookies", "issue": f"{bad_cookies} cookie(s) sans Secure/HttpOnly/SameSite.", "fix": "Ajouter `Secure; HttpOnly; SameSite=Lax` (ou `Strict`) sur tous les cookies de session."})

    # DNS Email & CAA posture (informational/hardening)
    if not spf_recs:
        score -= 3
        findings.append({"severity": "LOW", "category": "DNS", "issue": f"Enregistrement SPF absent sur `{apex}`.", "fix": "Publier un enregistrement TXT `v=spf1 ... -all` pour prévenir le spoofing e-mail."})
    if not dmarc_ok:
        score -= 4
        findings.append({"severity": "LOW", "category": "DNS", "issue": f"Enregistrement DMARC absent sur `_dmarc.{apex}`.", "fix": "Publier `v=DMARC1; p=quarantine; rua=mailto:dmarc@...` puis passer à `p=reject`."})
    elif not dmarc_strict:
        findings.append({"severity": "LOW", "category": "DNS", "issue": f"DMARC présent sur `{apex}` mais politique `p=none` (monitoring seul).", "fix": "Durcir vers `p=quarantine` ou `p=reject`."})
    if not caa_recs:
        findings.append({"severity": "LOW", "category": "DNS", "issue": f"Enregistrement CAA absent sur `{apex}`.", "fix": "Publier un enregistrement DNS CAA limitant l'émission de certificats à votre AC (ex. `letsencrypt.org`)."})

    score = max(0, min(100, score))
    grade = "A+" if score >= 95 else ("A" if score >= 85 else ("B" if score >= 75 else ("C" if score >= 60 else ("D" if score >= 40 else "F"))))
    return {
        "ok": True,
        "engine": "Nova CyberShield v8.0 Passive NetSec Inspector",
        "scope": "passive_read_only_ssrf_safe",
        "target": url,
        "final_url": cur,
        "http_status": final_status,
        "ttfb_ms": ttfb_ms,
        "elapsed_ms": int((time.time() - t0) * 1000),
        "security_score": score,
        "security_grade": grade,
        "dns": {
            "host": host,
            "apex": apex,
            "ipv4": ipv4,
            "ipv6": ipv6,
            "ptr": ptr,
            "mx_count": len(mx_recs),
            "spf": spf_recs[:2],
            "dmarc": dmarc_recs[:2],
            "caa": caa_recs[:3],
        },
        "tls": tls_info,
        "hops": hops,
        "headers_summary": {
            k: final_headers.get(k, "(absent)")[:180]
            for k in (
                "strict-transport-security", "content-security-policy", "x-content-type-options",
                "x-frame-options", "referrer-policy", "permissions-policy", "cross-origin-opener-policy",
                "access-control-allow-origin", "server", "x-powered-by",
            )
        },
        "findings": findings,
    }
