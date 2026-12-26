"""Nova v6.1 Autonomous Self-Learning & Reflection Memory.

Stores compact, deduplicated engineering/security/3D lessons in Redis (capped so
storage never grows unbounded and prompt recall stays <= ~200 tokens).
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any

GLOBAL_LESSONS_KEY = "nova:lessons:global"
PROJ_LESSONS_PREFIX = "nova:lessons:proj:"
MAX_GLOBAL_LESSONS = 40
MAX_PROJ_LESSONS = 20
SECURITY_LESSONS_KEY = "nova:lessons:security"
MAX_SECURITY_LESSONS = 60

_FOUNDATIONAL_SECURITY_LESSONS: list[tuple[str, str, str, str]] = [
    ("CWE-89", "injection", "SQLi par concaténation/f-string", "Utilise exclusivement des requêtes SQL paramétrées (?, $1, %s) et jamais d'interpolation de chaîne dans execute()/query()."),
    ("CWE-78", "injection", "Command Injection (shell=True / os.system)", "Exécute toute commande via liste d'arguments avec shell=False et allowlist stricte des binaires/paramètres."),
    ("CWE-79", "web_xss", "XSS / DOM-XSS via innerHTML", "Utilise textContent / DOM API (createElement) ou html.escape(..., quote=True) + CSP stricte sans unsafe-inline/unsafe-eval."),
    ("CWE-918", "network_ssrf", "SSRF vers loopback/RFC1918/metadata", "Valide schéma http/https, résous DNS, exige ipaddress.is_global sur chaque IP et re-valide chaque redirection HTTP."),
    ("CWE-22", "access_control", "Path Traversal ../../etc/passwd", "Résous le chemin canonique (BASE / rel).resolve() et vérifie target.is_relative_to(BASE.resolve()) avant toute lecture/écriture."),
    ("CWE-347", "auth_jwt", "JWT alg:none ou verify_signature=False", "Force un algorithme explicite (HS256/EdDSA/RS256), vérifie signature + exp + iss + aud, et charge le secret depuis l'environnement."),
    ("CWE-327", "crypto", "MD5/SHA1/ECB pour mots de passe ou chiffrement", "Utilise hashlib.scrypt / Argon2 / bcrypt avec sel unique par utilisateur et AES-GCM authentifié."),
    ("CWE-208", "crypto", "Comparaison == vulnérable aux timing attacks", "Compare toujours tokens, signatures HMAC et secrets avec hmac.compare_digest() ou crypto.timingSafeEqual()."),
    ("CWE-330", "crypto", "PRNG non cryptographique (random / Math.random)", "Génère tout jeton, session, CSRF ou OTP uniquement avec secrets.token_urlsafe(32) ou crypto.randomBytes(32)."),
    ("CWE-639", "access_control", "IDOR / BOLA sans contrôle de propriété", "Vérifie systématiquement l'identité authentifiée + propriété de la ressource (owner_id == current_user.id) ou RBAC côté serveur."),
    ("CWE-307", "rate_limit", "Brute-force / DoS sur auth ou API", "Applique un rate-limiter token-bucket/sliding-window par IP et par compte sur /login, /auth et endpoints coûteux."),
    ("CWE-942", "network_http", "CORS wildcard ou réflexion Origin + credentials", "Restreins Access-Control-Allow-Origin à une allowlist explicite de domaines, jamais * ni réflexion dynamique avec credentials."),
    ("CWE-295", "network_tls", "TLS faible ou verify=False / HSTS absent", "Exige TLS 1.2+/1.3, vérification stricte de certificat, HSTS max-age>=31536000, cookies Secure; HttpOnly; SameSite=Lax."),
    ("CWE-250", "infra_linux", "Conteneur root / ports internes 0.0.0.0 / SSH faible", "Exécute les conteneurs non-root avec cap_drop:[ALL], no-new-privileges:true, lie DB/Redis à 127.0.0.1/réseau interne et durcis UFW/Fail2ban/sysctl."),
]


def seed_foundational_security_lessons(rds: Any) -> int:
    """Idempotently seed core defensive OWASP/CWE/NetSec lessons in Redis."""
    if rds is None:
        return 0
    existing = _load_list(rds, SECURITY_LESSONS_KEY)
    seen_fps = {str(it.get("fp") or "") for it in existing}
    added = 0
    now = time.time()
    for cwe, cat, atk, defense in _FOUNDATIONAL_SECURITY_LESSONS:
        fp = _norm_fp(f"sec_{cwe}", f"{atk} {defense}")
        if fp in seen_fps:
            continue
        existing.append({
            "fp": fp,
            "cwe": cwe,
            "domain": f"sec:{cat}",
            "symptom": atk,
            "rule": f"[{cwe}] {defense}",
            "hits": 2,
            "ts": round(now, 1),
            "project": "global",
        })
        seen_fps.add(fp)
        added += 1
    if added:
        _save_list(rds, SECURITY_LESSONS_KEY, existing, MAX_SECURITY_LESSONS)
    return added


def record_security_lesson(
    rds: Any,
    cwe: str,
    category: str,
    attack_vector: str,
    defense_pattern: str,
    project_id: str = "",
) -> dict[str, Any]:
    """Record or reinforce a CWE-indexed defensive security lesson in nova:lessons:security."""
    cwe_clean = re.sub(r"[^A-Z0-9_-]", "", (cwe or "CWE-0").upper())[:16] or "CWE-0"
    cat_clean = re.sub(r"[^a-z0-9_-]", "", (category or "security").lower())[:24] or "security"
    atk = re.sub(r"\s+", " ", (attack_vector or "").strip())[:160]
    dfn = re.sub(r"\s+", " ", (defense_pattern or "").strip())[:320]
    if not dfn:
        return {"saved": False}
    rule_txt = dfn if dfn.startswith(f"[{cwe_clean}]") else f"[{cwe_clean}] {dfn}"
    fp = _norm_fp(f"sec_{cwe_clean}", f"{atk} {dfn}")
    now = time.time()
    items = _load_list(rds, SECURITY_LESSONS_KEY)
    created = False
    entry = None
    for it in items:
        if it.get("fp") == fp or (it.get("cwe") == cwe_clean and _norm_fp(cwe_clean, str(it.get("symptom") or "")) == _norm_fp(cwe_clean, atk)):
            it["hits"] = int(it.get("hits", 1)) + 1
            it["ts"] = round(now, 1)
            if len(rule_txt) > len(str(it.get("rule") or "")):
                it["rule"] = rule_txt
            entry = it
            break
    if entry is None:
        entry = {
            "fp": fp,
            "cwe": cwe_clean,
            "domain": f"sec:{cat_clean}",
            "symptom": atk,
            "rule": rule_txt,
            "hits": 1,
            "ts": round(now, 1),
            "project": (project_id or "global")[:40],
        }
        items.append(entry)
        created = True
    _save_list(rds, SECURITY_LESSONS_KEY, items, MAX_SECURITY_LESSONS)
    return {"saved": True, "created": created, "lesson": entry, "total_security_lessons": len(items)}


def _norm_fp(domain: str, text: str) -> str:
    norm = re.sub(r"[^a-z0-9]+", " ", f"{domain} {text}".lower()).strip()
    return hashlib.sha1(norm[:220].encode("utf-8", errors="ignore")).hexdigest()[:12]


def _load_list(rds: Any, key: str) -> list[dict[str, Any]]:
    if rds is None:
        return []
    try:
        raw = rds.get(key)
        if not raw:
            return []
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8", errors="ignore")
        arr = json.loads(raw)
        return arr if isinstance(arr, list) else []
    except Exception:
        return []


def _save_list(rds: Any, key: str, items: list[dict[str, Any]], cap: int) -> None:
    if rds is None:
        return
    try:
        items.sort(key=lambda x: (int(x.get("hits", 1)), float(x.get("ts", 0))), reverse=True)
        trimmed = items[:cap]
        rds.set(key, json.dumps(trimmed, ensure_ascii=False))
    except Exception:
        pass


def record_lesson(
    rds: Any,
    project_id: str,
    domain: str,
    symptom: str,
    fix_rule: str,
    *,
    is_global: bool = True,
) -> dict[str, Any]:
    """Record or reinforce a concise engineering/security lesson in Redis."""
    dom = re.sub(r"[^a-z0-9_-]", "", (domain or "general").lower())[:24] or "general"
    sym = re.sub(r"\s+", " ", (symptom or "").strip())[:160]
    fix = re.sub(r"\s+", " ", (fix_rule or "").strip())[:340]
    if not fix:
        return {"saved": False}
    fp = _norm_fp(dom, f"{sym} {fix}")
    now = time.time()
    entry = {
        "fp": fp,
        "domain": dom,
        "symptom": sym,
        "rule": fix,
        "hits": 1,
        "ts": round(now, 1),
        "project": (project_id or "")[:40],
    }

    targets: list[tuple[str, int]] = []
    if project_id:
        targets.append((f"{PROJ_LESSONS_PREFIX}{project_id}", MAX_PROJ_LESSONS))
    if is_global:
        targets.append((GLOBAL_LESSONS_KEY, MAX_GLOBAL_LESSONS))

    created = False
    for key, cap in targets:
        items = _load_list(rds, key)
        found = False
        for it in items:
            if it.get("fp") == fp:
                it["hits"] = int(it.get("hits", 1)) + 1
                it["ts"] = round(now, 1)
                if len(fix) > len(str(it.get("rule") or "")):
                    it["rule"] = fix
                found = True
                break
        if not found:
            items.append(dict(entry))
            created = True
        _save_list(rds, key, items, cap)

    return {"saved": True, "created": created, "lesson": entry}


def _tokenize(text: str) -> set[str]:
    return {
        w for w in re.findall(r"[a-z0-9_éèêàùç]{3,}", (text or "").lower())
        if w not in {"les", "des", "une", "pour", "avec", "dans", "sur", "que", "qui", "pas", "est", "sont", "the", "and", "for", "with"}
    }


def recall_lessons_block(
    rds: Any,
    project_id: str,
    objective: str,
    *,
    max_items: int = 4,
    max_chars: int = 900,
) -> str:
    """Return a compact, high-relevance learned-lessons block for prompt injection."""
    proj_items = _load_list(rds, f"{PROJ_LESSONS_PREFIX}{project_id}") if project_id else []
    glob_items = _load_list(rds, GLOBAL_LESSONS_KEY)
    sec_items = _load_list(rds, SECURITY_LESSONS_KEY)
    seen: set[str] = set()
    merged: list[tuple[float, dict[str, Any]]] = []
    obj_toks = _tokenize(objective)
    _is_sec_obj = bool(re.search(r"\b(?:s[ée]curit[ée]|security|owasp|pentest|vuln|cwe|xss|sqli|ssrf|csrf|jwt|auth|r[ée]seau|network|tls|ssl|vps|ssh|docker|firewall|ufw|fail2ban|hardening|durcissement|api|login)\b", objective or "", re.I))

    sources = [(2.5, proj_items), (1.0, glob_items)]
    if sec_items:
        sources.append((2.2 if _is_sec_obj else 0.9, sec_items))
    for src_boost, arr in sources:
        for it in arr:
            fp = str(it.get("fp") or "")
            if not fp or fp in seen:
                continue
            seen.add(fp)
            it_toks = _tokenize(f"{it.get('domain', '')} {it.get('symptom', '')} {it.get('rule', '')}")
            overlap = len(obj_toks & it_toks)
            score = src_boost + overlap * 2.0 + min(3.0, int(it.get("hits", 1)) * 0.4)
            if overlap > 0 or src_boost > 1.5:
                merged.append((score, it))

    if not merged:
        return ""
    merged.sort(key=lambda pair: pair[0], reverse=True)
    lines = ["\n=== LEÇONS APPRISES (AUTO-MÉMOIRE NOVA — NE JAMAIS RÉPÉTER CES ERREURS) ==="]
    used = len(lines[0])
    count = 0
    for _, it in merged:
        if count >= max_items:
            break
        line = f"- [{it.get('domain', 'gen')}] {it.get('rule', '')}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
        count += 1
    return ("\n".join(lines) + "\n") if count else ""


_AUTO_PATTERNS: list[tuple[re.Pattern[str], str, str, str]] = [
    (
        re.compile(r"Cannot access ['\"]?([A-Za-z0-9_$]+)['\"]? before initialization", re.I),
        "js_runtime",
        "TDZ ReferenceError before initialization",
        "Déclare TOUTES les constantes DOM (`const rowsEl = ...`) en haut du script AVANT d'appeler `init*()` ou `build*()` pour éviter tout ReferenceError TDZ.",
    ),
    (
        re.compile(r"camera\.fov|center_is_blank|Scène 3D WebGL vide/uniforme|reading 'toString'", re.I),
        "3d_webgl",
        "3D camera NaN or undefined car property",
        "Vérifie `Number.isFinite(...)` avant toute affectation `camera.fov/position/lookAt` et utilise les propriétés garanties de `NOVA3D` (`c.maxSpeed`, `c.colorHex`, `c.index`, `race.raceTime`).",
    ),
    (
        re.compile(r"7 voitures.*12 voitures|nombre de voitures|car count", re.I),
        "3d_racing",
        "Rust/JS entity count mismatch",
        "Synchronise exactement le nombre de voitures/entités demandé par le prompt entre le backend Rust (`src/`) et le rendu JS (`index.html`).",
    ),
    (
        re.compile(r"error\[E0583\]: file not found for module", re.I),
        "rust",
        "Missing Rust submodule file",
        "Ne déclare jamais `pub mod x;` dans `src/lib.rs` sans créer `src/x.rs` dans le même lot d'écritures parallèles.",
    ),
    (
        re.compile(r"SQLi|Injection SQL|SSRF|Path Traversal|XSS via innerHTML|IDOR", re.I),
        "security",
        "Security vulnerability detected",
        "Applique systématiquement requêtes SQL paramétrées, `textContent`/DOM API (0 `innerHTML`), `hmac.compare_digest`, validation IP anti-SSRF et confinement `Path.resolve().is_relative_to()`.",
    ),
    (
        re.compile(r"test_ssrf|check-url|gaierror|example\.com.*403", re.I),
        "security_network",
        "Offline sandbox DNS SSRF check",
        "En sandbox hors-ligne (sans DNS), `socket.getaddrinfo('example.com')` échoue : valide strictement les schémas http/https, hôtes locaux (`localhost`, `.local`, `.internal`) et IPs littérales privées/loopback/link-local/metadata (`ipaddress.is_global`), sans rejeter un FQDN public valide quand le DNS est indisponible hors-ligne (sauf si un résolveur injecté renvoie une IP privée).",
    ),
    (
        re.compile(r"503 == 200|internal server error.*500|ProgrammingError|same thread", re.I),
        "python_sqlite",
        "SQLite ThreadingHTTPServer thread-safety",
        "Dans tout serveur HTTP multi-threadé (`ThreadingHTTPServer`) utilisant `sqlite3`, ouvre TOUJOURS `sqlite3.connect(db_path, check_same_thread=False)` protégé par un `threading.Lock()` (ou une connexion par requête) et loggue l'exception serveur sur `sys.stderr` (sans jamais la fuiter au client HTTP).",
    ),
    (
        re.compile(r"script CDN externe bloqué|cdn\.tailwindcss|OrbitControls", re.I),
        "web_sandbox",
        "Blocked external CDN script",
        "N'ajoute jamais de CDN JS externe hors `three.min.js` (auto-inliné hors-ligne par Nova) : écris CSS, icônes SVG inline et contrôles caméra en vanilla autonome.",
    ),
]


def auto_learn_from_mission(
    rds: Any,
    project_id: str,
    objective: str,
    result_text: str,
    final_verdict: str,
    files_touched: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Distill concrete reusable lessons from mission diagnostics automatically."""
    learned: list[dict[str, Any]] = []
    blob = str(result_text or "")
    for pat, dom, sym, fix in _AUTO_PATTERNS:
        if pat.search(blob):
            res = record_lesson(rds, project_id, dom, sym, fix, is_global=True)
            if res.get("saved"):
                learned.append(res["lesson"])
    # Reinforce winning architecture on PASS for 3D/security projects
    if str(final_verdict or "").upper() == "PASS" and files_touched:
        low_obj = (objective or "").lower()
        if any(k in low_obj for k in ("3d", "circuit", "voiture", "ferme", "webgl", "three")) and any(f.endswith("index.html") for f in files_touched):
            res = record_lesson(
                rds, project_id, "3d_webgl", "Validated 3D architecture",
                "Architecture 3D validée PASS : noyau Rust cdylib + `window.NOVA3D` v3.0 auto-inliné (0 fallback manuel) + vérification `Number.isFinite` + Chromium Auto-QA.",
                is_global=False,
            )
            if res.get("created"):
                learned.append(res["lesson"])
    # v8.0: Auto-reinforce any CWE security lessons encountered & resolved in the mission
    for cwe_m in sorted(set(re.findall(r"\bCWE-\d{1,4}\b", blob)))[:6]:
        for fcwe, fcat, fatk, fdef in _FOUNDATIONAL_SECURITY_LESSONS:
            if fcwe == cwe_m:
                sres = record_security_lesson(rds, fcwe, fcat, fatk, fdef, project_id=project_id)
                if sres.get("saved"):
                    learned.append(sres["lesson"])
                break
    return learned


def get_lessons_stats(rds: Any, project_id: str = "") -> dict[str, Any]:
    g = _load_list(rds, GLOBAL_LESSONS_KEY)
    p = _load_list(rds, f"{PROJ_LESSONS_PREFIX}{project_id}") if project_id else []
    s = _load_list(rds, SECURITY_LESSONS_KEY)
    return {
        "global_count": len(g),
        "project_count": len(p),
        "security_count": len(s),
        "global": g[:10],
        "project": p[:10],
        "security": s[:20],
    }
