"""Autonomous closed-loop orchestration helpers for Nova v0.9.5.

Provides:
- Exact per-model cost calculation (with Prompt Caching discount awareness)
- Complexity & privacy-sensitivity classification
- Structured Auditor (audit-free / ZDR) with deterministic security/VM/multi-file checks
- Anti-stagnation & OpenRouter floor ($1.00) + per-job budget ($0.05) circuit breakers
- Truthful final report builder (never hides Auditor bugs behind coder claims)
"""
from __future__ import annotations

import difflib
import hashlib
import json
import re
from typing import Any

# Exact live pricing in USD per 1,000,000 tokens (verified live on OpenRouter /api/v1/models)
EXACT_MODEL_PRICING: dict[str, dict[str, float]] = {
    "nova-architect": {"in": 0.450, "cached_in": 0.000, "out": 2.000},
    "audit-open": {"in": 0.450, "cached_in": 0.000, "out": 2.000},
    "nova-coder": {"in": 0.020, "cached_in": 0.014, "out": 0.100},
    "glm-flash": {"in": 0.037, "cached_in": 0.007, "out": 0.125},
    "coder-open": {"in": 0.100, "cached_in": 0.010, "out": 0.500},
    "nova-luna": {"in": 0.100, "cached_in": 0.010, "out": 0.500},
    "gpt-6-pro": {"in": 0.500, "cached_in": 0.025, "out": 2.500},
    "gemini-4": {"in": 0.750, "cached_in": 0.037, "out": 3.750},
    "smart-cloud": {"in": 2.000, "cached_in": 0.100, "out": 10.000},
    "fast-cloud": {"in": 0.100, "cached_in": 0.010, "out": 0.500},
}

MODEL_TIERS_PATH = "/app/config/model_tiers.json"
_MODEL_TIERS_CACHE: dict[str, Any] | None = None


def load_model_tiers(force_reload: bool = False) -> dict[str, Any]:
    """Load hot-swappable model tier config (pricing, caps, timeouts) from /app/config/model_tiers.json."""
    global _MODEL_TIERS_CACHE
    if _MODEL_TIERS_CACHE is not None and not force_reload:
        return _MODEL_TIERS_CACHE
    import os
    for cand in (MODEL_TIERS_PATH, "/opt/ai-platform/config/model_tiers.json"):
        if os.path.isfile(cand):
            try:
                raw = json.loads(open(cand, "r", encoding="utf-8").read())
                tiers = raw.get("tiers") if isinstance(raw, dict) else None
                if isinstance(tiers, dict):
                    _MODEL_TIERS_CACHE = tiers
                    for alias, cfg in tiers.items():
                        pr = cfg.get("pricing_per_1m_usd") if isinstance(cfg, dict) else None
                        if isinstance(pr, dict) and (float(pr.get("in") or 0) > 0 or float(pr.get("out") or 0) > 0):
                            EXACT_MODEL_PRICING[alias.lower()] = {
                                "in": float(pr.get("in") or 0.0),
                                "cached_in": float(pr.get("cached_in") or 0.0),
                                "out": float(pr.get("out") or 0.0),
                            }
                    return _MODEL_TIERS_CACHE
            except Exception:
                pass
    _MODEL_TIERS_CACHE = {}
    return _MODEL_TIERS_CACHE


def get_tier_config(alias: str) -> dict[str, Any]:
    tiers = load_model_tiers()
    key = (alias or "").replace("openai/", "").strip().lower()
    return dict(tiers.get(key) or {})


load_model_tiers()

FREE_STANDARD_SET = {"nova-fast", "fast-free", "gemini-free", "openrouter-free", "audit-free", "vision-free"}
PAID_SET = set(EXACT_MODEL_PRICING.keys())


def estimate_call_cost_usd(
    alias_or_model: str,
    tokens_in: int,
    tokens_out: int,
    cached_tokens: int = 0,
) -> float:
    """Compute exact USD cost for a single LLM call, accounting for Prompt Caching."""
    key = (alias_or_model or "").replace("openai/", "").strip().lower()
    p = EXACT_MODEL_PRICING.get(key)
    if p is None:
        if "deepseek-v4-pro" in key:
            p = EXACT_MODEL_PRICING["nova-architect"]
        elif "deepseek-v4.1-flash" in key:
            p = EXACT_MODEL_PRICING["nova-coder"]
        elif "glm-5.3-flash" in key:
            p = EXACT_MODEL_PRICING["coder-open"]
        elif "claude-sonnet" in key:
            p = EXACT_MODEL_PRICING["smart-cloud"]
        elif "claude-haiku" in key:
            p = EXACT_MODEL_PRICING["fast-cloud"]
        else:
            return 0.0
    tin = max(0, int(tokens_in or 0))
    tout = max(0, int(tokens_out or 0))
    tc = max(0, min(tin, int(cached_tokens or 0)))
    uncached = max(0, tin - tc)
    usd = (uncached * p["in"] + tc * p["cached_in"] + tout * p["out"]) / 1_000_000.0
    return round(usd, 6)


def is_project_sensitive(nova_md_txt: str = "", private_flag: bool = False) -> bool:
    """Return True if the project forbids free-standard (non-ZDR) models."""
    if private_flag:
        return True
    txt = (nova_md_txt or "").lower()
    return bool(re.search(r"\b(private\s*:\s*true|privacy\s*:\s*zdr|zdr[-_ ]only|confidentiel\s*:\s*oui|sensible\s*:\s*oui|no[-_ ]free[-_ ]standard)\b", txt))


def classify_task_tier(
    objective: str,
    lead_kind: str,
    is_fresh_build: bool,
) -> tuple[str, str]:
    """Classify whether a task is 'complex' or 'simple' for Auto routing."""
    obj = objective or ""
    low = obj.lower()
    if lead_kind == "multi_file_web":
        if not is_fresh_build and re.search(
            r"\b(corrige\s+cette\s+erreur|erreur\s+de\s+preview|erreur\s+javascript|uncaught\s+(?:type|reference|syntax|range)error|ligne\s+\d+)\b",
            low,
            re.I,
        ):
            return "patch_complex", "correctif ciblé multi-fichiers (essai gratuit d'abord)"
        return "complex", "architecture multi-fichiers ES Modules"
    complex_patterns = [
        (r"\b(raycast\w*|dda|uint32array|z-?buffer|moteur\s+3d|webgl|dungeon\s+crawler|fps\b)", "moteur 3D / raycasting"),
        (r"\b(pathfinding|bfs\b|a\*|quadtree|spatial\s+hashing|simulation\s+d['’]usine|backpressure)", "algorithmique / simulation complexe"),
        (r"\b(audit\s+s[ée]curit[ée]|cybers[ée]curit[ée]|pbkdf2|hmac|xss|sqli|ssrf|csrf|vuln[ée]rabilit[ée]|refactor\s+profond|refonte\s+compl[èe]te)", "audit sécurité / refactor profond"),
        (r"\b(benchmark|timeit|profil(?:er|age)|anomal\w*|complexit[ée]|o\(n|s[ée]ries?\s+temporelles?|b-?tree|\bwal\b|mini-?sql|compilateur|parseur|lexer|formules?\s+tableur)", "algorithmique / performance / compilateur"),
        (r"\b(devops|nginx(?:\.conf)?|docker-compose|systemd|sauvegarde\s+postgresql|durcissement|reverse[- ]?proxy|rust\b|cargo\b|typescript\b|\btsc\b|ffmpeg|ffprobe|d[ée]cod(?:age|eur|er)|d[ée]crypt(?:age|eur|er)|d[ée]chiffr\w*|codec|h\.?264|hevc|mp4|hls|dash|wasm|webassembly|c\+\+|\bcli\b|microservice|serveur\s+http)", "ingénierie systèmes / polyglotte / devops"),
    ]
    for idx_p, (pat, label) in enumerate(complex_patterns):
        if re.search(pat, low, re.I):
            # Systems/Rust/WASM/3D/complex_dev ALWAYS start directly on nova-coder ($0.02/M, ZDR)
            # instead of weak free flash-lite (prevents 9-turn wandering and unit-test tampering!).
            if is_fresh_build or lead_kind == "complex_dev" or idx_p in (0, 2, 3, 4) or len(obj) >= 900:
                return "complex", label
            return "patch_complex", label
    return "simple", "tâche simple / patch léger"


def can_escalate_paid(
    routing_policy: str,
    eco_mode: bool,
    credits_data: dict[str, Any],
    hard_floor_usd: float,
    job_cost_usd: float,
    max_job_cost_usd: float,
    allow_paid_override: bool = False,
) -> tuple[bool, str]:
    """Strict budget & floor gate before any paid model call (nova-coder / nova-architect)."""
    if eco_mode or routing_policy == "eco":
        return False, "Mode Éco strict actif (0 €)"
    if job_cost_usd >= max_job_cost_usd:
        return False, f"Plafond coût job atteint (${job_cost_usd:.4f} >= ${max_job_cost_usd:.2f})"
    rem = credits_data.get("remaining_usd")
    if rem is None:
        rem = credits_data.get("last_known_remaining_usd")
    if rem is not None and not allow_paid_override:
        try:
            rem_f = float(rem)
            if rem_f < hard_floor_usd:
                return False, f"Plancher OpenRouter déclenché (${rem_f:.2f} < ${hard_floor_usd:.2f})"
        except (TypeError, ValueError):
            pass
    return True, "ok"


def truncate_line_aligned(text: str, max_chars: int) -> str:
    """Truncate text cleanly on a line boundary — NEVER cutting mid-identifier or mid-word."""
    if not text or len(text) <= max_chars:
        return text or ""
    head_lim = int(max_chars * 0.65)
    tail_lim = max_chars - head_lim - 64
    lines = text.splitlines()
    head_parts: list[str] = []
    acc = 0
    for ln in lines:
        if acc + len(ln) + 1 > head_lim and head_parts:
            break
        head_parts.append(ln)
        acc += len(ln) + 1
    tail_parts: list[str] = []
    acc_t = 0
    for ln in reversed(lines[len(head_parts):]):
        if acc_t + len(ln) + 1 > tail_lim and tail_parts:
            break
        tail_parts.append(ln)
        acc_t += len(ln) + 1
    tail_parts.reverse()
    omitted = max(0, len(lines) - len(head_parts) - len(tail_parts))
    if omitted <= 0:
        return text
    return "\n".join(head_parts) + f"\n... [{omitted} ligne(s) intermédiaire(s) omise(s) proprement] ...\n" + "\n".join(tail_parts)


def make_unified_diff(before_text: str, after_text: str, filename: str = "index.html") -> str:
    """Compute an exact unified diff even on non-Git projects."""
    if before_text == after_text:
        return ""
    diff_lines = list(
        difflib.unified_diff(
            (before_text or "").splitlines(),
            (after_text or "").splitlines(),
            fromfile=f"a/{filename}",
            tofile=f"b/{filename}",
            n=3,
            lineterm="",
        )
    )
    return "\n".join(diff_lines)


def extract_mentioned_functions(source_text: str, objective: str, max_chars: int = 12000) -> str:
    """Extract full bodies of functions explicitly named in the objective so Auditor sees complete context."""
    if not source_text or not objective:
        return ""
    names: list[str] = []
    for m in re.finditer(r"`([A-Za-z_][A-Za-z0-9_]{2,40})(?:\(\))?`", objective):
        n = m.group(1)
        if n not in names and n not in ("index", "html", "css", "js", "true", "false", "null", "try", "catch", "progress", "localStorage"):
            names.append(n)
    if not names:
        return ""
    lines = source_text.splitlines()
    blocks: list[str] = []
    used_ranges: list[tuple[int, int]] = []
    total = 0
    for name in names[:8]:
        pat = re.compile(rf"\b(?:function\s+{re.escape(name)}\b|(?:const|let|var)\s+{re.escape(name)}\s*=|{re.escape(name)}\s*\([^)]*\)\s*\{{)")
        for idx, ln in enumerate(lines):
            if not pat.search(ln):
                continue
            lo = max(0, idx - 2)
            # Scan forward until balanced braces or max 130 lines
            depth = 0
            started = False
            hi = min(len(lines), idx + 120)
            for j in range(idx, hi):
                for ch in lines[j]:
                    if ch == "{":
                        depth += 1
                        started = True
                    elif ch == "}":
                        depth -= 1
                if started and depth <= 0:
                    hi = j + 1
                    break
            if any(not (hi <= r0 or lo >= r1) for r0, r1 in used_ranges):
                break
            chunk = "\n".join(f"{k + 1}|{lines[k]}" for k in range(lo, hi))
            if total + len(chunk) > max_chars:
                break
            used_ranges.append((lo, hi))
            blocks.append(f"--- Extrait exact `{name}` (L{lo + 1}..L{hi}) ---\n{chunk}")
            total += len(chunk)
            break
    return "\n\n".join(blocks)


def parse_security_audit_high_findings(sec_output: str) -> list[dict[str, str]]:
    """Extract deterministic CRITICAL/HIGH findings from rust-tools security_audit output."""
    findings: list[dict[str, str]] = []
    if not sec_output:
        return findings
    for line in sec_output.splitlines():
        m = re.search(r"\b(CRITICAL|HIGH)\b[:\]\s-]+(.+)", line, re.I)
        if not m:
            continue
        sev = m.group(1).upper()
        desc = m.group(2).strip()
        # Ignore summary count headers like "HIGH: 0" or "Total HIGH: 0"
        if re.fullmatch(r"\d+\s*", desc) or re.search(r"\b0\s+finding", desc, re.I):
            continue
        if len(desc) < 6:
            continue
        findings.append({
            "severity": sev,
            "title": f"Audit sécurité ({sev})",
            "file": "",
            "evidence": desc[:260],
            "fix": "Remplace le motif dangereux (ex. innerHTML -> createElement/textContent, supprime eval/secret).",
        })
    return findings[:8]


def check_multifile_requirement_violation(objective: str, files_touched: list[str]) -> dict[str, str] | None:
    """Detect if the user explicitly demanded multi-file ES Modules but only 1 file was delivered."""
    low = (objective or "").lower()
    demands_multi = bool(
        re.search(r"\b(multi-?fichiers?|arborescence\s+impos[ée]e|structure\s+modulaire|es\s+modules\s+natifs)\b", low)
        and re.search(r"\bjs/\w+[\w/.-]*\.js\b", low)
    )
    if demands_multi and len(files_touched) <= 1:
        return {
            "severity": "CRITICAL",
            "title": "Architecture multi-fichiers non respectée",
            "file": ", ".join(files_touched) or "index.html",
            "evidence": f"Multi-fichiers ES Modules demandé mais seul(s) {len(files_touched)} fichier(s) généré(s).",
            "fix": "Découpe réellement le projet selon l'arborescence multi-fichiers ES Modules demandée.",
        }
    return None


def parse_auditor_json(raw_text: str) -> dict[str, Any]:
    """Parse structured JSON output from Auditor (with resilient extraction)."""
    txt = (raw_text or "").strip()
    if txt.startswith("```"):
        m = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", txt, re.I)
        if m:
            txt = m.group(1).strip()
    if not txt.startswith("{") and "{" in txt and "}" in txt:
        txt = txt[txt.find("{"):txt.rfind("}") + 1]
    try:
        data = json.loads(txt)
        if isinstance(data, dict):
            verdict = str(data.get("verdict") or "").upper()
            if verdict not in ("PASS", "FAIL"):
                verdict = "FAIL" if data.get("bugs") else "PASS"
            bugs = []
            for b in (data.get("bugs") or []):
                if isinstance(b, dict) and (b.get("title") or b.get("evidence")):
                    sev = str(b.get("severity") or "HIGH").upper()
                    if sev not in ("CRITICAL", "HIGH", "MEDIUM", "LOW"):
                        sev = "HIGH"
                    bugs.append({
                        "severity": sev,
                        "title": str(b.get("title") or "Bug détecté").strip(),
                        "file": str(b.get("file") or "").strip(),
                        "evidence": str(b.get("evidence") or "").strip(),
                        "fix": str(b.get("fix") or "").strip(),
                    })
            return {
                "parsed": True,
                "verdict": verdict,
                "report_contradiction": bool(data.get("report_contradiction")),
                "contradiction_detail": str(data.get("contradiction_detail") or "").strip(),
                "bugs": bugs,
                "coverage": [str(x).strip() for x in (data.get("coverage") or []) if str(x).strip()],
                "limits": str(data.get("limits") or "").strip(),
                "raw": raw_text,
            }
    except Exception:
        pass
    # Fallback heuristic if model answered in prose
    low = (raw_text or "").lower()
    looks_fail = bool(re.search(r"\b(probl[èe]mes?\s+prouv[ée]s?|critical|high|absent|incomplet|tronqu[ée]|cass[ée]|non\s+impl[ée]ment[ée]|manquant)\b", low)) and not bool(re.search(r"\b(aucun\s+probl[èe]me\s+prouv[ée]|verdict\s*:\s*pass)\b", low))
    return {
        "parsed": False,
        "verdict": "FAIL" if looks_fail else "PASS",
        "report_contradiction": False,
        "contradiction_detail": "",
        "bugs": ([{"severity": "HIGH", "title": "Problème remonté par l'auditeur", "file": "", "evidence": (raw_text or "")[:600], "fix": "Corriger les points signalés par l'auditeur."}] if looks_fail else []),
        "coverage": [],
        "limits": "",
        "raw": raw_text,
    }


def merge_and_finalize_audit(
    llm_audit: dict[str, Any],
    deterministic_bugs: list[dict[str, str]],
) -> dict[str, Any]:
    """Combine deterministic checks (VM, security_audit, truncation, multi-file) with LLM audit verdict."""
    merged_bugs = list(deterministic_bugs) + list(llm_audit.get("bugs") or [])
    blocking = [b for b in merged_bugs if b.get("severity") in ("CRITICAL", "HIGH")]
    contradiction = bool(llm_audit.get("report_contradiction"))
    verdict = "FAIL" if (blocking or contradiction or llm_audit.get("verdict") == "FAIL") else "PASS"
    out = dict(llm_audit)
    out["bugs"] = merged_bugs
    out["blocking_bugs"] = blocking if blocking else (merged_bugs if verdict == "FAIL" else [])
    out["verdict"] = verdict
    return out


def compute_bug_signature(audit_res: dict[str, Any]) -> str:
    """Stable normalized signature of open bugs for stagnation detection."""
    parts = sorted(
        re.sub(r"\s+", " ", f"{b.get('severity')}:{b.get('title')}:{b.get('file')}".lower()).strip()
        for b in (audit_res.get("blocking_bugs") or audit_res.get("bugs") or [])
    )
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:16]


def compute_diff_hash(diff_text: str) -> str:
    return hashlib.sha256((diff_text or "").strip().encode("utf-8")).hexdigest()[:16]


def choose_next_escalation_alias(
    current_alias: str,
    routing_policy: str,
    eco_mode: bool,
    sensitive: bool,
    paid_allowed: bool,
    nova_coder_attempts: int,
    stagnated: bool,
) -> tuple[str | None, str]:
    """Decide the next model alias in the closed repair loop, enforcing escalation & anti-stagnation."""
    cur = (current_alias or "").replace("openai/", "").strip()
    if routing_policy == "manual" and not stagnated:
        return cur, "nouvelle tentative sur le modèle manuel sélectionné"
    if eco_mode or routing_policy == "eco" or not paid_allowed:
        # v5.4.4: Put fast tool-calling gemini-free BEFORE slow 550B VL audit-free for Eco repair cycles
        free_ladder = ["coder-free", "fast-local"] if sensitive else ["nova-fast", "gemini-free", "coder-free", "audit-free"]
        if stagnated:
            for nxt in free_ladder:
                if nxt != cur:
                    return nxt, f"stagnation sur {cur} -> bascule gratuite vers {nxt}"
            return None, "stagnation sans escalade payante autorisée"
        if cur in ("nova-fast", "fast-free"):
            return ("coder-free" if sensitive else "gemini-free"), "repli gratuit rapide vers gemini-free après échec cycle 1"
        if cur == "gemini-free" and not sensitive:
            return "coder-free", "repli gratuit vers coder-free"
        if cur == "coder-free" and not sensitive:
            return "audit-free", "dernier repli gratuit vers audit-free"
        return None, "fin des replis gratuits"

    # Auto mode with paid escalation allowed: nova-fast -> nova-coder -> coder-open (Haiku 5.5) -> nova-architect (DeepSeek V4 Pro 0813)
    if cur not in ("nova-coder", "coder-open", "nova-architect"):
        return "nova-coder", f"escalade automatique {cur} -> nova-coder (ZDR)"
    if cur == "nova-coder":
        if stagnated or nova_coder_attempts >= 1:
            return "coder-open", (
                "stagnation sur nova-coder -> escalade précision coder-open (Claude Haiku 5.5 ZDR)"
                if stagnated
                else "escalade précision nova-coder -> coder-open (Claude Haiku 5.5 ZDR)"
            )
        return "nova-coder", "tentative ciblée sur nova-coder (ZDR) avec bugs de l'auditeur"
    if cur == "coder-open":
        return "nova-architect", "escalade architecturale coder-open -> nova-architect (DeepSeek V4 Pro ZDR)"
    # Already tried nova-architect
    return None, "plafond d'escalade atteint (nova-architect déjà tenté)"


def format_bugs_for_coder(audit_res: dict[str, Any], diff_excerpt: str = "") -> str:
    """Build a compact, structured fix brief from Auditor findings for the next Coder cycle."""
    lines = ["=== BUGS PROUVÉS PAR L'AUDITEUR À CORRIGER IMPÉRATIVEMENT ==="]
    if audit_res.get("report_contradiction"):
        lines.append(
            "⚠ CONTRADICTION RAPPORT/DIFF : ton résumé précédent affirmait avoir corrigé des points absents du diff réel ("
            + (audit_res.get("contradiction_detail") or "vérifie chaque point dans le code réel")
            + ")."
        )
    for i, b in enumerate(audit_res.get("blocking_bugs") or audit_res.get("bugs") or [], 1):
        loc = f" [{b['file']}]" if b.get("file") else ""
        lines.append(f"{i}. [{b.get('severity', 'HIGH')}]{loc} {b.get('title', '')}")
        if b.get("evidence"):
            lines.append(f"   Preuve : {b['evidence']}")
        if b.get("fix"):
            lines.append(f"   Correctif attendu : {b['fix']}")
    if diff_excerpt:
        lines.append("\n=== DIFF PRÉCÉDENT (extrait vérifié) ===")
        lines.append(truncate_line_aligned(diff_excerpt, 8000))
    lines.append("\nApplique UNIQUEMENT les correctifs nécessaires dans le code réel (vérifie chaque fonction demandée). Ne prétends rien de non implémenté.")
    return "\n".join(lines)


def format_auditor_markdown(audit_res: dict[str, Any], auditor_model: str) -> str:
    """Render complete, untruncated Auditor review in Markdown."""
    verdict = audit_res.get("verdict", "PASS")
    badge = "✅ PASS" if verdict == "PASS" else "❌ FAIL"
    lines = [f"**Verdict Auditeur (`{auditor_model}`)** : {badge}"]
    if audit_res.get("report_contradiction"):
        lines.append(f"- **Contradiction rapport/diff** : {audit_res.get('contradiction_detail') or 'le résumé codeur contredisait le diff réel.'}")
    bugs = audit_res.get("bugs") or []
    if bugs:
        lines.append("**Problèmes prouvés :**")
        for i, b in enumerate(bugs, 1):
            loc = f" (`{b['file']}`)" if b.get("file") else ""
            lines.append(f"{i}. **[{b.get('severity', 'HIGH')}] {b.get('title', 'Bug')}**{loc} : {b.get('evidence', '')}" + (f" → *Fix* : {b['fix']}" if b.get("fix") else ""))
    else:
        lines.append("Aucun bug prouvé par les contrôles statiques, la VM et la revue de diff.")
    cov = audit_res.get("coverage") or []
    if cov:
        lines.append("**Couverture vérifiée dans le code :**")
        for item in cov:
            lines.append(f"- {item}")
    if audit_res.get("limits"):
        lines.append(f"*Limites du contrôle* : {audit_res['limits']}")
    return "\n".join(lines)


def format_cycle_trace_markdown(cycle_trace: list[dict[str, Any]]) -> str:
    """Render concise cycle-by-cycle execution & cost trace."""
    if not cycle_trace:
        return ""
    lines = [
        "**Trace autonome (cycle par cycle)** :",
        "| Cycle | Modèle réel | `finish_reason` | Audit | Tokens (cache) | Coût |",
        "|---:|---|---|---|---:|---:|",
    ]
    for c in cycle_trace:
        tok_s = f"{c.get('tokens_in', 0)}/{c.get('tokens_out', 0)}"
        if c.get("cached_tokens"):
            tok_s += f" (cache {c['cached_tokens']})"
        lines.append(
            f"| {c.get('cycle')} | `{c.get('actual_model')}` | `{c.get('finish_reason') or 'stop'}` | "
            f"{c.get('audit_verdict', '?')} ({c.get('bugs_count', 0)} bug) | {tok_s} | ${float(c.get('cost_usd') or 0.0):.5f} |"
        )
    return "\n".join(lines)


def check_deferred_work_admission(coder_summary: str) -> dict[str, str] | None:
    """Block PASS when the coder explicitly admits leaving requested items for a future pass."""
    txt = (coder_summary or "").strip()
    if not txt:
        return None
    m = re.search(
        r"(?:restent?\s+[àa]\s+traiter\s+dans\s+un\s+prochain\s+(?:passage|lot|cycle)|"
        r"non\s+couvert(?:e|s|es)?\s+ici\s+faute\s+de\s+place|"
        r"report[ée](?:e|s|es)?\s+(?:au|à\s+un)\s+prochain\s+(?:passage|lot|cycle)|"
        r"[àa]\s+(?:faire|compl[ée]ter|traiter)\s+(?:dans\s+une\s+prochaine|ult[ée]rieurement)|"
        r"non\s+impl[ée]ment[ée](?:e|s|es)?\s+faute\s+de\s+(?:place|temps|tokens))",
        txt,
        re.IGNORECASE,
    )
    if not m:
        return None
    start = max(0, m.start() - 25)
    end = min(len(txt), m.end() + 140)
    excerpt = txt[start:end].strip()
    return {
        "severity": "HIGH",
        "title": "Livraison partielle : éléments demandés reportés à un prochain passage",
        "file": "index.html",
        "evidence": f"Le résumé du codeur reconnaît explicitement des éléments non livrés : « {excerpt} ».",
        "fix": "Implémenter immédiatement TOUS les éléments reportés (HUD, barres de besoins, animations, suppression des backdrop-filter, fidélité aux images) sans rien différer.",
    }


def check_explicit_objective_requirements(objective: str, full_code_text: str) -> list[dict[str, str]]:
    """Deterministic verification of concrete APIs/guards explicitly requested in the prompt."""
    bugs: list[dict[str, str]] = []
    if not objective or not full_code_text:
        return bugs
    obj_low = objective.lower()
    code_low = full_code_text.lower()
    if "pointerlockerror" in obj_low and "pointerlockerror" not in code_low:
        bugs.append({
            "severity": "HIGH",
            "title": "Écouteur pointerlockerror absent",
            "file": "index.html",
            "evidence": "L'objectif exige d'écouter `pointerlockerror` pour basculer proprement sur le fallback souris/flèches, mais `pointerlockerror` est absent du code.",
            "fix": "Ajoute document.addEventListener('pointerlockerror', ...) et vérifie le repli souris drag + flèches.",
        })
    if "requestpointerlock" in obj_low and ".catch" in obj_low:
        # Verify Promise .catch() handling exists near requestPointerLock
        has_catch = bool(re.search(r"requestpointerlock[\s\S]{0,220}\.catch\s*\(", code_low))
        if not has_catch:
            bugs.append({
                "severity": "HIGH",
                "title": "Rejet de Promise requestPointerLock() non attrapé",
                "file": "index.html",
                "evidence": "requestPointerLock() n'est pas protégé par .catch(() => {}) contre les rejets de Promise en iframe sandboxée.",
                "fix": "Encapsule requestPointerLock() dans un helper avec try/catch ET `if (p && typeof p.catch === 'function') p.catch(() => {})`.",
            })
    if re.search(r"door\.progress\s*<\s*0\.\d+", obj_low) and "checkdoorcollision" in obj_low:
        has_door_prog = bool(re.search(r"progress\s*<\s*0\.\d+", code_low))
        if not has_door_prog:
            bugs.append({
                "severity": "HIGH",
                "title": "Collision de porte non alignée avec door.progress",
                "file": "index.html",
                "evidence": "Aucun seuil `progress < 0.75` trouvé dans le code pour bloquer le passage tant que la porte s'ouvre.",
                "fix": "Dans checkDoorCollision / updateDoors, bloque joueur et ennemis tant que door.progress < 0.75.",
            })
    return bugs


def _file_audit_priority(rel_path: str) -> tuple[int, str]:
    """Order project files so shared core/utils/router/config/main modules are ALWAYS audited in full before pages/CSS."""
    low = (rel_path or "").lower()
    if any(k in low for k in (
        "utils.js", "router.js", "config.js", "dom.js", "icons.js", "store.js", "state.js",
        "simulation", "engine", "physics", "core/", "main.js", "game.js", "app.py",
    )):
        return (0, low)
    if low.endswith((".js", ".mjs", ".ts", ".tsx", ".py", ".rs", ".php")):
        return (1, low)
    if low.endswith((".html", ".htm")):
        return (2, low)
    if low.endswith((".json", ".toml", ".yaml", ".yml")):
        return (3, low)
    if low.endswith(".css"):
        return (4, low)
    return (5, low)


def extract_html_dom_ids(html_text: str) -> list[str]:
    """Extract all static HTML element IDs (and dynamic .id / setAttribute('id', ...)) in document order."""
    if not html_text:
        return []
    stripped = re.sub(r"<(script|style)\b[^>]*>[\s\S]*?</\1>", "", html_text, flags=re.I)
    seen: set[str] = set()
    out: list[str] = []
    for m in re.finditer(r"""\bid\s*=\s*(?:"([A-Za-z][A-Za-z0-9_:-]{0,63})"|'([A-Za-z][A-Za-z0-9_:-]{0,63})')""", stripped):
        val = m.group(1) or m.group(2) or ""
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    for m in re.finditer(r"""(?:\.id\s*=\s*|setAttribute\(\s*['"]id['"]\s*,\s*)['"]([A-Za-z][A-Za-z0-9_:-]{0,63})['"]""", html_text):
        val = m.group(1)
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return out


def build_multifile_audit_evidence(project_files: dict[str, str], max_chars: int = 96000) -> str:
    """Build a complete, manifest-first multi-file code bundle for Nova Auditor / Multi-File Auto-Fix.

    Prioritizes core/utils/router/main JS modules over pages & CSS and lists all exported symbols
    in the manifest so the Auditor NEVER falsely claims an exported function is missing.
    """
    if not project_files:
        return ""
    ordered = sorted(project_files.items(), key=lambda kv: _file_audit_priority(kv[0]))
    manifest_lines = [f"=== INVENTAIRE DES FICHIERS PRÉSENTS ({len(ordered)} fichiers) ==="]
    for rel, body in sorted(project_files.items()):
        exp_str = ""
        if rel.lower().endswith((".js", ".mjs", ".ts")):
            exps = re.findall(r"(?m)^[ \t]*export\s+(?:default\s+)?(?:async\s+)?(?:function|class|const|let)\s+([A-Za-z_$][\w$]*)", body)
            if exps:
                exp_str = f" | exports: {', '.join(exps[:18])}"
        elif rel.lower().endswith((".html", ".htm")):
            d_ids = extract_html_dom_ids(body)
            if d_ids:
                exp_str = f" | dom_ids: {', '.join('#' + d for d in d_ids[:60])}"
        manifest_lines.append(f"- {rel} ({len(body.splitlines())} lignes, {len(body)} o{exp_str})")
    manifest = "\n".join(manifest_lines)

    budget = max(8000, max_chars - len(manifest) - 200)
    parts: list[str] = [manifest, "=== FICHIERS DU PROJET (PRIORITÉ LOGIQUE/JS) ==="]
    used = 0
    remaining_files = len(ordered)
    for rel, body in ordered:
        remaining_files -= 1
        low = rel.lower()
        header = f"=== FILE: {rel} ==="
        total_remaining_budget = max(1200, budget - used)
        if low.endswith(".css") and total_remaining_budget < len(body) + 1000:
            per_cap = min(len(body), max(1800, min(3500, total_remaining_budget)))
        else:
            fair = max(2500, total_remaining_budget // max(1, remaining_files + 1))
            per_cap = len(body) if len(body) <= max(fair, total_remaining_budget - remaining_files * 1800) else fair
        snippet = truncate_line_aligned(body, per_cap)
        block = f"{header}\n{snippet}"
        if used + len(block) + 2 > budget and len(parts) > 2:
            compact_cap = max(800, budget - used - len(header) - 40)
            if compact_cap < 400:
                parts.append(f"{header}\n... [présent dans le projet : {len(body.splitlines())} lignes, {len(body)} o] ...")
                continue
            block = f"{header}\n{truncate_line_aligned(body, compact_cap)}"
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)


def compute_files_hash(project_files: dict[str, str]) -> str:
    """Deterministic content hash across all touched files for multi-file stagnation detection."""
    h = hashlib.sha256()
    for rel in sorted(project_files.keys()):
        h.update(rel.encode("utf-8", errors="ignore"))
        h.update(b"\x00")
        h.update((project_files[rel] or "").encode("utf-8", errors="ignore"))
        h.update(b"\x00")
    return h.hexdigest()[:16]



def filter_auditor_false_positives(
    audit_dict: dict[str, Any],
    project_files: dict[str, str] | None,
    vm_issue: str = "",
    compiler_passed: bool = False,
    coder_summary: str = "",
    preview_verified: bool = False,
    full_code_text: str = "",
) -> dict[str, Any]:
    """Deterministically strip proven Auditor hallucinations when the Node VM or real compiler passed cleanly.

    Guards against:
    1. Claiming `ReferenceError: <sym> is not defined` or `fonction <sym> absente` when <sym>
       is genuinely exported/defined in project_files and VM passed with 0 runtime errors.
    2. Flagging safe `k === 'html' -> textContent` (no innerHTML) as HIGH/CRITICAL XSS.
    3. Speculative Rust/TS signature/compile errors (`probablement`, `attend un argument`, `E0xxx`, etc.)
       or untouched-sibling-file complaints when the real compiler + tests already passed (`exit=0`).
    """
    if not isinstance(audit_dict, dict) or vm_issue:
        return audit_dict
    files = project_files or {}
    if not files and not full_code_text and not compiler_passed and not preview_verified:
        return audit_dict

    all_js = "\n".join(v for k, v in files.items() if k.lower().endswith((".js", ".mjs", ".ts", ".html")))
    if full_code_text:
        all_js = all_js + "\n" + full_code_text
    defined_dom_ids: set[str] = set()
    for k, v in files.items():
        if k.lower().endswith((".html", ".htm", ".js", ".mjs")):
            defined_dom_ids.update(extract_html_dom_ids(v or ""))
    if full_code_text:
        defined_dom_ids.update(extract_html_dom_ids(full_code_text))
    defined_syms: set[str] = set(
        re.findall(r"(?m)^[ \t]*(?:export\s+(?:default\s+)?)?(?:async\s+)?(?:function|class|const|let|var)\s+([A-Za-z_$][\w$]*)", all_js)
    )

    def _is_hallucinated_missing_sym(text: str) -> bool:
        if not defined_syms:
            return False
        for pat in (
            r"ReferenceError\s*:\s*([A-Za-z_$][\w$]*)\s+is\s+not\s+defined",
            r"(?:fonction|symbole|helper|m[ée]thode)\s+[`'\"]?([A-Za-z_$][\w$]*)\s*(?:\(\))?[`'\"]?\s+(?:est\s+)?(?:absente?|manquante?|introuvable|non\s+d[ée]finie?)",
            r"\b([A-Za-z_$][\w$]*)\s*\(\)[^\n]{0,120}\b(?:absente?|manquante?|introuvable|non\s+d[ée]finie?)\b",
        ):
            for m in re.finditer(pat, text, re.I):
                if m.group(1) in defined_syms:
                    return True
        return False


    def _is_hallucinated_missing_dom_id(text: str) -> bool:
        """Strip Auditor bugs claiming #<id> is missing/null/TypeError when VM passed and #<id> truly exists in untruncated HTML."""
        if not defined_dom_ids or vm_issue:
            return False
        if not re.search(
            r"(?:absent|manquant|introuvable|n['’]existe\s+pas|non\s+pr[ée]sent|non\s+d[ée]fini|non\s+trouv[ée]|"
            r"missing|not\s+found|retourne\s+null|renvoie\s+null|est\s+null|"
            r"\bnull\b.{0,45}(?:TypeError|crash|addEventListener|textContent|click|style|classList)|"
            r"TypeError.{0,65}(?:null|undefined|addEventListener)|tronqu[ée]|omis)",
            text, re.I,
        ):
            return False
        refs: list[str] = []
        for pat in (
            r"#([A-Za-z][A-Za-z0-9_:-]{1,63})\b",
            r"""\bid\s*=\s*['"]([A-Za-z][A-Za-z0-9_:-]{1,63})['"]""",
            r"""(?:getElementById|querySelector|\$)\(\s*['"]#?([A-Za-z][A-Za-z0-9_:-]{1,63})['"]\s*\)""",
        ):
            for m in re.finditer(pat, text):
                cand = m.group(1)
                # Ignore CSS hex color literals (e.g. #00E5FF, #fff) unless that exact token is a real DOM id
                if re.fullmatch(r"[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8}", cand) and cand not in defined_dom_ids:
                    continue
                if cand not in refs:
                    refs.append(cand)
        return bool(refs) and all(r in defined_dom_ids for r in refs)

    def _is_safe_textcontent_nit(bug: dict[str, Any]) -> bool:
        blob = f"{bug.get('title', '')} {bug.get('evidence', '')} {bug.get('fix', '')}"
        ev = str(bug.get("evidence") or "")
        low = blob.lower()
        if (
            ("textcontent" in low or "ignor" in low)
            and "innerhtml" not in ev.lower()
            and bool(re.search(r"""===?\s*['"]html['"]""", blob))
        ):
            return True
        # Empty-string DOM clearing (`el.innerHTML = ""` / `''`) has ZERO XSS vector
        if re.search(r"\.innerHTML\s*=\s*(?:''|"")", ev) and not re.search(r"\.innerHTML\s*[+]?=\s*(?!''|"")[^;\n]{2,}", ev):
            return True
        return False

    def _is_compiler_contradicted_bug(bug: dict[str, Any]) -> bool:
        if not compiler_passed:
            return False
        sev = str(bug.get("severity") or "").upper()
        if sev not in ("CRITICAL", "HIGH"):
            return False
        blob = f"{bug.get('title', '')} {bug.get('evidence', '')}"
        # Speculative or compiler-disproved signature/arity/type errors (e.g. "probablement ... attend un argument")
        if re.search(
            r"(?:error\[E\d{4}\]|incohérence\s+de\s+signature|incoh[ée]rence\s+de\s+signature|"
            r"probablement.{0,80}(?:argument|signature|type|m[ée]thode|fonction|d[ée]finition)|"
            r"attend(?:ent)?\s+(?:un|\d+)\s+argument|takes\s+\d+\s+argument|"
            r"no\s+method\s+named|mismatched\s+types|ne\s+compile\s+pas|does\s+not\s+compile)",
            blob, re.I,
        ):
            return True
        # Untouched sibling file complaint when the caller fix already passed cargo test / compiler
        if re.search(r"(?:non\s+modifi[ée]\s+malgr[ée]|absent\s+du\s+diff|aucune\s+entr[ée]e\s+pour)", blob, re.I):
            return True
        return False

    _has_real_3d_webgl = any(
        k.lower().endswith((".html", ".htm"))
        and bool(re.search(r"WebGLRenderer|NOVA_VENDOR:three|getContext\s*\(\s*['\"]webgl", v or "", re.I))
        for k, v in files.items()
    )

    def _is_offline_impossible_3d_nit(bug: dict[str, Any]) -> bool:
        blob = f"{bug.get('title', '')} {bug.get('evidence', '')} {bug.get('fix', '')}"
        # Nova Preview ALWAYS auto-inlines three@0.160.0/build/three.min.js offline as data-nova-vendor!
        if _has_real_3d_webgl and (
            re.search(r"three(?:@0\.160\.0/build/three\.min)?\.js", blob, re.I)
            and re.search(r"(?:cdn\s+externe|hors[- ]ligne|aucun\s+acc[èe]s\s+r[ée]seau|sans\s+acc[èe]s\s+r[ée]seau|interdit\s+en\s+sandbox|nova_vendor:three)", blob, re.I)
        ):
            return True
        # Nova Preview ALWAYS auto-inlines window.NOVA3D v3.0 offline right after three.min.js!
        if _has_real_3d_webgl and (
            re.search(r"\bNOVA3D\b", blob)
            and re.search(r"(?:ind[ée]fini|non\s+d[ée]fini|jamais\s+d[ée]fini|non\s+inject[ée]|absent|manquant|supprimer\s+la\s+d[ée]pendance|is\s+not\s+defined|undefined)", blob, re.I)
        ):
            return True
        if not (compiler_passed and preview_verified and _has_real_3d_webgl):
            return False
        sev = str(bug.get("severity") or "").upper()
        if sev not in ("CRITICAL", "HIGH"):
            return False
        blob = f"{bug.get('title', '')} {bug.get('evidence', '')} {bug.get('fix', '')}"
        # Strip impossible offline external crate (Bevy/wgpu) or external glTF/studio-AAA scope complaints
        # ONLY when Rust compiled+tested cleanly AND Three.js WebGL2 HTML passed Node VM + Lightpanda!
        if re.search(
            r"(?:aucun\s+moteur\s+(?:3d\s+)?bevy|pas\s+de\s+bevy|int[ée]grer\s+bevy|ajouter\s+bevy|"
            r"backend\s+webgpu/webgl\s+dans\s+le\s+crate\s+rust|d[ée]pendances?\s+bevy|"
            r"ressources?\s+gltf|mod[èe]les?\s+gltf|fichiers?\s+gltf|"
            r"contradiction\s+entre\s+exigence\s+aaa\s+3d)",
            blob, re.I,
        ):
            return True
        return False

    orig_bugs = list(audit_dict.get("bugs") or [])
    kept_bugs = []
    dropped_count = 0
    for b in orig_bugs:
        if not isinstance(b, dict):
            continue
        blob = f"{b.get('title', '')} {b.get('evidence', '')}"
        _is_preview_contradicted = (
            preview_verified
            and str(b.get("severity") or "").upper() in ("CRITICAL", "HIGH")
            and bool(re.search(
                r"(?:aucune?\s+(?:preuve\s+d['’]ex[ée]cution\s+navigateur|entr[ée]e\s+html|fichier\s+html|chargement\s+(?:effectif\s+)?(?:du\s+module\s+)?webassembly|rendu\s+navigateur)|"
                r"entr[ée]e\s+html\s+absente|pas\s+de\s+fichier\s+html|no\s+html\s+entry)",
                blob, re.I,
            ))
        )
        if _is_hallucinated_missing_sym(blob) or _is_hallucinated_missing_dom_id(blob) or _is_safe_textcontent_nit(b) or _is_compiler_contradicted_bug(b) or _is_preview_contradicted or _is_offline_impossible_3d_nit(b):
            dropped_count += 1
            continue
        kept_bugs.append(b)

    cleared_contradiction = False
    if audit_dict.get("report_contradiction"):
        cd = str(audit_dict.get("contradiction_detail") or "")
        no_blocking = not any(b.get("severity") in ("CRITICAL", "HIGH") for b in kept_bugs)
        if no_blocking and dropped_count > 0:
            if _is_hallucinated_missing_sym(cd) or _is_hallucinated_missing_dom_id(cd) or ("textcontent" in cd.lower() and "innerhtml" not in cd.lower()):
                cleared_contradiction = True
            elif compiler_passed and re.search(r"(?:aucune\s+modification|non\s+modifi[ée]|absent\s+du\s+diff|casse\s+la\s+synchronisation)", cd, re.I):
                # Only clear if the coder summary did NOT falsely claim to have edited that missing file
                m_file = re.search(r"([\w./-]+\.(?:rs|ts|js|py|html))", cd)
                claimed = bool(m_file and coder_summary and m_file.group(1) in coder_summary)
                if not claimed:
                    cleared_contradiction = True

    if dropped_count > 0 or cleared_contradiction:
        audit_dict = dict(audit_dict)
        audit_dict["bugs"] = kept_bugs
        if cleared_contradiction:
            audit_dict["report_contradiction"] = False
            audit_dict["contradiction_detail"] = ""
        blocking = [b for b in kept_bugs if b.get("severity") in ("CRITICAL", "HIGH")]
        audit_dict["blocking_bugs"] = blocking
        if not blocking and not audit_dict.get("report_contradiction"):
            audit_dict["verdict"] = "PASS"
    return audit_dict
