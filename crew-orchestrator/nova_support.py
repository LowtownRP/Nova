"""Local diagnostics and compact project context. No user-supplied network targets."""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter

LOG_GUIDE = "https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html"
SECRET_GUIDE = "https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html"
LOCAL_COMMANDS = {"/reseau", "/journaux", "/outils", "/securite", "/diagnostic", "/aide", "/details", "/droits","/competences","/recette"}


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFKD", text.lower()) if not unicodedata.combining(c))


def local_command(text):
    parts = (text or "").strip().split(None, 1)
    if not parts:
        return ""
    command = fold(parts[0])
    return command if command in LOCAL_COMMANDS else ""


def dev_budget(text, cap):
    """Optional Dev prefix. Never increase a limit already supplied by a client."""
    spec = text.lstrip()
    if not re.match(r"(?i)^/budget\b",spec):
        return text,cap
    match = re.fullmatch(r"(?is)/budget\s+([0-9]{4,6})(?:[ \t]+tokens?\b)?\s+(.+)",spec.strip())
    if (not match or not 1000<=int(match[1])<=500000 or not match[2].strip()
            or match[2].lstrip().startswith("/") or match[2].strip().lower() in {"token","tokens"}):
        raise ValueError("Écris /budget 40000 suivi d’une demande Dev. Utilise un entier entre 1000 et 500000, sans séparateur.")
    limit = int(match[1])
    return match[2].strip(), min(limit,cap) if cap is not None else limit


def read_only_goal(text):
    return bool(re.search(
        r"\b(?:lecture seule|read[ -]only|ne (?:modifie|change|touche|corrige|cree) (?:surtout )?(?:rien|aucun fichier|pas (?:le code|les fichiers|mon projet))|"
        r"sans (?:rien (?:modifier|changer|ecrire)|(?:modifier|changer|toucher) (?:les fichiers|le code|au projet)|aucune modification)|"
        r"(?:diagnostic|audit|analyse|plan) (?:seulement|uniquement)|juste (?:un diagnostic|une analyse|un plan))\b", fold(text)))


def web_disabled(text):
    return bool(re.search(r"\b(?:hors[ -]ligne|offline only|no (?:network|internet|web)|sans (?:aucun )?(?:internet|reseau|acces reseau|acces au web|recherche web|web)|"
                          r"n['’]ouvre (?:surtout )?pas (?:les liens|le lien|cette url)|ne (?:cherche|va) pas sur (?:le web|internet))\b", fold(text)))


def redact_chat(text):
    """Mask sensitive chat fragments before sending them to any remote service."""
    masked = 0
    for rx, substitute in (
        (r"(?im)(\b(?:authorization|cookie|set-cookie|x-api-key)\s*:\s*)[^\r\n]+", r"\1[MASQUÉ]"),
        (r"(?i)([?&](?:access_token|token|key|api_key|signature|sig|password|auth|x-amz-signature)=)[^&\s#]+",r"\1[MASQUÉ]"),
        (r"(?i)(\b[a-z][a-z0-9+.-]*://)[^/\s@]+@",r"\1[MASQUÉ]@"),
        (r"(?i)(\b(?:password|passwd|secret|token|api[_-]?key|mot de passe)\b[\"']?\s*[:=]\s*)(?:\"[^\"\n]+\"|'[^'\n]+'|[^\s,;]{6,})",r"\1[MASQUÉ]"),
        (r"(?i)\bBearer[ \t]+[A-Za-z0-9._+/=-]{6,}", "Bearer [MASQUÉ]"),
        (r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*", "[MASQUÉ]"),
    ):
        text, count = re.subn(rx,substitute,text)
        masked += count
    return text,masked


def middle_clip(text, limit):
    if len(text)<=limit:
        return text
    cut = "\n[... extrait ...]\n"
    if limit<=len(cut)+3:
        return text[:limit]
    keep = limit-len(cut)
    return text[:keep*2//3]+cut+text[-(keep-keep*2//3):]


def chat_text(message):
    if isinstance(message,str):
        return message
    if isinstance(message,list):
        return "\n".join(str(p.get("text") or "") for p in message if isinstance(p,dict) and p.get("text"))
    return ""


def answer_text(raw):
    if isinstance(raw, str):
        return raw
    if isinstance(raw, list):
        return "".join(p["text"] for p in raw if isinstance(p,dict) and isinstance(p.get("text"),str))
    return ""


def safe_count(value):
    try:
        return max(0,int(value))
    except (TypeError, ValueError, OverflowError):
        return 0


def workspace_profile(files):
    """Derive a small stack inventory from filenames without exposing any paths or source."""
    names = []
    for path in files:
        parts = path.strip().lower().split("/")
        if not parts[-1] or set(parts[:-1]) & {".git", "node_modules", ".venv", "target", "vendor", "__pycache__", "dist", "build"}:
            continue
        names.append(parts[-1])
    nameset = set(names)
    exts = {f.rsplit(".", 1)[-1] for f in names if "." in f}
    checks = []
    if "cargo.toml" in nameset:
        checks.append("Rust · cargo test --offline")
    elif "rs" in exts:
        checks.append("Rust · rustc")
    if "py" in exts or "pyproject.toml" in nameset:
        checks.append("Python · pytest" if any(n.startswith("test_") or n.endswith("_test.py") for n in names) else "Python · contrôle syntaxique")
    if exts & {"ts","tsx","mts","cts"} or "tsconfig.json" in nameset:
        checks.append("TypeScript · tsc --noEmit" if "tsconfig.json" in nameset else "TypeScript · esbuild")
    if exts & {"js","mjs","cjs","jsx"} or "package.json" in nameset:
        checks.append("JavaScript · node --test" if any(re.search(r"\.(?:test|spec)\.[cm]?js$",n) for n in names) else "JavaScript · contrôle syntaxique")
    if "php" in exts:
        checks.append("PHP · php -l")
    if exts & {"html","htm"}:
        checks.append("HTML · vérifier les interactions dans Chromium")
    if "wasm" in exts:
        checks.append("WebAssembly · vérifier le chargement")
    if exts & {"c","cpp","cc","cxx"}:
        checks.append("C/C++ · gcc ou g++")
    if "sh" in exts:
        checks.append("Shell · bash -n")
    for match,label in (
        ("pom.xml" in nameset,"Java · tests Maven"),
        (bool(nameset & {"build.gradle","build.gradle.kts"}),"JVM ou Android · tests Gradle"),
        (bool(exts & {"sln","csproj","fsproj"}),".NET · dotnet test"),
        ("pubspec.yaml" in nameset,"Dart ou Flutter · analyse et tests"),
        ("package.swift" in nameset,"Swift · swift test"),
        ("gemfile" in nameset,"Ruby · tests du projet"),
        ("mix.exs" in nameset,"Elixir · mix test"),
        ("cmakelists.txt" in nameset,"CMake · compilation et CTest"),
    ):
        if match:
            checks.append(label+" si l’environnement le permet")
    if "go.mod" in nameset:
        checks.append("Go · vérifier la disponibilité du compilateur")
    if "dockerfile" in nameset or nameset & {"compose.yml","compose.yaml","docker-compose.yml","docker-compose.yaml"}:
        checks.append("Conteneurs · revue de configuration")
    return names, checks


ONLINE_TOOLS = {"web_fetch","web_search","net_inspect","net_deep_audit","browser_inspect","clone_website",
                "stream_probe_media","stream_check_providers","stream_diagnose_player"}


def select_developer_tools(tools, text, files):
    """Reduce only the set already permitted by the caller. Keep local editing and validation."""
    intent = fold(text)
    names, checks = workspace_profile(files)
    disabled = set()
    if web_disabled(text):
        disabled |= ONLINE_TOOLS
    elif not re.search(r"https?://|\b(?:web_search|documentation|recherch\w*|cherch\w*|internet|sources?|en ligne|officiell?e?s?|actualites?|versions? recentes?)\b", intent):
        disabled.add("web_search")
    if not any(n.endswith((".html",".htm",".ts",".tsx",".jsx",".js",".css",".vue")) for n in names) and not re.search(
            r"\b(?:html5?|js|web\w*|front\w*|site|jeu|game|browser\w*|interface|page|navigateur|react|vue|css|dashboard|preview|wasm\w*|3d|three|webgl|canvas|svg|boutique|e-?commerce|commerce|vitrine|portfolio|landing|tableau de bord|lecteur|streaming|video|clone\w*|reprodui\w*|circuit|moto\w*|voiture\w*|ferme|appli\w*|restaurant|resto|reservation\w*|agenda|galerie)\b",intent):
        disabled.add("browser_test_project")
    if not re.search(r"\b(?:secur\w*|security\w*|audit\w*|cyber\w*|owasp|cwe|confidentialite|auth\w*|durcis\w*)\b",intent):
        disabled.add("learn_security_lesson")
    if not re.search(r"\b(?:supprim\w*|retire\w*|delete\w*|efface\w*|renomm\w*|nettoi\w*|refactor\w*|migration|deplace\w*)\b",intent):
        disabled.add("delete_file")
    return [t for t in tools if t["function"]["name"] not in disabled], checks


def compact_schemas(tools):
    """Preserve the tool contracts, including required arguments, enums and nested constraints."""
    def trim(value):
        if isinstance(value,list):
            return [trim(item) for item in value]
        if not isinstance(value,dict):
            return value
        out = {}
        for key,item in value.items():
            if key=="description" and isinstance(item,str) and len(item)>150:
                # Only shorten prose. A property named 'description' is a dict and survives.
                out[key] = item[:148].rsplit(" ",1)[0]+"…"
            else:
                out[key] = trim(item)
        return out
    # Repeated path/line conventions live once in the agent prompt. Never change validation.
    core = {
        "list_files":"Liste les fichiers. Ignore .git, target et node_modules.",
        "repo_map":"Inventaire des fichiers et symboles.",
        "ast_outline":"Symboles et lignes exactes du fichier via AST.",
        "read_file":"Lit une plage numérotée. Cible les lignes utiles.",
        "search_code":"Recherche de texte ou regex par ripgrep.",
        "write_file":"Crée ou remplace tout le fichier. Texte complet, sans TODO.",
        "append_file":"Ajoute du texte à la fin du fichier existant.",
        "patch_file":"Remplace old_text exact, une seule fois par défaut.",
        "replace_lines":"Remplace la plage. Contenu vide pour supprimer.",
        "git_status_diff":"État Git et résumé des changements.",
        "find_files":"Cherche des fichiers par motif glob.",
    }
    compact = trim(tools)
    for tool in compact:
        fn = tool.get("function",{})
        name = fn.get("name")
        if name not in core:
            continue
        fn["description"] = core[name]
        props = fn.get("parameters",{}).get("properties",{})
        for field in ("path","start_line","end_line","content","old_text","new_text","replace_all","query"):
            if field in props and isinstance(props[field],dict):
                props[field].pop("description",None)
    return compact


def normalize_calls(raw, turn):
    """Produce valid paired tool-call IDs even when the provider omits or repeats them."""
    result = []
    seen = set()
    for i, call in enumerate(raw[:16] if isinstance(raw,list) else []):
        if not isinstance(call,dict) or not isinstance(call.get("function"),dict):
            continue
        fn = call["function"]
        if not isinstance(fn.get("name"),str) or not fn["name"]:
            continue
        cid = str(call.get("id") or "")
        if not cid or cid in seen:
            cid = f"nova_{turn}_{i}"
            while cid in seen:
                cid += "_"
        seen.add(cid)
        result.append({**call,"id":cid,"type":"function","function":dict(fn)})
    return result


def project_report(files, security=False, truncated=False):
    names, checks = workspace_profile(files)
    if not names:
        return "Inventaire vide ou inaccessible. Aucun diagnostic du projet n’a pu être établi."
    lines = [f"**Inventaire local** · {len(names)} fichiers retenus" + (" · liste partielle" if truncated else "")]
    if checks:
        lines += ["Contrôles suggérés, non exécutés"] + ["- "+s for s in checks]
    else:
        lines.append("Aucune pile reconnue avec les seuls noms de fichiers.")
    if security:
        seen = set(names)
        risks = sum(n in {".env","id_rsa","id_ed25519","credentials.json","secrets.json"} or n.endswith((".key",".pem",".pfx",".p12"))
                    or (n.startswith(".env.") and not n.endswith((".sample",".template",".example",".dist"))) for n in names)
        lines += ["", "**Prévention**", f"- {risks} fichier(s) potentiellement sensibles d’après leur nom. Aucun contenu ouvert."]
        if risks:
            lines.append("- Vérifie les exclusions Git et les archives publiées. Remplace tout secret exposé et révoque l’ancien.")
        if ".gitignore" not in seen:
            lines.append("- Fichier .gitignore non observé. Vérifie les exclusions des secrets et des journaux.")
        if "dockerfile" in seen and ".dockerignore" not in seen:
            lines.append("- Vérifie les exclusions du contexte Docker. Aucun .dockerignore visible.")
        for manifest, locks in [("package.json",{"package-lock.json","pnpm-lock.yaml","yarn.lock","bun.lock","bun.lockb"}),
                                ("cargo.toml",{"cargo.lock"}),("pyproject.toml",{"poetry.lock","uv.lock","pdm.lock"})]:
            if manifest in seen and not locks & seen:
                lines.append(f"- {manifest} présent. Vérifie que le déploiement fige les versions des dépendances.")
        lines += ["Ces indices ne prouvent ni une exposition ni l’absence de problème.",
                  f"[Gestion des secrets · OWASP]({SECRET_GUIDE})"]
    return "\n".join(lines)


EVENTS = (
    ("Échecs d’authentification", re.compile(r"failed (?:password|publickey|login)|invalid user|authentication fail(?:ed|ure)|login failed",re.I)),
    ("Connexions SSH acceptées", re.compile(r"accepted (?:publickey|password|keyboard-interactive) for",re.I)),
    ("Blocages du pare-feu", re.compile(r"\[UFW (?:BLOCK|REJECT)\]|\b(?:firewall|iptables|nftables)\b.{0,60}\b(?:drop|reject|deny|blocked)\b",re.I)),
    ("Refus HTTP", re.compile(r'(?:HTTP/[\d.]+[" ]+|[" ]?status[" :=]+)(?:401|403)\b',re.I)),
    ("Limitation de débit", re.compile(r'(?:HTTP/[\d.]+[" ]+|[" ]?status[" :=]+)429\b',re.I)),
    ("Erreurs HTTP du serveur", re.compile(r'(?:HTTP/[\d.]+[" ]+|[" ]?status[" :=]+)5\d\d\b',re.I)),
    ("Problèmes de connexion", re.compile(r"connection (?:timed out|refused|reset)|upstream timed out|EAI_AGAIN|ECONNREFUSED|ETIMEDOUT",re.I)),
)


def log_report(text):
    """Aggregate a pasted excerpt in memory. Never return user strings, addresses or identities."""
    parts = text.strip().split(None, 1)
    if len(parts)<2:
        return ("Ajoute un extrait anonymisé après /journaux. Retire identifiants, adresses et secrets avant l’envoi. "
                "La conversation peut être conservée par ton application.")
    lines = parts[1][:60000].splitlines()
    counts = Counter()
    for line in lines[:1000]:
        for title, rx in EVENTS:
            if rx.search(line[:3000]):
                counts[title] += 1
                break
    total, classified = min(len(lines),1000), sum(counts.values())
    result = [f"**Journaux** · {total} {'ligne examinée' if total==1 else 'lignes examinées'} · {classified} {'ligne classée' if classified==1 else 'lignes classées'}"]
    if len(parts[1])>60000 or len(lines)>1000 or any(len(l)>3000 for l in lines[:1000]):
        result.append("Extrait tronqué pour limiter le traitement.")
    result += [f"- {title} · {value}" for title,value in counts.most_common()]
    if not counts:
        result.append("Aucun motif reconnu dans cet extrait. Vérifie le format et la période de collecte.")
    if counts[EVENTS[0][0]] or counts[EVENTS[1][0]]:
        result.append("Compare les heures des échecs et des accès réussis avec les connexions attendues. Confirme les accès inhabituels avec le propriétaire.")
    if counts[EVENTS[2][0]] or counts[EVENTS[3][0]]:
        result.append("Compare les refus aux règles prévues et aux changements récents avant toute modification.")
    if any(counts[label] for label,_ in EVENTS[4:]):
        result.append("Vérifie la disponibilité des services, la charge et les limites de débit pendant cette période.")
    result += ["Une ligne peut représenter une partie d’un événement. Ces comptes seuls ne prouvent pas une intrusion.",
               f"[Journalisation · OWASP]({LOG_GUIDE})"]
    return "\n".join(result)


def dependencies_report(checks):
    lines = ["**État des services internes de Nova**"]
    for label, probe in checks:
        start = time.monotonic()
        try:
            ok = bool(probe())
        except Exception:
            ok = False
        lines.append(f"- {label} · {'disponible' if ok else 'non confirmé'} · {round((time.monotonic()-start)*1000)} ms")
    lines.append("Mesures effectuées depuis Nova. Aucune adresse fournie dans la conversation n’est contactée.")
    return "\n".join(lines)


def mission_report(jobs, project, current):
    recent = [j for j in jobs if j.get("project_id")==project and j.get("job_id")!=current
              and j.get("status") in {"completed","failed","cancelled"} and j.get("actual_model")!="nova-local-cmd"][:20]
    if not recent:
        return "Aucune mission terminée pour ce projet dans l’historique récent."
    counts = Counter("Erreur" if j.get("status")=="failed" else "Annulée" if j.get("status")=="cancelled"
                     else {"PASS":"Validée","FAIL":"Contrôles en échec"}.get(j.get("final_verdict"),"Sans verdict") for j in recent)
    tokens = sum(safe_count(j.get("tokens_in"))+safe_count(j.get("tokens_out")) for j in recent)
    cost = 0.0
    for job in recent:
        try:
            amount = float(job.get("estimated_cost_usd") or 0)
        except (TypeError,ValueError,OverflowError):
            continue
        if math.isfinite(amount) and amount>0:
            cost += amount
    rows = [f"**{len(recent)} missions récentes** · {tokens} tokens bruts · coût estimé {cost:.5f} $"]
    rows.extend(f"- {k} · {v}" for k,v in counts.items())
    if any("budget" in str(j.get("result","")).lower() for j in recent if j.get("final_verdict")=="FAIL"):
        rows.append("Un échec mentionne le budget. Cible un seul correctif et son test avant de relancer une mission large.")
    return "\n".join(rows)


HELP = """**Commandes locales de Nova**
- /reseau vérifie les services internes de Nova.
- /journaux suivi de lignes anonymisées classe les événements SSH, HTTP et pare-feu.
- /droits compare les statuts de tes tests locaux avec les résultats attendus. Exemple sur deux lignes, « refus 403 » et « accord 200 ».
- /outils identifie les technologies et contrôles adaptés au projet dans Dev.
- /securite relève les points de prévention à vérifier dans Dev.
- /diagnostic résume les résultats et le coût des dernières missions de ce projet dans Dev.
- /details affiche le dernier rapport technique disponible du projet dans Dev.
- /competences montre les contrôles déjà réussis dans ce projet avec Nova.
- /recette suivi de ton objectif propose des tests et des guides officiels, sans les lancer.

Ces diagnostics sont en lecture seule, sans appel de modèle. N’envoie jamais de secret dans une conversation.

**Mission Dev avec plafond de tokens**
Écris par exemple « /budget 40000 Corrige le test qui échoue et vérifie le résultat ». Cette mission peut modifier le projet et utiliser le modèle choisi. Le plafond en dollars et le mode Éco restent inchangés."""
