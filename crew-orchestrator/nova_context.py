"""Bounded context and per-project records of observed, successful development checks."""
from __future__ import annotations

import asyncio
from collections import Counter
import re
import time

from nova_support import fold, middle_clip, safe_count, workspace_profile

SKIP = {".git","node_modules",".venv","vendor","__pycache__","target","dist","build",".next",".gradle","coverage"}
MARKERS = {
    "py": ("pyproject.toml","pytest.ini","setup.py","setup.cfg","requirements.txt"),
    "ts": ("tsconfig.json","package.json"),
    "js": ("package.json",),
    "rs": ("Cargo.toml",),
    "php": ("composer.json",)
}


def inventory(output):
    """Keep complete paths, prioritizing manifests even at the end of the listing."""
    manifest = set().union(*MARKERS.values())
    primary,rest = [],[]
    for line in output.splitlines():
        path = line.strip()
        parts = path.split("/")
        if not parts[-1] or set(parts[:-1]) & SKIP or parts[-1].lower()=="nova-preview.html":
            continue
        if parts[-1] in manifest or parts[-1] in {"index.html","go.mod","pom.xml","Dockerfile","build.gradle","Package.swift"}:
            primary.append(path)
        else:
            rest.append(path)
    return list(dict.fromkeys(primary+rest))[:1200]


def project_roots(changed, paths):
    """Resolve the nearest package for each edit, never infer a root outside this tree."""
    inventory = set(paths)
    result = {}
    for file in dict.fromkeys(changed):
        parts = file.split("/")
        if not file or any(x in (".","..","") or "\\" in x for x in parts) or set(parts[:-1]) & SKIP:
            continue
        ext = parts[-1].rsplit(".",1)[-1].lower()
        lang = {"jsx":"js","mjs":"js","cjs":"js","tsx":"ts","mts":"ts","cts":"ts"}.get(ext,ext)
        if parts[-1]=="Cargo.toml":
            lang="rs"
        elif parts[-1]=="tsconfig.json":
            lang="ts"
        markers = MARKERS.get(lang,())
        root = ""
        for i in range(len(parts)-1,0,-1):
            folder = "/".join(parts[:i])
            if any(folder+"/"+m in inventory for m in markers):
                root = folder
                break
        result.setdefault(root,[]).append(file[len(root)+1:] if root else file)
    return result


def dev_memory(history,continuity,recalled,links,lessons):
    """Spend the shared budget on several distinct signals, preserving user constraints first."""
    parts = [s.strip() for s in (history,lessons,continuity,links,recalled) if s and s.strip()]
    parts = list(dict.fromkeys(parts))
    remaining = 1600
    result = []
    for i,part in enumerate(parts):
        item = middle_clip(part,remaining-(len(parts)-i-1)*180)
        result.append(item)
        remaining -= len(item)+1
    return "\n".join(result)


def compact_dev_prompt(prompt, tools, text, files):
    """Keep the same prefix across turns. Omit platform instructions unrelated to this workspace."""
    names = {t["function"]["name"] for t in tools}
    shown = fold(text or "")
    inventory, _ = workspace_profile(files)
    hint = shown + " " + " ".join(inventory)
    use_rust = bool(re.search(r"\b(?:rust|cargo|rustc|wasm\w*|webassembly)\b|\.rs\b",hint))
    use_js = bool(re.search(r"\b(?:typescript|node\w*|javascript|tsc|bun|npm|html|web\w*|react|vue|vite|site|front\w*)\b|\.(?:[cm]?jsx?|tsx?|vue|svelte)\b|package\.json",hint))
    media = bool(re.search(r"\b(?:video\w*|media\w*|audio|ffmpeg|ffprobe|image\w*|codec|transcod\w*)\b",shown))
    out = []
    for line in prompt.splitlines():
        s = line.strip()
        if s.startswith("Tu disposes d'une boîte à outils"):
            continue
        if s.startswith("Tu travailles de manière autonome"):
            continue
        if s.startswith("3. ENVIRONNEMENT HORS-LIGNE"):
            out.append("Sandbox hors ligne. Utilise les dépendances présentes. Ne gaspille pas un tour en sondes de versions.")
            continue
        if s.startswith("5. ADMINISTRATION VPS") and not any(n.startswith("ssh_") for n in names):
            continue
        if s.startswith("- En Rust") and not use_rust:
            continue
        if s.startswith(("- En TypeScript","- IMPORTANT PAQUETS HORS-LIGNE")) and not use_js:
            continue
        if s.startswith("- En Vidéo") and not media:
            continue
        if s:
            out.append(line)
    return "\n".join(out)


def lean_history(tail, left, last_check):
    """Reduce duplicate outputs, retaining complete call/answer pairs and the most recent evidence."""
    seen = set()
    remaining = max(2400,min(11000,left//2))
    for msg in reversed(tail):
        body = msg.get("content")
        if not isinstance(body,str) or not body:
            continue
        if msg.get("role")=="assistant" and msg.get("tool_calls"):
            msg["content"] = middle_clip(body,560)
            continue
        if msg.get("role")!="tool":
            continue
        if len(body)>140 and body in seen:
            msg["content"] = "[Même résultat que l’appel suivant.]"
            continue
        seen.add(body)
        if len(body)>180 and body==last_check and len(body)<=900:
            msg["content"] = "[Voir le dernier contrôle ci-dessous.]"
            continue
        cap = min(4200,max(440,remaining))
        if len(body)>cap:
            diag = re.search(r"(?im)^(?:FAILED |error(?:\[|:)|Traceback |[^\n]{1,120}:\d+:\d+: error)",body)
            if diag and diag.start()>cap//2:
                body = body[:100]+"\n[…]\n"+body[diag.start():]
            body = middle_clip(body,cap)
        remaining -= len(body)
        msg["content"] = body
    return tail


def usage_counts(raw, prompt, completion_estimate):
    usage = raw if isinstance(raw,dict) else {}
    details = usage.get("prompt_tokens_details")
    details = details if isinstance(details,dict) else {}
    n_in = safe_count(usage.get("prompt_tokens")) or prompt
    n_out = safe_count(usage.get("completion_tokens")) or completion_estimate()
    cached = min(n_in,safe_count(details.get("cached_tokens") or usage.get("cached_tokens")))
    return n_in,n_out,cached


CHECKS = {
    "pytest": ("Python","pytest"),"unittest": ("Python","unittest"),
    "python": ("Python","vérification syntaxique Python"),
    "cargo_test": ("Rust","cargo test"),"cargo_build": ("Rust","cargo build"),
    "cargo_check": ("Rust","cargo check"),"tsc": ("TypeScript","tsc"),
    "node_test": ("JavaScript","node --test"),"node_check": ("JavaScript","node --check"),
    "php": ("PHP","php -l"),"chromium": ("HTML","Chromium sur ordinateur et mobile"),
    "bun": ("TypeScript","bun test"),"esbuild": ("TypeScript","esbuild"),
    "shell": ("Shell","bash -n"),"gcc": ("C/C++","gcc"),"g++": ("C/C++","g++"),
    "cart": ("HTML","parcours du panier dans Chromium"),
}


def observed_check(program,args):
    a = tuple(args or ())
    if any(v in {"--help","-h","--version","--collect-only","--no-run","--showConfig","--listTests","--listFilesOnly"} for v in a):
        return ""
    if program=="pytest":
        return "pytest"
    if program=="python3" and len(a)>1 and a[0]=="-m":
        return {"pytest":"pytest","unittest":"unittest","py_compile":"python"}.get(a[1],"")
    if program=="cargo" and a and a[0] in ("test","build","check"):
        return "cargo_"+a[0]
    if program=="node" and a:
        return {"--check":"node_check","--test":"node_test"}.get(a[0],"")
    if program=="tsc":
        return "tsc"
    if program in ("esbuild","gcc","g++") and a:
        return program
    if program=="bun" and a[:1]==("test",):
        return "bun"
    if program=="bash" and a[:1]==("-n",):
        return "shell"
    if program=="php" and a[:1]==("-l",):
        return "php"
    return ""


def note(ctx, prog, args, exit_code):
    key = observed_check(prog,args)
    if key:
        observed = getattr(ctx,"nova_checks",None)
        if not isinstance(observed,set):
            observed = set()
            ctx.nova_checks = observed
        if exit_code==0:
            observed.add(key)
        else:
            observed.discard(key)


def remember(rds,project,job,verdict,files,checks,browser,cart):
    """One bounded record per mission and kind. Never store commands, file names or model prose."""
    if verdict!="PASS" or not files:
        return []
    saved = set(checks or ()) & CHECKS.keys()
    if browser:
        saved.add("chromium")
        if cart.get("passed") is True:
            saved.add("cart")
    if not saved:
        return []
    key = "nova:checks:"+project
    now = time.time()
    try:
        with rds.pipeline(transaction=True) as pipe:
            pipe.zadd(key,{job+"|"+kind:now for kind in saved})
            pipe.zremrangebyrank(key,0,-101)
            pipe.expire(key,60*86400)
            pipe.execute()
    except Exception:
        return []
    return sorted(saved)


def check_history(rds,project):
    try:
        entries = rds.zrevrange("nova:checks:"+project,0,99)
        keys = [v.rsplit("|",1)[-1] for v in entries if isinstance(v,str)]
        return Counter(k for k in keys if k in CHECKS)
    except Exception:
        return Counter()


def relevant_checks(rds,project,files,objective):
    if not files:
        return ""
    stack = {c.split(" · ")[0] for c in workspace_profile(files)[1]}
    counts = check_history(rds,project)
    options = [CHECKS[k][1] for k,n in counts.most_common() if CHECKS[k][0] in stack and
               (k!="cart" or re.search(r"boutique|commerce|panier",fold(objective)))]
    return ("Contrôles déjà réussis ici, à réévaluer selon les changements · "+", ".join(options[:3])) if options else ""


def check_report(rds,project):
    results = check_history(rds,project)
    if not results:
        return "Aucun contrôle enregistré dans ce projet depuis l’activation du suivi. Seules les missions validées avec modifications comptent."
    lines = ["**Contrôles réussis dans ce projet**"]
    for kind,n in results.most_common():
        lines.append(f"- {CHECKS[kind][1]} · {n} "+("mission validée" if n==1 else "missions validées"))
    lines.append("Les 100 derniers couples mission et contrôle sont conservés. Une réussite passée ne dispense pas de relancer les tests.")
    return "\n".join(lines)


def fit_request(messages, tools, left, measure):
    """Reserve room for an answer. Trim only older context and never break a tool group."""
    count = measure(messages,tools)
    if count+max(128,count//10)+512<=left or len(messages)<5:
        return messages,count
    turns = [i for i,m in enumerate(messages) if i>=2 and m.get("role")=="assistant"]
    if len(turns)>1:
        cut = turns[-1]
        # A newer user instruction or control message must not be discarded.
        if not any(m.get("role") in ("user","system") for m in messages[2:cut]):
            messages = messages[:2]+messages[cut:]
            count = measure(messages,tools)
    if count+max(128,count//10)+512<=left:
        return messages,count
    trimmed = [dict(m) for m in messages]
    for msg in trimmed[2:]:
        value = msg.get("content")
        if msg.get("role")=="tool" and isinstance(value,str) and len(value)>1200:
            msg["content"] = middle_clip(value,1200)
    return trimmed,measure(trimmed,tools)


async def gather_web(client, url, key, links, query):
    """Fetch bounded public context concurrently. Merge in request order, not completion order."""
    result = dict(sources=[],web_search_used=False,web_query=query,web_engines=[],web_rate_limited=False,
                  web_warning="",web_context_parts=[])
    jobs = [("fetch",{"url":u}) for u in list(dict.fromkeys(links))[:2]]
    if query:
        jobs.append(("search",{"query":query,"max_results":5,"lang":"fr"}))
    if not jobs:
        return result
    async def one(op,payload):
        try:
            request = client.post(url+"/tools/web/"+op,headers={"Authorization":"Bearer "+key},json=payload)
            response = await asyncio.wait_for(request,timeout=12)
            if response.status_code==200:
                data = response.json()
                if isinstance(data,dict) and data.get("ok"):
                    return data
        except Exception:
            pass
        return {}
    answers = await asyncio.gather(*(one(*j) for j in jobs))
    warnings,seen = [],set()
    for (op,payload),answer in zip(jobs,answers):
        if op=="fetch":
            link = payload["url"]
            snippet = str(answer.get("output") or "")[:3000]
            if not snippet:
                warnings.append("Lecture de page indisponible")
                continue
            seen.add(link)
            result["sources"].append(dict(title=link,url=link,snippet=snippet[:180],source="web_fetch"))
            result["web_context_parts"].append(f"### Contenu de la page {link}\n{snippet}")
            continue
        data = answer.get("data")
        if not isinstance(data,dict):
            warnings.append("Recherche momentanément indisponible")
            continue
        result.update(web_search_used=True,web_engines=data.get("engines_used") or [],web_rate_limited=bool(data.get("rate_limited")))
        if isinstance(data.get("warnings"),list):
            warnings.extend(str(w)[:160] for w in data["warnings"][:2])
        hits = data.get("results")
        for item in hits[:5] if isinstance(hits,list) else []:
            if not isinstance(item,dict):
                continue
            link = str(item.get("url") or "").strip()
            if not link.startswith(("https://","http://")) or link in seen:
                continue
            seen.add(link)
            title = str(item.get("title") or link)[:140]
            snippet = str(item.get("snippet") or "")[:410]
            result["sources"].append(dict(title=title,url=link,snippet=snippet,source=str(item.get("source") or "web")[:60]))
            result["web_context_parts"].append(f"- [{title}]({link}) {snippet}")
    result["web_warning"] = " · ".join(dict.fromkeys(warnings))
    return result
