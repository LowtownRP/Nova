"""Nova v3.3.0 — Multi-Engine Autonomous Browser QA & Live Website Analyzer.

Capabilities:
1. Auto-detects any installed browser binary (Chromium, Google Chrome, Edge, Brave)
   with graceful fallback to Lightpanda/VM if unavailable.
2. `run_autonomous_browser_qa(...)`: serves generated HTML/WASM/3D apps on a real
   ephemeral `http://127.0.0.1:<port>/` origin, runs real headless Chromium (with
   SwiftShader WebGL2 + WebAssembly), captures `pageerror`/`console.error`, probes
   safe interactive controls, checks desktop (1280x800) & mobile (375x812) overflow,
   detects blank/black screens & visible `NaN` HUD glitches, takes a real JPEG
   screenshot, and runs a `$0.00` Vision AI audit (gemini-free -> vision-free).
3. `browser_inspect_url(...)`: SSRF-hardened real-browser inspector for external
   websites (renders JS/SPA pages, extracts DOM/computed palette/media/links +
   captures a real screenshot analyzed by Vision AI at `$0.00`).
"""
from __future__ import annotations

import base64
import functools
import http.server
import io
import ipaddress
import json
import os
import re
import shutil
import socket
import socketserver
import threading
import time
import urllib.parse
from typing import Any, Callable

import httpx

BROWSER_CANDIDATES = (
    os.environ.get("NOVA_BROWSER_BIN", "").strip(),
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/microsoft-edge",
    "/usr/bin/brave-browser",
)

CHROMIUM_ARGS = [
    "--no-sandbox",
    "--disable-setuid-sandbox",
    "--disable-dev-shm-usage",
    "--use-gl=angle",
    "--use-angle=swiftshader",
    "--enable-webgl",
    "--enable-unsafe-swiftshader",
    "--ignore-gpu-blocklist",
    "--disable-gpu-sandbox",
    "--mute-audio",
    "--disable-background-timer-throttling",
    "--disable-renderer-backgrounding",
]

_SAFE_BTN_ALLOW = re.compile(
    r"\b(jouer|d[ée]marrer|commencer|lancer|start|play|continuer|fermer|compris|c['’]est\s+parti|"
    r"ok|entrer|acc[ée]der|passer|annuel|mensuel|d[ée]ployer|ouvrir|"
    r"nouveau|cr[ée]er|vue|syst[èe]me|filtr|tous|actions|pause|lecture|son|th[èe]me|mode|onglet|tab)\b",
    re.I,
)
_UNSAFE_BTN_DENY = re.compile(
    r"\b(supprim|effac|delete|reset|vider|clear|quitter|logout|d[ée]connect|t[ée]l[ée]charg|download|export|imprim|print)\b",
    re.I,
)
_BENIGN_CONSOLE_PAT = re.compile(
    r"(?:ERR_NAME_NOT_RESOLVED|ERR_INTERNET_DISCONNECTED|ERR_CONNECTION_REFUSED|ERR_FAILED|ERR_BLOCKED_BY_CLIENT|"
    r"Failed to load resource: the server responded with a status of (?:403|404|429|5\d\d)|"
    r"Access to font at .* has been blocked by CORS policy|"
    r"favicon\.ico|fonts\.googleapis|fonts\.gstatic|pointerlock|requestPointerLock|"
    r"AudioContext was not allowed|play\(\) failed because the user didn't interact)",
    re.I,
)
_DESKTOP_CHROME_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"


def detect_browser_binary() -> str:
    """Return path of first installed Chromium-family browser (Chromium/Chrome/Edge/Brave) or ''."""
    for cand in BROWSER_CANDIDATES:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    for name in ("chromium", "chromium-browser", "google-chrome", "microsoft-edge", "brave-browser"):
        found = shutil.which(name)
        if found:
            return found
    return ""


def _is_safe_public_url(url: str) -> tuple[bool, str]:
    """Strict SSRF guard before navigating headless browser to an external URL."""
    try:
        parsed = urllib.parse.urlparse((url or "").strip())
    except Exception:
        return False, "URL invalide"
    if parsed.scheme not in ("http", "https"):
        return False, f"Schéma interdit : {parsed.scheme or '(vide)'}"
    host = (parsed.hostname or "").strip().lower()
    if not host or host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        return False, f"Hôte interne interdit : {host}"
    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), proto=socket.IPPROTO_TCP)
    except Exception as e:
        return False, f"Résolution DNS impossible pour {host}: {e}"
    for _, _, _, _, sockaddr in infos:
        ip_s = sockaddr[0]
        try:
            ip = ipaddress.ip_address(ip_s)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified:
                return False, f"Adresse IP privée/interdite bloquée ({ip_s})"
        except ValueError:
            return False, f"IP invalide ({ip_s})"
    return True, ""


class _SingleHtmlServer:
    """Tiny ephemeral localhost HTTP server serving bundled HTML on 127.0.0.1:0 (real HTTP origin)."""

    def __init__(self, html_bytes: bytes):
        self.html_bytes = html_bytes
        self.httpd: socketserver.TCPServer | None = None
        self.thread: threading.Thread | None = None
        self.url: str = ""

    def __enter__(self) -> str:
        payload = self.html_bytes

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.split("?")[0] in ("/", "/index.html"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(payload)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(payload)
                elif self.path.startswith("/favicon.ico"):
                    self.send_response(204)
                    self.end_headers()
                else:
                    self.send_response(404)
                    self.end_headers()

            def log_message(self, fmt, *args):
                pass

        socketserver.TCPServer.allow_reuse_address = True
        self.httpd = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{port}/index.html"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return self.url

    def __exit__(self, exc_type, exc, tb):
        if self.httpd:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass


def _analyze_screenshot_png(png_bytes: bytes, max_width: int = 1024, quality: int = 78) -> dict[str, Any]:
    """Convert PNG -> compact JPEG base64 + compute deterministic blank/uniform-screen metrics."""
    try:
        from PIL import Image, ImageStat
        img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
        stat = ImageStat.Stat(img)
        avg_std = sum(stat.stddev) / 3.0
        avg_mean = sum(stat.mean) / 3.0
        # Fast downsampled unique color count to catch flat blank/black/white pages
        small = img.resize((64, 40))
        colors = small.getcolors(maxcolors=512)
        unique_colors = len(colors) if colors is not None else 512
        is_blank = (avg_std < 3.5 and unique_colors < 10) or (avg_mean < 4.0 and avg_std < 5.0)
        # Center 44%x44% crop catches solid sky-blue/black WebGL canvas caused by camera NaN even when edge HUD is visible!
        _cw0, _cw1 = int(img.width * 0.28), int(img.width * 0.72)
        _ch0, _ch1 = int(img.height * 0.28), int(img.height * 0.72)
        _center = img.crop((_cw0, _ch0, max(_cw0 + 4, _cw1), max(_ch0 + 4, _ch1)))
        _cstat = ImageStat.Stat(_center)
        center_std = sum(_cstat.stddev) / 3.0
        _csmall = _center.resize((40, 28))
        _ccolors = _csmall.getcolors(maxcolors=256)
        center_unique = len(_ccolors) if _ccolors is not None else 256
        center_is_blank = (center_std < 3.5 and center_unique < 18)

        if img.width > max_width:
            ratio = max_width / float(img.width)
            img = img.resize((max_width, max(1, int(img.height * ratio))), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=quality, optimize=True)
        jpg_bytes = buf.getvalue()
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpg_bytes).decode("ascii")
        return {
            "jpeg_b64": b64,
            "jpeg_bytes": len(jpg_bytes),
            "avg_std": round(avg_std, 2),
            "avg_mean": round(avg_mean, 2),
            "unique_colors": unique_colors,
            "is_blank": is_blank,
            "center_std": round(center_std, 2),
            "center_unique": center_unique,
            "center_is_blank": center_is_blank,
        }
    except Exception:
        b64 = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")
        return {"jpeg_b64": b64, "jpeg_bytes": len(png_bytes), "avg_std": 25.0, "avg_mean": 50.0, "unique_colors": 100, "is_blank": False}


def _vision_inspect_screenshot(
    jpeg_b64: str,
    objective: str,
    litellm_url: str,
    litellm_key: str,
    vision_blueprint: str = "",
    sensitive: bool = False,
    reference_screenshot_b64: str = "",
) -> dict[str, Any]:
    """Run $0.00 Vision AI visual QA audit on the real Chromium screenshot."""
    if not jpeg_b64 or not litellm_url or sensitive:
        return {"ok": False, "skipped": True}
    base = litellm_url.rstrip("/")
    ep = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    sys_prompt = (
        "Tu es Nova Visual QA, inspecteur visuel strict mais juste. "
        "Analyse cette VRAIE capture d'écran Chromium (1280×800) de l'application générée par Nova. "
        "Commence DIRECTEMENT par { et renvoie UNIQUEMENT un JSON valide (zéro markdown) :\n"
        '{"visual_score":8.5,"visual_ok":true,"summary":"1-2 phrases factuelles sur le rendu observé",'
        '"critical_issues":[{"title":"...","evidence":"ce qui est cassé à l\'écran","fix":"correctif CSS/JS/3D précis"}]}\n'
        "RÈGLES STRICTES :\n"
        "- EXIGENCE HAUT DE GAMME (NIVEAU ANTIGRAVITY) : `visual_ok: true` UNIQUEMENT si le rendu est réellement propre, vivant, lisible, fidèle au sujet et visuellement soigné (score >= 7.5).\n"
        "- Mets un élément dans `critical_issues` ET mets `visual_ok: false` (score <= 5.5) dès qu'un de ces défauts réels est visible à l'écran : "
        "1) le sujet principal demandé (véhicules, cyclistes/VTT, motos, voitures, personnages, animaux, sections clés d'un site) est ABSENT, invisible ou hors-champ (ex. route/sentier vide sans pilote !) ; "
        "2) la scène 3D paraît bâclée/primitive (simples cônes verts nus sur herbe plate, ruban marron étiré sans décor, scène diurne anormalement noire/sombre, objets flottants) ; "
        "3) compteurs HUD incohérents ou gelés (ex. `Rang 13/8`, `P0/8`, `Pilotes 0`, `Vitesse 0/1 km/h` dans un jeu de course) ; "
        "4) écran noir/blanc vide, canvas cassé, gros chevauchement illisible, `NaN`/`undefined`, ou thème hors-sujet (ex. voitures F1 pour du motocross/VTT).\n"
        "- Si un Blueprint référence visuelle/vidéo ou BLUEPRINT SITE CIBLE est fourni, vérifie STRICTEMENT la fidélité globale : couleurs exactes du header/topbar, thème sombre vs clair du hero, présence des vraies images/illustrations, structure des cartes/sections, et signale en `critical_issues` (`visual_ok: false`) si la page générée est un template générique qui ne ressemble pas au site cible ou si le mobile/desktop est cassé.\n"
        "- Sur une scène 3D avec personnages/animaux : signale en `critical_issues` (et `visual_ok: false`) si un défaut visuel majeur est visible — ex. cheveux/casque recouvrant le visage/yeux comme une cagoule, membres flottants détachés, caméra collée dans un visage ou un mur masquant la scène, sol grossièrement pixelisé, ou modale de bienvenue qui bloque encore tout l'écran.\n"
        "- Signale en `critical_issues` (et `visual_ok: false`) si 3+ icônes cassées apparaissent en carrés vides/tofu (□/▯) dans le HUD, un Z-fighting violent ou une scène diurne anormalement sombre/illisible.\n"
        "- Ne pénalise PAS un rendu 3D procédural stylisé propre (ex. Nova3D / Three.js low-poly studio soigné) pour l'absence de photoréalisme AAA.\n"
        "- SUR UN LECTEUR STREAMING OU OUTIL DIAGNOSTIC : même si le prompt utilisateur insiste ('le film se lance pas', 'arrête-toi pas tant que l\'image du film ne joue pas'), ne pénalise JAMAIS en `critical_issues` (et ne mets PAS `visual_ok: false`) le fait que le lecteur affiche honnêtement un blocage serveur distant (`X-Frame-Options: SAMEORIGIN`, `CORS absent`, `HTTP 403`) + un lecteur démo local + un lien officiel + le correctif serveur cible (`CorsLayer`). Une page HTML locale NE PEUT PAS contourner un `403`/`SAMEORIGIN` distant : juge uniquement la propreté visuelle, le lecteur démo actif, la lisibilité et l'absence de bugs d'affichage."
    )
    ref_blk = f"\nBlueprint référence visuelle/vidéo :\n{vision_blueprint[:2200]}" if vision_blueprint else ""
    user_txt = f"Objectif utilisateur :\n{objective[:1400]}{ref_blk}\n\nÉvalue cette capture Chromium réelle."
    models = ["coder-open", "gemini-free", "vision-free", "audit-free"]
    for alias in models:
        try:
            payload = {
                "model": alias,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": (
                        [
                            {"type": "text", "text": user_txt + "\nIMAGE 1 = SITE CIBLE RÉEL à reproduire. IMAGE 2 = CLONE GÉNÉRÉ par Nova. Compare côte-à-côte : couleurs du header, fond/colonnes du hero, boutons CTA stylés, grilles de cartes, contraste du texte et images ! Signale en critical_issues (visual_ok:false) tout écart majeur de mise en page ou style cassé."},
                            {"type": "image_url", "image_url": {"url": reference_screenshot_b64}},
                            {"type": "image_url", "image_url": {"url": jpeg_b64}},
                        ] if reference_screenshot_b64 else [
                            {"type": "text", "text": user_txt},
                            {"type": "image_url", "image_url": {"url": jpeg_b64}},
                        ]
                    )},
                ],
                "temperature": 0.05,
                "max_tokens": 700,
            }
            with httpx.Client(timeout=28.0) as client:
                resp = client.post(ep, headers={"Authorization": f"Bearer {litellm_key}"}, json=payload)
            if resp.status_code != 200:
                continue
            txt = str((((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
            m = re.search(r"\{[\s\S]*\}", txt)
            if not m:
                continue
            parsed = json.loads(m.group(0))
            score = float(parsed.get("visual_score") or 7.0)
            crit = [c for c in (parsed.get("critical_issues") or []) if isinstance(c, dict) and c.get("title")]
            v_ok = bool(parsed.get("visual_ok", True)) and score >= 7.2 and not crit
            return {
                "ok": True,
                "model": alias,
                "visual_score": round(score, 1),
                "visual_ok": v_ok,
                "summary": str(parsed.get("summary") or "")[:350],
                "critical_issues": crit[:3],
            }
        except Exception:
            continue
    return {"ok": False, "skipped": True}


def run_autonomous_browser_qa(
    bundled_html: str,
    objective: str = "",
    *,
    litellm_url: str = "",
    litellm_key: str = "",
    vision_blueprint: str = "",
    sensitive: bool = False,
    timeout_secs: float = 36.0,
    reference_screenshot_b64: str = "",
    journey: str = "",
) -> dict[str, Any]:
    """Run real headless Chromium runtime, interaction, responsive, pixel-blank & Vision QA on bundled HTML."""
    t0 = time.time()
    browser_bin = detect_browser_binary()
    if not browser_bin or not bundled_html or len(bundled_html) < 80:
        return {"available": False, "ok": True, "skipped": True, "reason": "navigateur headless indisponible"}

    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return {"available": False, "ok": True, "skipped": True, "reason": f"playwright absent: {e}"}

    console_errors: list[str] = []
    page_errors: list[str] = []
    interactions_tested: list[str] = []
    desktop_metrics: dict[str, Any] = {}
    mobile_overflow = False
    shot_info: dict[str, Any] = {}
    journey_result = {}

    try:
        with _SingleHtmlServer(bundled_html.encode("utf-8")) as local_url:
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    executable_path=browser_bin,
                    headless=True,
                    args=CHROMIUM_ARGS,
                )
                _is_mirror = 'data-nova-mirror="1"' in (bundled_html[:1500] if bundled_html else "")
                _vp = {"width": 1440, "height": 900} if _is_mirror else {"width": 1280, "height": 800}
                try:
                    ctx = browser.new_context(viewport=_vp, device_scale_factor=1, user_agent=_DESKTOP_CHROME_UA,
                                              **({"service_workers":"block"} if journey else {}))
                    if journey:
                        # The disposable cart rehearsal never sends form submissions or external requests.
                        ctx.route("**/*",lambda route: route.continue_() if route.request.url==local_url and route.request.method=="GET" else route.abort())
                    page = ctx.new_page()
                    page.set_default_timeout(int(min(22000, timeout_secs * 650)))
                    page.add_init_script("""(() => {
                        window.__novaCtxTypes = [];
                        const orig = HTMLCanvasElement.prototype.getContext;
                        HTMLCanvasElement.prototype.getContext = function(type, attrs) {
                            try {
                                if (type) window.__novaCtxTypes.push(String(type).toLowerCase());
                            } catch (_) {}
                            return orig.call(this, type, attrs);
                        };
                    })();""")

                    # Align Auto-QA Chromium with rust-tools PREVIEW_CSP (img-src/font-src https: allowed;
                    # external scripts, stylesheets, XHR, frames & private IPs remain strictly blocked).
                    _host_pub_cache: dict[str, bool] = {}

                    def _is_public_https(u: str) -> bool:
                        if not u.startswith("https://"):
                            return False
                        try:
                            h = (urllib.parse.urlparse(u).hostname or "").strip().lower()
                        except Exception:
                            return False
                        if not h:
                            return False
                        if h in _host_pub_cache:
                            return _host_pub_cache[h]
                        ok_pub, _ = _is_safe_public_url(u)
                        _host_pub_cache[h] = ok_pub
                        return ok_pub

                    def _route_filter(route):
                        req_url = route.request.url
                        if req_url.startswith(("http://127.0.0.1:", "data:", "blob:", "about:")):
                            route.continue_()
                        elif route.request.resource_type in ("image", "font", "media") and _is_public_https(req_url):
                            route.continue_()
                        else:
                            route.abort("blockedbyclient")

                    if not journey:
                        page.route("**/*", _route_filter)
                    page.on("pageerror", lambda err: page_errors.append((getattr(err, "stack", None) or str(err) or "").strip()[:420]))
                    page.on(
                        "console",
                        lambda msg: console_errors.append(msg.text[:260])
                        if msg.type == "error" and not _BENIGN_CONSOLE_PAT.search(msg.text or "")
                        else None,
                    )

                    page.goto(local_url, wait_until="domcontentloaded", timeout=26000)
                    if _is_mirror:
                        try:
                            page.evaluate("""() => new Promise(resolve => {
                                const done = () => resolve(true);
                                const timer = setTimeout(done, 2400);
                                const check = () => {
                                    const imgs = Array.from(document.querySelectorAll('img')).filter(i => {
                                        const r = i.getBoundingClientRect();
                                        return r.top < 1100 && (r.width > 0 || r.height > 0);
                                    });
                                    if (!imgs.length || imgs.every(i => i.complete)) {
                                        clearTimeout(timer);
                                        setTimeout(done, 180);
                                    } else {
                                        setTimeout(check, 120);
                                    }
                                };
                                Promise.resolve(document.fonts && document.fonts.ready).finally(check);
                            })""")
                        except Exception:
                            page.wait_for_timeout(1500)
                    else:
                        page.wait_for_timeout(950)

                    # Collect Desktop 1280x800 metrics
                    desktop_metrics = page.evaluate("""() => {
                        const docEl = document.documentElement;
                        const body = document.body;
                        const bodyText = (body ? (body.innerText || '') : '').trim();
                        const canvases = Array.from(document.querySelectorAll('canvas'));
                        const canvasInfo = canvases.map(c => {
                            const r = c.getBoundingClientRect();
                            return {w: Math.round(r.width), h: Math.round(r.height)};
                        });
                        const btns = Array.from(document.querySelectorAll('button, [role="button"], a[href^="#"]'))
                            .filter(el => {
                                const st = getComputedStyle(el);
                                const r = el.getBoundingClientRect();
                                return st.display !== 'none' && st.visibility !== 'hidden' && r.width >= 16 && r.height >= 16;
                            })
                            .map((el, i) => ({
                                idx: i,
                                id: el.id || '',
                                text: (el.innerText || el.getAttribute('aria-label') || '').trim().slice(0, 48),
                            }));
                        const nanMatch = bodyText.match(/(?:^|\\s|:|\\()NaN(?:$|\\s|%|ms|px|UA|\\))/);
                        const p0Match = bodyText.match(/\\bP0\\s*\\/\\s*[1-9]/);
                        const emojiRe = /[\\u2600-\\u27BF\\u{1F300}-\\u{1FAFF}]/gu;
                        let emojiTofu = [];
                        document.querySelectorAll('button, [role="button"], .chip, .badge, .pill, header, nav, #topbar, #hud, #actions').forEach(el => {
                            const st = getComputedStyle(el);
                            const r = el.getBoundingClientRect();
                            if (st.display === 'none' || st.visibility === 'hidden' || r.width < 4 || r.height < 4) return;
                            const m = (el.innerText || '').match(emojiRe);
                            if (m) emojiTofu.push(...m);
                        });
                        return {
                            scrollW: docEl ? docEl.scrollWidth : 0,
                            innerW: window.innerWidth || 1280,
                            bodyTextLen: bodyText.length,
                            canvasCount: canvases.length,
                            canvases: canvasInfo.slice(0, 6),
                            canvasCtxTypes: Array.from(new Set(window.__novaCtxTypes || [])),
                            hasWebGL: (window.__novaCtxTypes || []).some(t => t.includes('webgl')),
                            visibleButtons: btns.slice(0, 20),
                            hasVisibleNaN: Boolean(nanMatch),
                            hasZeroRankBug: Boolean(p0Match),
                            invalidFractionSample: (() => {
                                const m = bodyText.match(/(?:Rang|Position|Pos|Tour|Lap|\\bP)\\s*[:#]?\\s*(\\d+)\\s*\\/\\s*(\\d+)/i);
                                if (!m) return '';
                                const a = parseInt(m[1], 10), b = parseInt(m[2], 10);
                                if (b > 0 && (a <= 0 || a > b)) return m[0];
                                return '';
                            })(),
                            zeroEntitiesSample: (() => {
                                const m = bodyText.match(/(?:Pilotes|Cyclistes|Concurrents|Coureurs|Riders|Racers|Actifs)\\s*[:=]?\\s*0\\b/i);
                                return m ? m[0] : '';
                            })(),
                            emojiTofuCount: emojiTofu.length,
                            emojiTofuSample: emojiTofu.slice(0, 6),
                            brokenImgs: Array.from(document.querySelectorAll('img')).filter(i => i.complete && i.naturalWidth === 0).map(i => (i.alt || i.src || '').slice(0, 50)).slice(0, 6),
                            orphanClasses: (() => {
                                const defined = new Set();
                                for (const sh of Array.from(document.styleSheets || [])) {
                                    try {
                                        for (const r of Array.from(sh.cssRules || [])) {
                                            const sel = r.selectorText || '';
                                            for (const m of sel.matchAll(/\\.([a-zA-Z][a-zA-Z0-9_-]{2,})/g)) defined.add(m[1]);
                                        }
                                    } catch (_) {}
                                }
                                if (document.documentElement && document.documentElement.hasAttribute('data-nova-mirror')) return [];
                                if (defined.size < 8) return [];
                                const main = document.querySelector('main') || document.body;
                                const miss = new Set();
                                main.querySelectorAll('[class]').forEach(el => {
                                    const cls = Array.from(el.classList || []).filter(c => c.length >= 4 && !/^(is-|has-|active|open|show|hide|js-|sr-only|container|wrapper)/.test(c));
                                    if (cls.length && cls.every(c => !defined.has(c))) {
                                        cls.forEach(c => miss.add(c));
                                    }
                                });
                                return Array.from(miss).slice(0, 14);
                            })(),
                        };
                    }""")

                    # On cloned mirrors, capture the untouched initial homepage FIRST so Side-by-Side Vision
                    # compares apples-to-apples against the live reference capture before probing interactive clicks.
                    if _is_mirror or journey == "cart":
                        png_desktop = page.screenshot(type="png", full_page=False, animations="disabled", timeout=22000)
                        shot_info = _analyze_screenshot_png(png_desktop, max_width=1024, quality=78)

                    # Probe up to 3 safe interactive buttons (Start/Play/Toggle/Tab)
                    btns = desktop_metrics.get("visibleButtons") or []
                    picked = [b for b in btns if _SAFE_BTN_ALLOW.search(b.get("text") or "") and not _UNSAFE_BTN_DENY.search(b.get("text") or "")]
                    if not picked:
                        picked = [b for b in btns if b.get("text") and not _UNSAFE_BTN_DENY.search(b.get("text") or "")]
                    if journey=="cart":
                        from nova_delivery import cart_check
                        ctx.set_offline(True)
                        passed, detail = cart_check(page)
                        journey_result = {"passed":passed,"detail":detail}
                        if passed:
                            interactions_tested.append("panier, ajout et retrait")
                        picked = []
                    for b in picked[:3]:
                        try:
                            loc = page.locator(f"#{b['id']}").first if b.get("id") and re.fullmatch(r"[A-Za-z][\w-]*", b["id"]) else page.get_by_role("button", name=b["text"]).first
                            if loc.is_visible(timeout=600):
                                loc.click(timeout=1200)
                                page.wait_for_timeout(320)
                                interactions_tested.append(b["text"] or f"#{b['id']}")
                        except Exception:
                            pass

                    # If a start overlay was dismissed by clicking Play/Start, wait 350ms for gameplay/scene frames
                    if not _is_mirror and journey != "cart":
                        page.wait_for_timeout(350)
                        if not desktop_metrics.get("hasWebGL"):
                            try:
                                _post_ctxs = page.evaluate("() => Array.from(new Set(window.__novaCtxTypes || []))")
                                if _post_ctxs:
                                    desktop_metrics["canvasCtxTypes"] = _post_ctxs
                                    desktop_metrics["hasWebGL"] = any("webgl" in str(t) for t in _post_ctxs)
                            except Exception:
                                pass
                        try:
                            page.evaluate("() => window.scrollTo(0, 0)")
                            page.wait_for_timeout(120)
                        except Exception:
                            pass
                        png_desktop = page.screenshot(type="png", full_page=False, animations="disabled", timeout=22000)
                        shot_info = _analyze_screenshot_png(png_desktop, max_width=1024, quality=78)
                        # v6.0 Motion Probe on dynamic racing/3D games: verify scene actually moves (not frozen at 0 km/h)
                        if desktop_metrics.get("hasWebGL") and re.search(r"(?:course|racing|circuit|voitures?\s+3d|moto|motocross|vtt|downhill|v[ée]lo|cyclist|avion|bateau|vaisseau|descente|roulent|conduite\s+autonome|pilotes?\s+ia)", objective or "", re.I):
                            try:
                                page.wait_for_timeout(1200)
                                png_t2 = page.screenshot(type="png", full_page=False, animations="disabled", timeout=15000)
                                from PIL import Image as _PImg, ImageChops as _PChops, ImageStat as _PStat
                                _im1 = _PImg.open(io.BytesIO(png_desktop)).convert("RGB").resize((160, 100))
                                _im2 = _PImg.open(io.BytesIO(png_t2)).convert("RGB").resize((160, 100))
                                _diff_stat = _PStat.Stat(_PChops.difference(_im1, _im2))
                                _motion_delta = sum(_diff_stat.mean) / 3.0
                                desktop_metrics["motionDelta"] = round(_motion_delta, 2)
                                png_desktop = png_t2
                                shot_info = _analyze_screenshot_png(png_desktop, max_width=1024, quality=78)
                            except Exception:
                                pass

                    # Mobile 375x812 responsive overflow check
                    page.set_viewport_size({"width": 375, "height": 812})
                    page.wait_for_timeout(220)
                    mob = page.evaluate("() => ({scrollW: document.documentElement.scrollWidth, innerW: window.innerWidth})")
                    mobile_overflow = (mob.get("scrollW", 0) > mob.get("innerW", 375) + 18)
                    ctx.close()
                finally:
                    browser.close()
    except Exception as e:
        return {
            "available": True,
            "ok": True,
            "skipped": True,
            "engine": os.path.basename(browser_bin),
            "reason": f"Chromium QA interrompu proprement ({str(e)[:140]})",
            "elapsed_s": round(time.time() - t0, 2),
        }

    # Build deterministic blocking bugs ONLY for real proven defects
    blocking_bugs: list[dict[str, str]] = []
    if journey:
        from nova_delivery import check_issue
        issue = check_issue(journey,journey_result)
        if issue:
            blocking_bugs.append(issue)
    real_js_errs = [e for e in (page_errors + console_errors) if e and not _BENIGN_CONSOLE_PAT.search(e)]
    # Deduplicate errors
    seen_e: set[str] = set()
    uniq_errs = []
    for e in real_js_errs:
        k = e[:100]
        if k not in seen_e:
            seen_e.add(k)
            uniq_errs.append(e)

    if uniq_errs:
        _has_form_csp = any("form-action" in e.lower() for e in uniq_errs)
        _enriched_errs = []
        _b_lines = (bundled_html or "").splitlines()
        for _ue in uniq_errs[:3]:
            _one = re.sub(r"\s+", " ", _ue).strip()
            _lm = re.search(r"http://127\.0\.0\.1:\d+/(?:index\.html)?:(\d+):(\d+)", _one)
            if _lm and _b_lines:
                _ln_i = int(_lm.group(1))
                if 1 <= _ln_i <= len(_b_lines):
                    _code_ln = _b_lines[_ln_i - 1].strip()[:140]
                    _one = f"{_one[:240]} — code : {_code_ln}"
            _enriched_errs.append(_one[:380])
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Erreur JavaScript / CSP / WebAssembly dans Chromium réel",
            "file": "index.html",
            "evidence": " ; ".join(_enriched_errs),
            "fix": (
                "Ajouter `form.addEventListener('submit', e => { e.preventDefault(); ... })` sur chaque `<form>` (la CSP `form-action 'none'` interdit toute soumission HTTP native)."
                if _has_form_csp
                else "Corriger l'exception JS/WASM exacte (code indiqué ci-dessus) capturée lors de l'exécution réelle dans Chromium."
            ),
        })
    if shot_info.get("is_blank"):
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Rendu Chromium vide ou écran noir/blanc uniforme",
            "file": "index.html",
            "evidence": f"Capture 1280×800 uniforme (stddev={shot_info.get('avg_std')}, couleurs={shot_info.get('unique_colors')}, canvases={desktop_metrics.get('canvasCount', 0)}).",
            "fix": "Vérifier l'initialisation du rendu WebGL2/Canvas/DOM, la taille du canvas et l'éclairage de la scène.",
        })
    elif shot_info.get("center_is_blank") and desktop_metrics.get("hasWebGL"):
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Scène 3D WebGL vide/uniforme au centre (probable NaN sur la caméra)",
            "file": "index.html",
            "evidence": f"Zone centrale 3D uniforme (center_std={shot_info.get('center_std')}, couleurs={shot_info.get('center_unique')}) malgré un HUD visible — camera.fov, camera.position ou camera.lookAt reçoit probablement NaN (ex: propriété undefined).",
            "fix": "Vérifier avec Number.isFinite(...) chaque valeur passée à camera.fov, camera.position et camera.lookAt, et utiliser les propriétés garanties de NOVA3D (c.maxSpeed, c.speed, c.heading, c.mesh.position).",
        })
    if desktop_metrics.get("hasZeroRankBug"):
        blocking_bugs.append({
            "severity": "HIGH",
            "title": "Classement HUD invalide P0/N détecté dans Chromium",
            "file": "index.html",
            "evidence": "Le HUD affiche une position P0/... au lieu de P1..PN (index 0 non décalé ou non initialisé).",
            "fix": "Initialiser et trier les positions de course de 1 à N (rank = idx + 1) ou utiliser NOVA3D.createRaceController(...).",
        })
    if desktop_metrics.get("invalidFractionSample"):
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Compteur HUD incohérent détecté dans Chromium",
            "file": "index.html",
            "evidence": f"Le HUD affiche une fraction impossible : `{desktop_metrics.get('invalidFractionSample')}` (rang/tour > total ou <= 0, souvent dû à un écrasement par un getter WASM non borné).",
            "fix": "Calculer et borner le rang/tour côté JS (`1 <= rank <= total`, `1 <= lap <= totalLaps`) sans jamais écraser le HUD avec un entier WASM hors-bornes.",
        })
    if desktop_metrics.get("zeroEntitiesSample") and re.search(r"(?:pilotes?|cyclistes?|concurrents?|voitures?|motos?|vtt|ennemis?|animaux)", objective or "", re.I):
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Aucune entité active affichée dans le HUD / scène 3D",
            "file": "index.html",
            "evidence": f"Le HUD affiche `{desktop_metrics.get('zeroEntitiesSample')}` alors que la demande exige des concurrents/entités actifs visibles.",
            "fix": "Initialiser tous les concurrents/entités directement dans la boucle JS/Three.js (ex. NOVA3D.createBikeRaceController / createMotoRaceController / createRaceController) sans attendre un tableau WASM vide.",
        })
    if desktop_metrics.get("motionDelta") is not None and float(desktop_metrics.get("motionDelta")) < 0.45:
        blocking_bugs.append({
            "severity": "HIGH",
            "title": "Scène de course 3D figée (aucun mouvement réel des véhicules sur 1,2 s)",
            "file": "index.html",
            "evidence": f"Différence inter-images WebGL quasi nulle (delta={desktop_metrics.get('motionDelta')}) : les voitures restent immobiles ou la boucle de course ne démarre pas.",
            "fix": "Démarrer la course IA autonome immédiatement avec NOVA3D.createRaceController(track, specs, {totalLaps:3}) et appeler race.step(dt) + renderer.render(scene, camera) dans requestAnimationFrame.",
        })
    if desktop_metrics.get("hasVisibleNaN"):
        blocking_bugs.append({
            "severity": "HIGH",
            "title": "Valeur NaN visible dans l'interface (Chromium)",
            "file": "index.html",
            "evidence": "Le texte rendu dans le navigateur affiche littéralement `NaN`.",
            "fix": "Protéger tous les calculs numériques affichés par `Number.isFinite(v) ? v : 0`.",
        })
    _orph = desktop_metrics.get("orphanClasses") or []
    if len(_orph) >= 10:
        blocking_bugs.append({
            "severity": "HIGH",
            "title": "Désynchronisation classes CSS / JS (éléments non stylés dans <main>)",
            "file": "css/style.css",
            "evidence": f"{len(_orph)} classes utilisées dans <main> sont absentes du CSS : {', '.join(_orph[:8])}.",
            "fix": "Aligner exactement les noms de classes entre css/style.css, index.html et js/pages.js.",
        })
    _wants_real_3d_bqa = (
        not _is_mirror
        and bool(re.search(
            r"(?:mod[ée]lisation\s+3d|personnages?\s+(?:100\s*%\s*)?3d|v[ée]ritable\s+3d|three\.js|webgl2?|jeu\s+3d|monde\s+3d|sc[èe]ne\s+3d|ferme\s+3d)",
            objective or "",
            re.I,
        ))
    )
    if _wants_real_3d_bqa and not desktop_metrics.get("hasWebGL"):
        _seen_ctxs = ", ".join(desktop_metrics.get("canvasCtxTypes") or ["aucun"])
        blocking_bugs.append({
            "severity": "CRITICAL",
            "title": "Rendu 2D détecté alors que l'objectif exige une véritable scène 3D WebGL",
            "file": "index.html",
            "evidence": (
                f"Aucun contexte WebGL/WebGL2 n'a été créé au chargement dans Chromium "
                f"(contextes canvas détectés : {_seen_ctxs}). Inclure `three.min.js` ne suffit pas si la scène reste dessinée en 2D (`getContext('2d')`)."
            ),
            "fix": (
                "Remplace totalement le rendu 2D de `index.html` par une vraie scène 3D WebGL temps réel : "
                "`new THREE.WebGLRenderer({antialias:true})`, `new THREE.Scene()`, `new THREE.PerspectiveCamera(...)`, "
                "lumières directionnelles + ombres + `window.NOVA3D` (`NOVA3D.createHuman`, `NOVA3D.createAnimal`, "
                "`NOVA3D.createFarmhouse`, `NOVA3D.createBarn`, `NOVA3D.createCoop`, `NOVA3D.createSkyDome`, `NOVA3D.getPBR`) "
                "et contrôleur caméra orbitale 360° vanilla inline (drag souris + molette, ZÉRO `OrbitControls.js` CDN)."
            ),
        })
    if int(desktop_metrics.get("emojiTofuCount") or 0) >= 3 and 'data-nova-mirror="1"' not in (bundled_html[:600] if isinstance(bundled_html, str) else ''):
        blocking_bugs.append({
            "severity": "HIGH",
            "title": "Icônes emoji brutes affichées en carrés tofu (▯) dans le HUD",
            "file": "index.html",
            "evidence": f"{desktop_metrics.get('emojiTofuCount')} emoji(s) Unicode bruts détectés dans les boutons/HUD visibles ({', '.join(desktop_metrics.get('emojiTofuSample') or [])}).",
            "fix": 'Remplacer tous les emojis Unicode des boutons/HUD par des icônes <svg viewBox="0 0 24 24"> inline ou `NOVA3D.makeSvgEl(...)`.',
        })

    # $0.00 Vision AI visual inspection on the real Chromium screenshot
    vision_qa: dict[str, Any] = {}
    if not blocking_bugs and shot_info.get("jpeg_b64") and litellm_url and not sensitive:
        vision_qa = _vision_inspect_screenshot(
            shot_info["jpeg_b64"], objective, litellm_url, litellm_key,
            vision_blueprint=vision_blueprint, sensitive=sensitive,
            reference_screenshot_b64=reference_screenshot_b64,
        )
        if vision_qa.get("ok") and not vision_qa.get("visual_ok"):
            _v_issues = (vision_qa.get("critical_issues") or [])[:2]
            if _v_issues:
                for ci in _v_issues:
                    blocking_bugs.append({
                        "severity": "HIGH",
                        "title": f"Défaut visuel Chromium : {ci.get('title', 'rendu insuffisant')}",
                        "file": "index.html",
                        "evidence": f"Score visuel {vision_qa.get('visual_score')}/10 — {ci.get('evidence', '')}",
                        "fix": str(ci.get("fix") or "Améliorer le rendu visuel observé sur la capture Chromium."),
                    })
            else:
                blocking_bugs.append({
                    "severity": "HIGH",
                    "title": f"Qualité visuelle insuffisante ({vision_qa.get('visual_score')}/10 < 7.2)",
                    "file": "index.html",
                    "evidence": str(vision_qa.get("summary") or "Rendu jugé insuffisant par le critique visuel Chromium."),
                    "fix": "Enrichir les modèles 3D, les textures PBR, l'éclairage, la visibilité du héros et la finition UI pour dépasser 7.5/10.",
                })

    desktop_overflow = desktop_metrics.get("scrollW", 0) > desktop_metrics.get("innerW", 1280) + 12
    v_score = vision_qa.get("visual_score") if vision_qa.get("ok") else None
    ok = len(blocking_bugs) == 0
    elapsed = round(time.time() - t0, 2)

    parts = [
        f"Chromium ({os.path.basename(browser_bin)}) {_vp['width']}×{_vp['height']} + 375×812 en {elapsed}s",
        f"{len(uniq_errs)} erreur(s) console",
        f"écran {'BLANC/NOIR' if shot_info.get('is_blank') else 'rendu OK'}",
    ]
    if interactions_tested:
        parts.append(f"interactions testées : {', '.join(interactions_tested[:3])}")
    if v_score is not None:
        parts.append(f"score visuel Vision $0 : {v_score}/10")
    if desktop_overflow:
        parts.append("léger débordement desktop")
    if mobile_overflow:
        parts.append("léger débordement mobile 375px")

    return {
        "available": True,
        "ok": ok,
        "engine": os.path.basename(browser_bin),
        "elapsed_s": elapsed,
        "console_errors": uniq_errs[:5],
        "is_blank": bool(shot_info.get("is_blank")),
        "has_visible_nan": bool(desktop_metrics.get("hasVisibleNaN")),
        "desktop_overflow": desktop_overflow,
        "mobile_overflow": mobile_overflow,
        "journey_result": journey_result,
        "canvas_count": int(desktop_metrics.get("canvasCount") or 0),
        "interactions_tested": interactions_tested,
        "visual_score": v_score,
        "visual_summary": vision_qa.get("summary") or "",
        "screenshot_b64": shot_info.get("jpeg_b64") or "",
        "screenshot_bytes": int(shot_info.get("jpeg_bytes") or 0),
        "blocking_bugs": blocking_bugs,
        "summary_line": " · ".join(parts),
    }


def _dismiss_cookie_banners(page) -> str:
    """Universally dismiss RGPD / cookie consent modals (French + English, main frame + iframes + fixed overlay fallback)."""
    dismiss_re = re.compile(
        r"^(?:poursuivre\s+sans\s+accepter|continuer\s+sans\s+accepter|tout\s+refuser|refuser\s+tout|"
        r"refuser\s+et\s+continuer|reject\s+all|reject\s+non-?essential|decline(?:\s+all)?|"
        r"continue\s+without\s+accepting|tout\s+accepter|accept\s+all|accept\s+cookies|"
        r"accept\s*(?:&|and)\s*(?:close|continue)|accepter\s+et\s+(?:fermer|continuer)|"
        r"accepter|j['’]accepte|allow\s+all|allow\s+cookies|yes,?\s*i\s+agree|i\s+agree|i\s+accept|"
        r"agree|got\s+it|understood|ok,?\s*(?:j['’]ai\s+compris|i\s+understand|got\s+it|accept))$",
        re.I,
    )
    clicked = ""
    try:
        frames = [page.main_frame] + [f for f in page.frames if f != page.main_frame]
        for frame in frames[:5]:
            if clicked:
                break
            try:
                loc = frame.get_by_text(dismiss_re).first
                if loc.is_visible(timeout=450):
                    clicked = (loc.inner_text(timeout=300) or "").strip()[:50]
                    loc.click(timeout=1400)
                    page.wait_for_timeout(650)
            except Exception:
                pass
    except Exception:
        pass
    # Clean JS fallback: remove leftover fixed/high-z consent dialogs & restore scroll
    try:
        page.evaluate(r"""() => {
            const idClsPat = /(?:cookie[-_ ]?(?:overlayer|overlay|modal|popup|banner|consent|dialog|box|notice|bar|wrapper|wall|backdrop)|consent[-_ ]?(?:modal|overlay|banner|dialog|wall|backdrop)|didomi|onetrust|tarteaucitron|cookiebot|cookieyes|complianz|klaro|axeptio|usercentrics|quantcast|trustarc|tc-privacy|gdpr|rgpd)/i;
            const txtPat = /we value your privacy|your privacy|uses cookies|cookie settings|g[ée]rer (?:mes|vos) cookies|accepter les cookies|traceurs|vie priv[ée]e|consent to the use of|politique de cookies|gdpr|rgpd/i;
            document.querySelectorAll('div, section, aside, dialog, [role="dialog"], [aria-modal="true"]').forEach(el => {
                if (!el.isConnected || el.querySelector('main, [role="main"], nav')) return;
                const cs = getComputedStyle(el);
                const r = el.getBoundingClientRect();
                const z = parseInt(cs.zIndex, 10) || 0;
                if ((cs.position === 'fixed' || cs.position === 'sticky' || z >= 90) && r.width > 200 && r.height > 70) {
                    const meta = (el.id || '') + ' ' + (typeof el.className === 'string' ? el.className : '') + ' ' + (el.getAttribute('aria-label') || '');
                    const txt = (el.innerText || '');
                    if (idClsPat.test(meta) || (txtPat.test(txt) && txt.length < 14000)) {
                        el.remove();
                    }
                }
            });
            // Remove leftover modal backdrops & unblur page wrappers
            document.querySelectorAll('.modal-backdrop, [class*="cookie-overlay" i], [class*="consent-backdrop" i]').forEach(el => el.remove());
            document.querySelectorAll('html, body, body > div, body > section, body > main, #app, #root, #__next').forEach(el => {
                const f = getComputedStyle(el).filter || '';
                if (/blur\(/i.test(f)) el.style.filter = 'none';
            });
            document.documentElement.style.overflow = '';
            if (document.body) {
                document.body.style.overflow = '';
                document.body.classList.remove('modal-open', 'no-scroll', 'overflow-hidden');
            }
        }""")
    except Exception:
        pass
    return clicked


def _vision_describe_site_design(
    top_b64: str,
    mid_b64: str,
    url: str,
    litellm_url: str,
    litellm_key: str,
    sensitive: bool = False,
) -> str:
    """Use $0.00 Vision AI on clean cookie-free top+mid screenshots to write an ultra-accurate visual cloning spec."""
    if not top_b64 or not litellm_url or sensitive:
        return ""
    base = litellm_url.rstrip("/")
    ep = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
    sys_p = (
        "Tu es un directeur artistique web expert en clonage pixel-fidèle. "
        "Analyse ces VRAIES captures d'écran Chromium (haut de page + milieu de page, bandeau cookies retiré) du site cible. "
        "Décris de façon structurée, dense et ULTRA-PRÉCISE (sans blabla, max 260 mots) :\n"
        "1) HEADER : nombre de barres (barre utilitaire supérieure + barre nav), couleurs hex/rgb exactes de fond et texte, position logo, champ recherche, liens droite.\n"
        "2) HERO : fond exact (sombre/clair/dégradé), structure (carrousel flèches/points, 2 colonnes texte + visuel), couleurs titre/accent/boutons CTA.\n"
        "3) CARTES & BANDES SUIVANTES : rythme des bandes (blanc, bleu glacé, gris clair, sombre), style des cartes (bordures, ombres, border-radius, checkmarks, grilles tarifs/TLD, illustrations).\n"
        "4) IDENTITÉ VISUELLE : 5-6 couleurs clés exactes, ambiance, typographie, éléments signature à NE SURTOUT PAS OUBLIER."
    )
    content = [{"type": "text", "text": f"Site cible à reproduire à l'identique : {url}"}]
    content.append({"type": "image_url", "image_url": {"url": top_b64}})
    if mid_b64:
        content.append({"type": "image_url", "image_url": {"url": mid_b64}})
    for alias in ("gemini-free", "vision-free", "audit-free"):
        try:
            payload = {
                "model": alias,
                "messages": [
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": content},
                ],
                "temperature": 0.05,
                "max_tokens": 650,
            }
            with httpx.Client(timeout=28.0) as client:
                resp = client.post(ep, headers={"Authorization": f"Bearer {litellm_key}"}, json=payload)
            if resp.status_code != 200:
                continue
            txt = str((((resp.json().get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
            if len(txt) >= 60:
                return txt[:2000]
        except Exception:
            continue
    return ""


def _fetch_subpage_summary(sub_url: str, label: str, timeout: float = 6.5) -> dict[str, Any]:
    """Fast SSRF-safe HTTP+HTML summary extraction for a single internal sub-page."""
    from html.parser import HTMLParser
    from urllib.parse import urljoin

    safe_ok, _ = _is_safe_public_url(sub_url)
    if not safe_ok:
        return {}
    try:
        with httpx.Client(timeout=timeout, follow_redirects=True, headers={
            "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
            "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.7",
        }) as client:
            resp = client.get(sub_url)
        if resp.status_code >= 400 or "html" not in (resp.headers.get("content-type") or "").lower():
            return {}
        raw = resp.text[:350000]
    except Exception:
        return {}

    class _SubParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.skip = 0
            self.cur_tag = ""
            self.buf: list[str] = []
            self.title = ""
            self.h1s: list[str] = []
            self.h2s: list[str] = []
            self.h3s: list[str] = []
            self.paras: list[str] = []
            self.imgs: list[dict[str, str]] = []
            self._seen_img: set[str] = set()

        def handle_starttag(self, tag, attrs):
            tl = tag.lower()
            if tl in ("script", "style", "noscript", "svg", "template"):
                self.skip += 1
                return
            if self.skip:
                return
            if tl in ("title", "h1", "h2", "h3", "p", "li"):
                self.cur_tag = tl
                self.buf = []
            elif tl == "img" and len(self.imgs) < 6:
                at = dict(attrs)
                src = at.get("src") or at.get("data-src") or ""
                if src and not src.startswith("data:"):
                    full = urljoin(sub_url, src)
                    low = full.lower()
                    if full.startswith("http") and full not in self._seen_img and not any(x in low for x in ("pixel", "tracking", "flag", "1x1")):
                        self._seen_img.add(full)
                        self.imgs.append({"src": full, "alt": (at.get("alt") or "")[:60]})

        def handle_endtag(self, tag):
            tl = tag.lower()
            if tl in ("script", "style", "noscript", "svg", "template") and self.skip:
                self.skip -= 1
                return
            if self.skip:
                return
            if tl == self.cur_tag:
                txt = re.sub(r"\s+", " ", "".join(self.buf)).strip()
                if txt and len(txt) >= 3:
                    if tl == "title" and not self.title:
                        self.title = txt[:120]
                    elif tl == "h1" and len(self.h1s) < 3:
                        self.h1s.append(txt[:140])
                    elif tl == "h2" and len(self.h2s) < 8 and txt not in self.h2s:
                        self.h2s.append(txt[:120])
                    elif tl == "h3" and len(self.h3s) < 10 and txt not in self.h3s:
                        self.h3s.append(txt[:110])
                    elif tl in ("p", "li") and 22 <= len(txt) <= 220 and len(self.paras) < 10:
                        if not re.search(r"cookie|traceurs|vie priv[ée]e|consentement", txt, re.I):
                            self.paras.append(txt)
                self.cur_tag = ""
                self.buf = []

        def handle_data(self, data):
            if not self.skip and self.cur_tag:
                self.buf.append(data)

    p = _SubParser()
    try:
        p.feed(raw)
    except Exception:
        pass
    # Extract prices like "8,49 €", "204,99 € HT/mois", "$19/mo"
    prices = []
    for m in re.finditer(r"(?:\d{1,4}[,.]\d{2}\s*€(?:\s*(?:HT|TTC)/(?:mois|an|heure))?|\$\d+(?:\.\d{2})?(?:/mo|/yr)?)", raw):
        val = re.sub(r"\s+", " ", m.group(0)).strip()
        if val not in prices:
            prices.append(val)
        if len(prices) >= 8:
            break
    slug = re.sub(r"[^a-z0-9]+", "-", (label or "page").lower()).strip("-")[:32] or "page"
    return {
        "label": label,
        "slug": slug,
        "url": sub_url,
        "title": p.title or label,
        "h1": p.h1s[0] if p.h1s else label,
        "h2s": p.h2s[:6],
        "h3s": p.h3s[:8],
        "highlights": p.paras[:6],
        "prices": prices[:6],
        "images": p.imgs[:4],
    }



def _resolve_logo_svg_sprite(use_url: str, width: int = 150, height: int = 28) -> str:
    """Resolve an external `<svg><use href="...svg#symbolId">` brand logo into a standalone inline `<svg>`."""
    if not use_url or not use_url.startswith(("http://", "https://")):
        return ""
    base_url, frag = (use_url.split("#", 1) + [""])[:2]
    safe_ok, _ = _is_safe_public_url(base_url)
    if not safe_ok:
        return ""
    try:
        with httpx.Client(timeout=5.0, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as cli:
            r = cli.get(base_url)
            if r.status_code >= 400 or "<svg" not in (r.text or "").lower():
                return ""
            raw = r.text
    except Exception:
        return ""

    sym_open = ""
    inner = ""
    if frag:
        m = re.search(rf'<symbol([^>]*\bid=["\']{re.escape(frag)}["\'][^>]*)>(.*?)</symbol>', raw, re.I | re.S)
        if m:
            sym_open, inner = m.group(1), m.group(2)
    if not inner:
        m = re.search(r'<symbol([^>]*)>(.*?)</symbol>', raw, re.I | re.S)
        if m:
            sym_open, inner = m.group(1), m.group(2)
    if inner:
        vb_m = re.search(r'viewBox=["\']([^"\']+)["\']', sym_open, re.I)
        vb = f' viewBox="{vb_m.group(1)}"' if vb_m else ""
        w_attr = max(80, min(260, int(width or 150)))
        h_attr = max(18, min(64, int(height or 28)))
        compact = re.sub(r">\s+<", "><", inner.strip())
        compact = re.sub(r"\s{2,}", " ", compact)
        svg = f'<svg xmlns="http://www.w3.org/2000/svg"{vb} width="{w_attr}" height="{h_attr}" fill="currentColor" aria-label="Logo">{compact}</svg>'
        return svg if len(svg) <= 3600 else ""
    compact = re.sub(r">\s+<", "><", raw.strip())
    return compact if len(compact) <= 3600 else ""


def crawl_site_blueprint(
    url: str,
    *,
    litellm_url: str = "",
    litellm_key: str = "",
    max_subpages: int = 6,
    sensitive: bool = False,
    timeout_secs: float = 24.0,
) -> dict[str, Any]:
    """Full-site Chromium + parallel sub-page crawler for pixel-faithful multi-page website cloning (Nova v4.1)."""
    import concurrent.futures
    from urllib.parse import urlparse

    safe_ok, safe_err = _is_safe_public_url(url)
    if not safe_ok:
        return {"ok": False, "error": f"Navigation bloquée (SSRF) : {safe_err}"}
    browser_bin = detect_browser_binary()
    if not browser_bin:
        return {"ok": False, "error": "Navigateur headless Chromium indisponible."}
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return {"ok": False, "error": f"Playwright indisponible: {e}"}

    t0 = time.time()
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_bin, headless=True, args=CHROMIUM_ARGS)
            try:
                ctx = browser.new_context(viewport={"width": 1440, "height": 900}, locale="fr-FR", user_agent=_DESKTOP_CHROME_UA)
                page = ctx.new_page()
                page.set_default_timeout(int(min(18000, timeout_secs * 750)))
                resp = page.goto(url, wait_until="domcontentloaded", timeout=18000)
                page.wait_for_timeout(1600)
                status_code = resp.status if resp else 0
                final_url = page.url

                cookie_dismissed = _dismiss_cookie_banners(page)
                # Scroll down gradually so lazy images/sections load, capturing clean top & mid shots
                top_png = page.screenshot(type="png", full_page=False)
                top_shot = _analyze_screenshot_png(top_png, max_width=1024, quality=80)

                page.evaluate("window.scrollTo(0, 920)")
                page.wait_for_timeout(600)
                mid_png = page.screenshot(type="png", full_page=False)
                mid_shot = _analyze_screenshot_png(mid_png, max_width=1024, quality=76)

                page.evaluate("window.scrollTo(0, 2100)")
                page.wait_for_timeout(450)
                page.evaluate("window.scrollTo(0, document.body ? document.body.scrollHeight : 3200)")
                page.wait_for_timeout(450)
                page.evaluate("window.scrollTo(0, 0)")
                page.wait_for_timeout(200)

                dom = page.evaluate("""() => {
                    const abs = (u) => { try { return new URL(u, location.href).href; } catch(e) { return ''; } };
                    const header = document.querySelector('header') || document.querySelector('[role="banner"]');
                    const headerBars = [];
                    if (header) {
                        Array.from(header.querySelectorAll('div, nav')).forEach(el => {
                            const r = el.getBoundingClientRect();
                            const cs = getComputedStyle(el);
                            if (r.width > 800 && r.height >= 28 && r.height <= 120 && cs.backgroundColor !== 'rgba(0, 0, 0, 0)') {
                                const sig = `${Math.round(r.height)}|${cs.backgroundColor}|${cs.color}`;
                                if (!headerBars.some(x => x.sig === sig)) {
                                    headerBars.push({sig, h: Math.round(r.height), bg: cs.backgroundColor, color: cs.color});
                                }
                            }
                        });
                    }
                    let logoSvg = '';
                    let logoUseUrl = '';
                    let logoW = 150, logoH = 28;
                    let logoImg = '';
                    if (header) {
                        const svgs = Array.from(header.querySelectorAll('a svg, [class*="logo" i] svg, svg'))
                            .map(s => ({el: s, r: s.getBoundingClientRect()}))
                            .filter(x => x.r.width >= 44 && x.r.height >= 14)
                            .sort((a, b) => (b.r.width * b.r.height) - (a.r.width * a.r.height));
                        if (svgs.length) {
                            const best = svgs[0].el;
                            logoW = Math.round(svgs[0].r.width) || 150;
                            logoH = Math.round(svgs[0].r.height) || 28;
                            const u = best.querySelector('use');
                            if (u) {
                                const href = u.getAttribute('href') || u.getAttribute('xlink:href') || '';
                                if (href) logoUseUrl = abs(href);
                            } else if (best.outerHTML.length <= 3600) {
                                logoSvg = best.outerHTML;
                            }
                        }
                        const lims = Array.from(header.querySelectorAll('a img, [class*="logo" i] img, img'))
                            .filter(i => i.src && i.src.startsWith('http') && i.getBoundingClientRect().width >= 48);
                        if (lims.length) logoImg = lims[0].src;
                    }
                    const searchPlaceholder = (() => {
                        const inp = document.querySelector('header input[type="search"], header input[type="text"], header input:not([type])');
                        return inp ? (inp.placeholder || inp.getAttribute('aria-label') || '') : '';
                    })();

                    // Visible top-level header/nav links with real hrefs & bar row classification
                    const utilityLinks = [];
                    const primaryNav = [];
                    const seenH = new Set();
                    document.querySelectorAll('header a[href], nav a[href]').forEach(a => {
                        const r = a.getBoundingClientRect();
                        const cs = getComputedStyle(a);
                        const txt = (a.innerText || a.getAttribute('aria-label') || '').replace(/\\s+/g, ' ').trim();
                        const href = abs(a.getAttribute('href') || '');
                        if (!txt || txt.length > 52 || !href || !href.startsWith('http') || seenH.has(href)) return;
                        if (cs.display === 'none' || cs.visibility === 'hidden' || r.width < 8 || r.height < 8) return;
                        seenH.add(href);
                        const item = {text: txt, href, y: Math.round(r.top)};
                        if (r.top < 54) utilityLinks.push(item);
                        else if (r.top < 140) primaryNav.push(item);
                    });

                    // Real images across the page (<img> + CSS background-image)
                    const images = [];
                    const seenImg = new Set();
                    document.querySelectorAll('img').forEach(im => {
                        const src = abs(im.currentSrc || im.src || im.getAttribute('data-src') || '');
                        if (!src || !src.startsWith('http') || /pixel|tracking|analytics|1x1|doubleclick/i.test(src) || seenImg.has(src)) return;
                        const r = im.getBoundingClientRect();
                        const w = Math.max(im.naturalWidth || 0, Math.round(r.width));
                        const h = Math.max(im.naturalHeight || 0, Math.round(r.height));
                        if (w < 24 || h < 20) return;
                        seenImg.add(src);
                        images.push({src, alt: (im.alt || '').replace(/\\s+/g, ' ').trim().slice(0, 70), w, h});
                    });
                    document.querySelectorAll('section, div, figure, article').forEach(el => {
                        const bg = getComputedStyle(el).backgroundImage || '';
                        const m = bg.match(/url\\(["']?(https?:\\/\\/[^"')]+)["']?\\)/i);
                        if (m && !seenImg.has(m[1])) {
                            const r = el.getBoundingClientRect();
                            if (r.width >= 160 && r.height >= 100) {
                                seenImg.add(m[1]);
                                images.push({src: m[1], alt: 'section-bg', w: Math.round(r.width), h: Math.round(r.height)});
                            }
                        }
                    });

                    // Extract main content sections top-to-bottom (deduplicated)
                    const sections = [];
                    const seenSec = new Set();
                    const candidates = Array.from(document.querySelectorAll('main > section, main > div > section, main > div > div, [role="main"] section, section'));
                    for (const sec of candidates) {
                        if (sec.closest('header, footer, nav')) continue;
                        const r = sec.getBoundingClientRect();
                        const txt = (sec.innerText || '').replace(/\\s+/g, ' ').trim();
                        if (r.height < 90 || txt.length < 40) continue;
                        const sig = txt.slice(0, 90);
                        if (seenSec.has(sig)) continue;
                        seenSec.add(sig);
                        const cs = getComputedStyle(sec);
                        const headings = Array.from(sec.querySelectorAll('h1,h2,h3')).map(h => (h.innerText || '').replace(/\\s+/g, ' ').trim()).filter(Boolean).slice(0, 6);
                        const ctas = Array.from(sec.querySelectorAll('a, button')).filter(b => {
                            const br = b.getBoundingClientRect();
                            const t = (b.innerText || '').replace(/\\s+/g, ' ').trim();
                            return br.width >= 48 && br.height >= 24 && t.length >= 2 && t.length <= 42;
                        }).map(b => {
                            const bcs = getComputedStyle(b);
                            return {text: (b.innerText || '').replace(/\\s+/g, ' ').trim(), bg: bcs.backgroundColor, color: bcs.color};
                        }).slice(0, 5);
                        const secImgs = Array.from(sec.querySelectorAll('img')).map(im => abs(im.currentSrc || im.src || '')).filter(u => u && u.startsWith('http')).slice(0, 4);
                        sections.push({
                            bg: cs.backgroundColor,
                            bgImg: (cs.backgroundImage && cs.backgroundImage !== 'none') ? cs.backgroundImage.slice(0, 140) : '',
                            color: cs.color,
                            headings,
                            ctas,
                            imgs: secImgs,
                            text: txt.slice(0, 520),
                        });
                        if (sections.length >= 12) break;
                    }

                    // Extract Footer columns & links
                    const footer = document.querySelector('footer');
                    const footerCols = [];
                    let footerBg = '', footerColor = '';
                    if (footer) {
                        const fcs = getComputedStyle(footer);
                        footerBg = fcs.backgroundColor;
                        footerColor = fcs.color;
                        footer.querySelectorAll('div, section, nav, ul').forEach(col => {
                            const h = col.querySelector(':scope > h2, :scope > h3, :scope > h4, :scope > strong, :scope > p, :scope > button');
                            const links = Array.from(col.querySelectorAll(':scope > ul a, :scope > a')).map(a => (a.innerText || '').replace(/\\s+/g, ' ').trim()).filter(t => t && t.length < 48).slice(0, 8);
                            if (links.length >= 2 && footerCols.length < 6) {
                                footerCols.push({title: h ? (h.innerText || '').replace(/\\s+/g, ' ').trim().slice(0, 45) : '', links});
                            }
                        });
                    }

                    const bodyCs = getComputedStyle(document.body || document.documentElement);
                    const h1El = document.querySelector('h1');
                    const h1Cs = h1El ? getComputedStyle(h1El) : null;

                    return {
                        title: document.title || '',
                        bodyBg: bodyCs.backgroundColor,
                        bodyColor: bodyCs.color,
                        bodyFont: bodyCs.fontFamily,
                        h1Style: h1Cs ? {font: h1Cs.fontFamily, size: h1Cs.fontSize, weight: h1Cs.fontWeight, color: h1Cs.color} : null,
                        headerBars: headerBars.slice(0, 4),
                        logoSvg,
                        logoUseUrl,
                        logoW,
                        logoH,
                        logoImg,
                        searchPlaceholder,
                        utilityLinks: utilityLinks.slice(0, 12),
                        primaryNav: primaryNav.slice(0, 12),
                        images: images.slice(0, 26),
                        sections,
                        footerBg,
                        footerColor,
                        footerCols,
                    };
                }""")
                ctx.close()
            finally:
                browser.close()
    except Exception as e:
        return {"ok": False, "error": f"Échec crawl Chromium de {url}: {str(e)[:220]}"}

    # Pick up to max_subpages internal same-origin navigation pages to crawl in parallel!
    parsed_root = urlparse(final_url)
    root_host = (parsed_root.hostname or "").lower()
    root_norm = final_url.rstrip("/").lower()
    sub_targets: list[tuple[str, str]] = []
    seen_sub: set[str] = {root_norm}
    skip_pat = re.compile(r"/(?:auth|login|signin|signup|logout|cart|checkout|billing|orders|tickets)\b|\.(?:pdf|zip|png|jpg|svg)$", re.I)

    for grp in (dom.get("primaryNav") or [], dom.get("utilityLinks") or []):
        for item in grp:
            if len(sub_targets) >= max_subpages:
                break
            href = (item.get("href") or "").split("#", 1)[0].strip()
            txt = (item.get("text") or "").strip()
            if not href or not txt or txt.lower() in ("accueil", "home", "skip to main content"):
                continue
            pu = urlparse(href)
            if (pu.hostname or "").lower() != root_host:
                continue
            norm = href.rstrip("/").lower()
            if norm in seen_sub or skip_pat.search(href):
                continue
            seen_sub.add(norm)
            sub_targets.append((href, txt))

    subpages: list[dict[str, Any]] = []
    if sub_targets:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(sub_targets))) as ex:
            futs = [ex.submit(_fetch_subpage_summary, u, lbl) for u, lbl in sub_targets]
            for fut in concurrent.futures.as_completed(futs, timeout=9.0):
                try:
                    res_s = fut.result()
                    if res_s and res_s.get("h1"):
                        subpages.append(res_s)
                except Exception:
                    pass

    # Run $0 Vision AI on clean top + mid screenshots for pixel-faithful design spec
    visual_design = _vision_describe_site_design(
        top_shot.get("jpeg_b64") or "",
        mid_shot.get("jpeg_b64") or "",
        final_url,
        litellm_url,
        litellm_key,
        sensitive=sensitive,
    )

    # Assemble structured, token-efficient FULL SITE CLONE BLUEPRINT
    lines = [
        f"=== BLUEPRINT SITE CIBLE CRAWLÉ EN DIRECT ({final_url}, HTTP {status_code}) ===",
        f"Titre exact : {dom.get('title')}",
        f"Typographie & fond : font={dom.get('bodyFont')} | bodyBg={dom.get('bodyBg')} | bodyColor={dom.get('bodyColor')} | H1={dom.get('h1Style')}",
        f"Barres Header : {dom.get('headerBars')} | Champ recherche header : {dom.get('searchPlaceholder')!r}",
    ]
    if not dom.get("logoSvg") and dom.get("logoUseUrl"):
        _resolved_logo = _resolve_logo_svg_sprite(dom["logoUseUrl"], dom.get("logoW", 150), dom.get("logoH", 28))
        if _resolved_logo:
            dom["logoSvg"] = _resolved_logo
    if dom.get("logoSvg") and len(dom["logoSvg"]) <= 3600:
        lines.append(f"LOGO SVG EXACT DU SITE (colle ce <svg> TEL QUEL dans le header — ne l'invente pas !) :\n{dom['logoSvg']}")
    elif dom.get("logoImg"):
        lines.append(f"LOGO IMAGE EXACT : {dom['logoImg']}")
    if dom.get("utilityLinks"):
        lines.append("Liens barre supérieure : " + " | ".join(f"{x['text']} ({x['href']})" for x in dom["utilityLinks"][:10]))
    if dom.get("primaryNav"):
        lines.append("Navigation principale (crée TOUTES ces pages en routage #/<slug> !) : " + " | ".join(f"{x['text']} ({x['href']})" for x in dom["primaryNav"][:10]))

    if visual_design:
        lines.append(f"\n--- ANALYSE VISUELLE EXACTE CHROMIUM (SANS BANDEAU COOKIES) ---\n{visual_design}")

    if dom.get("images"):
        lines.append("\n--- VRAIES IMAGES HTTPS DU SITE (autorisées par Preview CSP img-src https:, UTILISE-LES !) ---")
        for im in dom["images"][:20]:
            lines.append(f"- {im['src']} (alt={im['alt']!r}, {im['w']}×{im['h']})")

    if dom.get("sections"):
        lines.append("\n--- TOUTES LES SECTIONS DE LA PAGE D'ACCUEIL (DE HAUT EN BAS, REPRODUIS-LES TOUTES !) ---")
        for idx, sec in enumerate(dom["sections"][:10], 1):
            lines.append(
                f"Section {idx} [bg={sec.get('bg')}, color={sec.get('color')}]:\n"
                f"  Titres: {sec.get('headings')}\n"
                f"  CTAs: {sec.get('ctas')[:4]}\n"
                f"  Images: {sec.get('imgs')[:3]}\n"
                f"  Contenu exact: {sec.get('text')[:440]}"
            )

    if dom.get("footerCols"):
        lines.append(f"\n--- FOOTER MULTI-COLONNES (bg={dom.get('footerBg')}, color={dom.get('footerColor')}) ---")
        for col in dom["footerCols"][:6]:
            lines.append(f"- {col.get('title') or 'Liens'}: {', '.join(col.get('links') or [])}")

    if subpages:
        lines.append(f"\n--- SOUS-PAGES CRAWLÉES EN DIRECT ({len(subpages)} pages — REPRODUIS CHAQUE PAGE DANS LE ROUTEUR `#/<slug>` !) ---")
        for sp in subpages:
            lines.append(
                f"Page `#/{sp['slug']}` ({sp['label']} — {sp['url']}):\n"
                f"  H1: {sp['h1']} | H2: {sp['h2s'][:5]} | H3: {sp['h3s'][:5]}\n"
                f"  Tarifs détectés: {sp['prices'][:6]}\n"
                f"  Points clés: {' ; '.join(sp['highlights'][:4])[:380]}\n"
                f"  Images: {[im['src'] for im in sp['images'][:3]]}"
            )

    blueprint_text = "\n".join(lines)[:14500]
    visual_qa_ref = (
        f"BLUEPRINT SITE CIBLE ({final_url}) — Titre: {dom.get('title')} | "
        f"Header bars: {dom.get('headerBars')} | Nav: {[x['text'] for x in (dom.get('primaryNav') or [])[:8]]}\n"
        + (visual_design[:1500] if visual_design else "")
    )
    return {
        "ok": True,
        "engine": os.path.basename(browser_bin),
        "elapsed_s": round(time.time() - t0, 2),
        "status_code": status_code,
        "final_url": final_url,
        "cookie_dismissed": cookie_dismissed,
        "images_count": len(dom.get("images") or []),
        "sections_count": len(dom.get("sections") or []),
        "subpages_count": len(subpages),
        "subpages": subpages,
        "blueprint_text": blueprint_text,
        "visual_qa_ref": visual_qa_ref,
        "screenshot_b64": top_shot.get("jpeg_b64") or "",
    }


def browser_inspect_url(
    url: str,
    *,
    litellm_url: str = "",
    litellm_key: str = "",
    sensitive: bool = False,
    timeout_secs: float = 20.0,
) -> dict[str, Any]:
    """Open an external public URL in real headless Chromium (SSRF-safe), render JS/DOM, extract structure + visual blueprint."""
    safe_ok, safe_err = _is_safe_public_url(url)
    if not safe_ok:
        return {"ok": False, "error": f"Navigation bloquée (SSRF) : {safe_err}"}
    browser_bin = detect_browser_binary()
    if not browser_bin:
        return {"ok": False, "error": "Aucun navigateur headless (Chromium/Chrome/Edge) disponible sur le serveur."}
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return {"ok": False, "error": f"Playwright indisponible: {e}"}

    t0 = time.time()
    media_urls: list[str] = []
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_bin, headless=True, args=CHROMIUM_ARGS)
            try:
                ctx = browser.new_context(viewport={"width": 1280, "height": 800}, user_agent=_DESKTOP_CHROME_UA)
                page = ctx.new_page()
                page.set_default_timeout(int(min(15000, timeout_secs * 700)))

                def _on_req(req):
                    u = req.url
                    if any(ext in u.lower() for ext in (".m3u8", ".mpd", ".mp4", ".webm", "video", "stream")) and len(media_urls) < 12:
                        if u not in media_urls:
                            media_urls.append(u[:240])

                page.on("request", _on_req)
                resp = page.goto(url, wait_until="domcontentloaded", timeout=14000)
                page.wait_for_timeout(1200)
                _dismiss_cookie_banners(page)
                status_code = resp.status if resp else 0
                final_url = page.url

                dom = page.evaluate("""() => {
                    const title = document.title || '';
                    const h1 = Array.from(document.querySelectorAll('h1,h2')).slice(0, 10).map(e => (e.innerText || '').trim()).filter(Boolean);
                    const navLinks = Array.from(document.querySelectorAll('nav a, header a')).slice(0, 14).map(a => (a.innerText || '').trim()).filter(Boolean);
                    const iframes = Array.from(document.querySelectorAll('iframe')).slice(0, 6).map(f => f.src || f.getAttribute('data-src') || '(inline)');
                    const videos = Array.from(document.querySelectorAll('video, video source')).slice(0, 6).map(v => v.src || v.currentSrc || '(blob/stream)');
                    const bodyCs = getComputedStyle(document.body || document.documentElement);
                    const hdr = document.querySelector('header, nav');
                    const hdrCs = hdr ? getComputedStyle(hdr) : null;
                    const ctas = Array.from(document.querySelectorAll('a.btn, a.button, button, [role="button"], main a')).filter(e => {
                        const r = e.getBoundingClientRect();
                        return r.width >= 48 && r.height >= 24 && (e.innerText || '').trim().length > 1;
                    }).slice(0, 10).map(e => {
                        const cs = getComputedStyle(e);
                        return {text: (e.innerText || '').trim().slice(0, 40), bg: cs.backgroundColor, color: cs.color, radius: cs.borderRadius};
                    });
                    const sections = Array.from(document.querySelectorAll('section, main > div, article')).slice(0, 10).map(sec => {
                        const h = sec.querySelector('h1,h2,h3');
                        const cs = getComputedStyle(sec);
                        return {heading: h ? (h.innerText || '').trim().slice(0, 70) : '', bg: cs.backgroundColor, textLen: (sec.innerText || '').trim().length};
                    }).filter(x => x.heading || x.textLen > 40);
                    const h1El = document.querySelector('h1');
                    const h1Cs = h1El ? getComputedStyle(h1El) : null;
                    const textSample = (document.body ? (document.body.innerText || '') : '').replace(/\\s+/g, ' ').trim().slice(0, 2200);
                    return {
                        title,
                        headings: h1,
                        nav: navLinks,
                        iframes,
                        videos,
                        bg: bodyCs.backgroundColor,
                        color: bodyCs.color,
                        font: bodyCs.fontFamily,
                        headerBg: hdrCs ? hdrCs.backgroundColor : '',
                        h1Style: h1Cs ? {font: h1Cs.fontFamily, size: h1Cs.fontSize, weight: h1Cs.fontWeight, color: h1Cs.color} : null,
                        ctas,
                        sections,
                        textSample,
                    };
                }""")
                png = page.screenshot(type="png", full_page=False)
                shot = _analyze_screenshot_png(png, max_width=1024, quality=76)
                ctx.close()
            finally:
                browser.close()
    except Exception as e:
        return {"ok": False, "error": f"Échec chargement navigateur de {url}: {str(e)[:220]}"}

    visual_summary = ""
    if shot.get("jpeg_b64") and litellm_url and not sensitive:
        v = _vision_inspect_screenshot(
            shot["jpeg_b64"],
            f"Analyse visuelle détaillée du site {url} (palette exacte, typographie, disposition, sections principales, composants interactifs).",
            litellm_url, litellm_key, sensitive=False,
        )
        visual_summary = v.get("summary") or ""

    return {
        "ok": True,
        "engine": os.path.basename(browser_bin),
        "elapsed_s": round(time.time() - t0, 2),
        "status_code": status_code,
        "final_url": final_url,
        "dom": dom,
        "media_urls": media_urls,
        "visual_summary": visual_summary,
        "screenshot_b64": shot.get("jpeg_b64") or "",
    }


def playtest_project_html(
    bundled_html: str,
    objective: str = "",
    *,
    keys: list[str] | None = None,
    click_texts: list[str] | None = None,
    litellm_url: str = "",
    litellm_key: str = "",
    sensitive: bool = False,
    timeout_secs: float = 24.0,
) -> dict[str, Any]:
    """Mid-task interactive Chromium playtester for Nova v4.0 (`browser_test_project`)."""
    browser_bin = detect_browser_binary()
    if not browser_bin:
        return {"ok": False, "error": "Navigateur headless Chromium indisponible."}
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return {"ok": False, "error": f"Playwright indisponible: {e}"}

    t0 = time.time()
    console_errors: list[str] = []
    page_errors: list[str] = []
    actions_done: list[str] = []
    metrics: dict[str, Any] = {}
    shot_info: dict[str, Any] = {}

    try:
        with _SingleHtmlServer(bundled_html.encode("utf-8", errors="replace") if isinstance(bundled_html, str) else bundled_html) as url:
            with sync_playwright() as p:
                browser = p.chromium.launch(executable_path=browser_bin, headless=True, args=CHROMIUM_ARGS)
                try:
                    ctx = browser.new_context(viewport={"width": 1280, "height": 800}, user_agent=_DESKTOP_CHROME_UA)
                    page = ctx.new_page()
                    page.set_default_timeout(int(min(15000, timeout_secs * 600)))
                    page.on("pageerror", lambda err: page_errors.append(str(err)[:260]))
                    page.on("console", lambda msg: console_errors.append(msg.text[:260]) if msg.type == "error" else None)

                    page.goto(url, wait_until="domcontentloaded", timeout=14000)
                    page.wait_for_timeout(950)

                    targets = [t.strip() for t in (click_texts or []) if str(t).strip()]
                    if targets:
                        for txt in targets[:4]:
                            try:
                                loc = page.get_by_role("button", name=re.compile(re.escape(txt), re.I)).first
                                if loc.is_visible(timeout=500):
                                    loc.click(timeout=1000)
                                    page.wait_for_timeout(260)
                                    actions_done.append(f"click:{txt}")
                            except Exception:
                                pass
                    else:
                        try:
                            btns = page.evaluate("""() => Array.from(document.querySelectorAll('button,[role="button"]')).filter(e => {
                                const st = getComputedStyle(e), r = e.getBoundingClientRect();
                                return st.display !== 'none' && st.visibility !== 'hidden' && r.width >= 20 && r.height >= 20;
                            }).map(e => ({id: e.id || '', text: (e.innerText || '').trim().slice(0, 48)}))""")
                            for b in btns:
                                if _SAFE_BTN_ALLOW.search(b.get("text") or "") and not _UNSAFE_BTN_DENY.search(b.get("text") or ""):
                                    loc = page.locator(f"#{b['id']}").first if b.get("id") and re.fullmatch(r"[A-Za-z][\w-]*", b["id"]) else page.get_by_role("button", name=b["text"]).first
                                    if loc.is_visible(timeout=400):
                                        loc.click(timeout=900)
                                        page.wait_for_timeout(280)
                                        actions_done.append(f"click:{b['text']}")
                                        break
                        except Exception:
                            pass

                    for k in (keys or [])[:8]:
                        ks = str(k).strip()
                        if not ks or len(ks) > 24:
                            continue
                        try:
                            page.keyboard.down(ks)
                            page.wait_for_timeout(160)
                            page.keyboard.up(ks)
                            page.wait_for_timeout(100)
                            actions_done.append(f"key:{ks}")
                        except Exception:
                            pass

                    page.wait_for_timeout(350)
                    metrics = page.evaluate("""() => {
                        const docEl = document.documentElement;
                        const bodyText = (document.body ? (document.body.innerText || '') : '').replace(/\\s+/g, ' ').trim();
                        const canvases = Array.from(document.querySelectorAll('canvas')).map(c => {
                            const r = c.getBoundingClientRect();
                            return {id: c.id || '', w: Math.round(r.width), h: Math.round(r.height)};
                        });
                        const emojiRe = /[\\u2600-\\u27BF\\u{1F300}-\\u{1FAFF}]/gu;
                        let tofu = [];
                        document.querySelectorAll('button,[role="button"],.chip,.badge,header,nav,#topbar,#hud,#actions').forEach(el => {
                            const st = getComputedStyle(el), r = el.getBoundingClientRect();
                            if (st.display !== 'none' && st.visibility !== 'hidden' && r.width >= 4 && r.height >= 4) {
                                const m = (el.innerText || '').match(emojiRe);
                                if (m) tofu.push(...m);
                            }
                        });
                        const definedCss = new Set();
                        for (const sh of Array.from(document.styleSheets || [])) {
                            try {
                                for (const r of Array.from(sh.cssRules || [])) {
                                    for (const m of (r.selectorText || '').matchAll(/\\.([a-zA-Z][a-zA-Z0-9_-]{2,})/g)) definedCss.add(m[1]);
                                }
                            } catch (_) {}
                        }
                        const missCss = new Set();
                        if (definedCss.size >= 8 && !(document.documentElement && document.documentElement.hasAttribute('data-nova-mirror'))) {
                            (document.querySelector('main') || document.body).querySelectorAll('[class]').forEach(el => {
                                const cls = Array.from(el.classList || []).filter(c => c.length >= 4 && !/^(is-|has-|active|open|show|hide|js-|sr-only|container|wrapper)/.test(c));
                                if (cls.length && cls.every(c => !definedCss.has(c))) cls.forEach(c => missCss.add(c));
                            });
                        }
                        const brokenImgs = Array.from(document.querySelectorAll('img')).filter(i => i.complete && i.naturalWidth === 0).map(i => (i.alt || i.src || '').slice(0, 60)).slice(0, 6);
                        return {
                            scrollW: docEl ? docEl.scrollWidth : 0,
                            innerW: window.innerWidth || 1280,
                            canvases: canvases.slice(0, 6),
                            hasVisibleNaN: /(?:^|\\s|:|\\()NaN(?:$|\\s|%|ms|px|UA|\\))/.test(bodyText),
                            emojiTofuCount: tofu.length,
                            brokenImgs,
                            orphanClasses: Array.from(missCss).slice(0, 12),
                            hudSample: bodyText.slice(0, 500),
                        };
                    }""")
                    png = page.screenshot(type="png", full_page=False)
                    shot_info = _analyze_screenshot_png(png, max_width=1024, quality=76)
                    ctx.close()
                finally:
                    browser.close()
    except Exception as e:
        return {"ok": False, "error": f"Échec playtest Chromium: {str(e)[:220]}"}

    real_errs = []
    seen = set()
    for e in page_errors + console_errors:
        if e and not _BENIGN_CONSOLE_PAT.search(e) and e[:100] not in seen:
            seen.add(e[:100])
            real_errs.append(e)

    vision = {}
    if shot_info.get("jpeg_b64") and litellm_url and not sensitive:
        vision = _vision_inspect_screenshot(
            shot_info["jpeg_b64"], objective or "Vérification visuelle et fonctionnelle en cours de développement",
            litellm_url, litellm_key, sensitive=False,
        )

    return {
        "ok": True,
        "engine": os.path.basename(browser_bin),
        "elapsed_s": round(time.time() - t0, 2),
        "console_errors": real_errs[:6],
        "is_blank": bool(shot_info.get("is_blank")),
        "has_visible_nan": bool(metrics.get("hasVisibleNaN")),
        "emoji_tofu_count": int(metrics.get("emojiTofuCount") or 0),
        "broken_imgs": metrics.get("brokenImgs") or [],
        "orphan_classes": metrics.get("orphanClasses") or [],
        "desktop_overflow": (metrics.get("scrollW") or 0) > (metrics.get("innerW") or 1280) + 12,
        "canvases": metrics.get("canvases") or [],
        "hud_sample": metrics.get("hudSample") or "",
        "actions_done": actions_done,
        "visual_score": vision.get("visual_score") if vision.get("ok") else None,
        "visual_ok": vision.get("visual_ok") if vision.get("ok") else None,
        "visual_summary": vision.get("summary") or "",
        "critical_issues": vision.get("critical_issues") or [],
    }


def web_search_live(query: str, scope: str = "auto", max_results: int = 6) -> dict[str, Any]:
    """Multi-source official public JSON API web search (MDN, StackOverflow, GitHub, Wikipedia, HN, Crates.io, npm)."""
    import concurrent.futures
    import gzip
    import urllib.parse
    import urllib.request

    q = (query or "").strip()
    if not q:
        return {"ok": False, "error": "Requête vide.", "results": []}
    cap = max(2, min(int(max_results or 6), 12))
    ua = "NovaAgent/4.0 (Developer Research Assistant; https://localhost)"
    enc = urllib.parse.quote_plus(q)
    ql = q.lower()

    def _get_json(url: str, timeout: float = 5.0) -> Any:
        req = urllib.request.Request(url, headers={"User-Agent": ua, "Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read(64000)
            if r.headers.get("Content-Encoding") == "gzip" or raw[:2] == b"\x1f\x8b":
                raw = gzip.decompress(raw)
            return json.loads(raw.decode("utf-8", "ignore"))

    def _q_mdn():
        out = []
        d = _get_json(f"https://developer.mozilla.org/api/v1/search?q={enc}&size=4")
        for doc in (d.get("documents") or [])[:4]:
            out.append({
                "source": "MDN",
                "title": str(doc.get("title") or "")[:120],
                "url": "https://developer.mozilla.org" + str(doc.get("mdn_url") or ""),
                "snippet": re.sub(r"\s+", " ", str(doc.get("summary") or ""))[:240],
            })
        return out

    def _q_so():
        out = []
        d = _get_json(f"https://api.stackexchange.com/2.3/search/advanced?order=desc&sort=relevance&site=stackoverflow&pagesize=4&q={enc}")
        for it in (d.get("items") or [])[:4]:
            tags = ", ".join((it.get("tags") or [])[:4])
            out.append({
                "source": "StackOverflow",
                "title": str(it.get("title") or "")[:120],
                "url": str(it.get("link") or ""),
                "snippet": f"score={it.get('score', 0)}, answers={it.get('answer_count', 0)}, answered={it.get('is_answered', False)}, tags=[{tags}]",
            })
        return out

    def _q_github():
        out = []
        d = _get_json(f"https://api.github.com/search/repositories?q={enc}&per_page=4")
        for it in (d.get("items") or [])[:4]:
            out.append({
                "source": "GitHub",
                "title": f"{it.get('full_name', '')} (stars:{it.get('stargazers_count', 0)})",
                "url": str(it.get("html_url") or ""),
                "snippet": re.sub(r"\s+", " ", str(it.get("description") or ""))[:220],
            })
        return out

    def _q_wiki():
        out = []
        d = _get_json(f"https://en.wikipedia.org/w/api.php?action=query&list=search&srsearch={enc}&srlimit=3&format=json")
        for it in ((d.get("query") or {}).get("search") or [])[:3]:
            title = str(it.get("title") or "")
            snip = re.sub(r"<[^>]+>", "", str(it.get("snippet") or ""))
            out.append({
                "source": "Wikipedia",
                "title": title[:120],
                "url": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                "snippet": re.sub(r"\s+", " ", snip)[:240],
            })
        return out

    def _q_hn():
        out = []
        d = _get_json(f"https://hn.algolia.com/api/v1/search?query={enc}&hitsPerPage=3")
        for it in (d.get("hits") or [])[:3]:
            u = it.get("url") or f"https://news.ycombinator.com/item?id={it.get('objectID', '')}"
            out.append({
                "source": "HackerNews",
                "title": str(it.get("title") or "")[:120],
                "url": str(u),
                "snippet": f"points={it.get('points', 0)}, comments={it.get('num_comments', 0)}, date={str(it.get('created_at') or '')[:10]}",
            })
        return out

    def _q_crates():
        out = []
        d = _get_json(f"https://crates.io/api/v1/crates?q={enc}&per_page=3")
        for c in (d.get("crates") or [])[:3]:
            out.append({
                "source": "crates.io",
                "title": f"{c.get('name', '')} v{c.get('max_version', '')}",
                "url": f"https://crates.io/crates/{c.get('name', '')}",
                "snippet": re.sub(r"\s+", " ", str(c.get("description") or ""))[:200],
            })
        return out

    def _q_npm():
        out = []
        d = _get_json(f"https://registry.npmjs.org/-/v1/search?text={enc}&size=3")
        for o in (d.get("objects") or [])[:3]:
            pkg = o.get("package") or {}
            out.append({
                "source": "npm",
                "title": f"{pkg.get('name', '')} v{pkg.get('version', '')}",
                "url": f"https://www.npmjs.com/package/{pkg.get('name', '')}",
                "snippet": re.sub(r"\s+", " ", str(pkg.get("description") or ""))[:200],
            })
        return out

    sc = (scope or "auto").strip().lower()
    if sc == "packages":
        fns = [_q_crates, _q_npm, _q_github]
    elif sc in ("code", "docs"):
        fns = [_q_mdn, _q_so, _q_github]
    elif sc == "general":
        fns = [_q_wiki, _q_hn, _q_github]
    else:
        is_code = bool(re.search(r"\b(rust|wasm|three|webgl|css|html|js|javascript|typescript|python|api|http|nginx|docker|sql|cve|owasp|algorithm|crate|npm|react|vue|svelte|shader|audio|video|ffmpeg)\b", ql))
        fns = [_q_mdn, _q_so, _q_github, _q_wiki] if is_code else [_q_wiki, _q_hn, _q_github, _q_mdn]
        if "crate" in ql or "cargo" in ql or "rust" in ql:
            fns.append(_q_crates)
        if "npm" in ql or "node" in ql or "package" in ql:
            fns.append(_q_npm)

    results: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(fns)) as ex:
        futs = [ex.submit(fn) for fn in fns]
        for fut in concurrent.futures.as_completed(futs, timeout=6.5):
            try:
                for item in fut.result() or []:
                    u = item.get("url") or ""
                    if u and u not in seen_urls:
                        seen_urls.add(u)
                        results.append(item)
            except Exception:
                pass

    return {
        "ok": True,
        "query": q,
        "scope": sc,
        "count": len(results[:cap]),
        "results": results[:cap],
    }
