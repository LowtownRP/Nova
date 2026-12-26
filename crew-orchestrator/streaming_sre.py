"""Nova Streaming SRE v8.1 — Passive Video Player, HLS/DASH & Multi-Provider Diagnostics.

Strictly read-only, passive & SSRF-safe (uses cyber_shield.validate_public_audit_target on
every URL and every redirect hop). Never bypasses anti-bot/CAPTCHA/DRM controls; instead
reports exact HTTP/TLS/CORS/CSP/XFO/HLS/DOM diagnostics so Nova can repair player code,
Nginx/proxy configs, and automatic multi-provider failover reliably.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from cyber_shield import validate_public_audit_target

_MEDIA_ERR_MAP = {
    1: "MEDIA_ERR_ABORTED (lecture interrompue)",
    2: "MEDIA_ERR_NETWORK (erreur réseau / CORS / 403 / 404 / timeout)",
    3: "MEDIA_ERR_DECODE (codec non supporté ou segment corrompu)",
    4: "MEDIA_ERR_SRC_NOT_SUPPORTED (format/MIME invalide, HTML renvoyé au lieu du flux ou flux mort)",
}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _safe_fetch_head_or_slice(
    raw_url: str,
    *,
    max_bytes: int = 32768,
    timeout: float = 8.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """SSRF-safe HTTP(S) fetch with hop-by-hop validation, reading at most max_bytes."""
    ok, err, meta = validate_public_audit_target(raw_url)
    if not ok:
        return {"ok": False, "blocked_ssrf": True, "error": err, "url": raw_url}

    opener = urllib.request.build_opener(_NoRedirect())
    cur = meta["url"]
    hops: list[dict[str, Any]] = []
    headers_base = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        "Accept": "*/*",
        "Origin": "https://nova-player-check.example",
    }
    if extra_headers:
        headers_base.update(extra_headers)

    for _ in range(5):
        hop_ok, hop_err, _ = validate_public_audit_target(cur)
        if not hop_ok:
            return {"ok": False, "blocked_ssrf": True, "error": f"Redirection SSRF bloquée : {hop_err}", "hops": hops}
        req = urllib.request.Request(cur, headers=headers_base, method="GET")
        t0 = time.time()
        try:
            with opener.open(req, timeout=timeout) as resp:
                ttfb_ms = int((time.time() - t0) * 1000)
                status = int(resp.status)
                hdrs = {k.lower(): v for k, v in resp.headers.items()}
                body = resp.read(max_bytes)
                hops.append({"url": cur, "status": status, "ttfb_ms": ttfb_ms})
                return {
                    "ok": True,
                    "final_url": cur,
                    "status": status,
                    "ttfb_ms": ttfb_ms,
                    "headers": hdrs,
                    "body": body,
                    "hops": hops,
                }
        except urllib.error.HTTPError as he:
            ttfb_ms = int((time.time() - t0) * 1000)
            status = int(he.code)
            hdrs = {k.lower(): v for k, v in (he.headers.items() if he.headers else [])}
            body = b""
            try:
                body = he.read(min(max_bytes, 4096))
            except Exception:
                pass
            hops.append({"url": cur, "status": status, "ttfb_ms": ttfb_ms})
            if status in (301, 302, 303, 307, 308) and hdrs.get("location"):
                cur = urllib.parse.urljoin(cur, hdrs["location"])
                continue
            return {
                "ok": False,
                "final_url": cur,
                "status": status,
                "ttfb_ms": ttfb_ms,
                "headers": hdrs,
                "body": body,
                "hops": hops,
                "error": f"HTTP {status}",
            }
        except Exception as exc:
            return {"ok": False, "final_url": cur, "status": 0, "ttfb_ms": int((time.time() - t0) * 1000), "error": str(exc)[:220], "hops": hops}
    return {"ok": False, "final_url": cur, "status": 0, "error": "Trop de redirections (>5)", "hops": hops}


def _detect_challenge_or_error(status: int, hdrs: dict[str, str], snippet: str) -> str:
    low = snippet.lower()
    if hdrs.get("cf-mitigated") or "challenge-platform" in low or "cf-turnstile" in low or "just a moment..." in low:
        return "anti_bot_or_cloudflare_challenge"
    if status == 403:
        return "http_403_forbidden_or_hotlink_referer_block"
    if status == 404 or status == 410:
        return f"http_{status}_stream_or_embed_not_found"
    if status == 429:
        return "http_429_rate_limited"
    if status >= 500:
        return f"http_{status}_provider_server_error"
    return ""


def stream_probe_media(raw_url: str, *, referer: str = "", timeout: float = 9.0) -> dict[str, Any]:
    """Diagnose an HLS (.m3u8), DASH (.mpd), direct video (.mp4/.webm), or iframe embed URL (passive, SSRF-safe)."""
    extra = {"Range": "bytes=0-32767"}
    if referer and referer.startswith(("http://", "https://")):
        extra["Referer"] = referer
    res = _safe_fetch_head_or_slice(raw_url, max_bytes=32768, timeout=timeout, extra_headers=extra)
    if res.get("blocked_ssrf"):
        return res

    status = int(res.get("status") or 0)
    hdrs = res.get("headers") or {}
    body: bytes = res.get("body") or b""
    text_sample = body[:8192].decode("utf-8", "ignore")
    final_url = str(res.get("final_url") or raw_url)
    ctype = (hdrs.get("content-type") or "").lower()
    acao = hdrs.get("access-control-allow-origin") or ""
    acah = hdrs.get("access-control-allow-headers") or ""
    xfo = hdrs.get("x-frame-options") or ""
    csp = hdrs.get("content-security-policy") or ""
    corp = hdrs.get("cross-origin-resource-policy") or ""
    accept_ranges = hdrs.get("accept-ranges") or ""

    issues: list[str] = []
    recommendations: list[str] = []
    kind = "unknown"
    hls_info: dict[str, Any] = {}
    dash_info: dict[str, Any] = {}

    if final_url.lower().startswith("http://"):
        issues.append("Mixed content : flux en HTTP clair (bloqué dans les navigateurs sur un site HTTPS).")
        recommendations.append("Passer le flux/embed en HTTPS ou via proxy TLS.")

    challenge = _detect_challenge_or_error(status, hdrs, text_sample)
    if challenge:
        issues.append(f"Fournisseur en erreur/blocage ({challenge}, HTTP {status}).")
        if "referer" in challenge or status == 403:
            recommendations.append("Vérifier `referrerpolicy` (`no-referrer` vs `origin`) ou basculer automatiquement sur un fournisseur miroir sain.")
        elif "challenge" in challenge:
            recommendations.append("Le fournisseur renvoie une vérification anti-bot : prévoir un basculement automatique (failover) vers un fournisseur alternatif fiable.")
        else:
            recommendations.append("Activer le basculement automatique (failover avec timeout court) vers le fournisseur suivant dans la liste.")

    is_m3u8_url = ".m3u8" in final_url.lower()
    is_mpd_url = ".mpd" in final_url.lower()
    is_mp4_url = any(ext in final_url.lower() for ext in (".mp4", ".webm", ".mkv", ".ts", ".m4s"))

    if text_sample.lstrip().startswith("#EXTM3U") or "mpegurl" in ctype:
        kind = "hls_m3u8"
        lines = [ln.strip() for ln in text_sample.splitlines() if ln.strip()]
        is_master = any(ln.startswith("#EXT-X-STREAM-INF") for ln in lines)
        variants = []
        first_uri = ""
        for idx, ln in enumerate(lines):
            if ln.startswith("#EXT-X-STREAM-INF"):
                bw = re.search(r"BANDWIDTH=(\d+)", ln)
                rs = re.search(r"RESOLUTION=([0-9x]+)", ln)
                cd = re.search(r'CODECS="([^"]+)"', ln)
                next_u = lines[idx + 1] if idx + 1 < len(lines) and not lines[idx + 1].startswith("#") else ""
                variants.append({
                    "bandwidth": int(bw.group(1)) if bw else None,
                    "resolution": rs.group(1) if rs else "",
                    "codecs": cd.group(1) if cd else "",
                    "uri": next_u[:120],
                })
                if not first_uri and next_u:
                    first_uri = urllib.parse.urljoin(final_url, next_u)
            elif not ln.startswith("#") and not first_uri:
                first_uri = urllib.parse.urljoin(final_url, ln)
        hls_info = {
            "playlist_type": "master" if is_master else "media",
            "variants_count": len(variants),
            "variants": variants[:6],
            "has_encryption": any("#EXT-X-KEY" in ln for ln in lines),
            "first_target_url": first_uri[:200],
        }
        # Probe first variant/segment cleanly (SSRF-safe)
        if first_uri:
            seg = _safe_fetch_head_or_slice(first_uri, max_bytes=128, timeout=5.0, extra_headers={"Range": "bytes=0-127"})
            hls_info["first_target_status"] = seg.get("status", 0)
            hls_info["first_target_ok"] = bool(seg.get("ok") and int(seg.get("status") or 0) in (200, 206))
            if not hls_info["first_target_ok"]:
                issues.append(f"Premier segment/variante HLS en échec (HTTP {seg.get('status', 0)}) : token expiré ou CDN mort.")
                recommendations.append("Rafraîchir l'URL signée ou basculer sur le serveur miroir.")
        if not acao:
            issues.append("CORS absent (`Access-Control-Allow-Origin`) : HLS.js / Video.js sera bloqué par le navigateur.")
            recommendations.append("Ajouter `Access-Control-Allow-Origin` + `Access-Control-Allow-Headers: Range` côté CDN/Nginx.")
    elif "<mpd" in text_sample.lower() or "dash+xml" in ctype:
        kind = "dash_mpd"
        dash_info = {
            "adaptations": len(re.findall(r"<AdaptationSet\b", text_sample, re.I)),
            "has_drm_contentprotection": bool(re.search(r"<ContentProtection\b", text_sample, re.I)),
        }
        if not acao:
            issues.append("CORS absent sur le manifeste DASH (.mpd) : Shaka/dash.js sera bloqué.")
            recommendations.append("Ajouter `Access-Control-Allow-Origin` + `Range` côté CDN/Nginx.")
    elif ctype.startswith("video/") or is_mp4_url:
        kind = "direct_video"
        if is_mp4_url and "text/html" in ctype:
            issues.append("L'URL vidéo renvoie du `text/html` au lieu d'un flux `video/*` (lien expiré ou page d'erreur).")
        if not accept_ranges:
            issues.append("`Accept-Ranges: bytes` absent : le seek (avance/retour dans la barre) risque d'échouer.")
    elif "text/html" in ctype:
        kind = "html_embed_or_page"
        if is_m3u8_url or is_mpd_url:
            issues.append("L'URL manifeste (.m3u8/.mpd) renvoie du HTML au lieu d'une playlist valide !")
        if xfo.upper() in ("DENY", "SAMEORIGIN"):
            issues.append(f"Iframe bloquée par `X-Frame-Options: {xfo}`.")
            recommendations.append("Cette source ne peut pas être embarquée en iframe cross-origin ; la retirer ou la marquer non-embeddable.")
        m_fa = re.search(r"frame-ancestors\s+([^;]+)", csp, re.I)
        if m_fa:
            fa_val = m_fa.group(1).strip()
            if "'none'" in fa_val.lower() or fa_val.lower() == "'self'":
                issues.append(f"Iframe bloquée par CSP `frame-ancestors {fa_val}`.")
                recommendations.append("Fournisseur non-embeddable via iframe : privilégier un miroir autorisant l'intégration.")
        if corp.lower() == "same-origin":
            issues.append("`Cross-Origin-Resource-Policy: same-origin` bloque le chargement cross-origin.")

    embeddable = not any("Iframe bloquée" in i or "anti_bot" in i or "HTTP 403" in i or "HTTP 404" in i or "HTTP 5" in i for i in issues)
    cors_ready = bool(acao)
    healthy = bool(res.get("ok") and status in (200, 206) and not challenge and (
        (kind == "hls_m3u8" and hls_info.get("first_target_ok", True))
        or (kind == "dash_mpd")
        or (kind == "direct_video" and "text/html" not in ctype)
        or (kind == "html_embed_or_page" and not (is_m3u8_url or is_mpd_url) and embeddable)
    ))

    cross_origin_blocked = bool(status in (401, 403) or not embeddable or not cors_ready)
    stop_loop_note = ""
    if status in (401, 403) or not embeddable:
        stop_loop_note = (
            "BLOCAGE SERVEUR DISTANT PROUVÉ (HTTP 401/403, X-Frame-Options ou CORS absent). "
            "Aucune réécriture HTML/JS côté client ne peut forcer la lecture cross-origin de ce flux protégé. "
            "NE relance PAS ce probe et NE réécris PAS index.html en boucle : affiche clairement ce diagnostic exact, "
            "propose un lecteur démo local + bouton d'ouverture officielle + correctif côté serveur cible (CorsLayer / frame-ancestors), "
            "valide UNE fois puis conclus immédiatement."
        )
    return {
        "ok": True,
        "scope": "passive_ssrf_safe",
        "url": raw_url,
        "final_url": final_url,
        "kind": kind,
        "healthy": healthy,
        "status": status,
        "ttfb_ms": res.get("ttfb_ms", 0),
        "content_type": ctype[:120],
        "cors_ready": cors_ready,
        "embeddable_iframe": embeddable,
        "cross_origin_blocked": cross_origin_blocked,
        "stop_loop_note": stop_loop_note,
        "accept_ranges": accept_ranges,
        "hls": hls_info or None,
        "dash": dash_info or None,
        "issues": issues,
        "recommendations": recommendations,
    }


def stream_check_providers(urls: list[str], *, referer: str = "", timeout: float = 8.0) -> dict[str, Any]:
    """Check up to 10 streaming providers/mirrors in parallel and compute an optimal failover order."""
    clean_urls = [str(u).strip() for u in (urls or []) if str(u).strip()][:10]
    if not clean_urls:
        return {"ok": False, "error": "Liste d'URLs fournisseurs vide."}

    results: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(clean_urls))) as ex:
        futs = {ex.submit(stream_probe_media, u, referer=referer, timeout=timeout): u for u in clean_urls}
        for fut in concurrent.futures.as_completed(futs, timeout=timeout + 8.0):
            u = futs[fut]
            try:
                results.append(fut.result())
            except Exception as exc:
                results.append({"ok": False, "url": u, "healthy": False, "status": 0, "ttfb_ms": 9999, "issues": [str(exc)[:160]]})

    # Rank: healthy first by lowest TTFB, then degraded
    results.sort(key=lambda r: (0 if r.get("healthy") else 1, int(r.get("ttfb_ms") or 9999)))
    healthy_urls = [r["url"] for r in results if r.get("healthy")]
    broken = [{"url": r["url"], "status": r.get("status", 0), "issues": r.get("issues", [])} for r in results if not r.get("healthy")]

    return {
        "ok": True,
        "engine": "Nova Streaming SRE v8.1",
        "total_checked": len(results),
        "healthy_count": len(healthy_urls),
        "broken_count": len(broken),
        "recommended_failover_order": healthy_urls,
        "broken_providers": broken,
        "details": results,
    }


def stream_diagnose_player(raw_url: str, *, timeout_secs: float = 20.0) -> dict[str, Any]:
    """Open a streaming page in real headless Chromium (SSRF-safe) and diagnose <video>, <iframe>, HLS/DASH & console/network errors."""
    ok, err, meta = validate_public_audit_target(raw_url)
    if not ok:
        return {"ok": False, "blocked_ssrf": True, "error": err}

    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        return {"ok": False, "error": f"Playwright indisponible : {exc}"}

    from browser_qa import detect_browser_binary
    browser_bin = detect_browser_binary()
    if not browser_bin:
        return {"ok": False, "error": "Binaire Chromium introuvable."}

    url = meta["url"]
    console_errors: list[str] = []
    failed_requests: list[dict[str, Any]] = []
    media_requests: list[dict[str, Any]] = []
    t0 = time.time()

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(
                executable_path=browser_bin,
                headless=True,
                args=["--no-sandbox", "--disable-dev-shm-usage", "--disable-gpu", "--mute-audio"],
            )
            context = browser.new_context(viewport={"width": 1280, "height": 800})
            page = context.new_page()
            page.set_default_timeout(int(min(18000, timeout_secs * 800)))

            # SSRF guard on every browser request (never allow hitting private IPs/localhost from public page)
            def _route_guard(route):
                r_url = route.request.url
                if r_url.startswith(("http://", "https://")):
                    h_ok, _, _ = validate_public_audit_target(r_url)
                    if not h_ok:
                        route.abort("blockedbyclient")
                        return
                route.continue_()

            page.route("**/*", _route_guard)
            page.on("console", lambda m: console_errors.append(m.text[:220]) if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(f"PageError: {str(e)[:220]}"))
            page.on("requestfailed", lambda req: failed_requests.append({
                "url": req.url[:180], "type": req.resource_type, "reason": str(req.failure or "failed")[:120],
            }) if len(failed_requests) < 25 else None)

            api_endpoints: list[dict[str, Any]] = []
            def _on_resp(resp):
                u_l = resp.url.lower()
                st = resp.status
                ctype = (resp.headers.get("content-type") or "").lower()
                is_media = any(k in u_l for k in (".m3u8", ".mpd", ".ts", ".m4s", ".mp4", ".webm", ".vtt", "embed", "player", "stream")) or "mpegurl" in ctype or ctype.startswith("video/")
                is_api = ("application/json" in ctype or "/api/" in u_l) and len(api_endpoints) < 15
                if st >= 400 and len(failed_requests) < 25:
                    failed_requests.append({"url": resp.url[:180], "status": st, "type": resp.request.resource_type})
                if is_media and len(media_requests) < 20:
                    media_requests.append({
                        "url": resp.url[:180],
                        "status": st,
                        "content_type": ctype[:80],
                        "acao": resp.headers.get("access-control-allow-origin") or "",
                    })
                if is_api:
                    entry = {"url": resp.url[:180], "status": st, "content_type": ctype[:60]}
                    if st == 200 and "application/json" in ctype and any(k in u_l for k in ("playback", "stream", "source", "watch", "player", "video", "embed")):
                        try:
                            entry["json_preview"] = resp.text()[:650]
                        except Exception:
                            pass
                    api_endpoints.append(entry)

            page.on("response", _on_resp)
            resp_main = page.goto(url, wait_until="domcontentloaded", timeout=16000)
            page.wait_for_timeout(2500)

            dom_diag = page.evaluate("""() => {
                const videos = Array.from(document.querySelectorAll('video')).map(v => {
                    const r = v.getBoundingClientRect();
                    return {
                        src: (v.getAttribute('src') || '').slice(0, 200),
                        currentSrc: (v.currentSrc || '').slice(0, 200),
                        readyState: v.readyState,
                        networkState: v.networkState,
                        errorCode: v.error ? v.error.code : 0,
                        errorMsg: v.error ? (v.error.message || '') : '',
                        paused: v.paused,
                        width: Math.round(r.width),
                        height: Math.round(r.height),
                        videoWidth: v.videoWidth || 0,
                        videoHeight: v.videoHeight || 0,
                    };
                });
                const iframes = Array.from(document.querySelectorAll('iframe')).map(f => {
                    const r = f.getBoundingClientRect();
                    return {
                        src: (f.getAttribute('src') || '').slice(0, 200),
                        sandbox: f.getAttribute('sandbox') || '',
                        allow: (f.getAttribute('allow') || '').slice(0, 140),
                        referrerpolicy: f.getAttribute('referrerpolicy') || '',
                        width: Math.round(r.width),
                        height: Math.round(r.height),
                    };
                });
                const libs = {
                    hlsjs: typeof window.Hls !== 'undefined',
                    videojs: typeof window.videojs !== 'undefined',
                    plyr: typeof window.Plyr !== 'undefined',
                    shaka: typeof window.shaka !== 'undefined',
                    artplayer: typeof window.Artplayer !== 'undefined',
                };
                const tracks = Array.from(document.querySelectorAll('video track, video source')).map(el => ({
                    tag: el.tagName.toLowerCase(),
                    src: (el.getAttribute('src') || '').slice(0, 200),
                    type: el.getAttribute('type') || el.getAttribute('kind') || '',
                    lang: el.getAttribute('srclang') || '',
                })).slice(0, 12);
                const playerScripts = Array.from(document.querySelectorAll('script[src]'))
                    .map(s => (s.getAttribute('src') || '').slice(0, 180))
                    .filter(u => /hls|dash|shaka|video|plyr|artplayer|jwplayer|player|embed|stream|wasm/i.test(u))
                    .slice(0, 12);
                const bodyTxt = (document.body ? (document.body.innerText || '') : '').slice(0, 1200).toLowerCase();
                const challengeHit = /just a moment|checking your browser|verify you are human|cf-turnstile|hcaptcha|recaptcha/i.test(document.title + ' ' + bodyTxt);
                return { title: document.title || '', finalUrl: location.href, finalOrigin: location.origin, videos, iframes, tracks, playerScripts, libs, challengeHit };
            }""")
            browser.close()
    except Exception as exc:
        return {"ok": False, "error": f"Erreur diagnostic Chromium lecteur : {str(exc)[:240]}"}

    root_causes: list[str] = []
    for v in dom_diag.get("videos") or []:
        ec = int(v.get("errorCode") or 0)
        if ec:
            root_causes.append(f"<video> erreur {ec} : {_MEDIA_ERR_MAP.get(ec, 'inconnue')} (src={v.get('currentSrc') or v.get('src')})")
        elif v.get("readyState", 0) == 0 and (v.get("src") or v.get("currentSrc")):
            root_causes.append(f"<video> bloqué à readyState=0 (flux non chargé ou bloqué CORS/réseau).")
    for fr in failed_requests:
        if any(k in str(fr.get("url", "")).lower() for k in (".m3u8", ".mpd", ".mp4", "embed", "player", "api")):
            root_causes.append(f"Requête média/API échouée ({fr.get('status') or fr.get('reason')}) : {fr.get('url')}")
    for ce in console_errors:
        if any(k in ce.lower() for k in ("cors", "csp", "content security policy", "mixed content", "refused to frame", "hls", "media")):
            root_causes.append(f"Console navigateur : {ce}")

    blocked_challenge = bool(dom_diag.get("challengeHit")) or (resp_main and resp_main.status in (403, 503) and any("cf-mitigated" in str(k).lower() for k in (resp_main.headers or {})))
    if blocked_challenge:
        root_causes.insert(0, "Page protégée par une vérification anti-bot/CAPTCHA (non contournée par politique sécurité — basculer sur un fournisseur alternatif sain).")
    _hdr_xfo = ((resp_main.headers.get("x-frame-options") or "") if resp_main else "").strip()
    _hdr_csp = ((resp_main.headers.get("content-security-policy") or "")[:220] if resp_main else "").strip()
    _hdr_acao = ((resp_main.headers.get("access-control-allow-origin") or "") if resp_main else "").strip()
    if _hdr_xfo.upper() in ("DENY", "SAMEORIGIN"):
        root_causes.append(f"Intégration iframe cross-origin bloquée par le serveur distant (`X-Frame-Options: {_hdr_xfo}`).")
    if re.search(r"frame-ancestors\s+[^;]*(?:'none'|'self')", _hdr_csp, re.I):
        root_causes.append("Intégration iframe cross-origin bloquée par CSP `frame-ancestors`.")
    if not _hdr_acao:
        root_causes.append("CORS absent (`Access-Control-Allow-Origin`) : les flux/API du domaine ne sont pas lisibles directement depuis un site tiers.")
    _xorigin_blocked = bool(_hdr_xfo.upper() in ("DENY", "SAMEORIGIN") or not _hdr_acao or blocked_challenge)
    _stop_note = (
        "BLOCAGE CROSS-ORIGIN SERVEUR DISTANT PROUVÉ (`X-Frame-Options`/CORS). "
        "NE relance PAS `stream_diagnose_player` sur cette URL et NE réécris PAS `index.html` en boucle : "
        "implémente un lecteur HTML5/HLS autonome propre avec diagnostic technique honnête, bouton d'ouverture sur le site officiel "
        "et correctif côté serveur cible (`CorsLayer` / `frame-ancestors`), valide UNE fois avec `browser_test_project`, puis conclus."
    ) if _xorigin_blocked else ""
    return {
        "ok": True,
        "engine": "Nova Streaming Player Chromium SRE v8.4",
        "url": url,
        "final_url": dom_diag.get("finalUrl") or url,
        "final_origin": dom_diag.get("finalOrigin") or "",
        "http_status": resp_main.status if resp_main else 0,
        "page_headers": {
            "x_frame_options": _hdr_xfo,
            "csp_frame_ancestors": _hdr_csp,
            "acao": _hdr_acao,
        },
        "cross_origin_blocked": _xorigin_blocked,
        "stop_loop_note": _stop_note,
        "blocked_by_challenge": blocked_challenge,
        "elapsed_s": round(time.time() - t0, 2),
        "title": dom_diag.get("title", ""),
        "player_libs_detected": dom_diag.get("libs", {}),
        "player_scripts": dom_diag.get("playerScripts", []),
        "videos": dom_diag.get("videos", [])[:6],
        "tracks_and_sources": dom_diag.get("tracks", []),
        "iframes": dom_diag.get("iframes", [])[:8],
        "media_requests": media_requests[:15],
        "api_endpoints": api_endpoints[:15],
        "failed_requests": failed_requests[:15],
        "console_errors": console_errors[:15],
        "root_causes": root_causes[:12],
    }
