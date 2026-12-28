"""Nova v5.0 — Universal Pixel-Identical Full-Site Mirror Engine.

Captures ANY public website in real Chromium with:
- Automatic cookie/RGPD consent dismissal
- Dynamic hover-diff mega-menu recording across <header> AND sibling <nav> bars
- Open Shadow DOM flattening (preserves Web Components / icon libraries like osds-icon)
- External SVG <use href="...svg#id"> sprite sheet inlining (100% vector-exact logos & icons)
- Pure Homepage CSS cascade (css/site.css) + isolated Per-Page Delta CSS (<style id="nova-subpage-css">)
  so sub-page stylesheets NEVER pollute or override Homepage's topbar/header/footer!
- Multi-page sub-page crawling in true nav-bar priority order (standalone pages/*.html + js/pages-data.js)
- CSP-safe interactive rehydration (js/mirror-app.js: mega-menus, SPA router, carousels,
  tabs/accordions, mobile drawer, and form-action 'none'-safe search/domain checker).
"""
from __future__ import annotations

import base64
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time
from typing import Any, Callable
from urllib.parse import urljoin, urlparse

import httpx

import browser_qa

_SKIP_URL_RE = re.compile(
    r"/(?:auth|login|signin|sign-in|signup|sign-up|register|logout|cart|checkout|billing|"
    r"orders|tickets|webmail|manager|console|account|mon-compte|oauth|sso|my-account)\b|"
    r"\.(?:pdf|zip|tar|gz|dmg|exe|mp4|mp3|png|jpe?g|webp|gif|svg|ico|xml|json)$",
    re.I,
)

_CSS_URL_RE = re.compile(r"""url\(\s*(?:"([^"]+)"|'([^']+)'|([^)'"\s]+))\s*\)""", re.I)

_HEADER_CHROME_CSS_RE = re.compile(
    r"(?:^|[\s,>+~])(?:header\b|footer\b|\.ods-header|\.menu-desktop|\.ovhcloud-mainmenu|\.language-switcher|\.site-header|\.site-footer)",
    re.I,
)


def _norm_path(url_or_path: str) -> str:
    """Normalize a URL or path into a canonical lookup key like '/fr/public-cloud' or '/'."""
    s = (url_or_path or "").strip()
    if s.startswith(("http://", "https://")):
        s = urlparse(s).path or "/"
    s = s.split("#", 1)[0].split("?", 1)[0].strip()
    if not s.startswith("/"):
        s = "/" + s
    if len(s) > 1:
        s = s.rstrip("/")
    return s.lower()


def _clean_target_url(url: str) -> str:
    """Strip ad/analytics tracking query parameters (_gl, gclid, gbraid, fbclid, utm_*) while keeping functional params."""
    from urllib.parse import parse_qsl, urlencode, urlunparse
    p = urlparse((url or "").strip())
    if not p.query:
        return (url or "").strip()
    drop_re = re.compile(r"^(?:_gl|_ga|_gid|gclid|gbraid|wbraid|fbclid|msclkid|mc_cid|mc_eid|utm_[a-z0-9_]+)$", re.I)
    kept = [(k, v) for k, v in parse_qsl(p.query, keep_blank_values=True) if not drop_re.match(k)]
    return urlunparse((p.scheme, p.netloc, p.path or "/", p.params, urlencode(kept), ""))


def _slug_for_path(path: str, home_path: str) -> str:
    """Turn a URL path like '/fr/public-cloud/compute' into a clean filename slug."""
    p = _norm_path(path)
    hp = _norm_path(home_path)
    if hp != "/" and p.startswith(hp + "/"):
        p = p[len(hp) + 1:]
    else:
        p = p.lstrip("/")
    slug = re.sub(r"[^a-z0-9]+", "-", p.lower()).strip("-")
    return (slug or "page")[:64]


def _rewrite_css_urls(css_text: str, base_url: str) -> str:
    """Resolve relative url(...) inside CSS against base_url (preserving data:/blob:/#)."""
    if not css_text or not base_url:
        return css_text

    def _repl(m: re.Match[str]) -> str:
        raw = (m.group(1) or m.group(2) or m.group(3) or "").strip()
        if not raw or raw.startswith(("data:", "blob:", "#", "http://", "https://")):
            if raw.startswith("//"):
                return f'url("https:{raw}")'
            return m.group(0)
        resolved = urljoin(base_url, raw)
        if resolved.startswith("http://"):
            resolved = "https://" + resolved[7:]
        return f'url("{resolved}")'

    return _CSS_URL_RE.sub(_repl, css_text)


def _fetch_text_safe(url: str, timeout: float = 6.0) -> str:
    ok, _ = browser_qa._is_safe_public_url(url)
    if not ok:
        return ""
    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
                )
            },
        ) as cli:
            r = cli.get(url)
            if r.status_code < 400:
                return r.text
    except Exception:
        pass
    return ""


def _build_svg_sprite_sheet(sprite_refs: list[dict[str, str]]) -> str:
    """Download unique external SVG sprites once and assemble one hidden inline <svg> symbol sheet."""
    if not sprite_refs:
        return ""
    by_url: dict[str, list[dict[str, str]]] = {}
    for ref in sprite_refs:
        u = (ref.get("url") or "").strip()
        if u and u.startswith(("http://", "https://")):
            by_url.setdefault(u, []).append(ref)

    symbols_out: list[str] = []
    seen_sym_ids: set[str] = set()
    for svg_url, refs in list(by_url.items())[:18]:
        raw = _fetch_text_safe(svg_url, timeout=6.0)
        if not raw or "<svg" not in raw.lower():
            continue
        for ref in refs:
            sym_id = ref.get("symId") or ""
            frag = ref.get("frag") or ""
            if not sym_id or sym_id in seen_sym_ids:
                continue
            seen_sym_ids.add(sym_id)
            sym_open = ""
            inner = ""
            if frag:
                m = re.search(
                    rf'<symbol([^>]*\bid=["\']{re.escape(frag)}["\'][^>]*)>(.*?)</symbol>',
                    raw,
                    re.I | re.S,
                )
                if m:
                    sym_open, inner = m.group(1), m.group(2)
                else:
                    mg = re.search(
                        rf'<(?:g|svg)([^>]*\bid=["\']{re.escape(frag)}["\'][^>]*)>(.*?)</(?:g|svg)>',
                        raw,
                        re.I | re.S,
                    )
                    if mg:
                        sym_open, inner = mg.group(1), mg.group(2)
            if not inner:
                m = re.search(r"<symbol([^>]*)>(.*?)</symbol>", raw, re.I | re.S)
                if m:
                    sym_open, inner = m.group(1), m.group(2)
            if not inner:
                m = re.search(r"<svg([^>]*)>(.*?)</svg>", raw, re.I | re.S)
                if m:
                    sym_open, inner = m.group(1), m.group(2)
            if inner:
                vb_m = re.search(r'viewBox=["\']([^"\']+)["\']', sym_open, re.I)
                if not vb_m:
                    vb_m = re.search(r'viewBox=["\']([^"\']+)["\']', raw[:600], re.I)
                vb = f' viewBox="{vb_m.group(1)}"' if vb_m else ""
                compact = re.sub(r">\s+<", "><", inner.strip())
                symbols_out.append(f'<symbol id="{sym_id}"{vb}>{compact}</symbol>')

    if not symbols_out:
        return ""
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" aria-hidden="true" focusable="false" '
        'style="position:absolute;width:0;height:0;overflow:hidden;pointer-events:none">'
        + "".join(symbols_out)
        + "</svg>"
    )


_DISMISS_CONSENT_DOM_JS = r"""() => {
    const sels = [
        '#onetrust-consent-sdk', '#onetrust-banner-sdk', '.onetrust-pc-dark-filter',
        '#didomi-host', '#CybotCookiebotDialog', '#CybotCookiebotDialogBodyUnderlay',
        '[id*="tc-privacy"]', '[class*="tc-privacy"]', '[id*="privacy-wrapper"]',
        '[class*="cookie-overlayer" i]', '[class*="cookie-overlay" i]', '[class*="cookie-box" i]',
        '[class*="cookie-popup" i]', '[class*="cookie-banner" i]', '[class*="cookie-modal" i]',
        '[class*="cookie-wall" i]', '[class*="cookie-notice" i]', '[id*="cookie-consent" i]',
        '[class*="consent-modal" i]', '[class*="consent-overlay" i]', '[aria-label*="cookie" i][role="dialog"]',
        '[aria-label*="confidentialité" i][role="dialog"]'
    ];
    for (const s of sels) {
        try { document.querySelectorAll(s).forEach(el => { if (!el.querySelector('main, [role="main"], nav')) el.remove(); }); } catch(_) {}
    }
    const consentTxtPat = /we value your privacy|your privacy|uses cookies|cookie settings|consent to the use of|traceurs|vie priv[ée]e|gdpr|rgpd/i;
    document.querySelectorAll('div, section, aside, dialog, [role="dialog"], [aria-modal="true"]').forEach(el => {
        if (!el.isConnected || el.querySelector('main, [role="main"], nav')) return;
        const cs = getComputedStyle(el);
        const r = el.getBoundingClientRect();
        const z = parseInt(cs.zIndex, 10) || 0;
        if ((cs.position === 'fixed' || z >= 90) && r.width > 200 && r.height > 70) {
            const txt = (el.innerText || '');
            if (consentTxtPat.test(txt) && txt.length < 14000) el.remove();
        }
    });
    if (document.documentElement) {
        document.documentElement.style.overflow = '';
        document.documentElement.classList.remove('no-scroll', 'modal-open', 'tc-modal-open', 'overflow-hidden');
    }
    document.querySelectorAll('.modal-backdrop, [class*="cookie-overlay" i], [class*="consent-backdrop" i]').forEach(el => el.remove());
    document.querySelectorAll('html, body, body > div, body > section, body > main, #app, #root, #__next').forEach(el => {
        try { if (/blur\(/i.test(getComputedStyle(el).filter || '')) el.style.filter = 'none'; } catch(_) {}
    });
    if (document.body) {
        document.body.style.overflow = '';
        document.body.classList.remove('no-scroll', 'modal-open', 'tc-modal-open', 'overflow-hidden');
    }
}"""


_EXTRACT_CSS_AND_DOM_JS = r"""(opts) => {
    const isHome = Boolean(opts && opts.isHome);
    const spriteStartIdx = Number((opts && opts.spriteStartIdx) || 0);
    const abs = (u, base) => {
        try {
            if (!u) return '';
            const s = String(u).trim();
            if (!s || s.startsWith('data:') || s.startsWith('blob:') || s.startsWith('#') || s.startsWith('javascript:')) return s;
            let res = new URL(s, base || location.href).href;
            if (res.startsWith('http://')) res = 'https://' + res.slice(7);
            return res;
        } catch (_) { return u || ''; }
    };
    const rewriteSrcset = (val) => {
        if (!val) return '';
        return String(val).split(',').map(part => {
            const p = part.trim();
            if (!p) return '';
            const bits = p.split(/\s+/);
            bits[0] = abs(bits[0], location.href);
            return bits.join(' ');
        }).filter(Boolean).join(', ');
    };
    const rewriteInlineCssUrls = (css, base) => {
        if (!css || !css.includes('url(')) return css;
        return css.replace(/url\(\s*(?:"([^"]+)"|'([^']+)'|([^)'"\s]+))\s*\)/gi, (m, a, b, c) => {
            const raw = (a || b || c || '').trim();
            if (!raw || raw.startsWith('data:') || raw.startsWith('blob:') || raw.startsWith('#')) return m;
            return 'url("' + abs(raw, base) + '")';
        });
    };

    // 1. Identify <main> OR synthesize a layout-transparent <div data-nova-main="1" style="display:contents"> between header/nav and footer!
    let mainEl = document.querySelector('main, [role="main"]');
    if (!mainEl) {
        let hdr = document.querySelector('header, [role="banner"]');
        if (!hdr) {
            const navCands = Array.from(document.querySelectorAll('nav, [role="navigation"]'));
            hdr = navCands.find(n => {
                const r = n.getBoundingClientRect();
                return r.top >= -10 && r.top < 260 && r.width > 400 && r.height >= 24 && r.height < 420;
            }) || navCands[0] || null;
        }
        const ftr = document.querySelector('footer, [role="contentinfo"]');
        // Find lowest common ancestor of header/nav and footer (handles #app-root, #container, #app, #root, #__next, or body!)
        let layoutRoot = document.body;
        if (hdr && ftr) {
            let cur = hdr.parentElement;
            while (cur && cur !== document.documentElement) {
                if (cur.contains(ftr)) { layoutRoot = cur; break; }
                cur = cur.parentElement;
            }
        } else if (ftr && ftr.parentElement && ftr.parentElement !== document.documentElement) {
            layoutRoot = ftr.parentElement;
        } else if (hdr && hdr.parentElement && hdr.parentElement !== document.documentElement) {
            layoutRoot = hdr.parentElement;
        } else {
            layoutRoot = document.querySelector('#app-root, #__next, #root, #app') || document.body;
        }
        const skipTags = new Set(['script', 'style', 'noscript', 'link', 'template', 'header', 'footer', 'iframe']);
        const skipIdsRe = /(?:cboxOverlay|colorbox|cookie|consent|modal|toast|popup|overlay|lightbox|batBeacon|adBlockerCheck|hs-web-interactives|_hj)/i;
        const kids = Array.from(layoutRoot ? layoutRoot.children : []);
        // Find exact direct child indices of header and footer inside layoutRoot
        const hdrIdx = hdr ? kids.findIndex(c => c === hdr || c.contains(hdr)) : -1;
        const ftrIdx = ftr ? kids.findIndex(c => c === ftr || c.contains(ftr)) : -1;
        const contentKids = kids.filter((el, idx) => {
            const tag = el.tagName.toLowerCase();
            if (skipTags.has(tag)) return false;
            if (idx === hdrIdx || idx === ftrIdx) return false;
            if (hdrIdx >= 0 && idx < hdrIdx) return false;
            if (ftrIdx >= 0 && idx > ftrIdx) return false;
            if (tag === 'nav' && idx <= hdrIdx + 1) return false;
            if (el.id && skipIdsRe.test(el.id) && (el.innerText || '').trim().length < 40) return false;
            return true;
        });
        if (contentKids.length === 1 && (contentKids[0].innerText || '').trim().length > 80) {
            mainEl = contentKids[0];
        } else if (contentKids.length >= 1) {
            const synth = document.createElement('div');
            synth.className = 'nova-synthetic-main';
            synth.setAttribute('data-nova-main', '1');
            synth.style.display = 'contents';
            layoutRoot.insertBefore(synth, contentKids[0]);
            contentKids.forEach(c => synth.appendChild(c));
            mainEl = synth;
        }
    }
    if (mainEl) mainEl.setAttribute('data-nova-main', '1');

    // 2. Collect balanced, atomic, browser-matched CSS rules in exact cascade order (CSSOM Level 4: @layer, @container, @scope, Tailwind escaped colons \:)!
    const matchRoot = (!isHome && mainEl) ? mainEl : document;
    const alwaysKeepSelRe = /(?:^|,)\s*(?::root|html|body|\*|::?(?:before|after|selection|backdrop))(?:\b|[\s,:{[.>~+]|$)/i;
    const stripPseudo = (sel) => {
        // CRITICAL: Never strip Tailwind escaped colons like .lg\:tw-flex or .hover\:bg-blue-500!
        // Protect escaped colons (\:) before stripping real pseudo-classes/pseudo-elements.
        let s = sel.replace(/\\:/g, '__NOVA_ECOL__');
        s = s.replace(/::?(?:before|after|placeholder|selection|backdrop|marker|file-selector-button|first-line|first-letter|hover|focus|focus-visible|focus-within|active|visited|target|disabled|enabled|checked|indeterminate|invalid|valid|required|optional|read-only|open|popover-open|autofill|webkit-[a-z0-9-]+|moz-[a-z0-9-]+)(?:\([^)]*\))?/gi, '');
        s = s.replace(/__NOVA_ECOL__/g, '\\:').trim();
        s = s.replace(/\s*[>+~]\s*$/, '').trim();
        return s;
    };
    const selectorMatchesLive = (selText) => {
        if (!selText) return false;
        if (isHome && alwaysKeepSelRe.test(selText)) return true;
        if (isHome && /menu-desktop|megamenu|mega-menu|data-nova-mm|aria-expanded|data-nav/i.test(selText)) return true;
        // On sub-pages, skip header/topbar/footer chrome rules so homepage header cascade stays 100% untouched!
        if (!isHome && /(?:ods-header|menu-desktop|ovhcloud-mainmenu|language-switcher|site-header|site-footer)/i.test(selText)) return false;
        const parts = selText.split(',');
        for (const rawPart of parts) {
            const p = rawPart.trim();
            if (!p) continue;
            const clean = stripPseudo(p);
            if (!clean || clean === '*') return isHome;
            try {
                if (matchRoot.querySelector(clean)) return true;
            } catch (_) {
                return isHome;
            }
        }
        return false;
    };
    const filterRules = (rulesList, baseHref) => {
        const out = [];
        for (const r of Array.from(rulesList || [])) {
            try {
                const cname = (r && r.constructor && r.constructor.name) ? r.constructor.name : '';
                if (r.type === 1) {
                    if (selectorMatchesLive(r.selectorText)) {
                        out.push(rewriteInlineCssUrls(r.cssText, baseHref));
                    }
                } else if (r.type === 5 || r.type === 7 || r.type === 8 || cname === 'CSSLayerStatementRule' || cname === 'CSSPropertyRule') {
                    if (isHome) out.push(rewriteInlineCssUrls(r.cssText, baseHref));
                } else if (r.type === 4 || r.type === 12 || cname === 'CSSLayerBlockRule' || cname === 'CSSContainerRule' || cname === 'CSSScopeRule' || cname === 'CSSStartingStyleRule') {
                    const inner = filterRules(r.cssRules, baseHref);
                    if (inner.length) {
                        let header = '';
                        if (r.type === 4) header = '@media ' + (r.conditionText || (r.media && r.media.mediaText) || 'all');
                        else if (r.type === 12) header = '@supports ' + (r.conditionText || '');
                        else if (cname === 'CSSLayerBlockRule') header = r.name ? ('@layer ' + r.name) : '@layer';
                        else if (cname === 'CSSContainerRule') header = '@container ' + ((r.containerName ? (r.containerName + ' ') : '') + (r.containerQuery || r.conditionText || '')).trim();
                        else if (cname === 'CSSScopeRule') header = '@scope' + (r.start ? (' (' + r.start + ')') : '') + (r.end ? (' to (' + r.end + ')') : '');
                        else if (cname === 'CSSStartingStyleRule') header = '@starting-style';
                        if (header) out.push(header + ' {\n' + inner.join('\n') + '\n}');
                    }
                }
            } catch (_) {}
        }
        return out;
    };

    const cssRules = [];
    const corsSheetUrls = [];
    const allSheets = Array.from(document.styleSheets || []).concat(Array.from(document.adoptedStyleSheets || []));
    for (const sh of allSheets) {
        const baseHref = sh.href || location.href;
        try {
            const rules = sh.cssRules;
            if (rules && rules.length) {
                const kept = filterRules(rules, baseHref);
                for (const k of kept) cssRules.push(k);
            }
        } catch (_) {
            if (sh.href && sh.href.startsWith('http')) corsSheetUrls.push(sh.href);
        }
    }

    // 3. Flatten open Shadow DOMs (Web Components like osds-icon!) into light DOM
    const shadowRules = [];
    let shIdx = 0;
    const flattenShadow = (root) => {
        const hosts = Array.from(root.querySelectorAll('*')).filter(el => el.shadowRoot);
        for (const host of hosts) {
            const sr = host.shadowRoot;
            if (!sr) continue;
            shIdx += 1;
            const shId = 'sh-' + shIdx;
            host.setAttribute('data-nova-sh', shId);
            sr.querySelectorAll('style').forEach(st => {
                let txt = (st.textContent || '').trim();
                if (!txt) return;
                txt = txt.replace(/:host\(([^)]+)\)/g, '[data-nova-sh="' + shId + '"]$1');
                txt = txt.replace(/:host\b/g, '[data-nova-sh="' + shId + '"]');
                shadowRules.push(rewriteInlineCssUrls(txt, location.href));
            });
            const frag = document.createElement('span');
            frag.className = 'nova-sh-inner';
            frag.style.display = 'contents';
            let hasContent = false;
            Array.from(sr.childNodes).forEach(ch => {
                if (ch.nodeType === 1) {
                    const tag = ch.tagName.toLowerCase();
                    if (tag === 'style' || tag === 'script' || tag === 'slot') return;
                    frag.appendChild(ch.cloneNode(true));
                    hasContent = true;
                } else if (ch.nodeType === 3 && (ch.textContent || '').trim()) {
                    frag.appendChild(ch.cloneNode(true));
                    hasContent = true;
                }
            });
            if (hasContent && !host.querySelector('.nova-sh-inner')) {
                host.appendChild(frag);
            }
        }
    };
    try { flattenShadow(isHome ? document : (mainEl || document)); } catch (_) {}

    // 4. Ensure scroll-reveal / lazy elements aren't stuck at opacity:0
    document.querySelectorAll('[data-aos], .aos-init, .wow').forEach(el => {
        el.style.opacity = '1';
        el.style.transform = 'none';
    });

    // 5. Collect prioritized internal links in EXACT visual / DOM order!
    const origin = location.origin;
    const navLinks = [];
    const seenHref = new Set();
    let orderIdx = 0;
    const pushLink = (a, prio) => {
        const raw = a.getAttribute('href') || '';
        if (!raw || raw.startsWith('#') || raw.startsWith('mailto:') || raw.startsWith('tel:') || raw.startsWith('javascript:')) return;
        let full = '';
        try { full = new URL(raw, location.href).href.split('#')[0].split('?')[0]; } catch (_) { return; }
        if (!full.startsWith(origin)) return;
        const norm = full.replace(/\/+$/, '').toLowerCase();
        if (seenHref.has(norm)) return;
        seenHref.add(norm);
        const txt = (a.innerText || a.textContent || a.getAttribute('aria-label') || a.getAttribute('title') || '').replace(/\s+/g, ' ').trim().slice(0, 64);
        navLinks.push({href: full, text: txt, prio, order: orderIdx++});
    };

    if (isHome) {
        Array.from(document.querySelectorAll('nav a, header nav a, [class*="menu-desktop__tab"], [role="menubar"] a')).forEach(a => {
            const cs = getComputedStyle(a);
            const r = a.getBoundingClientRect();
            if (cs.visibility !== 'hidden' && cs.display !== 'none' && r.y >= 16 && r.y <= 195 && r.width >= 20 && r.height >= 14) {
                pushLink(a, 1);
            }
        });
        Array.from(document.querySelectorAll('header a')).forEach(a => {
            const cs = getComputedStyle(a);
            const r = a.getBoundingClientRect();
            if (cs.visibility !== 'hidden' && cs.display !== 'none' && r.y >= 0 && r.y <= 70 && r.width >= 20 && r.height >= 14) {
                pushLink(a, 2);
            }
        });
        const panels = Array.from(document.querySelectorAll('[data-nova-mm-panel]')).sort((a, b) => {
            const idA = a.getAttribute('data-nova-mm-panel');
            const idB = b.getAttribute('data-nova-mm-panel');
            const tA = document.querySelector('[data-nova-mm-trigger="' + idA + '"]');
            const tB = document.querySelector('[data-nova-mm-trigger="' + idB + '"]');
            const yA = tA ? tA.getBoundingClientRect().y : 0;
            const yB = tB ? tB.getBoundingClientRect().y : 0;
            const utilA = yA < 48 ? 1 : 0;
            const utilB = yB < 48 ? 1 : 0;
            return utilA - utilB;
        });
        for (let round = 0; round < 3; round++) {
            for (const pnl of panels) {
                const links = Array.from(pnl.querySelectorAll('a[href]')).filter(a => {
                    const h = a.getAttribute('href') || '';
                    const t = (a.innerText || a.textContent || '').trim();
                    return h && !h.startsWith('#') && !h.startsWith('tel:') && !h.startsWith('mailto:') && t.length >= 3;
                });
                if (links[round]) pushLink(links[round], 3);
            }
        }
        Array.from(document.querySelectorAll('nav a[href], header a[href]')).forEach(a => {
            const h = (a.getAttribute('href') || '').trim();
            if (h && !h.startsWith('#') && !h.startsWith('tel:') && !h.startsWith('mailto:')) {
                pushLink(a, 3.5);
            }
        });
        document.querySelectorAll('[data-nova-main="1"] a[href], main a[href]').forEach(a => pushLink(a, 4));
    }

    // 5.5 Capture real playing frame of live <video> elements via offscreen <canvas> (fixes 1x1 stub posters like IONOS!)
    const liveVideoPosters = new Map();
    let vidSeq = 0;
    let vidPosterBudget = 240000;
    Array.from(document.querySelectorAll('video')).forEach(v => {
        try {
            if (vidPosterBudget <= 0 || v.readyState < 2 || !v.videoWidth || !v.videoHeight) return;
            const r = v.getBoundingClientRect();
            if (r.width < 120 || r.height < 80) return;
            const scale = Math.min(1, 960 / v.videoWidth);
            const cw = Math.max(16, Math.round(v.videoWidth * scale));
            const ch = Math.max(16, Math.round(v.videoHeight * scale));
            const cv = document.createElement('canvas');
            cv.width = cw;
            cv.height = ch;
            const ctx2 = cv.getContext('2d');
            if (!ctx2) return;
            ctx2.drawImage(v, 0, 0, cw, ch);
            const dataUrl = cv.toDataURL('image/jpeg', 0.78);
            if (dataUrl && dataUrl.startsWith('data:image/jpeg;base64,') && dataUrl.length < 140000 && dataUrl.length <= vidPosterBudget) {
                const vidKey = 'nv-' + (++vidSeq);
                v.setAttribute('data-nova-vid-key', vidKey);
                liveVideoPosters.set(vidKey, dataUrl);
                vidPosterBudget -= dataUrl.length;
            }
        } catch (_) {}
    });

    // 5.6 Capture live <canvas> frames (WebGL/WebGL2 gradients, globes, charts) with alpha via WebP/PNG!
    const liveCanvasImgs = new Map();
    let cvSeq = 0;
    let cvImgBudget = 360000;
    Array.from(document.querySelectorAll('canvas')).forEach(cv => {
        try {
            if (cvImgBudget <= 0 || !cv.width || !cv.height) return;
            const r = cv.getBoundingClientRect();
            if (r.width < 100 || r.height < 60 || r.top > 4500) return;
            // Quick 16x16 non-blank probe
            const probe = document.createElement('canvas');
            probe.width = 16; probe.height = 16;
            const pctx = probe.getContext('2d');
            if (!pctx) return;
            pctx.drawImage(cv, 0, 0, 16, 16);
            const pd = pctx.getImageData(0, 0, 16, 16).data;
            let nonEmpty = 0;
            for (let i = 3; i < pd.length; i += 4) { if (pd[i] > 12) nonEmpty++; }
            if (nonEmpty < 4) return;
            const scale = Math.min(1, 1024 / Math.max(cv.width, r.width));
            const outW = Math.max(32, Math.round(cv.width * scale));
            const outH = Math.max(32, Math.round(cv.height * scale));
            const tmp = document.createElement('canvas');
            tmp.width = outW; tmp.height = outH;
            const tctx = tmp.getContext('2d');
            if (!tctx) return;
            tctx.drawImage(cv, 0, 0, outW, outH);
            let dataUrl = tmp.toDataURL('image/webp', 0.82);
            if (!dataUrl || !dataUrl.startsWith('data:image/webp')) dataUrl = tmp.toDataURL('image/png');
            if (dataUrl && dataUrl.length < 180000 && dataUrl.length <= cvImgBudget) {
                const ck = 'ncv-' + (++cvSeq);
                cv.setAttribute('data-nova-cv-key', ck);
                liveCanvasImgs.set(ck, dataUrl);
                cvImgBudget -= dataUrl.length;
            }
        } catch (_) {}
    });

    // 6. Clone body cleanly for serialization (strip ALL <script>, <noscript>, <template>, <style>, <link>!)
    const bodyClone = document.body.cloneNode(true);
    document.querySelectorAll('[data-nova-vid-key]').forEach(v => v.removeAttribute('data-nova-vid-key'));
    document.querySelectorAll('[data-nova-cv-key]').forEach(c => c.removeAttribute('data-nova-cv-key'));
    // Reset mid-transition horizontal carousel transforms so Slide 1 is always cleanly centered!
    bodyClone.querySelectorAll('[class*="swiper-wrapper" i], [class*="splide__list" i], [class*="slick-track" i], [class*="carousel" i] [style*="translate"], [class*="slider" i] [style*="translate"], [class*="glide__slides" i]').forEach(tr => {
        if (tr.style && /translate/i.test(tr.style.transform || '')) {
            tr.style.transform = 'translate3d(0px, 0px, 0px)';
            tr.style.transitionDuration = '0ms';
        }
    });
    // Auto-deduplicate duplicate HTML id attributes from enterprise CMS markup (e.g. Drupal mobile/desktop menus)
    const seenIds = new Set();
    let dupIdSeq = 0;
    bodyClone.querySelectorAll('[id]').forEach(el => {
        const idv = (el.getAttribute('id') || '').trim();
        if (!idv) return;
        if (seenIds.has(idv)) {
            dupIdSeq += 1;
            el.setAttribute('id', idv + '-nova-' + dupIdSeq);
        } else {
            seenIds.add(idv);
        }
    });
    bodyClone.querySelectorAll('script, noscript, template, style, link').forEach(e => e.remove());
    bodyClone.querySelectorAll('iframe').forEach(fr => {
        const src = (fr.getAttribute('src') || fr.getAttribute('data-src') || '').toLowerCase();
        if (!src || /googletagmanager|doubleclick|facebook|hotjar|intercom|crisp|drift|hubspot|onetrust|didomi|privacy|consent|recaptcha|hcaptcha|turnstile|ads\.|analytics/.test(src)) {
            fr.remove();
        }
    });

    // 7. Absolutize images, sources, posters, inline style url(), remove empty broken <img>, inline SVG sprites
    const spriteRefs = [];
    const seenSpriteKey = new Map();
    let symCounter = spriteStartIdx;

    // Remove tracking beacons, ad-block checkers & dead SSR framework serialization props
    bodyClone.querySelectorAll('[id^="batBeacon"], #adBlockerCheck, [id^="hs-web-interactives"], [id^="_hj"]').forEach(el => el.remove());
    bodyClone.querySelectorAll('astro-island').forEach(el => {
        ['props', 'opts', 'component-url', 'renderer-url', 'ssr', 'client'].forEach(a => el.removeAttribute(a));
    });
    bodyClone.querySelectorAll('[data-props], [data-page], [data-initial-state]').forEach(el => {
        ['data-props', 'data-page', 'data-initial-state'].forEach(a => {
            const v = el.getAttribute(a);
            if (v && v.length > 4000) el.removeAttribute(a);
        });
    });

    const trackerImgRe = /(?:bat\.bing\.com|doubleclick\.net|facebook\.com\/tr|google-analytics\.com|googletagmanager\.com|ads\.linkedin|analytics\.twitter|hotjar|clarity\.ms)/i;
    bodyClone.querySelectorAll('img').forEach(img => {
        const dsrc = img.getAttribute('data-src') || img.getAttribute('data-lazy-src') || img.getAttribute('data-original') || '';
        let src = (img.getAttribute('src') || '').trim();
        if (dsrc && (!src || src.startsWith('data:image/gif') || src.startsWith('data:image/svg+xml;base64,PHN2Zy'))) {
            src = dsrc.trim();
        }
        if (src && (trackerImgRe.test(src) || (img.getAttribute('width') === '0' && img.getAttribute('height') === '0'))) {
            img.remove();
            return;
        }
        if (!src) {
            img.removeAttribute('src');
            img.style.display = 'none';
        } else {
            img.setAttribute('src', abs(src, location.href));
        }
        if (img.getAttribute('srcset')) img.setAttribute('srcset', rewriteSrcset(img.getAttribute('srcset')));
        if (img.getAttribute('data-srcset')) {
            img.setAttribute('srcset', rewriteSrcset(img.getAttribute('data-srcset')));
            img.removeAttribute('data-srcset');
        }
        img.removeAttribute('loading');
        img.removeAttribute('decoding');
        img.removeAttribute('crossorigin');
        img.setAttribute('referrerpolicy', 'no-referrer');
    });
    bodyClone.querySelectorAll('source').forEach(srcEl => {
        if (srcEl.getAttribute('srcset')) srcEl.setAttribute('srcset', rewriteSrcset(srcEl.getAttribute('srcset')));
        if (srcEl.getAttribute('data-srcset')) {
            srcEl.setAttribute('srcset', rewriteSrcset(srcEl.getAttribute('data-srcset')));
            srcEl.removeAttribute('data-srcset');
        }
        const ssrc = srcEl.getAttribute('src') || srcEl.getAttribute('data-src') || '';
        if (ssrc) srcEl.setAttribute('src', abs(ssrc, location.href));
    });
    bodyClone.querySelectorAll('video').forEach(v => {
        const vsrc = (v.getAttribute('src') || v.getAttribute('data-src') || '').trim();
        if (vsrc) v.setAttribute('src', abs(vsrc, location.href));
        const vk = v.getAttribute('data-nova-vid-key');
        if (vk && liveVideoPosters.has(vk)) {
            v.setAttribute('poster', liveVideoPosters.get(vk));
            v.removeAttribute('data-nova-vid-key');
        } else {
            const vpost = (v.getAttribute('poster') || v.getAttribute('data-poster') || '').trim();
            if (vpost) v.setAttribute('poster', abs(vpost, location.href));
        }
        v.removeAttribute('crossorigin');
    });
    bodyClone.querySelectorAll('audio').forEach(a => {
        const asrc = (a.getAttribute('src') || a.getAttribute('data-src') || '').trim();
        if (asrc) a.setAttribute('src', abs(asrc, location.href));
        a.removeAttribute('crossorigin');
    });
    bodyClone.querySelectorAll('track[src], embed[src]').forEach(el => {
        const s = (el.getAttribute('src') || '').trim();
        if (s) el.setAttribute('src', abs(s, location.href));
    });
    bodyClone.querySelectorAll('object[data]').forEach(el => {
        const d = (el.getAttribute('data') || '').trim();
        if (d) el.setAttribute('data', abs(d, location.href));
    });
    bodyClone.querySelectorAll('canvas[data-nova-cv-key]').forEach(c => {
        const ck = c.getAttribute('data-nova-cv-key');
        c.removeAttribute('data-nova-cv-key');
        if (ck && liveCanvasImgs.has(ck)) {
            const prevSty = (c.getAttribute('style') || '').trim();
            const bg = 'background-image:url("' + liveCanvasImgs.get(ck) + '");background-size:100% 100%;background-repeat:no-repeat;';
            c.setAttribute('style', prevSty ? (prevSty.replace(/;?$/, ';') + bg) : bg);
        }
    });
    bodyClone.querySelectorAll('image').forEach(im => {
        const h = im.getAttribute('href') || im.getAttribute('xlink:href');
        if (h) im.setAttribute('href', abs(h, location.href));
    });
    bodyClone.querySelectorAll('[style*="url("]').forEach(el => {
        el.setAttribute('style', rewriteInlineCssUrls(el.getAttribute('style') || '', location.href));
    });
    bodyClone.querySelectorAll('use').forEach(u => {
        const raw = u.getAttribute('href') || u.getAttribute('xlink:href') || '';
        if (!raw || raw.startsWith('#')) return;
        const full = abs(raw, location.href);
        if (!full.startsWith('http')) return;
        const hashIdx = full.indexOf('#');
        const baseUrl = hashIdx >= 0 ? full.slice(0, hashIdx) : full;
        const frag = hashIdx >= 0 ? full.slice(hashIdx + 1) : '';
        const key = baseUrl + '#' + frag;
        let symId = seenSpriteKey.get(key);
        if (!symId) {
            symCounter += 1;
            symId = 'nova-sym-' + symCounter;
            seenSpriteKey.set(key, symId);
            spriteRefs.push({url: baseUrl, frag, symId});
        }
        u.setAttribute('href', '#' + symId);
        if (u.hasAttribute('xlink:href')) u.setAttribute('xlink:href', '#' + symId);
    });
    bodyClone.querySelectorAll('a[href]').forEach(a => {
        const raw = (a.getAttribute('href') || '').trim();
        if (!raw || raw.startsWith('#') || raw.startsWith('mailto:') || raw.startsWith('tel:') || raw.startsWith('javascript:')) return;
        a.setAttribute('href', abs(raw, location.href));
    });

    const clonedMain = bodyClone.querySelector('[data-nova-main="1"]');
    const mainHtml = clonedMain ? clonedMain.innerHTML : '';
    const fullBodyHtml = bodyClone.innerHTML;

    return {
        title: document.title || '',
        lang: document.documentElement ? (document.documentElement.getAttribute('lang') || 'fr') : 'fr',
        htmlClass: document.documentElement ? (document.documentElement.className || '') : '',
        bodyClass: document.body ? (document.body.className || '') : '',
        bodyStyle: document.body ? (document.body.getAttribute('style') || '') : '',
        origin: location.origin,
        pathname: location.pathname || '/',
        hasMainSlot: Boolean(clonedMain),
        mainHtml,
        bodyHtml: isHome ? fullBodyHtml : '',
        cssRules: cssRules.concat(shadowRules),
        corsSheetUrls,
        spriteRefs,
        navLinks: isHome ? navLinks : [],
    };
}"""


def _record_mega_menus_live(page: Any) -> list[dict[str, Any]]:
    """Hover (and safely click <button>/non-navigating triggers) on top-level nav items to record exact mega-menu DOM diffs."""
    triggers = page.evaluate(r"""() => {
        const out = [];
        const seen = new Set();
        const cands = Array.from(document.querySelectorAll('nav a, nav button, header a, header button, [role="menubar"] a, [role="menubar"] button, [class*="menu-desktop"] a, [class*="menu-desktop"] button'));
        for (const el of cands) {
            const cs = getComputedStyle(el);
            if (cs.visibility === 'hidden' || cs.display === 'none') continue;
            const r = el.getBoundingClientRect();
            const txt = (el.innerText || '').replace(/\s+/g, ' ').trim();
            if (!txt || txt.length < 2 || txt.length > 52) continue;
            if (r.y < 14 || r.y > 195 || r.width < 24 || r.height < 14) continue;
            if (seen.has(txt)) continue;
            seen.add(txt);
            const tag = el.tagName.toLowerCase();
            const href = (el.getAttribute('href') || '').trim();
            const safeClick = (tag === 'button' || el.getAttribute('role') === 'button' || !href || href === '#' || href.startsWith('javascript:'));
            const idx = out.length;
            el.setAttribute('data-nova-mm-cand', String(idx));
            out.push({idx, text: txt, x: r.left + r.width / 2, y: r.top + r.height / 2, safeClick});
            if (out.length >= 15) break;
        }
        return out;
    }""")
    if not triggers:
        return []

    recorded: list[dict[str, Any]] = []
    try:
        page.mouse.move(4, 4)
        page.wait_for_timeout(180)
    except Exception:
        pass

    panel_query = 'nav section, nav div, nav ul, header section, header div, header nav, header ul, [class*="menu" i], [class*="panel" i], [class*="dropdown" i], [role="menu"], body > div, body > section'

    for t in triggers:
        idx = t["idx"]
        page.evaluate(r"""(args) => {
            window.__novaMmSnap = [];
            const els = Array.from(document.querySelectorAll(args.q));
            let k = 0;
            for (const el of els) {
                if (!el.getAttribute('data-nova-mm-uid')) el.setAttribute('data-nova-mm-uid', 'u' + (++k));
                const cs = getComputedStyle(el);
                const r = el.getBoundingClientRect();
                const vis = cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05 && r.width > 220 && r.height > 80;
                window.__novaMmSnap.push({
                    uid: el.getAttribute('data-nova-mm-uid'),
                    vis,
                    cls: Array.from(el.classList || []),
                });
            }
            const trg = document.querySelector('[data-nova-mm-cand="' + args.idx + '"]');
            window.__novaTrgSnap = trg ? {
                cls: Array.from(trg.classList || []),
                pCls: trg.parentElement ? Array.from(trg.parentElement.classList || []) : [],
            } : null;
        }""", {"q": panel_query, "idx": idx})

        def _detect_panel_diff(trigger_mode: str):
            return page.evaluate(r"""(args) => {
            const snapMap = new Map((window.__novaMmSnap || []).map(x => [x.uid, x]));
            const newlyVisible = [];
            const els = Array.from(document.querySelectorAll(args.q));
            for (const el of els) {
                const cs = getComputedStyle(el);
                const r = el.getBoundingClientRect();
                const vis = cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05 && r.width > 220 && r.height > 80 && r.height < 890;
                if (!vis) continue;
                const uid = el.getAttribute('data-nova-mm-uid');
                const prev = uid ? snapMap.get(uid) : null;
                if (!prev || !prev.vis) {
                    const curCls = Array.from(el.classList || []);
                    const prevCls = prev ? prev.cls : [];
                    const removed = prevCls.filter(c => !curCls.includes(c));
                    const added = curCls.filter(c => !prevCls.includes(c));
                    const textLen = (el.innerText || '').trim().length;
                    if (textLen >= 20) {
                        newlyVisible.push({
                            el, uid, isNew: !prev, removed, added,
                            area: r.width * r.height,
                            hasDiff: removed.length > 0 || added.length > 0 || !prev,
                            textLen,
                        });
                    }
                }
            }
            if (!newlyVisible.length) return null;
            const withDiff = newlyVisible.filter(x => x.hasDiff);
            const pool = withDiff.length ? withDiff : newlyVisible;
            const topPool = pool.filter(cand => !pool.some(other => other.el !== cand.el && other.el.contains(cand.el)));
            topPool.sort((a, b) => b.area - a.area);
            const best = topPool[0];
            const trg = document.querySelector('[data-nova-mm-cand="' + args.idx + '"]');
            if (!trg || !best) return null;
            trg.setAttribute('data-nova-mm-trigger', String(args.idx));
            best.el.setAttribute('data-nova-mm-panel', String(args.idx));
            const trgNow = Array.from(trg.classList || []);
            const trgPrev = (window.__novaTrgSnap && window.__novaTrgSnap.cls) || [];
            const pNow = trg.parentElement ? Array.from(trg.parentElement.classList || []) : [];
            const pPrev = (window.__novaTrgSnap && window.__novaTrgSnap.pCls) || [];
            // Always snapshot the open panel HTML (pruning display:none sibling menus inside shared flyout wrappers
            // like IONOS/Stripe/Radix so a 450KB container shrinks to ~18KB per active menu!)
            let portalHtml = '';
            try {
                const pClone = best.el.cloneNode(true);
                const liveAll = Array.from(best.el.querySelectorAll('*'));
                const cloneAll = Array.from(pClone.querySelectorAll('*'));
                for (let k = liveAll.length - 1; k >= 0; k--) {
                    const lv = liveAll[k];
                    const cv = cloneAll[k];
                    if (!lv || !cv || !cv.parentNode) continue;
                    const lcs = getComputedStyle(lv);
                    if (lcs.display === 'none' && (lv.innerHTML || '').length > 400) {
                        cv.remove();
                    }
                }
                const cleanOuter = pClone.outerHTML || '';
                if (cleanOuter.length <= 185000) portalHtml = cleanOuter;
            } catch (_) {
                const rawOuter = best.el.outerHTML || '';
                if (rawOuter.length <= 185000) portalHtml = rawOuter;
            }
            if (best.isNew) {
                best.el.setAttribute('data-nova-mm-portal', '1');
            }
            return {
                id: String(args.idx),
                panelUid: best.uid || '',
                triggerText: (trg.innerText || '').trim().slice(0, 52),
                panelRemoved: best.removed,
                panelAdded: best.added,
                triggerAdded: trgNow.filter(c => !trgPrev.includes(c)),
                triggerRemoved: trgPrev.filter(c => !trgNow.includes(c)),
                parentAdded: pNow.filter(c => !pPrev.includes(c)),
                parentRemoved: pPrev.filter(c => !pNow.includes(c)),
                isPortal: best.isNew,
                portalHtml,
                triggerMode: args.mode,
            };
        }""", {"q": panel_query, "idx": idx, "mode": trigger_mode})

        hit = None
        used_click = False
        try:
            page.mouse.move(t["x"], t["y"])
            page.wait_for_timeout(240)
            hit = _detect_panel_diff("hover")
        except Exception:
            hit = None

        if not hit and t.get("safeClick"):
            try:
                page.mouse.click(t["x"], t["y"])
                page.wait_for_timeout(280)
                hit = _detect_panel_diff("click")
                used_click = True
            except Exception:
                hit = None

        try:
            if used_click:
                page.keyboard.press("Escape")
                page.wait_for_timeout(120)
                still_open = page.evaluate("""(idx) => {
                    const p = document.querySelector('[data-nova-mm-panel="' + idx + '"]');
                    if (!p) return false;
                    const cs = getComputedStyle(p); const r = p.getBoundingClientRect();
                    return cs.display !== 'none' && cs.visibility !== 'hidden' && r.width > 120 && r.height > 60;
                }""", idx)
                if still_open:
                    page.mouse.click(t["x"], t["y"])
                    page.wait_for_timeout(140)
            page.mouse.move(4, 4)
            page.wait_for_timeout(120)
        except Exception:
            pass

        if hit:
            recorded.append(hit)

    # Detect shared flyout containers (multiple triggers mapped to the SAME DOM uid, e.g. IONOS <ionos-nav>)
    # or unmounted portals, and materialize an independent hidden panel clone for each trigger!
    uid_counts: dict[str, int] = {}
    for h in recorded:
        u = h.get("panelUid") or ""
        if u:
            uid_counts[u] = uid_counts.get(u, 0) + 1

    for h in recorded:
        u = h.get("panelUid") or ""
        is_shared = bool(u and uid_counts.get(u, 0) > 1)
        if (h.get("isPortal") or is_shared) and h.get("portalHtml"):
            h["isPortal"] = True
            h["panelRemoved"] = []
            h["panelAdded"] = []
            page.evaluate(r"""(info) => {
                const orig = info.uid ? document.querySelector('[data-nova-mm-uid="' + info.uid + '"]') : null;
                if (orig && orig.getAttribute('data-nova-mm-panel')) {
                    orig.removeAttribute('data-nova-mm-panel');
                }
                if (!document.querySelector('[data-nova-mm-panel="' + info.id + '"][data-nova-mm-portal="1"]')) {
                    const host = (orig && orig.parentElement) || document.querySelector('nav, header') || document.body;
                    const wrap = document.createElement('div');
                    wrap.innerHTML = info.portalHtml;
                    const node = wrap.firstElementChild;
                    if (node) {
                        node.setAttribute('data-nova-mm-panel', info.id);
                        node.setAttribute('data-nova-mm-portal', '1');
                        node.removeAttribute('data-nova-mm-uid');
                        node.hidden = true;
                        host.appendChild(node);
                    }
                }
            }""", {"id": h["id"], "uid": u, "portalHtml": h["portalHtml"]})
        h.pop("portalHtml", None)
        h.pop("panelUid", None)

    try:
        page.keyboard.press("Escape")
        page.mouse.click(4, 4)
        page.mouse.move(4, 4)
        page.wait_for_timeout(320)
        # Also clear leftover Bootstrap/generic dropdown open classes on nav items before snapshot
        page.evaluate("""() => {
            document.querySelectorAll('header .open, nav .open, header .show, nav .show').forEach(el => {
                if (el.querySelector('.dropdown-menu, ul')) el.classList.remove('open', 'show');
            });
            document.querySelectorAll('header .dropdown-menu.show, nav .dropdown-menu.show').forEach(el => el.classList.remove('show'));
        }""")
    except Exception:
        pass
    page.evaluate(r"""() => {
        document.querySelectorAll('[data-nova-mm-cand]').forEach(e => e.removeAttribute('data-nova-mm-cand'));
        document.querySelectorAll('[data-nova-mm-uid]').forEach(e => e.removeAttribute('data-nova-mm-uid'));
        delete window.__novaMmSnap;
        delete window.__novaTrgSnap;
    }""")
    return recorded


def _merge_atomic_css_rules(
    rules: list[str],
    raw_cors_sheets: list[str],
    *,
    exclude_hashes: set[str] | None = None,
    max_chars: int = 1_200_000,
) -> tuple[str, set[str]]:
    """Merge complete balanced CSS rules while tracking hashes (NEVER splits mid-block or drops '}')."""
    seen: set[str] = set(exclude_hashes or set())
    out: list[str] = []
    total = 0
    for r in rules:
        s = (r or "").strip()
        if not s:
            continue
        h = hashlib.md5(s.encode("utf-8", errors="ignore")).hexdigest()
        if h in seen:
            continue
        seen.add(h)
        if total + len(s) + 1 > max_chars:
            continue
        out.append(s)
        total += len(s) + 1
    for sheet in raw_cors_sheets:
        s = (sheet or "").strip()
        if s and total + len(s) + 2 <= max_chars:
            out.append(s)
            total += len(s) + 2
    return "\n".join(out), seen




_FONT_FACE_BLOCK_RE = re.compile(r"@font-face\s*\{[^}]*\}", re.I)
_CSS_URL_RE = re.compile(r"""url\(\s*(?:"([^"]+)"|'([^']+)'|([^'"\)\s]+))\s*\)""", re.I)
_FONT_MIME_MAP = {
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".ttf": "font/ttf",
    ".otf": "font/otf",
}


def _guess_font_mime(url: str, ct: str = "") -> str:
    low_u = url.split("?", 1)[0].split("#", 1)[0].lower()
    for ext, mime in _FONT_MIME_MAP.items():
        if low_u.endswith(ext):
            return mime
    low_ct = (ct or "").lower()
    if "woff2" in low_ct:
        return "font/woff2"
    if "woff" in low_ct:
        return "font/woff"
    if "ttf" in low_ct or "truetype" in low_ct:
        return "font/ttf"
    if "otf" in low_ct or "opentype" in low_ct:
        return "font/otf"
    return "font/woff2"


def _inline_non_cors_fonts(
    css_text: str,
    *,
    cache: dict[str, str | None] | None = None,
    max_single_bytes: int = 185_000,
    max_total_bytes: int = 720_000,
) -> tuple[str, int]:
    """Probe @font-face HTTPS URLs; keep ACAO:* fonts remote, base64-inline non-CORS fonts, drop dead non-CORS refs."""
    if not css_text or "@font-face" not in css_text.lower():
        return css_text, 0
    if cache is None:
        cache = {}

    cand_urls: list[str] = []
    seen_u: set[str] = set()
    for blk_m in _FONT_FACE_BLOCK_RE.finditer(css_text):
        for um in _CSS_URL_RE.finditer(blk_m.group(0)):
            u = (um.group(1) or um.group(2) or um.group(3) or "").strip()
            if u.startswith("https://") and u not in seen_u and u not in cache:
                seen_u.add(u)
                cand_urls.append(u)

    cand_urls.sort(key=lambda u: (0 if ".woff2" in u.lower() else (1 if ".woff" in u.lower() else 2)))
    probed: dict[str, tuple[str, bytes, str]] = {}

    def _probe_one(u: str) -> tuple[str, str, bytes, str]:
        ok_pub, _ = browser_qa._is_safe_public_url(u)
        if not ok_pub:
            return u, "drop", b"", ""
        try:
            with httpx.Client(
                timeout=4.5,
                follow_redirects=True,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                    "Origin": "https://nova-preview.invalid",
                },
            ) as cli:
                r = cli.get(u)
            if r.status_code != 200 or not r.content:
                return u, "drop", b"", ""
            acao = (r.headers.get("access-control-allow-origin") or "").strip()
            if acao == "*":
                return u, "keep", b"", ""
            ct = (r.headers.get("content-type") or "").lower()
            head = r.content[:64].lstrip().lower()
            if "text/html" in ct or head.startswith((b"<!doctype", b"<html", b"<head")):
                return u, "drop", b"", ""
            if len(r.content) <= max_single_bytes:
                return u, "inline", r.content, _guess_font_mime(u, ct)
            return u, "drop", b"", ""
        except Exception:
            return u, "drop", b"", ""

    if cand_urls:
        with ThreadPoolExecutor(max_workers=min(6, len(cand_urls))) as pool:
            for u, action, raw, mime in pool.map(_probe_one, cand_urls[:28]):
                probed[u] = (action, raw, mime)

    total_inlined = 0
    inlined_count = 0
    for u in cand_urls[:28]:
        action, raw, mime = probed.get(u, ("drop", b"", ""))
        if action == "keep":
            cache[u] = u
        elif action == "inline" and (total_inlined + len(raw) <= max_total_bytes):
            b64 = base64.b64encode(raw).decode("ascii")
            cache[u] = f"data:{mime};base64,{b64}"
            total_inlined += len(raw)
            inlined_count += 1
        else:
            cache[u] = None

    def _rewrite_block(blk_m: re.Match) -> str:
        blk = blk_m.group(0)
        dropped_any = False

        def _rep_url(um: re.Match) -> str:
            nonlocal dropped_any
            u = (um.group(1) or um.group(2) or um.group(3) or "").strip()
            if not u.startswith("https://"):
                return um.group(0)
            mapped = cache.get(u, u)
            if mapped is None:
                dropped_any = True
                return "__NOVA_DROP_FONT_URL__"
            return f'url("{mapped}")'

        rewritten = _CSS_URL_RE.sub(_rep_url, blk)
        if dropped_any:
            rewritten = re.sub(r'__NOVA_DROP_FONT_URL__(?:\s*format\([^)]*\))?\s*,?', '', rewritten)
            rewritten = re.sub(r',\s*(?=;|\})', '', rewritten)
            rewritten = re.sub(r'src\s*:\s*;', '', rewritten, flags=re.I)
            if "url(" not in rewritten.lower() and "local(" not in rewritten.lower():
                return ""
        return rewritten

    out_css = _FONT_FACE_BLOCK_RE.sub(_rewrite_block, css_text)
    return out_css, inlined_count


def _trim_subpage_main_html(html: str, max_chars: int = 145_000) -> str:
    """Compact whitespace and comments from sub-page mainHtml so pages-data.js stays fast & lean."""
    s = re.sub(r"<!--[\s\S]*?-->", "", html or "")
    s = re.sub(r"\s{2,}", " ", s).strip()
    if len(s) > max_chars:
        cut = s.rfind("</section>", 0, max_chars)
        if cut < max_chars // 2:
            cut = s.rfind("</div>", 0, max_chars)
        if cut > 1000:
            s = s[:cut + 10]
    return s


_MIRROR_HELPER_CSS = """
/* === Nova v5.0 Mirror Runtime Polish === */
[data-nova-mm-panel][data-nova-mm-open="1"] {
  visibility: visible !important;
  opacity: 1 !important;
  pointer-events: auto !important;
  z-index: 9990 !important;
}
[data-nova-mm-panel][data-nova-mm-portal="1"][hidden] {
  display: none !important;
}
.nova-toast {
  position: fixed;
  right: 20px;
  bottom: 20px;
  z-index: 2147483000;
  max-width: 420px;
  background: #000e9c;
  color: #ffffff;
  border: 1px solid rgba(255,255,255,0.22);
  border-radius: 10px;
  padding: 12px 16px;
  font: 500 14px/1.45 system-ui, -apple-system, sans-serif;
  box-shadow: 0 12px 32px rgba(0, 14, 156, 0.35);
  transition: opacity 0.2s ease, transform 0.2s ease;
}
.nova-search-modal {
  position: fixed;
  inset: 0;
  z-index: 2147483500;
  background: rgba(5, 12, 48, 0.62);
  display: flex;
  align-items: flex-start;
  justify-content: center;
  padding: 72px 16px 24px;
  font-family: system-ui, -apple-system, sans-serif;
}
.nova-search-modal[hidden] { display: none !important; }
.nova-search-card {
  width: 100%;
  max-width: 640px;
  background: #ffffff;
  color: #0f172a;
  border-radius: 14px;
  box-shadow: 0 24px 64px rgba(0, 0, 0, 0.35);
  overflow: hidden;
}
.nova-search-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 16px 20px;
  background: #000e9c;
  color: #ffffff;
  font-weight: 700;
  font-size: 16px;
}
.nova-search-close {
  background: rgba(255,255,255,0.16);
  border: 0;
  color: #ffffff;
  border-radius: 8px;
  padding: 6px 12px;
  cursor: pointer;
  font-weight: 600;
}
.nova-search-body {
  padding: 18px 20px;
  max-height: 68vh;
  overflow-y: auto;
}
.nova-search-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 10px 12px;
  border: 1px solid #e2e8f0;
  border-radius: 10px;
  margin-bottom: 8px;
}
.nova-search-row a {
  color: #0050d7;
  font-weight: 600;
  text-decoration: none;
}
.nova-badge-ok {
  background: #dcfce7;
  color: #166534;
  padding: 3px 10px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 700;
}
"""


_MIRROR_APP_JS = r"""/* Nova v5.0 — Universal Pixel-Identical Site Mirror Runtime (zero innerHTML, CSP-safe) */
(() => {
  "use strict";

  const ORIGIN = String(window.__NOVA_ORIGIN__ || "");
  const HOME_PATH = String(window.__NOVA_HOME_PATH__ || "/");
  const PAGES = window.__NOVA_PAGES__ || {};
  const MEGAMENUS = Array.isArray(window.__NOVA_MEGAMENUS__) ? window.__NOVA_MEGAMENUS__ : [];

  const mainEl = document.querySelector('[data-nova-main="1"]') || document.querySelector("main");
  const homeTitle = document.title || "";
  const homeNodes = mainEl ? Array.from(mainEl.childNodes).map((n) => n.cloneNode(true)) : [];

  function setSubpageCss(cssText) {
    let st = document.getElementById("nova-subpage-css");
    if (!st) {
      st = document.createElement("style");
      st.id = "nova-subpage-css";
      document.head.appendChild(st);
    }
    st.textContent = cssText || "";
  }

  function normPath(raw) {
    let s = String(raw || "").trim();
    if (!s) return HOME_PATH;
    if (s.startsWith("#")) s = s.slice(1);
    try {
      if (s.startsWith("http://") || s.startsWith("https://")) {
        const u = new URL(s);
        if (ORIGIN && u.origin !== ORIGIN) return "";
        s = u.pathname || "/";
      }
    } catch (_) {
      return "";
    }
    s = s.split("#")[0].split("?")[0].trim();
    if (s.startsWith("pages/") && s.endsWith(".html")) {
      const slug = s.slice(6, -5);
      for (const key of Object.keys(PAGES)) {
        if (PAGES[key] && PAGES[key].slug === slug) return key;
      }
    }
    if (s === "index.html" || s === "/index.html" || s === "/") return HOME_PATH;
    if (!s.startsWith("/")) s = "/" + s;
    if (s.length > 1) s = s.replace(/\/+$/, "");
    return s.toLowerCase();
  }

  let toastTimer = null;
  function showToast(msg) {
    let el = document.getElementById("nova-mirror-toast");
    if (!el) {
      el = document.createElement("div");
      el.id = "nova-mirror-toast";
      el.className = "nova-toast";
      document.body.appendChild(el);
    }
    el.textContent = msg;
    el.style.opacity = "1";
    el.style.transform = "translateY(0)";
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      el.style.opacity = "0";
      el.style.transform = "translateY(10px)";
    }, 3200);
  }

  // 1. Dynamic Mega-Menu Rehydration (exact Chromium-recorded class diffs + hover-intent!)
  let activeMmId = null;
  let closeMmTimer = null;

  function applyMmState(spec, open) {
    const trg = document.querySelector('[data-nova-mm-trigger="' + spec.id + '"]');
    const pnl = document.querySelector('[data-nova-mm-panel="' + spec.id + '"]');
    if (!trg || !pnl) return;
    if (open) {
      (spec.panelRemoved || []).forEach((c) => pnl.classList.remove(c));
      (spec.panelAdded || []).forEach((c) => pnl.classList.add(c));
      (spec.triggerAdded || []).forEach((c) => trg.classList.add(c));
      (spec.triggerRemoved || []).forEach((c) => trg.classList.remove(c));
      if (trg.parentElement) {
        (spec.parentAdded || []).forEach((c) => trg.parentElement.classList.add(c));
        (spec.parentRemoved || []).forEach((c) => trg.parentElement.classList.remove(c));
      }
      pnl.removeAttribute("hidden");
      pnl.setAttribute("data-nova-mm-open", "1");
      trg.setAttribute("aria-expanded", "true");
    } else {
      (spec.panelRemoved || []).forEach((c) => pnl.classList.add(c));
      (spec.panelAdded || []).forEach((c) => pnl.classList.remove(c));
      (spec.triggerAdded || []).forEach((c) => trg.classList.remove(c));
      (spec.triggerRemoved || []).forEach((c) => trg.classList.add(c));
      if (trg.parentElement) {
        (spec.parentAdded || []).forEach((c) => trg.parentElement.classList.remove(c));
        (spec.parentRemoved || []).forEach((c) => trg.parentElement.classList.add(c));
      }
      if (spec.isPortal) pnl.setAttribute("hidden", "");
      pnl.removeAttribute("data-nova-mm-open");
      trg.setAttribute("aria-expanded", "false");
    }
  }

  function closeAllMegaMenus() {
    if (closeMmTimer) {
      clearTimeout(closeMmTimer);
      closeMmTimer = null;
    }
    MEGAMENUS.forEach((spec) => applyMmState(spec, false));
    activeMmId = null;
  }

  function openMegaMenu(id) {
    if (closeMmTimer) {
      clearTimeout(closeMmTimer);
      closeMmTimer = null;
    }
    if (activeMmId === id) return;
    MEGAMENUS.forEach((spec) => applyMmState(spec, spec.id === id));
    activeMmId = id;
  }

  function scheduleCloseMegaMenu() {
    if (closeMmTimer) clearTimeout(closeMmTimer);
    closeMmTimer = setTimeout(closeAllMegaMenus, 220);
  }

  function initMegaMenus() {
    MEGAMENUS.forEach((spec) => {
      const trg = document.querySelector('[data-nova-mm-trigger="' + spec.id + '"]');
      const pnl = document.querySelector('[data-nova-mm-panel="' + spec.id + '"]');
      if (!trg || !pnl) return;
      if (spec.triggerMode === "click") {
        trg.addEventListener("click", (e) => {
          e.preventDefault();
          e.stopPropagation();
          if (activeMmId === spec.id) closeAllMegaMenus();
          else openMegaMenu(spec.id);
        });
      } else {
        trg.addEventListener("mouseenter", () => openMegaMenu(spec.id));
        trg.addEventListener("focus", () => openMegaMenu(spec.id));
        trg.addEventListener("mouseleave", scheduleCloseMegaMenu);
        pnl.addEventListener("mouseenter", () => {
          if (closeMmTimer) {
            clearTimeout(closeMmTimer);
            closeMmTimer = null;
          }
        });
        pnl.addEventListener("mouseleave", scheduleCloseMegaMenu);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeAllMegaMenus();
        const sm = document.getElementById("nova-search-modal");
        if (sm) sm.hidden = true;
      }
    });
    document.addEventListener("click", (e) => {
      const target = e.target;
      if (!target || typeof target.closest !== "function") return;
      if (!target.closest("[data-nova-mm-trigger]") && !target.closest("[data-nova-mm-panel]")) {
        closeAllMegaMenus();
      }
    });
  }

  // 2. Hero Carousel / Slider Rehydration
  function initCarousels(scope) {
    const root = scope || document;
    const carousels = Array.from(
      root.querySelectorAll('[class*="carousel" i], [class*="slider" i], [class*="swiper" i], [aria-roledescription="carousel"]')
    );
    const handled = new Set();
    carousels.forEach((box) => {
      if (handled.has(box)) return;
      const slides = Array.from(
        box.querySelectorAll('[class*="slide" i], [class*="carousel-item" i], [role="group"]')
      ).filter((s) => s.parentElement && !s.querySelector('[class*="slide" i]'));
      if (slides.length < 2) return;
      const br = box.getBoundingClientRect();
      const visInView = slides.filter((s) => {
        const r = s.getBoundingClientRect();
        return r.width > 40 && r.height > 40 && r.left >= br.left - 24 && r.right <= br.right + 24;
      });
      if (visInView.length >= 2) return;
      if (br.width > 300 && slides[0].getBoundingClientRect().width > 40 && slides[0].getBoundingClientRect().width < br.width * 0.65) return;
      handled.add(box);
      let idx = 0;
      let paused = false;
      const track = slides[0] && slides[0].parentElement;
      if (track && track.style && /translate/i.test(track.style.transform || "")) {
        track.style.transform = "translate3d(0px, 0px, 0px)";
      }
      const dots = Array.from(box.querySelectorAll('[class*="dot" i], [class*="bullet" i], [class*="pagination" i] button, [role="tab"]'));
      const show = (n) => {
        idx = (n + slides.length) % slides.length;
        if (track && track.style) track.style.transform = "none";
        slides.forEach((s, i) => {
          s.style.display = i === idx ? "" : "none";
          s.setAttribute("aria-hidden", i === idx ? "false" : "true");
        });
        dots.forEach((d, i) => {
          d.setAttribute("aria-current", i === idx ? "true" : "false");
          d.classList.toggle("is-active", i === idx);
        });
      };
      show(0);
      dots.forEach((d, i) => {
        d.addEventListener("click", (e) => { e.preventDefault(); show(i); });
      });
      const prevBtn = box.querySelector('[class*="prev" i], [aria-label*="précédent" i], [aria-label*="previous" i]');
      const nextBtn = box.querySelector('[class*="next" i], [aria-label*="suivant" i], [aria-label*="next" i]');
      const pauseBtn = box.querySelector('[class*="pause" i], [aria-label*="pause" i]');
      if (prevBtn) prevBtn.addEventListener("click", (e) => { e.preventDefault(); show(idx - 1); });
      if (nextBtn) nextBtn.addEventListener("click", (e) => { e.preventDefault(); show(idx + 1); });
      if (pauseBtn) {
        pauseBtn.addEventListener("click", (e) => {
          e.preventDefault();
          paused = !paused;
          pauseBtn.setAttribute("aria-pressed", String(paused));
        });
      }
      setInterval(() => {
        if (!paused && document.contains(box)) show(idx + 1);
      }, 6500);
    });
  }

  // 3. Tabs & Accordions Rehydration
  function initInteractiveWidgets(scope) {
    const root = scope || document;
    root.querySelectorAll('[role="tab"]').forEach((tab) => {
      if (tab.dataset.novaTabBound) return;
      tab.dataset.novaTabBound = "1";
      tab.addEventListener("click", (e) => {
        e.preventDefault();
        const list = tab.closest('[role="tablist"]');
        if (!list) return;
        list.querySelectorAll('[role="tab"]').forEach((t) => {
          const active = t === tab;
          t.setAttribute("aria-selected", String(active));
          const cid = t.getAttribute("aria-controls");
          const panel = cid ? document.getElementById(cid) : null;
          if (panel) panel.hidden = !active;
        });
      });
    });
  }

  // 4. Multi-Page Instant SPA Router (DOMParser -> replaceChildren, ZERO innerHTML!)
  function findBestPage(path) {
    if (!path || path === HOME_PATH || path === "/") return { isHome: true, key: HOME_PATH };
    if (PAGES[path]) return { isHome: false, key: path, page: PAGES[path], exact: true };
    let bestKey = "";
    for (const k of Object.keys(PAGES)) {
      if (k !== HOME_PATH && k !== "/" && path.startsWith(k + "/") && k.length > bestKey.length) {
        bestKey = k;
      }
    }
    if (bestKey) return { isHome: false, key: bestKey, page: PAGES[bestKey], exact: false, requestedPath: path };
    return null;
  }

  function renderRoute(rawPath, pushHash, labelHint) {
    if (!mainEl) return false;
    const p = normPath(rawPath);
    const match = findBestPage(p);
    if (!match) return false;

    closeAllMegaMenus();
    if (match.isHome) {
      setSubpageCss("");
      mainEl.replaceChildren(...homeNodes.map((n) => n.cloneNode(true)));
      document.title = homeTitle;
    } else {
      setSubpageCss(match.page.extraCss || "");
      const parser = new DOMParser();
      const doc = parser.parseFromString("<div>" + (match.page.mainHtml || "") + "</div>", "text/html");
      const wrap = doc.body.firstElementChild;
      if (wrap) {
        mainEl.replaceChildren(...Array.from(wrap.childNodes));
      }
      document.title = match.page.title || homeTitle;
      if (!match.exact) {
        showToast("Section : " + (labelHint || match.requestedPath) + " → " + (match.page.title || match.key));
      }
    }
    if (pushHash) {
      const targetHash = match.isHome ? "#/" : "#" + match.key;
      if (window.location.hash !== targetHash) {
        try { window.location.hash = targetHash; } catch (_) {}
      }
    }
    window.scrollTo({ top: 0, behavior: "instant" });
    initCarousels(mainEl);
    initInteractiveWidgets(mainEl);
    return true;
  }

  document.addEventListener("click", (e) => {
    const a = e.target && typeof e.target.closest === "function" ? e.target.closest("a[href]") : null;
    if (!a) return;
    const href = (a.getAttribute("href") || "").trim();
    if (!href || href.startsWith("mailto:") || href.startsWith("tel:") || href.startsWith("javascript:")) return;
    if (href.startsWith("#") && !href.startsWith("#/")) {
      const target = document.querySelector(href);
      if (target) {
        e.preventDefault();
        target.scrollIntoView({ behavior: "smooth" });
      }
      return;
    }
    e.preventDefault();
    const label = (a.innerText || a.getAttribute("aria-label") || "").replace(/\s+/g, " ").trim().slice(0, 48);
    const path = normPath(href);
    if (path && renderRoute(path, true, label)) return;
    showToast("Lien externe / non cloné (sandbox) : " + (label || href.slice(0, 60)));
  });

  window.addEventListener("hashchange", () => {
    const h = window.location.hash || "";
    if (h.startsWith("#/")) renderRoute(h.slice(1), false, "");
  });

  // 5. Global CSP-safe Form Interceptor (form-action 'none') + Interactive Search / Domain Checker
  function openSearchModal(query) {
    let modal = document.getElementById("nova-search-modal");
    if (!modal) {
      modal = document.createElement("div");
      modal.id = "nova-search-modal";
      modal.className = "nova-search-modal";
      const card = document.createElement("div");
      card.className = "nova-search-card";
      const head = document.createElement("div");
      head.className = "nova-search-head";
      const hTitle = document.createElement("span");
      hTitle.id = "nova-search-title";
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "nova-search-close";
      closeBtn.textContent = "Fermer";
      closeBtn.addEventListener("click", () => { modal.hidden = true; });
      head.append(hTitle, closeBtn);
      const body = document.createElement("div");
      body.id = "nova-search-body";
      body.className = "nova-search-body";
      card.append(head, body);
      modal.appendChild(card);
      modal.addEventListener("click", (ev) => { if (ev.target === modal) modal.hidden = true; });
      document.body.appendChild(modal);
    }
    const q = String(query || "").trim();
    const hTitle = document.getElementById("nova-search-title");
    const body = document.getElementById("nova-search-body");
    if (!hTitle || !body) return;
    hTitle.textContent = q ? ("Résultats pour « " + q + " »") : "Recherche & noms de domaine";
    const rows = [];

    const base = q.toLowerCase().replace(/^https?:\/\//, "").replace(/[^a-z0-9.-]/g, "").split(".")[0] || "monprojet";
    [".fr (4,99 € HT/an)", ".com (8,49 € HT/an)", ".eu (6,99 € HT/an)", ".io (30,99 € HT/an)"].forEach((tld) => {
      const ext = tld.split(" ")[0];
      const row = document.createElement("div");
      row.className = "nova-search-row";
      const name = document.createElement("strong");
      name.textContent = base + ext;
      const meta = document.createElement("span");
      meta.textContent = tld.slice(ext.length).trim();
      const badge = document.createElement("span");
      badge.className = "nova-badge-ok";
      badge.textContent = "Disponible";
      row.append(name, meta, badge);
      rows.push(row);
    });

    const ql = q.toLowerCase();
    Object.keys(PAGES).forEach((k) => {
      const pg = PAGES[k];
      const txt = ((pg && pg.title) || k).toLowerCase();
      if (!ql || txt.includes(ql) || k.includes(ql)) {
        const row = document.createElement("div");
        row.className = "nova-search-row";
        const link = document.createElement("a");
        link.href = "#" + k;
        link.textContent = (pg && pg.title) || k;
        link.addEventListener("click", (ev) => {
          ev.preventDefault();
          modal.hidden = true;
          renderRoute(k, true, link.textContent);
        });
        const slugSpan = document.createElement("span");
        slugSpan.textContent = k;
        row.append(link, slugSpan);
        rows.push(row);
      }
    });

    body.replaceChildren(...rows);
    modal.hidden = false;
  }

  document.addEventListener("submit", (e) => {
    e.preventDefault();
    const form = e.target;
    const inp = form && typeof form.querySelector === "function"
      ? form.querySelector('input[type="search"], input[type="text"], input:not([type="hidden"]):not([type="submit"])')
      : null;
    openSearchModal(inp ? inp.value : "");
  }, true);

  // 6. Standard HTML5 <video> Player Rehydration (CSP-safe vanilla controls for cloned video/dialog elements)
  function initVideoPlayers(root) {
    const scope = root || document;
    scope.querySelectorAll("video").forEach((video) => {
      if (video.dataset.novaVideoWired === "1") return;
      video.dataset.novaVideoWired = "1";
      const dlg = video.closest("dialog");
      if (dlg && dlg.hasAttribute("open")) {
        try {
          if (typeof dlg.showModal === "function") {
            if (dlg.open) dlg.close();
            dlg.showModal();
          }
        } catch (_) {
          dlg.style.position = "fixed";
          dlg.style.inset = "0";
          dlg.style.zIndex = "99999";
        }
      }
      const container = dlg || video.closest(".lecteur, .player, [class*='player'], [class*='lecteur']") || video.parentElement || document.body;
      const frame = container.querySelector(".lecteur-cadre, [class*='cadre']") || container;
      const syncState = () => {
        const paused = video.paused || video.ended;
        frame.classList.toggle("en-pause", paused);
        frame.classList.toggle("paused", paused);
        const playBtn = container.querySelector('button[aria-label*="Lecture" i], button[aria-label*="Play" i], button[aria-label*="Pause" i], button.commande-lecture');
        if (playBtn) {
          playBtn.setAttribute("aria-label", paused ? "Lecture" : "Pause");
          playBtn.setAttribute("aria-pressed", paused ? "false" : "true");
        }
      };
      const togglePlay = () => {
        if (video.paused || video.ended) {
          const p = video.play();
          if (p && typeof p.catch === "function") p.catch(() => { video.controls = true; });
        } else {
          video.pause();
        }
      };
      video.addEventListener("play", syncState);
      video.addEventListener("pause", syncState);
      video.addEventListener("ended", syncState);
      video.addEventListener("error", () => { video.controls = true; });
      video.addEventListener("click", (ev) => { ev.stopPropagation(); togglePlay(); });

      const fmt = (sec) => {
        const s = Math.max(0, Math.floor(Number(sec) || 0));
        return Math.floor(s / 60) + ":" + String(s % 60).padStart(2, "0");
      };
      const slider = container.querySelector('[role="slider"]');
      if (slider) {
        const updateSlider = () => {
          const dur = Number(video.duration) || 0;
          const cur = Number(video.currentTime) || 0;
          const pct = dur > 0 ? Math.min(100, Math.max(0, (cur / dur) * 100)) : 0;
          slider.setAttribute("aria-valuemax", String(Math.round(dur)));
          slider.setAttribute("aria-valuenow", String(Math.round(cur)));
          slider.setAttribute("aria-valuetext", fmt(cur) + " sur " + fmt(dur));
          slider.style.setProperty("--progression", pct.toFixed(2) + "%");
          slider.style.setProperty("--niveau", pct.toFixed(2) + "%");
          const fill = slider.querySelector(".barre-lue, .barre-progres, [class*='progres'], [class*='rempl'], [class*='fill']");
          if (fill) fill.style.width = pct.toFixed(2) + "%";
        };
        video.addEventListener("timeupdate", updateSlider);
        video.addEventListener("loadedmetadata", updateSlider);
        slider.addEventListener("click", (ev) => {
          const rect = slider.getBoundingClientRect();
          const dur = Number(video.duration) || 0;
          if (rect.width > 0 && dur > 0) {
            const ratio = Math.min(1, Math.max(0, (ev.clientX - rect.left) / rect.width));
            video.currentTime = ratio * dur;
            updateSlider();
          }
        });
      }

      let wiredAnyBtn = false;
      container.querySelectorAll("button").forEach((btn) => {
        const lbl = ((btn.getAttribute("aria-label") || "") + " " + (btn.getAttribute("data-info") || "") + " " + (btn.className || "")).toLowerCase();
        if (/commande-lecture|lecture|play|pause/.test(lbl) && !/quitter|fermer|close|suivant|next/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => { ev.preventDefault(); ev.stopPropagation(); togglePlay(); });
        } else if (/reculer|rewind|-10/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => { ev.preventDefault(); video.currentTime = Math.max(0, (video.currentTime || 0) - 10); });
        } else if (/avancer|forward|\+10/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => { ev.preventDefault(); video.currentTime = Math.min(video.duration || (video.currentTime + 10), (video.currentTime || 0) + 10); });
        } else if (/couper le son|mute|son/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => { ev.preventDefault(); video.muted = !video.muted; btn.setAttribute("aria-pressed", video.muted ? "true" : "false"); });
        } else if (/plein [ée]cran|fullscreen|commande-plein/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => {
            ev.preventDefault();
            try {
              if (document.fullscreenElement) document.exitFullscreen?.();
              else (container.requestFullscreen || video.requestFullscreen)?.call(container.requestFullscreen ? container : video);
            } catch (_) {}
          });
        } else if (/quitter la lecture|lecteur-retour|fermer|close/.test(lbl)) {
          wiredAnyBtn = true;
          btn.addEventListener("click", (ev) => {
            ev.preventDefault();
            video.pause();
            const dlg = btn.closest("dialog");
            if (dlg) { if (typeof dlg.close === "function" && dlg.open) dlg.close(); dlg.removeAttribute("open"); }
          });
        }
      });

      const vol = container.querySelector('input[type="range"][aria-label*="Volume" i], .volume input[type="range"]');
      if (vol) {
        vol.addEventListener("input", () => {
          const v = Math.min(1, Math.max(0, Number(vol.value) || 0));
          video.volume = v;
          video.muted = v === 0;
          vol.style.setProperty("--niveau", Math.round(v * 100) + "%");
        });
      }

      if (!wiredAnyBtn) {
        video.controls = true;
      } else {
        requestAnimationFrame(() => {
          const pb = container.querySelector('button.commande-lecture, button[aria-label*="Lecture" i], button[aria-label*="Play" i]');
          const r = pb ? pb.getBoundingClientRect() : null;
          if (!r || r.width < 4 || r.height < 4) video.controls = true;
        });
      }
      syncState();
    });
  }

  // Boot
  initMegaMenus();
  initCarousels(document);
  initInteractiveWidgets(document);
  initVideoPlayers(document);
  if (window.location.hash && window.location.hash.startsWith("#/")) {
    renderRoute(window.location.hash.slice(1), false, "");
  }
})();
"""


def clone_full_site(
    url: str,
    write_file_fn: Callable[[str, str], None],
    *,
    max_pages: int = 10,
    timeout_secs: float = 115.0,
) -> dict[str, Any]:
    """Capture ANY public website pixel-identically (homepage + mega-menus + sub-pages) and write clean workspace files."""
    safe_ok, safe_err = browser_qa._is_safe_public_url(url)
    if not safe_ok:
        return {"ok": False, "error": f"Navigation bloquée (SSRF) : {safe_err}"}

    browser_bin = browser_qa.detect_browser_binary()
    if not browser_bin:
        return {"ok": False, "error": "Navigateur headless Chromium indisponible."}
    try:
        from playwright.sync_api import sync_playwright
    except Exception as e:
        return {"ok": False, "error": f"Playwright indisponible : {e}"}

    t0 = time.time()
    max_pages = max(1, min(14, int(max_pages or 10)))
    home_css_rules: list[str] = []
    home_cors_sheets: list[str] = []
    seen_cors_sheets: set[str] = set()
    all_sprite_refs: list[dict[str, str]] = []
    sprite_counter = 0
    mega_menus: list[dict[str, Any]] = []
    pages_map: dict[str, dict[str, Any]] = {}
    written_files: list[str] = []
    ref_shot_b64 = ""

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=browser_bin, headless=True, args=browser_qa.CHROMIUM_ARGS)
            try:
                url = _clean_target_url(url)
                ctx = browser.new_context(
                    viewport={"width": 1440, "height": 900},
                    locale="fr-FR",
                    user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                )
                page = ctx.new_page()
                page.set_default_timeout(20000)
                # Force preserveDrawingBuffer:true on WebGL/WebGL2 canvases (Stripe rainbow wave, Three.js, globes!)
                # so we can extract pure, isolated GPU-rendered canvas frames with alpha transparency!
                page.add_init_script('''(() => {
                    const origGetCtx = HTMLCanvasElement.prototype.getContext;
                    HTMLCanvasElement.prototype.getContext = function(type, attrs) {
                        if (type === 'webgl' || type === 'webgl2' || type === 'experimental-webgl') {
                            attrs = Object.assign({}, attrs || {}, { preserveDrawingBuffer: true });
                        }
                        return origGetCtx.call(this, type, attrs);
                    };
                })();''')

                # --- 1. Capture Homepage ---
                try:
                    page.goto(url, wait_until="networkidle", timeout=22000)
                except Exception:
                    page.goto(url, wait_until="domcontentloaded", timeout=18000)
                page.wait_for_timeout(1300)
                browser_qa._dismiss_cookie_banners(page)
                page.evaluate(_DISMISS_CONSENT_DOM_JS)
                page.wait_for_timeout(300)

                # Reference screenshot is captured right after hover/scroll so carousel slide matches serialized DOM!

                for y in (900, 1800, 3200):
                    page.evaluate(f"window.scrollTo(0, {y})")
                    page.wait_for_timeout(260)
                page.evaluate("window.scrollTo(0, document.body ? document.body.scrollHeight : 4200)")
                page.wait_for_timeout(300)
                page.evaluate("window.scrollTo(0, 0)")
                page.wait_for_timeout(250)

                try:
                    mega_menus = _record_mega_menus_live(page)
                except Exception:
                    mega_menus = []

                try:
                    page.evaluate(_DISMISS_CONSENT_DOM_JS)
                    page.mouse.move(4, 4)
                    page.wait_for_timeout(180)
                    ref_png = page.screenshot(type="png", full_page=False, animations="disabled", timeout=20000)
                    ref_shot_b64 = browser_qa._analyze_screenshot_png(ref_png, max_width=1024, quality=78).get("jpeg_b64") or ""
                except Exception:
                    pass
                home_snap = page.evaluate(_EXTRACT_CSS_AND_DOM_JS, {"isHome": True, "spriteStartIdx": sprite_counter})
                final_url = page.url
                origin = home_snap.get("origin") or f"{urlparse(final_url).scheme}://{urlparse(final_url).netloc}"
                home_path = _norm_path(home_snap.get("pathname") or urlparse(final_url).path or "/")

                if home_snap.get("cssRules"):
                    home_css_rules = list(home_snap["cssRules"])
                cors_to_fetch: list[str] = []
                for cu in (home_snap.get("corsSheetUrls") or [])[:64]:
                    if cu not in seen_cors_sheets:
                        seen_cors_sheets.add(cu)
                        cors_to_fetch.append(cu)
                if cors_to_fetch:
                    with ThreadPoolExecutor(max_workers=min(8, len(cors_to_fetch))) as pool:
                        fetched_css = list(pool.map(lambda u: _fetch_text_safe(u, timeout=6.0), cors_to_fetch))
                    for cu, raw_css in zip(cors_to_fetch, fetched_css):
                        if raw_css:
                            home_cors_sheets.append(_rewrite_css_urls(raw_css, cu))
                for sr in home_snap.get("spriteRefs") or []:
                    all_sprite_refs.append(sr)
                    sprite_counter += 1

                # Build PURE Homepage CSS + rule-hash index BEFORE visiting sub-pages!
                home_css_text, home_css_hashes = _merge_atomic_css_rules(
                    home_css_rules, home_cors_sheets, max_chars=1_650_000
                )

                # --- 2. Rank & Crawl Priority Sub-Pages (EXACT nav-bar DOM order!) ---
                nav_cands = sorted(
                    home_snap.get("navLinks") or [],
                    key=lambda x: (x.get("prio", 9), x.get("order", 9999)),
                )
                sub_targets: list[tuple[str, str]] = []
                seen_paths: set[str] = {home_path, "/"}
                home_prefix = home_path if home_path != "/" and len(home_path) <= 6 else ""

                for item in nav_cands:
                    if len(sub_targets) >= max_pages - 1:
                        break
                    href = (item.get("href") or "").strip()
                    txt = (item.get("text") or "").strip()
                    if not href or _SKIP_URL_RE.search(href):
                        continue
                    np = _norm_path(href)
                    if np in seen_paths:
                        continue
                    if home_prefix and not (np == home_prefix or np.startswith(home_prefix + "/")):
                        continue
                    seen_paths.add(np)
                    sub_targets.append((href, txt))

                for sub_url, sub_label in sub_targets:
                    if time.time() - t0 > timeout_secs - 12:
                        break
                    ok_sub, _ = browser_qa._is_safe_public_url(sub_url)
                    if not ok_sub:
                        continue
                    try:
                        try:
                            page.goto(sub_url, wait_until="domcontentloaded", timeout=14000)
                        except Exception:
                            continue
                        page.wait_for_timeout(1100)
                        page.evaluate(_DISMISS_CONSENT_DOM_JS)
                        page.evaluate("window.scrollTo(0, 1200)")
                        page.wait_for_timeout(200)
                        page.evaluate("window.scrollTo(0, 0)")
                        sub_snap = page.evaluate(
                            _EXTRACT_CSS_AND_DOM_JS,
                            {"isHome": False, "spriteStartIdx": sprite_counter},
                        )
                        sub_path = _norm_path(sub_snap.get("pathname") or urlparse(page.url).path)
                        if sub_path == home_path or not sub_snap.get("mainHtml"):
                            continue
                        # Keep ONLY delta CSS rules not in Homepage & not touching header/footer chrome!
                        delta_rules = [
                            r for r in (sub_snap.get("cssRules") or [])
                            if not _HEADER_CHROME_CSS_RE.search(r.split("{", 1)[0])
                        ]
                        extra_css, _ = _merge_atomic_css_rules(
                            delta_rules, [], exclude_hashes=home_css_hashes, max_chars=95_000
                        )
                        for sr in sub_snap.get("spriteRefs") or []:
                            all_sprite_refs.append(sr)
                            sprite_counter += 1
                        slug = _slug_for_path(sub_path, home_path)
                        pages_map[sub_path] = {
                            "slug": slug,
                            "title": sub_snap.get("title") or sub_label or slug,
                            "url": page.url,
                            "mainHtml": _trim_subpage_main_html(sub_snap.get("mainHtml") or "", max_chars=140_000),
                            "extraCss": extra_css,
                        }
                    except Exception:
                        continue

                ctx.close()
            finally:
                browser.close()
    except Exception as e:
        return {"ok": False, "error": f"Échec clonage Chromium de {url} : {str(e)[:240]}"}

    # --- 3. Build Shared SVG Sprite Sheet, Pure Homepage CSS & Inline Non-CORS Fonts ---
    sprite_sheet = _build_svg_sprite_sheet(all_sprite_refs)
    font_cache: dict[str, str | None] = {}
    home_css_clean, inlined_fonts = _inline_non_cors_fonts(home_css_text, cache=font_cache)
    for _pk, _pv in pages_map.items():
        if _pv.get("extraCss") and "@font-face" in _pv["extraCss"].lower():
            _pv["extraCss"], _sub_f = _inline_non_cors_fonts(_pv["extraCss"], cache=font_cache)
            inlined_fonts += _sub_f
    merged_css = home_css_clean + "\n" + _MIRROR_HELPER_CSS

    # --- 4. Assemble Clean Files & Write to Workspace ---
    lang = re.sub(r"[^a-zA-Z0-9_-]", "", home_snap.get("lang") or "fr") or "fr"
    html_cls = (home_snap.get("htmlClass") or "").replace('"', "")
    body_cls = (home_snap.get("bodyClass") or "").replace('"', "")
    body_sty = (home_snap.get("bodyStyle") or "").replace('"', "'")
    title_safe = (home_snap.get("title") or url).replace("<", "&lt;").replace(">", "&gt;")
    home_body = home_snap.get("bodyHtml") or ""

    def _build_html_doc(page_title: str, body_inner: str, asset_prefix: str = "", extra_css: str = "") -> str:
        safe_extra = extra_css.replace("</style", "<\\/style") if extra_css else ""
        extra_tag = f'  <style id="nova-subpage-css">\n{safe_extra}\n  </style>\n' if safe_extra else '  <style id="nova-subpage-css"></style>\n'
        return (
            "<!DOCTYPE html>\n"
            f'<html lang="{lang}" class="{html_cls}" data-nova-mirror="1">\n'
            "<head>\n"
            '  <meta charset="utf-8">\n'
            '  <meta name="viewport" content="width=device-width, initial-scale=1">\n'
            '  <meta name="referrer" content="no-referrer">\n'
            f"  <title>{page_title}</title>\n"
            f'  <link rel="stylesheet" href="{asset_prefix}css/site.css">\n'
            + extra_tag
            + "</head>\n"
            f'<body class="{body_cls}"' + (f' style="{body_sty}"' if body_sty else "") + ">\n"
            + (sprite_sheet + "\n" if sprite_sheet else "")
            + body_inner
            + "\n"
            + f'  <script src="{asset_prefix}js/pages-data.js"></script>\n'
            + f'  <script src="{asset_prefix}js/mirror-app.js"></script>\n'
            + "</body>\n</html>\n"
        )

    write_file_fn("css/site.css", merged_css)
    written_files.append("css/site.css")

    pages_js = (
        "window.__NOVA_ORIGIN__ = " + json.dumps(origin, ensure_ascii=False) + ";\n"
        "window.__NOVA_HOME_PATH__ = " + json.dumps(home_path, ensure_ascii=False) + ";\n"
        "window.__NOVA_MEGAMENUS__ = " + json.dumps(mega_menus, ensure_ascii=False).replace("</", "<\\/") + ";\n"
        "window.__NOVA_PAGES__ = " + json.dumps(pages_map, ensure_ascii=False).replace("</", "<\\/") + ";\n"
    )
    write_file_fn("js/pages-data.js", pages_js)
    written_files.append("js/pages-data.js")

    write_file_fn("js/mirror-app.js", _MIRROR_APP_JS)
    written_files.append("js/mirror-app.js")

    index_html = _build_html_doc(title_safe, home_body, asset_prefix="")
    write_file_fn("index.html", index_html)
    written_files.append("index.html")

    if home_snap.get("hasMainSlot") and pages_map:
        home_main_raw = home_snap.get("mainHtml") or ""
        for _p_key, p_info in pages_map.items():
            slug = p_info["slug"]
            rel_p = f"pages/{slug}.html"
            sub_title = (p_info.get("title") or slug).replace("<", "&lt;").replace(">", "&gt;")
            if home_main_raw and home_main_raw in home_body:
                sub_body = home_body.replace(home_main_raw, p_info.get("mainHtml") or "", 1)
            else:
                sub_body = f'<main data-nova-main="1">{p_info.get("mainHtml") or ""}</main>'
            write_file_fn(rel_p, _build_html_doc(sub_title, sub_body, asset_prefix="../", extra_css=p_info.get("extraCss") or ""))
            written_files.append(rel_p)

    return {
        "ok": True,
        "elapsed_s": round(time.time() - t0, 2),
        "origin": origin,
        "home_path": home_path,
        "title": home_snap.get("title") or "",
        "pages_cloned": [home_path] + list(pages_map.keys()),
        "pages_count": 1 + len(pages_map),
        "mega_menus_recorded": [
            {
                "id": m["id"],
                "trigger": m.get("triggerText", ""),
                "diff": (m.get("panelRemoved") or []) + (m.get("panelAdded") or []),
                "trigger_mode": m.get("triggerMode", "hover"),
            }
            for m in mega_menus
        ],
        "svg_sprites_inlined": len(all_sprite_refs),
        "fonts_inlined": inlined_fonts,
        "css_bytes": len(merged_css.encode("utf-8")),
        "pages_data_bytes": len(pages_js.encode("utf-8")),
        "index_bytes": len(index_html.encode("utf-8")),
        "files_written": written_files,
        "reference_screenshot_b64": ref_shot_b64,
    }
