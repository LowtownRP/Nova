import os
"""Local checks for Nova's single-page Dev workflow. No generated script is executed."""
from html.parser import HTMLParser
import json
import re
import subprocess

SHOW_ONLY = re.compile(
    r"(?:(?:fai[st]|fai[st]s?[- ]moi)\s+voir(?:\s+(?:le site|la page|le r[ée]sultat))?"
    r"|(?:montre|affiche|ouvre)(?:[- ]moi)?(?:\s+(?:la page|le site|le r[ée]sultat|la preview|l['’]aper[çc]u))?"
    r"|(?:pr[ée]visualise|preview|aper[çc]u)(?:\s+(?:le site|la page))?"
    r"|(?:https?://)?localhost(?::\d+)?/?\s+(?:[çc]a\s+)?(?:ne\s+)?(?:marche|fonctionne)\s+pas)[\s!?.]*",
    re.I,
)

class Document(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.styles = []
        self.scripts = []
        self.external_css = False
        self.current = None
        self.ids = set()
        self.classes = set()
        self.tags = set()
        self.button_ids = []
        self.svg_selectors = set()
        self.svg_depth = 0
        self._tag_stack = []
        self.id_descendants = {}
        self.ids_with_children = set()
        self.has_inlined_vendor_three = False
        self.script_labels = []
        self.error = ""

    def handle_starttag(self, tag, attrs):
        at = dict(attrs)
        tlow = tag.lower()
        self.tags.add(tlow)
        for _ptag, _pid in self._tag_stack:
            if _pid:
                self.ids_with_children.add(_pid)
        for cn in (at.get("class") or "").split():
            self.classes.add(cn)
        ident = at.get("id")
        if tag == "svg":
            self.svg_depth += 1
        if self.svg_depth:
            self.svg_selectors.add(tag)
            for attr_name in ("fill", "stroke"):
                val = (at.get(attr_name) or "").strip().lower()
                if "gradient(" in val and not val.startswith("url("):
                    self.error = f"attribut SVG {attr_name}='{val[:40]}' invalide : utilise <defs><linearGradient> + url(#id)"
            if ident:
                self.svg_selectors.add("#"+ident)
            for name in (at.get("class") or "").split():
                self.svg_selectors.update(("."+name,tag+"."+name))
        if ident:
            if ident in self.ids:
                self.error = f"identifiant dupliqué #{ident[:60]}"
            self.ids.add(ident)
            for _ptag, _pid in self._tag_stack:
                if _pid:
                    self.id_descendants.setdefault(_pid, set()).add(ident)
            if tlow == "button":
                self.button_ids.append(ident)
        _void_tags = {"area","base","br","col","embed","hr","img","input","link","meta","param","source","track","wbr"}
        if tlow not in _void_tags:
            self._tag_stack.append((tlow, ident or ""))
        if tag == "link" and "stylesheet" in (at.get("rel") or "").lower():
            self.external_css = True
        if at.get("style"):
            self.styles.append(at["style"])
        if tag in ("script", "style"):
            vendor_attr = (at.get("data-nova-vendor") or "").strip().lower()
            if tag == "script" and vendor_attr:
                if vendor_attr == "three.min.js":
                    self.has_inlined_vendor_three = True
                self.current = (tag, "__nova_vendor_skip__", [], "")
            else:
                _s_lbl = (at.get("data-nova-esm-bundle") or at.get("data-nova-inline") or "").strip()
                self.current = (tag, (at.get("type") or "").lower().split(";")[0].strip(), [], _s_lbl)

    def handle_data(self, data):
        if self.current:
            self.current[2].append(data)

    def handle_endtag(self, tag):
        tlow = tag.lower()
        for _idx in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[_idx][0] == tlow:
                del self._tag_stack[_idx:]
                break
        if tlow == "svg":
            self.svg_depth = max(0, self.svg_depth-1)
        if self.current and tag == self.current[0]:
            _, kind, pieces, _s_lbl = self.current
            self.current = None
            if tag == "style":
                self.styles.append("".join(pieces))
            elif kind in ("", "module", "text/javascript", "application/javascript"):
                self.scripts.append((kind, "".join(pieces)))
                self.script_labels.append(_s_lbl)


def _extract_css_zindex(css_text: str, selector_pat: str) -> int | None:
    best: int | None = None
    for m in re.finditer(selector_pat + r"\s*\{([^}]*)\}", css_text, re.I | re.S):
        zm = re.search(r"\bz-index\s*:\s*(-?\d+)", m.group(1), re.I)
        if zm:
            val = int(zm.group(1))
            if best is None or val > best:
                best = val
    return best


def _check_overlay_click_trap(html: str) -> str:
    """Detect full-screen invisible touch layers placed AFTER #hud/.overlay without lower z-index (blocks all clicks)."""
    if not html:
        return ""
    body_m = re.search(r"(?is)<body\b[^>]*>([\s\S]*?)</body>", html)
    body = body_m.group(1) if body_m else html
    css = "\n".join(re.findall(r"(?is)<style[^>]*>([\s\S]*?)</style>", html))
    if not css:
        return ""
    # Check #touch-zones / .touch-zones appearing AFTER #hud in DOM
    m_hud = re.search(r"""(?i)\bid\s*=\s*["']hud["']""", body)
    m_tz = re.search(r"""(?i)\bid\s*=\s*["'](touch-zones|touch-layer|touch-controls)["']""", body)
    if m_hud and m_tz and m_tz.start() > m_hud.start():
        tz_id = re.escape(m_tz.group(1))
        tz_block = re.search(rf"#{tz_id}\s*\{{([^}}]*)\}}", css, re.I | re.S)
        if tz_block and re.search(r"\binset\s*:\s*0\b", tz_block.group(1), re.I):
            z_tz = _extract_css_zindex(css, rf"#{tz_id}")
            z_hud = _extract_css_zindex(css, r"#hud")
            z_ov = _extract_css_zindex(css, r"(?:#hud\s+)?\.overlay")
            eff_hud = max([v for v in (z_hud, z_ov) if v is not None], default=None)
            eff_tz = z_tz if z_tz is not None else 0
            if eff_hud is None or eff_hud <= eff_tz:
                return (
                    f"couche plein écran #{m_tz.group(1)} placée après #hud dans le DOM sans z-index supérieur "
                    f"sur #hud/.overlay : elle intercepte tous les clics souris sur Jouer/Pause/Mute"
                )
    # Check HTML elements with `hidden` attribute whose CSS class/id sets display:flex|grid|block without [hidden]{display:none}
    has_hidden_css = bool(re.search(r"\[hidden\][^{]*\{[^}]*display\s*:\s*none", css, re.I | re.S))
    if not has_hidden_css:
        for m_hid in re.finditer(r"<(?:div|section|aside|dialog)\b([^>]*\bhidden\b[^>]*)>", body, re.I):
            attrs = m_hid.group(1)
            cls_m = re.search(r"""\bclass\s*=\s*["']([^"']+)["']""", attrs, re.I)
            id_m = re.search(r"""\bid\s*=\s*["']([^"']+)["']""", attrs, re.I)
            tokens: list[str] = []
            if cls_m:
                tokens.extend("." + re.escape(c) for c in cls_m.group(1).split() if c)
            if id_m:
                tokens.append("#" + re.escape(id_m.group(1)))
            for sel in tokens:
                blk = re.search(rf"{sel}\s*\{{([^}}]*)\}}", css, re.I | re.S)
                if blk and re.search(r"\bdisplay\s*:\s*(?:flex|grid|block|inline-flex|inline-grid)\b", blk.group(1), re.I):
                    if re.search(r"position\s*:\s*(?:fixed|absolute)", blk.group(1), re.I) or any(k in sel.lower() for k in ("modal", "overlay", "drawer", "dialog", "backdrop")):
                        return (
                            f"piège CSS [hidden] sur {sel.replace(chr(92), '')} : l'élément porte l'attribut HTML `hidden` mais le CSS définit "
                            f"`display: flex/grid/block` sans règle `[hidden] {{ display: none !important; }}`, laissant l'overlay bloqué ouvert et interceptant tous les clics"
                        )
    # Check floating HUD prompts/dialogs/toasts using left:50% + translateX(-50%) WITHOUT position:absolute|fixed (pushes text off-screen!)
    pos_classes = {
        m_pc.group(1)
        for m_pc in re.finditer(r"\.([a-zA-Z0-9_-]+)\s*\{[^}]*position\s*:\s*(?:absolute|fixed)", css, re.I | re.S)
    }
    for m_ov in re.finditer(r"#(prompt|dialog|toast|tooltip|notif|banner|hint-box)\s*\{([^}]*)\}", css, re.I | re.S):
        ov_id, ov_body = m_ov.group(1), m_ov.group(2)
        if re.search(r"left\s*:\s*50%", ov_body, re.I) and re.search(r"translateX\s*\(\s*-50%", ov_body, re.I):
            if not re.search(r"position\s*:\s*(?:absolute|fixed)", ov_body, re.I):
                # Verify whether the HTML element inherits position:absolute/fixed via a positioned class
                el_m = re.search(rf"""<[^>]*\bid\s*=\s*["']{re.escape(ov_id)}["'][^>]*>""", body, re.I)
                el_classes = set()
                if el_m:
                    cm = re.search(r"""\bclass\s*=\s*["']([^"']+)["']""", el_m.group(0), re.I)
                    if cm:
                        el_classes = set(cm.group(1).split())
                if not (el_classes & pos_classes):
                    return (
                        f"piège CSS hors-écran sur #{ov_id} : `left:50%; transform:translateX(-50%)` est défini sans `position: absolute` ni `position: fixed` "
                        f"(ni classe positionnée), ce qui décale #{ov_id} hors de l'écran à gauche — ajoute `position: absolute` sur #{ov_id}"
                    )
    return ""


def _count_direct_element_children(html_fragment: str) -> int:
    """Count top-level HTML element children inside a container innerHTML snippet."""
    void_tags = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"}
    depth = 0
    count = 0
    for m in re.finditer(r"<!--[\s\S]*?-->|<(/?)([a-zA-Z][\w:-]*)\b[^>]*?(/?)>", html_fragment):
        if m.group(0).startswith("<!--"):
            continue
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        self_close = bool(m.group(3)) or tag in void_tags
        if is_close:
            if depth > 0:
                depth -= 1
        else:
            if depth == 0:
                count += 1
            if not self_close:
                depth += 1
    return count


def _extract_element_inner(html: str, elem_id: str) -> str:
    """Extract inner HTML of <div id="elem_id">...</div> with balanced tag depth."""
    m = re.search(rf"""(?is)<([a-zA-Z][\w:-]*)\b[^>]*\bid\s*=\s*["']{re.escape(elem_id)}["'][^>]*>""", html)
    if not m:
        return ""
    tag = m.group(1).lower()
    start = m.end()
    depth = 1
    for tm in re.finditer(rf"(?is)<(/?){re.escape(tag)}\b[^>]*?(/?)>", html[start:]):
        if tm.group(1):
            depth -= 1
            if depth == 0:
                return html[start:start + tm.start()]
        elif not tm.group(2):
            depth += 1
    return ""


def _check_hud_midscreen_trap(html: str, extra_css: str = "") -> str:
    """Detect fullscreen flex-column justify-content:space-between #hud with >=3 direct children (floating bars across center)."""
    if not html:
        return ""
    css = "\n".join(re.findall(r"(?is)<style[^>]*>([\s\S]*?)</style>", html))
    if extra_css:
        css = css + "\n" + extra_css
    if not css:
        return ""
    for hud_id in ("hud", "game-hud", "ui-hud"):
        blocks = [m.group(1) for m in re.finditer(rf"(?:^|[}}\s,])#{re.escape(hud_id)}\s*\{{([^}}]*)\}}", css, re.I | re.S)]
        if not blocks:
            continue
        merged = "\n".join(blocks)
        is_full = bool(re.search(r"\b(?:inset\s*:\s*0|height\s*:\s*100(?:%|vh))\b", merged, re.I))
        is_flex_col = bool(re.search(r"\bdisplay\s*:\s*flex\b", merged, re.I)) and bool(
            re.search(r"\bflex-direction\s*:\s*column\b", merged, re.I)
        )
        is_sb = bool(re.search(r"\bjustify-content\s*:\s*space-between\b", merged, re.I))
        if is_full and is_flex_col and is_sb:
            inner = _extract_element_inner(html, hud_id)
            if inner:
                n_children = _count_direct_element_children(inner)
                if n_children >= 3:
                    return (
                        f"piège layout HUD : #{hud_id} plein écran (flex-direction: column + justify-content: space-between) "
                        f"contient {n_children} blocs enfants directs — les blocs intermédiaires flottent au milieu de l'écran ; "
                        f"regroupe-les dans exactement 2 conteneurs (#hud-header en haut et #hud-footer en bas)"
                    )
    return ""


def _check_canvas_visual_traps(js_sources: list[str]) -> str:
    """Detect fatal Canvas 2D pixel-buffer bugs: self-blit after clearRect (black screen) & little-endian Uint32Array ARGB/ABGR swap."""
    joined = "\n".join(js_sources or [])
    if not joined:
        return ""
    # Strip comments to avoid false positives in doc comments
    clean = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", joined)

    # 1. Self-blit after clearRect/fillRect: putImageData on main ctx, then clearRect, then drawImage(this.canvas, ...)
    for src in js_sources or []:
        c = re.sub(r"//[^\n]*|/\*[\s\S]*?\*/", "", src)
        m_put = re.search(r"\b(?:this\.)?(ctx|context)\s*\.\s*putImageData\s*\(", c)
        if m_put:
            tail = c[m_put.end():m_put.end() + 1400]
            if re.search(r"\.\s*(?:clearRect|fillRect)\s*\(", tail) and re.search(
                r"\.\s*drawImage\s*\(\s*(?:this\.)?(?:canvas|ctx\.canvas)\b", tail
            ):
                return (
                    "bug rendu Canvas 2D critique (écran noir) : putImageData() sur le canvas principal suivi de clearRect()/fillRect() "
                    "puis drawImage(this.canvas, ...) efface toute la scène avant de la recopier — crée un canvas offscreen dédié "
                    "(this.simCanvas) pour putImageData() puis dessine this.simCanvas sur le canvas principal"
                )

    # 2. Little-endian Uint32Array ARGB vs ABGR color inversion trap
    has_u32_img = bool(re.search(r"\bnew\s+Uint32Array\s*\([^)]*imageData\.data\.buffer", clean))
    if has_u32_img:
        has_abgr_packer = bool(re.search(r"\b(?:packABGR|toABGR|rgbaToAbgr|abgr)\b", clean, re.I))
        # Look for canonical 0xffRRGGBB warm/cool material hex literals (Lava/Fire/Red/Blue/Water) written directly as 0xff...
        suspect_argb = re.search(
            r"(?i)\b(?:LAVA|FIRE|MAGMA|RED|ORANGE|BLOOD)\b[^;\n]{0,60}0xff(?:ff|fe|f[0-9a-f]|e[0-9a-f])[0-9a-f]{2}(?:0[0-9a-f]|1[0-9a-f]|2[0-9a-f]|3[0-9a-f])\b",
            clean,
        ) or re.search(
            r"(?i)\b(?:WATER|EAU|ICE|BLUE|CYAN)\b[^;\n]{0,60}0xff(?:0[0-9a-f]|1[0-9a-f]|2[0-9a-f]|3[0-9a-f]|4[0-9a-f])[0-9a-f]{2}(?:c[0-9a-f]|d[0-9a-f]|e[0-9a-f]|f[0-9a-f])\b",
            clean,
        )
        if suspect_argb and not has_abgr_packer:
            return (
                "bug couleurs Uint32Array little-endian (ARGB vs ABGR) : des constantes hex 0xffRRGGBB sont utilisées avec "
                "new Uint32Array(imageData.data.buffer), ce qui inverse Rouge et Bleu à l'écran (Lave bleue, Eau orange) — "
                "utilise packABGR(r, g, b) = ((0xff << 24) | (b << 16) | (g << 8) | r) >>> 0"
            )
    return ""



_NOVA_VENDOR_THREE_PATH = os.getenv("NOVA_VENDOR_THREE_PATH", "/opt/nova-vendor/three.min.js")
_NOVA_VENDOR_NOVA3D_PATH = os.getenv("NOVA_VENDOR_NOVA3D_PATH", "/opt/nova-vendor/nova3d.min.js")
_VENDOR_THREE_BYTES_CACHE: bytes | None = None


def _is_vendored_nova3d_src(url: str) -> bool:
    clean = re.split(r"[?#]", (url or "").strip(), maxsplit=1)[0].rstrip("/").lower()
    if not clean:
        return False
    fname = clean.rsplit("/", 1)[-1]
    return clean in ("{{nova_vendor:nova3d}}", "{{nova_vendor:nova3d.min.js}}", "{{nova_vendor:nova3d.js}}") or fname in ("nova3d.min.js", "nova3d.js")


def _load_vendored_nova3d_bytes() -> bytes:
    for cand in (_NOVA_VENDOR_NOVA3D_PATH, "/opt/ai-platform/data/vendor/nova3d.min.js"):
        if cand and os.path.isfile(cand):
            try:
                with open(cand, "rb") as _fh:
                    data = _fh.read()
                if data:
                    return data
            except OSError:
                pass
    return b""



def _is_vendored_three_src(url: str) -> bool:
    clean = re.split(r"[?#]", (url or "").strip(), maxsplit=1)[0].rstrip("/").lower()
    if not clean:
        return False
    fname = clean.rsplit("/", 1)[-1]
    if clean in ("{{nova_vendor:three}}", "{{nova_vendor:three.min.js}}", "{{nova_vendor:three.js}}"):
        return True
    if fname in ("three.min.js", "three.js", "three.umd.js", "three.umd.min.js", "three.cjs"):
        return True
    return bool(re.search(
        r"(?:jsdelivr\.net/npm|unpkg\.com|cdnjs\.cloudflare\.com/ajax/libs)/three(?:\.js)?(?:@[0-9.]+)?(?:/build/three(?:\.min)?\.js)?$",
        clean,
        re.I,
    ))


def _load_vendored_three_bytes() -> bytes:
    global _VENDOR_THREE_BYTES_CACHE
    if _VENDOR_THREE_BYTES_CACHE is not None:
        return _VENDOR_THREE_BYTES_CACHE
    for cand in (_NOVA_VENDOR_THREE_PATH, "/opt/ai-platform/data/vendor/three.min.js"):
        if cand and os.path.isfile(cand):
            try:
                with open(cand, "rb") as _fh:
                    data = _fh.read()
                if data:
                    _VENDOR_THREE_BYTES_CACHE = data
                    return data
            except OSError:
                pass
    _VENDOR_THREE_BYTES_CACHE = b""
    return b""


def _html_uses_vendored_three(html: str) -> bool:
    if not html:
        return False
    if re.search(r"\{\{NOVA_VENDOR:three(?:\.min\.js|\.js)?\}\}", html, re.I):
        return True
    for m in re.finditer(r'(?is)<script\b[^>]*\bsrc\s*=\s*["\']\s*([^"\']+)["\']', html):
        if _is_vendored_three_src(m.group(1)):
            return True
    return False


def _rewrite_three_src_for_local_server(html: str) -> str:
    """Rewrite vendored Three.js & Nova3D <script src="..."> to /__nova_vendor/... on the SAME line (0 line shift)."""
    if not html:
        return html
    wants_n3d = "NOVA3D" in html and "nova3d.min.js" not in html and "NOVA_VENDOR:nova3d" not in html

    def _sub(m: re.Match) -> str:
        src = m.group(2).strip()
        if _is_vendored_nova3d_src(src):
            return f'{m.group(1)}"/__nova_vendor/nova3d.min.js"{m.group(3)}'
        if _is_vendored_three_src(src):
            return f'{m.group(1)}"/__nova_vendor/three.min.js"{m.group(3)}'
        return m.group(0)

    out = re.sub(
        r'(?is)<script\b[^>]*>\s*\{\{NOVA_VENDOR:three(?:\.min\.js|\.js)?\}\}\s*</script>',
        '<script src="/__nova_vendor/three.min.js"></script>',
        html,
    )
    out = re.sub(
        r'(?is)<script\b[^>]*>\s*\{\{NOVA_VENDOR:nova3d(?:\.min\.js|\.js)?\}\}\s*</script>',
        '<script src="/__nova_vendor/nova3d.min.js"></script>',
        out,
    )
    out = re.sub(
        r'(?is)(<script\b[^>]*\bsrc\s*=\s*)(?:["\']([^"\']+)["\'])([^>]*>)',
        _sub,
        out,
    )
    if wants_n3d and "/__nova_vendor/three.min.js" in out and "/__nova_vendor/nova3d.min.js" not in out:
        out = re.sub(
            r'(?is)(<script\b[^>]*src="/__nova_vendor/three\.min\.js"[^>]*>\s*</script>)',
            r'\1<script src="/__nova_vendor/nova3d.min.js"></script>',
            out,
            count=1,
        )
    return out


def _check_external_cdn_scripts(html: str) -> str:
    """Reject external <script src="http(s)://..."> (Tailwind/Lucide/GSAP/addons CDN) except offline-vendored Three.js."""
    if not html:
        return ""
    has_vendor_three = bool(_load_vendored_three_bytes())
    for m in re.finditer(r'(?is)<script\b[^>]*\bsrc\s*=\s*["\']\s*((?:https?:)?//[^"\']+)["\']', html):
        url = m.group(1).strip()
        if (has_vendor_three and _is_vendored_three_src(url)) or _is_vendored_nova3d_src(url):
            continue
        return (
            f"script CDN externe bloqué en Preview sandboxée (CSP sans réseau) : {url[:90]} — "
            "seul Three.js (<script src=\"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js\"></script>) "
            "est intégré hors-ligne par Nova ; écris le reste en CSS pur autonome, icônes SVG inline et JS vanilla sans addon CDN"
        )
    return ""

def _extract_local_block_window(js_clean: str, start_pos: int, var_name: str, max_chars: int = 1800) -> str:
    """Return only the lexical block tail immediately following `const var_name = getElementById(...)`.
    Stops when enclosing `{` closes, when `var_name` is re-declared, or after max_chars.
    Prevents false positives when two unrelated functions both use `const el = ...`.
    """
    end_lim = min(len(js_clean), start_pos + max_chars)
    seg = js_clean[start_pos:end_lim]
    depth = 0
    in_str = ""
    esc = False
    redecl_pat = re.compile(rf"\b(?:const|let|var)\s+{re.escape(var_name)}\b")
    out_end = len(seg)
    for i, ch in enumerate(seg):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == in_str:
                in_str = ""
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                out_end = i
                break
            depth -= 1
    window = seg[:out_end]
    m_re = redecl_pat.search(window)
    if m_re:
        window = window[:m_re.start()]
    return window


def _check_dom_clobber_and_shorthand_ids(doc: Document, js_text: str) -> str:
    """Catch two classic high-impact DOM bugs on Cycle 1 without cross-function false positives:
    1. Parent element #A contains child #B, and JS overwrites #A.textContent/#A.innerText/#A.replaceChildren()
       within the SAME lexical scope while also querying #B -> destroys #B from DOM (TypeError null).
    2. Shorthand helper `const $ = id => document.getElementById(id)` called with an ID missing from HTML.
    """
    if not js_text:
        return ""
    js_clean = re.sub(
        r'(`(?:\\.|[^`\\])*`|\'(?:\\.|[^\'\\])*\'|"(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/',
        lambda m: m.group(1) if m.group(1) is not None else "",
        js_text,
    )

    aliases = set(re.findall(
        r"""\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*(?:\(?\s*[A-Za-z_$][\w$]*\s*\)?\s*=>\s*document\.getElementById\s*\(|document\.getElementById\.bind\s*\()""",
        js_clean,
    ))
    aliases.update(re.findall(
        r"""\bfunction\s+([A-Za-z_$][\w$]*)\s*\([^)]*\)\s*\{\s*return\s+document\.getElementById\s*\(""",
        js_clean,
    ))
    text_helpers = set(re.findall(
        r"""\bfunction\s+([A-Za-z_$][\w$]*)\s*\(\s*[A-Za-z_$][\w$]*\s*,[^)]*\)\s*\{[^}]{0,220}\.(?:textContent|innerText)\s*=""",
        js_clean,
    ))

    created_ids = set(re.findall(r"""\.id\s*=\s*['"]([A-Za-z0-9_-]+)['"]""", js_clean))
    created_ids.update(re.findall(r"""setAttribute\(\s*['"]id['"]\s*,\s*['"]([A-Za-z0-9_-]+)['"]\s*\)""", js_clean))

    for al in sorted(aliases):
        esc_al = re.escape(al)
        for m in re.finditer(rf"""(?<![.\w$]){esc_al}\(\s*['"]([A-Za-z0-9_-]+)['"]\s*\)""", js_clean):
            ref_id = m.group(1)
            if ref_id not in doc.ids and ref_id not in created_ids:
                return f"élément HTML manquant : {al}('{ref_id}') introuvable dans le DOM (vérifie l'attribut id=\"{ref_id}\")"

    if doc.id_descendants:
        alias_pat = "|".join(re.escape(a) for a in sorted(aliases))
        getter_pat = rf"(?:document\.getElementById|(?:{alias_pat}))" if alias_pat else r"document\.getElementById"

        clobbered_ids: set[str] = set()
        # Direct call clobber: $('ammoBig').textContent = ... or document.getElementById('ammoBig').replaceChildren(...)
        for cm in re.finditer(
            rf"""{getter_pat}\(\s*['"]([A-Za-z0-9_-]+)['"]\s*\)\s*(?:\?\.)?\s*(?:\.(?:textContent|innerText)\s*=|\.replaceChildren\s*\()""",
            js_clean,
        ):
            clobbered_ids.add(cm.group(1))
        # Helper call clobber: setText('ammoBig', ...)
        for th in text_helpers:
            for tm in re.finditer(rf"""(?<![.\w$]){re.escape(th)}\(\s*['"]([A-Za-z0-9_-]+)['"]\s*,""", js_clean):
                clobbered_ids.add(tm.group(1))
        # Local-block-scoped variable clobber: `const el = $('ammoBig'); ... el.textContent = ...` in SAME block only!
        for vm in re.finditer(
            rf"""\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*{getter_pat}\(\s*['"]([A-Za-z0-9_-]+)['"]\s*\)""",
            js_clean,
        ):
            vname, vid = vm.group(1), vm.group(2)
            if vid not in doc.id_descendants:
                continue
            local_win = _extract_local_block_window(js_clean, vm.end(), vname)
            if re.search(rf"""(?<![.\w$]){re.escape(vname)}\s*(?:\?\.)?\s*(?:\.(?:textContent|innerText)\s*=|\.replaceChildren\s*\()""", local_win):
                clobbered_ids.add(vid)

        for pid in sorted(clobbered_ids):
            children = doc.id_descendants.get(pid)
            if not children:
                continue
            for cid in sorted(children):
                if cid in created_ids:
                    continue
                if re.search(rf"""['"]#?{re.escape(cid)}['"]""", js_clean):
                    return (
                        f"conflit DOM destructif : '#{pid}' contient l'enfant '#{cid}' dans le HTML, "
                        f"mais le script écrase #{pid}.textContent ce qui supprime '#{cid}' du DOM (erreur null) — "
                        f"sépare '#{pid}' et '#{cid}' en deux balises <span> sœurs dans un conteneur parent"
                    )
    return ""


def _check_3d_visual_craft(js_text: str) -> str:
    """Ensure rich Three.js 3D apps (>150 lines) include real procedural textures/shaders (not flat grey cubes) and active Raycaster."""
    if not js_text or "THREE.WebGLRenderer" not in js_text:
        return ""
    non_empty_lines = sum(1 for ln in js_text.splitlines() if ln.strip())
    if non_empty_lines < 150:
        return ""
    has_proc_tex = bool(re.search(
        r"\bTHREE\.(?:CanvasTexture|DataTexture|ShaderMaterial|CubeTexture|PMREMGenerator|VideoTexture)\b"
        r"|\bNOVA3D\b"
        r"|\b(?:getPBR|makeCanvasTex|createBuilding|createRaceTrack|createCar|createMotocrossTrack|createMotorcycle|createMotoRaceController|createForestTrailTrack|createBicycle|createBikeRaceController|createHuman|createAnimal|createFarmhouse|setupStudioLighting)\s*\(",
        js_text,
    ))
    if not has_proc_tex:
        return (
            "rendu 3D trop basique (aucune texture procédurale CanvasTexture/ShaderMaterial détectée) : "
            "génère de vraies textures THREE.CanvasTexture 512x512 adaptées au thème (sol/herbe/bois/pierre/façades, ciel dégradé) avec anisotropy pour un rendu riche"
        )
    if "new THREE.Raycaster" in js_text and not re.search(r"\b(?:setFromCamera|\.set\s*\()\b", js_text):
        return (
            "THREE.Raycaster instancié mais jamais appelé (setFromCamera manquant) : "
            "aligne le tir sur le centre du viseur via raycaster.setFromCamera(new THREE.Vector2(0,0), camera)"
        )
    return ""



def check_subject_fidelity(objective: str, html: str) -> str:
    """Hard gate preventing vehicle/genre mismatch (e.g. rendering F1/GT cars on asphalt for a Motocross prompt)."""
    if not objective or not html:
        return ""
    html = re.sub(r"<script\b[^>]*data-nova-vendor[^>]*>[\s\S]*?</script>", "", html, flags=re.I)
    obj_clean = re.sub(r"\b\d+\s*fps\b", "", objective, flags=re.I)
    wants_moto = bool(re.search(
        r"\b(?:motocross|motos?|motocyclettes?|deux[- ]roues|dirt\s*bike|supercross|enduro|freestyle\s+mx)\b",
        obj_clean, re.I,
    ))
    wants_car = bool(re.search(
        r"\b(?:voitures?|automobile|supercar|hypercar|gt3|formule\s*1|monoplace|f1\b)\b",
        obj_clean, re.I,
    ))
    if wants_moto and not wants_car:
        if re.search(r"\bNOVA3D\.(?:createRaceTrack|createCar|createRaceController)\b", html) or re.search(r"['\"](?:supercar|hypercar|gt3|lmp)['\"]", html):
            return (
                "CONTRADICTION SUJET CRITIQUE : l'objectif demande un jeu de MOTOCROSS / MOTOS 3D, "
                "mais index.html utilise NOVA3D.createRaceTrack / createCar / createRaceController (voitures sur asphalte F1) ! "
                "Remplace IMPÉRATIVEMENT par NOVA3D.createMotocrossTrack({layout:'supercross', width:14, bannerText:...}) + "
                "NOVA3D.createMotoRaceController(track, specs, {totalLaps:3}) avec race.bikes (motos cross 3D, pilotes MX articulés, piste terre/boue, tremplins, sauts et figures)."
            )
    return ""

def web_issue(html):
    trimmed = re.sub(r"(?:\s*<!--[\s\S]*?-->\s*)+$", "", html or "")
    if not re.search(r"</body\s*>\s*</html\s*>\s*$", trimmed, re.I):
        return "fin du document HTML manquante"
    doc = Document()
    try:
        doc.feed(html)
        doc.close()
    except (ValueError, AssertionError):
        return "balise HTML illisible"
    if doc.current:
        return "bloc script ou style non terminé"
    if doc.error:
        return doc.error
    cdn_err = _check_external_cdn_scripts(html)
    if cdn_err:
        return cdn_err
    click_trap = _check_overlay_click_trap(html)
    if click_trap:
        return click_trap
    hud_trap = _check_hud_midscreen_trap(html)
    if hud_trap:
        return hud_trap
    canvas_trap = _check_canvas_visual_traps([s for _, s in doc.scripts])
    if canvas_trap:
        return canvas_trap
    css = re.sub(r"/\*.*?\*/", "", "\n".join(doc.styles), flags=re.S)
    frames = set(re.findall(r"@(?:-webkit-)?keyframes\s+([\w-]+)", css, re.I))
    if not doc.external_css and "@import" not in css and "@keyframes" not in "\n".join(s for _,s in doc.scripts):
        reserved = {"none","initial","inherit","unset","revert","linear","ease","ease-in","ease-out","ease-in-out",
                    "normal","reverse","alternate","alternate-reverse","forwards","backwards","both","infinite",
                    "running","paused","step-start","step-end","auto"}
        for decl in re.findall(r"(?:^|[;{\s])animation(?:-name)?\s*:\s*([^;}]+)", css, re.I):
            if "var(" in decl:
                continue
            for part in re.sub(r"[\w-]+\([^()]*\)|!important", " ", decl).split(","):
                for word in part.split():
                    if re.fullmatch(r"[a-zA-Z_][\w-]*", word) and word.lower() not in reserved and word not in frames:
                        return "animation CSS sans @keyframes correspondant : " + word[:64]
    if re.search(r"rotate\([^)]*\)\s*translate[XY]?\(\s*0(?:px|%|em|rem|vw|vh)?\s*(?:,\s*0(?:px|%|em|rem|vw|vh)?\s*)?\)", css, re.I):
        return "animation orbitale CSS inactive : translate(0) a un rayon nul"
    if len(doc.scripts) > 24:
        return "trop de scripts intégrés pour la vérification"
    for _s_idx, (kind, script) in enumerate(doc.scripts):
        # SVG elements do not implement HTMLElement.click(). Limit the check to
        # literal selectors and simple, direct bindings to avoid guessing types.
        bindings = re.finditer(
            r"""\bconst\s+([\w$]+)\s*=\s*document\.(querySelector|getElementById)\(\s*['"]([.#\w-]+)['"]\s*\)""",script)
        for binding in bindings:
            name, method, selector = binding.groups()
            if method == "getElementById":
                selector = "#"+selector
            if selector in doc.svg_selectors and re.search(r"\b"+re.escape(name)+r"\.click\s*\(",script):
                return f"{name} est un SVG sans méthode click(). Utilise un bouton HTML ou une fonction partagée entre clavier et clic."
        if not script.strip():
            continue
        cmd = ["/usr/local/bin/node","--check","--input-type="+("module" if kind=="module" else "commonjs")]
        proc = subprocess.run(cmd, input=script, capture_output=True, text=True, timeout=5,
                              cwd="/tmp", env={"LANG":"C.UTF-8"})
        if proc.returncode:
            line = re.search(r"\[stdin\]:(\d+)", proc.stderr)
            issue = re.search(r"SyntaxError: [^\n]+", proc.stderr)
            snippet = ""
            if line:
                ln = int(line[1])
                slines = script.splitlines()
                if 1 <= ln <= len(slines):
                    snippet = " — code : " + slines[ln - 1].strip()[:120]
            _lbl = doc.script_labels[_s_idx] if _s_idx < len(doc.script_labels) else ""
            _lbl_p = f" ({_lbl})" if _lbl else ""
            return "JavaScript" + _lbl_p + " ligne " + (line[1] if line else "?") + " : " + (issue[0][:120] if issue else "syntaxe invalide") + snippet
    # Check missing DOM IDs & destructive parent .textContent clobber
    all_js = "\n".join(s for _, s in doc.scripts)
    clobber_err = _check_dom_clobber_and_shorthand_ids(doc, all_js)
    if clobber_err:
        return clobber_err
    craft3d_err = _check_3d_visual_craft(all_js)
    if craft3d_err:
        return craft3d_err
    if all_js.strip():
        # Reject lazy placeholder/omission comments (e.g. "// TODO", "// NOTE: Le code complet...", "// ... reste du code")
        lazy_m = re.search(
            r"(?im)(?://|/\*)\s*(?:TODO\b|FIXME\b|XXX\b|\.\.\.|…"
            r"|NOTE\s*:[^\n]{0,80}(?:complet|tronqu|simplifi|omis|manquant|reste|placeholder|r[ée]sum|pour\s+rester)"
            r"|(?:le\s+)?reste\s+du\s+code|code\s+complet\s+(?:ici|omis|à|non)"
            r"|[àa]\s+compl[ée]ter|placeholder|implement\s+here|omitted\s+for\s+brevity)",
            all_js,
        )
        if lazy_m:
            return f"code incomplet ou placeholder détecté ({lazy_m.group(0).strip()[:90]}) : écris 100% du code fonctionnel sans aucun raccourci"
        # Strip comments safely without eating `http://` inside string literals
        js_no_comments = re.sub(
            r'''(`(?:\\.|[^`\\])*`|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/''',
            lambda m: m.group(1) if m.group(1) is not None else "",
            all_js,
        )
        for m in re.finditer(r"\bdocument\.getElementById\(\s*(['\"])([^\'\"\r\n]{1,120})\1\s*\)", js_no_comments):
            ref_id = m.group(2)
            if ref_id not in doc.ids:
                dyn_pat = rf"(?:\.id\s*=\s*['\"]{re.escape(ref_id)}['\"]|id\s*=\s*['\"]{re.escape(ref_id)}['\"]|setAttribute\(\s*['\"]id['\"]\s*,\s*['\"]{re.escape(ref_id)}['\"])"
                if not re.search(dyn_pat, js_no_comments):
                    # v5.5.2: Allow explicitly null-guarded lookups (`?.` or `const x = getElementById(...); if (x) ...`)
                    _after_gid = js_no_comments[m.end():m.end() + 180]
                    _before_gid = js_no_comments[max(0, m.start() - 48):m.start()]
                    if _after_gid.lstrip().startswith(("?.", "&&", "||", "??", "?", "==", "!=", ")")):
                        continue
                    _vm = re.search(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*=\s*$", _before_gid)
                    if _vm:
                        _vn = re.escape(_vm.group(1))
                        if re.search(rf"(?:\bif\s*\(\s*!?\s*{_vn}\b|\b{_vn}\s*(?:\?\.|&&|\|\||\?\?|\?))", _after_gid):
                            continue
                    return f"document.getElementById('{ref_id}') introuvable dans le HTML"

        # Check undefined top-level camelCase helper function calls (catches ReferenceError like updateNextPreview())
        js_no_str = re.sub(r'''`(?:\\.|[^`\\])*`|'(?:\\.|[^'\\])*'|"(?:\\.|[^"\\])*"''', "''", js_no_comments)
        dlg_m = re.search(r"(?:(?<![.\w$])|\b(?:window|self|globalThis)\.)(alert|confirm|prompt)\s*\(", js_no_str)
        if dlg_m:
            dlg_pref = js_no_str[max(0, dlg_m.start() - 16):dlg_m.start()]
            if not re.search(r"\b(?:function|class|get|set)\s*$", dlg_pref):
                return f"{dlg_m.group(1)}() est bloqué dans l'iframe Preview sandboxée (utilise un bandeau/toast ou une modale HTML interne)"
        defined = set(re.findall(r"\bfunction\s+([A-Za-z_$][\w$]*)", js_no_str))
        defined.update(re.findall(r"\b(?:const|let|var)\s+([A-Za-z_$][\w$]*)\b", js_no_str))
        # Any identifier assigned anywhere (handles multi-declarator `const a=1, spawnPiece=()=>...`, `let x; x=()=>...`, `window.fn=...`)
        defined.update(re.findall(r"\b([A-Za-z_$][\w$]*)\s*(?:=(?!=)|:(?!:))", js_no_str))
        for dm in re.finditer(r"\b(?:const|let|var)\s*[{\[]([^}\]]+)[}\]]\s*=", js_no_str):
            defined.update(re.findall(r"\b([A-Za-z_$][\w$]*)\b", dm.group(1)))
        defined.update(re.findall(r"\bclass\s+([A-Za-z_$][\w$]*)", js_no_str))
        # Collect object/class shorthand methods (including multiline params and default `{}` args)
        defined.update(re.findall(r"(?<![.\w$])([a-z][a-z0-9]*[A-Z][A-Za-z0-9_]*)\s*\([^;]{0,160}?\)\s*\{", js_no_str, re.S))
        # Also include function, arrow, and class/object shorthand method parameter names (e.g. showConfirm(msg, onConfirm) {)
        for pm in re.finditer(r"\bfunction(?:\s+[A-Za-z_$][\w$]*)?\s*\(([^)]*)\)|\(([^)]*)\)\s*=>", js_no_str):
            plist = pm.group(1) or pm.group(2) or ""
            defined.update(re.findall(r"\b([A-Za-z_$][\w$]*)\b", plist))
        _ctrl_kw = {"if", "for", "while", "switch", "catch", "with", "return", "throw", "typeof", "await", "new"}
        for mm in re.finditer(r"(?<![.\w$])([A-Za-z_$][\w$]*)\s*\(([^()]{1,220})\)\s*\{", js_no_str):
            if mm.group(1) in _ctrl_kw:
                continue
            defined.update(re.findall(r"\b([A-Za-z_$][\w$]*)\b", mm.group(2)))
        js_globals = {
            "requestAnimationFrame", "cancelAnimationFrame", "setInterval", "clearInterval",
            "setTimeout", "clearTimeout", "parseInt", "parseFloat", "isNaN", "isFinite",
            "encodeURI", "decodeURI", "encodeURIComponent", "decodeURIComponent",
            "getComputedStyle", "matchMedia", "queueMicrotask", "structuredClone",
            "reportError", "createImageBitmap", "requestIdleCallback", "cancelIdleCallback",
            "scrollTo", "scrollBy", "addEventListener", "removeEventListener",
            "AudioContext", "webkitAudioContext", "IntersectionObserver", "ResizeObserver",
            "MutationObserver", "PerformanceObserver", "AbortController", "URLSearchParams",
            "FormData", "CustomEvent", "EventTarget", "ImageData", "Path2D",
            "OffscreenCanvas", "Float32Array", "Uint8Array", "Uint8ClampedArray", "Int32Array",
            "dispatchEvent", "getSelection", "KeyboardEvent", "MouseEvent", "PointerEvent",
            "FocusEvent", "InputEvent", "WheelEvent", "TouchEvent", "HashChangeEvent", "PopStateEvent",
        }
        for cm in re.finditer(r"(?<![.\w$])([a-z][a-z0-9]*[A-Z][A-Za-z0-9_]*)\s*\(", js_no_str):
            fn_name = cm.group(1)
            prefix = js_no_str[max(0, cm.start() - 18):cm.start()]
            if re.search(r"\b(?:function|new|class|get|set|async)\s*$", prefix):
                continue
            # Ignore object/class method shorthand definitions like `foo(a) {`
            after_paren = js_no_str[cm.end():cm.end() + 160]
            if re.match(r"[^;]{0,150}?\)\s*\{", after_paren, re.S):
                defined.add(fn_name)
                continue
            if fn_name not in defined and fn_name not in js_globals:
                # Guard against JS regex literals (e.g. /['"]/g) tricking naive string-stripper into swallowing a real function definition!
                if re.search(rf"(?:\bfunction\s+{re.escape(fn_name)}\s*\(|\b(?:const|let|var)\s+{re.escape(fn_name)}\s*=|\b{re.escape(fn_name)}\s*=\s*(?:async\s*)?(?:function\b|\([^)]*\)\s*=>))", all_js):
                    defined.add(fn_name)
                    continue
                return f"fonction non définie appelée dans le script : {fn_name}()"
    lp_err = _lightpanda_runtime_issue(html)
    if lp_err:
        return lp_err
    # Keep deterministic Node VM physics/Canvas/gravity simulator for <canvas> apps or when Lightpanda is unavailable
    has_three = _html_uses_vendored_three(html) or doc.has_inlined_vendor_three
    if "canvas" in doc.tags or has_three or not os.path.isfile("/usr/local/bin/lightpanda"):
        rt_err = _js_runtime_issue(doc, has_three=has_three)
        if rt_err:
            return rt_err
    return ""


_RUNTIME_SMOKE_JS = r"""
const vm = require('node:vm');
const fs = require('node:fs');
const data = JSON.parse(fs.readFileSync(0, 'utf8'));
const ids = new Set(data.ids || []);
const idsWithChildren = new Set(data.idsWithChildren || []);
const classes = new Set(data.classes || []);
const tags = new Set(data.tags || []);

let canvasDrawCalls = 0;
function makeCtxWebGL(canvas) {
  const g = {
    canvas,
    drawingBufferWidth: (canvas && canvas.width) || 800,
    drawingBufferHeight: (canvas && canvas.height) || 600,
    VERSION: 7938, SHADING_LANGUAGE_VERSION: 35724, VENDOR: 7936, RENDERER: 7937,
    MAX_TEXTURE_SIZE: 3379, MAX_CUBE_MAP_TEXTURE_SIZE: 34076, MAX_RENDERBUFFER_SIZE: 34024, MAX_VIEWPORT_DIMS: 3386,
    MAX_VERTEX_ATTRIBS: 34921, MAX_VERTEX_UNIFORM_VECTORS: 36347, MAX_FRAGMENT_UNIFORM_VECTORS: 36349, MAX_VARYING_VECTORS: 36348,
    MAX_TEXTURE_IMAGE_UNITS: 34930, MAX_VERTEX_TEXTURE_IMAGE_UNITS: 35660, MAX_COMBINED_TEXTURE_IMAGE_UNITS: 35661, MAX_SAMPLES: 36183,
    VIEWPORT: 2978, SCISSOR_BOX: 3088, ACTIVE_UNIFORMS: 35718, ACTIVE_ATTRIBUTES: 35721, LINK_STATUS: 35714, COMPILE_STATUS: 35713,
    FRAMEBUFFER_COMPLETE: 36053, VERTEX_SHADER: 35633, FRAGMENT_SHADER: 35632, TEXTURE_2D: 3553, TEXTURE_CUBE_MAP: 34067,
    ARRAY_BUFFER: 34962, ELEMENT_ARRAY_BUFFER: 34963, STATIC_DRAW: 35044, DYNAMIC_DRAW: 35048, FLOAT: 5126, UNSIGNED_BYTE: 5121,
    UNSIGNED_SHORT: 5123, UNSIGNED_INT: 5125, RGBA: 6408, RGB: 6407, DEPTH_TEST: 2929, BLEND: 3042, CULL_FACE: 2884, TRIANGLES: 4,
    COLOR_BUFFER_BIT: 16384, DEPTH_BUFFER_BIT: 256, STENCIL_BUFFER_BIT: 1024, SRC_ALPHA: 770, ONE_MINUS_SRC_ALPHA: 771,
    LEQUAL: 515, LESS: 513, BACK: 1029, FRONT: 1028, CCW: 2305, CW: 2304, NEAREST: 9728, LINEAR: 9729, CLAMP_TO_EDGE: 33071, REPEAT: 10497,
    UNPACK_FLIP_Y_WEBGL: 37440, UNPACK_PREMULTIPLY_ALPHA_WEBGL: 37441, UNPACK_COLORSPACE_CONVERSION_WEBGL: 37443,
    HIGH_FLOAT: 36338, MEDIUM_FLOAT: 36337, LOW_FLOAT: 36336, HIGH_INT: 36341, MEDIUM_INT: 36340, LOW_INT: 36339,
    getContextAttributes(){ return { alpha:true, antialias:true, depth:true, stencil:true, premultipliedAlpha:true, preserveDrawingBuffer:false, powerPreference:'default' }; },
    getParameter(p){
      if (p === 7938) return 'WebGL 2.0 (Nova Headless)';
      if (p === 35724) return 'WebGL GLSL ES 3.00';
      if (p === 7936 || p === 7937) return 'Nova Headless';
      if (p === 3386) return new Int32Array([4096, 4096]);
      if (p === 2978 || p === 3088) return new Int32Array([0, 0, 800, 600]);
      if (p === 3379 || p === 34076 || p === 34024) return 4096;
      if (p === 36347 || p === 36349) return 256;
      return 16;
    },
    getShaderPrecisionFormat(){ return { rangeMin:127, rangeMax:127, precision:23 }; },
    getExtension(n){
      if (n === 'WEBGL_lose_context') return { loseContext(){}, restoreContext(){} };
      if (n === 'EXT_blend_minmax') return { MIN_EXT: 32775, MAX_EXT: 32776 };
      if (n === 'EXT_texture_filter_anisotropic' || n === 'WEBKIT_EXT_texture_filter_anisotropic') return { MAX_TEXTURE_MAX_ANISOTROPY_EXT: 34047, TEXTURE_MAX_ANISOTROPY_EXT: 34046 };
      if (n === 'OES_vertex_array_object') return { createVertexArrayOES(){ return {}; }, bindVertexArrayOES(){}, deleteVertexArrayOES(){} };
      return null;
    },
    getSupportedExtensions(){ return []; },
    getShaderParameter(){ return true; },
    getProgramParameter(pr, p){ if (p === 35718 || p === 35721) return 0; return true; },
    getShaderInfoLog(){ return ''; },
    getProgramInfoLog(){ return ''; },
    createProgram(){ return {}; }, createShader(){ return {}; }, createBuffer(){ return {}; },
    createTexture(){ return {}; }, createFramebuffer(){ return {}; }, createRenderbuffer(){ return {}; },
    createVertexArray(){ return {}; }, createQuery(){ return {}; }, createSampler(){ return {}; },
    getAttribLocation(){ return 0; }, getUniformLocation(){ return {}; }, getUniformBlockIndex(){ return 0; },
    getActiveUniform(){ return { name:'u', size:1, type:5126 }; }, getActiveAttrib(){ return { name:'a', size:1, type:5126 }; },
    checkFramebufferStatus(){ return 36053; }, isContextLost(){ return false; }, getError(){ return 0; },
    drawArrays(){ canvasDrawCalls++; }, drawElements(){ canvasDrawCalls++; }, clear(){ canvasDrawCalls++; },
    readPixels(){}, finish(){}, flush(){},
  };
  return new Proxy(g, {
    get(t, k){
      if (k in t) return t[k];
      if (typeof k === 'string') {
        if (/^[A-Z0-9_]+$/.test(k)) return 0;
        return function(){};
      }
    }
  });
}
function makeImageData(wOrImg, h) {
  let w = 1, hh = 1;
  if (wOrImg && typeof wOrImg === 'object' && typeof wOrImg.width === 'number') {
    w = Math.max(1, wOrImg.width | 0);
    hh = Math.max(1, (wOrImg.height | 0) || 1);
  } else {
    w = Math.max(1, wOrImg | 0);
    hh = Math.max(1, h | 0);
  }
  const rawBytes = w * hh * 4;
  const maxBytes = 4 * 1024 * 1024;
  const bytes = Math.max(4, Math.min(maxBytes, rawBytes) & ~3);
  return { width: w, height: hh, data: new Uint8ClampedArray(bytes) };
}
function makeCtx2d(canvasEl) {
  const base = {
    canvas: canvasEl || null,
    fillStyle: '', strokeStyle: '', lineWidth: 1, font: '12px sans-serif',
    textAlign: 'left', textBaseline: 'top', globalAlpha: 1, shadowBlur: 0, shadowColor: '',
    shadowOffsetX: 0, shadowOffsetY: 0, lineCap: 'butt', lineJoin: 'miter', miterLimit: 10,
    globalCompositeOperation: 'source-over', imageSmoothingEnabled: true,
    measureText: (s) => ({ width: String(s || '').length * 8 || 10, actualBoundingBoxAscent: 10, actualBoundingBoxDescent: 2 }),
    createLinearGradient: () => ({ addColorStop() {} }),
    createRadialGradient: () => ({ addColorStop() {} }),
    createConicGradient: () => ({ addColorStop() {} }),
    createPattern: () => ({ setTransform() {} }),
    createImageData: (w, h) => makeImageData(w, h),
    getImageData: (x, y, w, h) => makeImageData(w, h),
    getTransform: () => ({ a: 1, b: 0, c: 0, d: 1, e: 0, f: 0 }),
    getLineDash: () => [],
    isPointInPath: () => false,
    isPointInStroke: () => false,
  };
  const checkArgs = new Set(['fillRect','strokeRect','clearRect','arc','moveTo','lineTo','translate']);
  const drawOps = new Set(['fillRect','strokeRect','fill','stroke','arc','fillText','strokeText','drawImage','putImageData','roundRect']);
  return new Proxy(base, {
    get(t, p) {
      if (p in t) return t[p];
      if (checkArgs.has(p) || drawOps.has(p)) {
        return (...args) => {
          if (p === 'putImageData') {
            canvasEl._hadPutImageData = true;
            canvasEl._clearedAfterPut = false;
          } else if (p === 'clearRect' && canvasEl._hadPutImageData) {
            canvasEl._clearedAfterPut = true;
          } else if (p === 'drawImage' && args[0] === canvasEl && canvasEl._clearedAfterPut) {
            throw new Error('Self-blit Canvas après clearRect (écran noir) : utilise un canvas offscreen dédié pour putImageData()');
          }
          if (drawOps.has(p)) canvasDrawCalls++;
          if (checkArgs.has(p)) {
            for (const a of args) {
              if (typeof a === 'number' && Number.isNaN(a)) {
                throw new Error('Coordonnée NaN passée à ctx.' + String(p) + '()');
              }
            }
          }
        };
      }
      return () => {};
    },
    set(t, p, v) { t[p] = v; return true; }
  });
}

let _dispatchDepth = 0;
function _fireListeners(list, evObj, target) {
  if (!list || !list.length || _dispatchDepth >= 8) return true;
  _dispatchDepth++;
  try {
    const e = evObj && typeof evObj === 'object' ? evObj : { type: String(evObj || '') };
    if (!e.target) e.target = target;
    e.currentTarget = target;
    if (typeof e.preventDefault !== 'function') e.preventDefault = () => { e.defaultPrevented = true; };
    if (typeof e.stopPropagation !== 'function') e.stopPropagation = () => {};
    if (typeof e.stopImmediatePropagation !== 'function') e.stopImmediatePropagation = () => {};
    for (const fn of list.slice(0, 12)) {
      if (typeof fn === 'function') fn.call(target, e);
      else if (fn && typeof fn.handleEvent === 'function') fn.handleEvent(e);
    }
    return !e.defaultPrevented;
  } finally {
    _dispatchDepth--;
  }
}

class DOMEvent {
  constructor(type, init = {}) {
    this.type = String(type || '');
    this.bubbles = Boolean(init && init.bubbles);
    this.cancelable = Boolean(init && init.cancelable);
    this.composed = Boolean(init && init.composed);
    this.defaultPrevented = false;
    this.target = null;
    this.currentTarget = null;
    this.timeStamp = fakeNow;
    this.isTrusted = false;
    if (init && typeof init === 'object') {
      for (const [k, v] of Object.entries(init)) {
        if (!(k in this)) this[k] = v;
      }
    }
  }
  preventDefault() { this.defaultPrevented = true; }
  stopPropagation() {}
  stopImmediatePropagation() {}
  composedPath() { return this.target ? [this.target] : []; }
}
class DOMCustomEvent extends DOMEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.detail = init && 'detail' in init ? init.detail : null;
  }
}
class DOMUIEvent extends DOMEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.view = (init && init.view) || null;
    this.detail = (init && init.detail) || 0;
  }
}
class DOMKeyboardEvent extends DOMUIEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.key = (init && init.key) || '';
    this.code = (init && init.code) || '';
    this.keyCode = (init && init.keyCode) || 0;
    this.which = (init && init.which) || this.keyCode;
    this.ctrlKey = Boolean(init && init.ctrlKey);
    this.metaKey = Boolean(init && init.metaKey);
    this.shiftKey = Boolean(init && init.shiftKey);
    this.altKey = Boolean(init && init.altKey);
    this.repeat = Boolean(init && init.repeat);
  }
  getModifierState() { return false; }
}
class DOMMouseEvent extends DOMUIEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.clientX = (init && init.clientX) || 0;
    this.clientY = (init && init.clientY) || 0;
    this.pageX = (init && init.pageX) || this.clientX;
    this.pageY = (init && init.pageY) || this.clientY;
    this.screenX = (init && init.screenX) || 0;
    this.screenY = (init && init.screenY) || 0;
    this.offsetX = (init && init.offsetX) || 0;
    this.offsetY = (init && init.offsetY) || 0;
    this.movementX = (init && init.movementX) || 0;
    this.movementY = (init && init.movementY) || 0;
    this.button = (init && init.button) || 0;
    this.buttons = (init && init.buttons) || 0;
    this.ctrlKey = Boolean(init && init.ctrlKey);
    this.metaKey = Boolean(init && init.metaKey);
    this.shiftKey = Boolean(init && init.shiftKey);
    this.altKey = Boolean(init && init.altKey);
  }
}
class DOMPointerEvent extends DOMMouseEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.pointerId = (init && init.pointerId) || 1;
    this.pointerType = (init && init.pointerType) || 'mouse';
    this.isPrimary = init && 'isPrimary' in init ? Boolean(init.isPrimary) : true;
  }
}
class DOMWheelEvent extends DOMMouseEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.deltaX = (init && init.deltaX) || 0;
    this.deltaY = (init && init.deltaY) || 0;
    this.deltaZ = (init && init.deltaZ) || 0;
    this.deltaMode = (init && init.deltaMode) || 0;
  }
}
class DOMTouchEvent extends DOMUIEvent {
  constructor(type, init = {}) {
    super(type, init);
    this.touches = (init && init.touches) || [];
    this.targetTouches = (init && init.targetTouches) || [];
    this.changedTouches = (init && init.changedTouches) || [];
  }
}
class DOMFocusEvent extends DOMUIEvent {
  constructor(type, init = {}) { super(type, init); this.relatedTarget = (init && init.relatedTarget) || null; }
}
class DOMInputEvent extends DOMUIEvent {
  constructor(type, init = {}) { super(type, init); this.data = (init && init.data) ?? null; this.inputType = (init && init.inputType) || ''; }
}
class DOMHashChangeEvent extends DOMEvent {
  constructor(type, init = {}) { super(type, init); this.oldURL = (init && init.oldURL) || ''; this.newURL = (init && init.newURL) || ''; }
}
class DOMPopStateEvent extends DOMEvent {
  constructor(type, init = {}) { super(type, init); this.state = (init && init.state) ?? null; }
}
class DOMEventTarget {
  constructor() { this._l = {}; }
  addEventListener(ev, fn) { if (typeof fn === 'function') (this._l[ev] = this._l[ev] || []).push(fn); }
  removeEventListener(ev, fn) { if (this._l[ev]) this._l[ev] = this._l[ev].filter(f => f !== fn); }
  dispatchEvent(ev) { return _fireListeners(this._l[ev && ev.type], ev, this); }
}

function makeStyleObj() {
  const props = Object.create(null);
  const methods = {
    setProperty(k, v) { props[String(k)] = String(v ?? ''); },
    getPropertyValue(k) { return props[String(k)] || ''; },
    removeProperty(k) { const old = props[String(k)] || ''; delete props[String(k)]; return old; },
    cssText: '',
  };
  return new Proxy(methods, {
    get(t, p) {
      if (p in t) return t[p];
      if (typeof p === 'string' && p in props) return props[p];
      return '';
    },
    set(t, p, v) {
      if (p === 'cssText') { t.cssText = String(v ?? ''); return true; }
      props[String(p)] = String(v ?? '');
      return true;
    },
  });
}

function makeEl(tag, id) {
  const listeners = {};
  const attrs = {};
  const cls = new Set();
  const style = makeStyleObj();
  const el = {
    nodeType: 1,
    tagName: String(tag || 'DIV').toUpperCase(),
    nodeName: String(tag || 'DIV').toUpperCase(),
    id: id || '', className: '', textContent: '', innerText: '', innerHTML: '',
    value: '', checked: false, disabled: false, hidden: false, open: false, tabIndex: 0,
    href: '', src: '', type: '', name: '', placeholder: '', title: '', role: '', ariaLabel: '',
    width: 300, height: 600, clientWidth: 300, clientHeight: 600, offsetWidth: 300, offsetHeight: 600,
    scrollTop: 0, scrollLeft: 0, scrollWidth: 300, scrollHeight: 600, offsetTop: 0, offsetLeft: 0, offsetParent: null,
    style, dataset: {}, children: [], childNodes: [], parentElement: null, parentNode: null,
    get firstChild() { return this.children[0] || null; },
    get lastChild() { return this.children[this.children.length - 1] || null; },
    get firstElementChild() { return this.children[0] || null; },
    get lastElementChild() { return this.children[this.children.length - 1] || null; },
    nextSibling: null, previousSibling: null, nextElementSibling: null, previousElementSibling: null,
    classList: {
      add(...a){ a.forEach(x=>cls.add(x)); },
      remove(...a){ a.forEach(x=>cls.delete(x)); },
      toggle(x, f){ if(f===undefined){ if(cls.has(x)){cls.delete(x);return false;} cls.add(x);return true; } if(f) cls.add(x); else cls.delete(x); return !!f; },
      contains(x){ return cls.has(x); },
      replace(a, b){ if (cls.has(a)) { cls.delete(a); cls.add(b); return true; } return false; },
      forEach(fn){ cls.forEach(fn); },
      get length(){ return cls.size; },
    },
    _ctx2d: null,
    _ctxGl: null,
    getContext(kind){
      const k = String(kind || '').toLowerCase();
      if (k === 'webgl' || k === 'webgl2' || k === 'experimental-webgl') {
        if (!this._ctxGl) this._ctxGl = makeCtxWebGL(this);
        return this._ctxGl;
      }
      if (!this._ctx2d) this._ctx2d = makeCtx2d(this);
      return this._ctx2d;
    },
    toDataURL(){ return 'data:image/png;base64,'; },
    toBlob(cb){ if (typeof cb === 'function') cb(null); },
    requestPointerLock(){ return Promise.resolve(); },
    requestFullscreen(){ return Promise.resolve(); },
    setPointerCapture(){},
    releasePointerCapture(){},
    scrollIntoView(){}, scrollTo(){}, scrollBy(){},
    getBoundingClientRect: () => ({ left:0, top:0, right:300, bottom:600, width:300, height:600, x:0, y:0 }),
    getClientRects: () => [{ left:0, top:0, right:300, bottom:600, width:300, height:600, x:0, y:0 }],
    setAttribute(k,v){ attrs[k]=String(v); if(k==='id') ids.add(String(v)); },
    getAttribute(k){ return k in attrs ? attrs[k] : null; },
    removeAttribute(k){ delete attrs[k]; },
    hasAttribute(k){ return k in attrs; },
    toggleAttribute(k, f){ const on = f === undefined ? !(k in attrs) : !!f; if (on) attrs[k]=''; else delete attrs[k]; return on; },
    addEventListener(ev, fn){ (listeners[ev]=listeners[ev]||[]).push(fn); },
    removeEventListener(ev, fn){ if (listeners[ev]) listeners[ev] = listeners[ev].filter(f => f !== fn); },
    dispatchEvent(ev){ return _fireListeners(listeners[ev && ev.type], ev, this); },
    appendChild(c){ if(c){ this.children.push(c); this.childNodes.push(c); c.parentNode=this; c.parentElement=this; } return c; },
    append(...a){ a.forEach(c=>this.appendChild(c)); },
    prepend(...a){ a.forEach(c=>this.appendChild(c)); },
    removeChild(c){ return c; }, replaceChild(n,o){ return o; }, replaceWith(){}, after(){}, before(){},
    replaceChildren(...a){ this.children=[]; this.childNodes=[]; a.forEach(c=>this.appendChild(c)); },
    insertBefore(c){ return this.appendChild(c); },
    insertAdjacentHTML(){}, insertAdjacentText(){}, insertAdjacentElement(_pos, c){ return c; },
    remove(){}, focus(){}, blur(){}, select(){}, setSelectionRange(){},
    showModal(){ this.open = true; }, close(){ this.open = false; },
    reset(){}, submit(){}, checkValidity(){ return true; }, reportValidity(){ return true; },
    play(){ return Promise.resolve(); }, pause(){}, load(){},
    animate(){ return { finished: Promise.resolve(), cancel(){}, pause(){}, play(){}, finish(){}, onfinish: null }; },
    click(){ _fireListeners(listeners.click, new DOMMouseEvent('click', { bubbles: true }), this); },
    querySelector(sel){ return doc.querySelector(sel); },
    querySelectorAll(sel){ return doc.querySelectorAll(sel); },
    getElementsByTagName(t){ return doc.getElementsByTagName(t); },
    getElementsByClassName(c){ return doc.getElementsByClassName(c); },
    matches(){ return false; },
    contains(other){ return other === this || this.children.includes(other); },
    closest(){ return null; },
    cloneNode(){ return makeEl(tag, ''); },
  };
  if (el.tagName === 'BUTTON') createdButtons.push(el);
  return el;
}

const createdButtons = [];
const elCache = new Map();
const bodyEl = makeEl('BODY', '');
bodyEl.clientWidth = 1280; bodyEl.clientHeight = 720; bodyEl.offsetWidth = 1280; bodyEl.offsetHeight = 720;
function getOrMake(key, tag, id) {
  if (!elCache.has(key)) {
    const e = makeEl(tag, id);
    e.parentElement = bodyEl;
    e.parentNode = bodyEl;
    if (id && idsWithChildren.has(id)) {
      const ch = makeEl('SPAN', '');
      ch.parentElement = e;
      ch.parentNode = e;
      e.children.push(ch);
      e.childNodes.push(ch);
    }
    elCache.set(key, e);
  }
  return elCache.get(key);
}
const headEl = makeEl('HEAD', '');
const docEl = makeEl('HTML', '');
const domReadyCbs = [];
const rafCbs = [];
let rafSeq = 0;
const keyCbs = [];
const keyUpCbs = [];

const doc = {
  body: bodyEl, head: headEl, documentElement: docEl, readyState: 'complete', title: '',
  hidden: false, visibilityState: 'visible', pointerLockElement: null, fullscreenElement: null,
  exitPointerLock(){ this.pointerLockElement = null; },
  exitFullscreen(){ this.fullscreenElement = null; return Promise.resolve(); },
  createElement: (t) => makeEl(t, ''),
  createElementNS: (_, t) => makeEl(t, ''),
  createTextNode: (t) => ({ textContent: String(t) }),
  createDocumentFragment: () => makeEl('FRAGMENT', ''),
  getElementById: (id) => ids.has(id) ? getOrMake('#' + id, 'CANVAS', id) : null,
  querySelector: (sel) => {
    const s = String(sel || '').trim();
    if (s.startsWith('#')) {
      const id = s.slice(1).split(/[\s.:\[]/)[0];
      return ids.has(id) ? getOrMake('#' + id, 'DIV', id) : null;
    }
    if (s.startsWith('.')) {
      const cl = s.slice(1).split(/[\s.:\[]/)[0];
      return classes.has(cl) ? getOrMake('.' + cl, 'DIV', '') : null;
    }
    if (s.startsWith('[')) return null;
    const tg = s.split(/[\s.#:\[]/)[0].toLowerCase();
    return (!tg || tags.has(tg)) ? getOrMake('tag:' + tg, tg || 'DIV', '') : null;
  },
  querySelectorAll: (sel) => {
    if (String(sel || '').trim().startsWith('[')) return [];
    const o = doc.querySelector(sel);
    return o ? [o] : [];
  },
  getElementsByClassName: (c) => classes.has(c) ? [getOrMake('.' + c, 'DIV', '')] : [],
  getElementsByTagName: (t) => [getOrMake('tag:' + t, t, '')],
  activeElement: bodyEl,
  scrollingElement: docEl,
  styleSheets: [],
  fonts: { ready: Promise.resolve(), add(){}, check: () => true },
  cookie: '', currentScript: null, referrer: '', URL: 'about:srcdoc',
  elementFromPoint: () => bodyEl,
  elementsFromPoint: () => [bodyEl],
  hasFocus: () => true,
  execCommand: () => false,
  getSelection: () => ({ toString: () => '', removeAllRanges(){}, addRange(){} }),
  createRange: () => ({ selectNodeContents(){}, collapse(){}, getBoundingClientRect: () => ({ left:0, top:0, right:0, bottom:0, width:0, height:0 }) }),
  createTreeWalker: () => ({ nextNode: () => null, currentNode: bodyEl }),
  _listeners: {},
  addEventListener(ev, fn) {
    if (typeof fn === 'function') (this._listeners[ev] = this._listeners[ev] || []).push(fn);
    if (ev === 'DOMContentLoaded' && typeof fn === 'function') domReadyCbs.push(fn);
    if (ev === 'keydown' && typeof fn === 'function') keyCbs.push(fn);
    if (ev === 'keyup' && typeof fn === 'function') keyUpCbs.push(fn);
  },
  removeEventListener(ev, fn) {
    if (this._listeners[ev]) this._listeners[ev] = this._listeners[ev].filter(f => f !== fn);
  },
  dispatchEvent(ev) {
    return _fireListeners(this._listeners[ev && ev.type], ev, this);
  },
};

const makeAudioParam = (v) => ({
  value: v,
  setValueAtTime(){ return this; },
  linearRampToValueAtTime(){ return this; },
  exponentialRampToValueAtTime(){ return this; },
  setTargetAtTime(){ return this; },
  cancelScheduledValues(){ return this; },
});
const makeAudioNode = (audioCtx) => ({
  context: audioCtx,
  connect(){ return this; },
  disconnect(){},
  start(){},
  stop(){},
  frequency: makeAudioParam(440),
  detune: makeAudioParam(0),
  gain: makeAudioParam(1),
  Q: makeAudioParam(1),
  pan: makeAudioParam(0),
  threshold: makeAudioParam(-24),
  knee: makeAudioParam(30),
  ratio: makeAudioParam(12),
  attack: makeAudioParam(0.003),
  release: makeAudioParam(0.25),
  type: 'sine',
  buffer: null,
  loop: false,
  curve: null,
  oversample: 'none',
});

let fakeNow = 1000;
const sandbox = {
  document: doc,
  console: { log(){}, warn(){}, error(){}, info(){}, debug(){}, table(){}, group(){}, groupEnd(){}, time(){}, timeEnd(){}, assert(){}, dir(){} },
  innerWidth: 1280, innerHeight: 720, devicePixelRatio: 1,
  // localStorage/sessionStorage getters attached via Object.defineProperty on ctx below to guarantee clean SecurityError
  navigator: { userAgent: 'NovaCheck', language: 'fr-FR', languages: ['fr-FR', 'en-US'], platform: 'Win32', hardwareConcurrency: 4, maxTouchPoints: 0, onLine: true, vibrate(){ return false; }, clipboard: { writeText: async () => {}, readText: async () => '' } },
  location: { href: 'about:srcdoc', origin: 'null', protocol: 'about:', pathname: 'srcdoc', hash: '', search: '', reload(){}, assign(){}, replace(){} },
  history: { length: 1, state: null, pushState(_s, _t, u){ if (u !== undefined && u !== null && String(u) !== '') { const e = new Error("Failed to execute 'pushState' on 'History': A history state object with URL '" + String(u) + "' cannot be created in a document with origin 'null' (about:srcdoc) — protège history.pushState par try/catch"); e.name = 'SecurityError'; throw e; } }, replaceState(_s, _t, u){ if (u !== undefined && u !== null && String(u) !== '') { const e = new Error("Failed to execute 'replaceState' on 'History': origin 'null' (about:srcdoc) — protège history.replaceState par try/catch"); e.name = 'SecurityError'; throw e; } }, back(){}, forward(){}, go(){} },
  alert(){}, confirm(){ return true; }, prompt(){ return ''; }, scrollTo(){}, scrollBy(){}, focus(){}, blur(){},
  performance: { now: () => fakeNow, timeOrigin: 1700000000000, mark(){}, measure(){}, getEntriesByName(){ return []; }, clearMarks(){}, clearMeasures(){} },
  matchMedia: (q) => ({ matches: false, media: String(q || ''), onchange: null, addEventListener(){}, removeEventListener(){}, addListener(){}, removeListener(){} }),
  getComputedStyle: () => new Proxy({ width: '300px', height: '600px', fontSize: '14px', lineHeight: '20px', color: '#ffffff', backgroundColor: '#07090f', getPropertyValue(k) { return (k && k in this) ? String(this[k]) : ''; }, setProperty() {}, removeProperty() { return ''; } }, { get(t, p) { return p in t ? t[p] : ''; } }),
  requestAnimationFrame: (cb) => { if (typeof cb === 'function' && rafCbs.length < 16) rafCbs.push(cb); return ++rafSeq; },
  cancelAnimationFrame: () => {},
  setTimeout: () => 1, clearTimeout: () => {}, setInterval: () => 1, clearInterval: () => {},
  _winListeners: {},
  addEventListener: (ev, fn) => {
    if (typeof fn === 'function') (sandbox._winListeners[ev] = sandbox._winListeners[ev] || []).push(fn);
    if ((ev === 'load' || ev === 'DOMContentLoaded') && typeof fn === 'function') domReadyCbs.push(fn);
    if (ev === 'keydown' && typeof fn === 'function') keyCbs.push(fn);
    if (ev === 'keyup' && typeof fn === 'function') keyUpCbs.push(fn);
  },
  removeEventListener: (ev, fn) => {
    if (sandbox._winListeners[ev]) sandbox._winListeners[ev] = sandbox._winListeners[ev].filter(f => f !== fn);
  },
  dispatchEvent: (ev) => _fireListeners(sandbox._winListeners[ev && ev.type], ev, sandbox),
  DOMParser: class { parseFromString(){ return { body: makeEl('BODY', '') }; } },
  Image: class { constructor(){ this.width=100; this.height=100; } },
  Audio: class { play(){ return Promise.resolve(); } pause(){} },
  AudioContext: class {
    constructor(){ this.state = 'running'; this.sampleRate = 44100; }
    createOscillator(){ return makeAudioNode(this); }
    createGain(){ return makeAudioNode(this); }
    createBiquadFilter(){ return makeAudioNode(this); }
    createDynamicsCompressor(){ return makeAudioNode(this); }
    createStereoPanner(){ return makeAudioNode(this); }
    createWaveShaper(){ return makeAudioNode(this); }
    createAnalyser(){ return Object.assign(makeAudioNode(this), { fftSize: 256, frequencyBinCount: 128, getByteFrequencyData(){}, getByteTimeDomainData(){} }); }
    createBuffer(ch, len, sr){ const n = Math.max(1, Math.min(65536, (len|0)||1024)); const chans = new Map(); return { numberOfChannels: ch||1, length: n, sampleRate: sr||44100, duration: n/(sr||44100), getChannelData(i){ const k=i|0; if(!chans.has(k)) chans.set(k, new Float32Array(n)); return chans.get(k); } }; }
    createBufferSource(){ return makeAudioNode(this); }
    get currentTime(){ return 0; } get destination(){ return makeAudioNode(this); }
    resume(){ this.state = 'running'; return Promise.resolve(); }
    suspend(){ this.state = 'suspended'; return Promise.resolve(); }
    close(){ this.state = 'closed'; return Promise.resolve(); }
  },
  Math, Date, JSON, Array, Object, Number, String, Boolean, RegExp, Map, Set, WeakMap, WeakSet, Promise, Symbol, Error, TypeError, RangeError, ReferenceError,
  Uint8Array, Uint8ClampedArray, Uint16Array, Uint32Array, Int8Array, Int16Array, Int32Array, Float32Array, Float64Array, ArrayBuffer, DataView,
  ImageData: class ImageData {
    constructor(a, b, c) {
      if (a instanceof Uint8ClampedArray) { this.data = a; this.width = b | 0; this.height = (c | 0) || Math.max(1, (a.length / 4 / Math.max(1, this.width)) | 0); }
      else { const img = makeImageData(a, b); this.data = img.data; this.width = img.width; this.height = img.height; }
    }
  },
  Path2D: class Path2D { addPath(){} closePath(){} moveTo(){} lineTo(){} bezierCurveTo(){} quadraticCurveTo(){} arc(){} arcTo(){} ellipse(){} rect(){} roundRect(){} },
  DOMMatrix: class DOMMatrix { constructor(){ this.a=1;this.b=0;this.c=0;this.d=1;this.e=0;this.f=0; } },
  OffscreenCanvas: class OffscreenCanvas { constructor(w,h){ this.width=w||300;this.height=h||150; } getContext(){ return makeCtx2d(this); } },
  ResizeObserver: class ResizeObserver { observe(){} unobserve(){} disconnect(){} },
  IntersectionObserver: class IntersectionObserver { observe(){} unobserve(){} disconnect(){} takeRecords(){ return []; } },
  MutationObserver: class MutationObserver { observe(){} disconnect(){} takeRecords(){ return []; } },
  PerformanceObserver: class PerformanceObserver { observe(){} disconnect(){} takeRecords(){ return []; } },
  EventTarget: DOMEventTarget,
  Event: DOMEvent,
  CustomEvent: DOMCustomEvent,
  UIEvent: DOMUIEvent,
  KeyboardEvent: DOMKeyboardEvent,
  MouseEvent: DOMMouseEvent,
  PointerEvent: DOMPointerEvent,
  WheelEvent: DOMWheelEvent,
  TouchEvent: DOMTouchEvent,
  FocusEvent: DOMFocusEvent,
  InputEvent: DOMInputEvent,
  HashChangeEvent: DOMHashChangeEvent,
  PopStateEvent: DOMPopStateEvent,
  SubmitEvent: DOMEvent,
  ClipboardEvent: DOMEvent,
  DragEvent: DOMMouseEvent,
  TransitionEvent: DOMEvent,
  AnimationEvent: DOMEvent,
  ErrorEvent: DOMEvent,
  MessageEvent: DOMEvent,
  MediaQueryListEvent: DOMEvent,
  StorageEvent: DOMEvent,
  Node: class Node {},
  Element: class Element {},
  HTMLElement: class HTMLElement {},
  SVGElement: class SVGElement {},
  HTMLCanvasElement: class HTMLCanvasElement {},
  HTMLInputElement: class HTMLInputElement {},
  HTMLSelectElement: class HTMLSelectElement {},
  HTMLTextAreaElement: class HTMLTextAreaElement {},
  HTMLOptionElement: class HTMLOptionElement {},
  HTMLAnchorElement: class HTMLAnchorElement {},
  HTMLIFrameElement: class HTMLIFrameElement {},
  HTMLDivElement: class HTMLDivElement {},
  HTMLSpanElement: class HTMLSpanElement {},
  HTMLButtonElement: class HTMLButtonElement {},
  HTMLFormElement: class HTMLFormElement {},
  HTMLImageElement: class HTMLImageElement {},
  HTMLMediaElement: class HTMLMediaElement {},
  HTMLVideoElement: class HTMLVideoElement {},
  HTMLAudioElement: class HTMLAudioElement {},
  Document: class Document {},
  DocumentFragment: class DocumentFragment {},
  Window: class Window {},
  DOMRect: class DOMRect { constructor(x=0,y=0,w=0,h=0){ this.x=x;this.y=y;this.width=w;this.height=h;this.left=x;this.top=y;this.right=x+w;this.bottom=y+h; } },
  NodeFilter: { SHOW_ALL: 0xFFFFFFFF, SHOW_ELEMENT: 1, SHOW_TEXT: 4, FILTER_ACCEPT: 1, FILTER_REJECT: 2, FILTER_SKIP: 3 },
  CSS: { supports: () => true, escape: (s) => String(s).replace(/([^\w-])/g, '\\$1') },
  URL: Object.assign(URL, { createObjectURL: () => 'blob:nova-mock', revokeObjectURL: () => {} }),
  URLSearchParams, TextEncoder, TextDecoder, Intl, BigInt, Proxy, Reflect, URIError, SyntaxError, EvalError, WebAssembly,
  ReadableStream: typeof ReadableStream !== 'undefined' ? ReadableStream : class ReadableStream {},
  WritableStream: typeof WritableStream !== 'undefined' ? WritableStream : class WritableStream {},
  TransformStream: typeof TransformStream !== 'undefined' ? TransformStream : class TransformStream {},
  CompressionStream: class CompressionStream { constructor(){ this.readable = {}; this.writable = {}; } },
  DecompressionStream: class DecompressionStream { constructor(){ this.readable = {}; this.writable = {}; } },
  MediaSource: Object.assign(class MediaSource extends DOMEventTarget { constructor(){ super(); this.readyState='closed'; this.sourceBuffers=[]; } addSourceBuffer(){ return Object.assign(new DOMEventTarget(), { updating:false, appendBuffer(){}, remove(){}, abort(){} }); } endOfStream(){} }, { isTypeSupported: () => true }),
  SourceBuffer: class SourceBuffer extends DOMEventTarget {},
  MediaStream: class MediaStream extends DOMEventTarget { getTracks(){ return []; } getVideoTracks(){ return []; } getAudioTracks(){ return []; } },
  MediaRecorder: Object.assign(class MediaRecorder extends DOMEventTarget { start(){} stop(){} pause(){} resume(){} }, { isTypeSupported: () => true }),
  VideoDecoder: Object.assign(class VideoDecoder { constructor(){ this.state='unconfigured'; } configure(){ this.state='configured'; } decode(){} flush(){ return Promise.resolve(); } reset(){} close(){ this.state='closed'; } }, { isConfigSupported: async () => ({ supported: true }) }),
  AudioDecoder: Object.assign(class AudioDecoder { constructor(){ this.state='unconfigured'; } configure(){ this.state='configured'; } decode(){} flush(){ return Promise.resolve(); } reset(){} close(){ this.state='closed'; } }, { isConfigSupported: async () => ({ supported: true }) }),
  VideoEncoder: Object.assign(class VideoEncoder { constructor(){ this.state='unconfigured'; } configure(){ this.state='configured'; } encode(){} flush(){ return Promise.resolve(); } reset(){} close(){ this.state='closed'; } }, { isConfigSupported: async () => ({ supported: true }) }),
  AudioEncoder: Object.assign(class AudioEncoder { constructor(){ this.state='unconfigured'; } configure(){ this.state='configured'; } encode(){} flush(){ return Promise.resolve(); } reset(){} close(){ this.state='closed'; } }, { isConfigSupported: async () => ({ supported: true }) }),
  EncodedVideoChunk: class EncodedVideoChunk { constructor(i={}){ Object.assign(this, i); } },
  EncodedAudioChunk: class EncodedAudioChunk { constructor(i={}){ Object.assign(this, i); } },
  VideoFrame: class VideoFrame { constructor(){ this.codedWidth=640; this.codedHeight=360; } close(){} },
  AudioData: class AudioData { constructor(){ this.numberOfFrames=0; } close(){} },
  Worker: class Worker extends DOMEventTarget { postMessage(){} terminate(){} },
  SharedWorker: class SharedWorker extends DOMEventTarget { constructor(){ super(); this.port = new DOMEventTarget(); } },
  BroadcastChannel: class BroadcastChannel extends DOMEventTarget { postMessage(){} close(){} },
  MessageChannel: class MessageChannel { constructor(){ this.port1 = Object.assign(new DOMEventTarget(), { postMessage(){}, start(){}, close(){} }); this.port2 = Object.assign(new DOMEventTarget(), { postMessage(){}, start(){}, close(){} }); } },
  WebSocket: Object.assign(class WebSocket extends DOMEventTarget { constructor(u){ super(); this.url=u; this.readyState=3; } send(){} close(){} }, { CONNECTING:0, OPEN:1, CLOSING:2, CLOSED:3 }),
  EventSource: class EventSource extends DOMEventTarget { close(){} },
  RTCPeerConnection: class RTCPeerConnection extends DOMEventTarget { close(){} },
  WebGLRenderingContext: class WebGLRenderingContext {},
  WebGL2RenderingContext: class WebGL2RenderingContext {},
  Headers: class Headers { constructor(){ this._m=new Map(); } get(k){ return this._m.get(String(k).toLowerCase())??null; } set(k,v){ this._m.set(String(k).toLowerCase(),String(v)); } has(k){ return this._m.has(String(k).toLowerCase()); } },
  Request: class Request { constructor(u){ this.url=String(u||''); } },
  Response: class Response { constructor(b=''){ this.ok=true; this.status=200; this._b=b; } text(){ return Promise.resolve(String(this._b||'')); } json(){ return Promise.resolve({}); } arrayBuffer(){ return Promise.resolve(new ArrayBuffer(0)); } blob(){ return Promise.resolve(new Blob()); } },
  fetch: () => Promise.resolve({ ok: false, status: 0, headers: new Map(), text: async () => '', json: async () => ({}), arrayBuffer: async () => new ArrayBuffer(0), blob: async () => ({ size: 0 }) }),
  AbortController: class AbortController { constructor(){ this.signal = { aborted: false, addEventListener(){}, removeEventListener(){} }; } abort(){ this.signal.aborted = true; } },
  AbortSignal: class AbortSignal {},
  FormData: class FormData { constructor(){ this._m = new Map(); } append(k,v){ this._m.set(k,v); } set(k,v){ this._m.set(k,v); } get(k){ return this._m.get(k) ?? null; } has(k){ return this._m.has(k); } entries(){ return this._m.entries(); } [Symbol.iterator](){ return this._m.entries(); } },
  Blob: class Blob { constructor(parts = [], opts = {}){ this.size = 0; this.type = opts.type || ''; } text(){ return Promise.resolve(''); } arrayBuffer(){ return Promise.resolve(new ArrayBuffer(0)); } slice(){ return new Blob(); } },
  File: class File { constructor(parts = [], name = '', opts = {}){ this.name = name; this.size = 0; this.type = opts.type || ''; } text(){ return Promise.resolve(''); } arrayBuffer(){ return Promise.resolve(new ArrayBuffer(0)); } },
  FileReader: class FileReader extends DOMEventTarget { readAsText(){} readAsDataURL(){} readAsArrayBuffer(){} },
  structuredClone: (v) => (typeof structuredClone === 'function' ? structuredClone(v) : JSON.parse(JSON.stringify(v))),
  requestIdleCallback: (cb) => { if (typeof cb === 'function') cb({ didTimeout: false, timeRemaining: () => 16 }); return 1; },
  cancelIdleCallback: () => {},
  getSelection: () => ({ toString: () => '', removeAllRanges(){}, addRange(){} }),
  scrollX: 0, scrollY: 0, pageXOffset: 0, pageYOffset: 0, outerWidth: 1280, outerHeight: 720,
  screen: { width: 1280, height: 720, availWidth: 1280, availHeight: 720, colorDepth: 24, pixelDepth: 24 },
  crypto: (() => {
    try {
      const wc = require('node:crypto').webcrypto;
      if (wc && wc.subtle) return wc;
    } catch (_) {}
    return {
      getRandomValues(arr){ for (let i=0;i<arr.length;i++) arr[i]=(Math.random()*256)|0; return arr; },
      randomUUID(){ return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, c => { const r = (Math.random()*16)|0; return (c==='x'?r:(r&0x3|0x8)).toString(16); }); },
      subtle: { digest: async () => new ArrayBuffer(32), importKey: async () => ({}), decrypt: async () => new ArrayBuffer(0), encrypt: async () => new ArrayBuffer(0) },
    };
  })(),
  atob: (s) => Buffer.from(String(s), 'base64').toString('binary'),
  btoa: (s) => Buffer.from(String(s), 'binary').toString('base64'),
  queueMicrotask: (fn) => { if (typeof fn === 'function') Promise.resolve().then(fn); },
  parseInt, parseFloat, isNaN, isFinite, encodeURI, decodeURI, encodeURIComponent, decodeURIComponent,
};
sandbox.window = sandbox;
sandbox.self = sandbox;
sandbox.globalThis = sandbox;
sandbox.webkitAudioContext = sandbox.AudioContext;

try {
  const ctx = vm.createContext(sandbox);
  vm.runInContext(`
    for (const sName of ['localStorage', 'sessionStorage']) {
      Object.defineProperty(globalThis, sName, {
        configurable: true,
        get() { throw new Error("SecurityError: " + sName + " inaccessible dans un iframe sandboxé (entoure-le d'un try/catch)"); }
      });
    }
  `, ctx, { timeout: 200 });
  if (data.vendorThreePath) {
    try {
      const vThree = fs.readFileSync(data.vendorThreePath, 'utf8');
      vm.runInContext(vThree, ctx, { timeout: 1500, filename: 'nova_vendor_three.js' });
    } catch (_) {}
  }
  if (data.vendorNova3dPath) {
    ctx.__NOVA_VM_SMOKE = true;
    try {
      const vN3d = fs.readFileSync(data.vendorNova3dPath, 'utf8');
      vm.runInContext(vN3d, ctx, { timeout: 1500, filename: 'nova_vendor_nova3d.js' });
    } catch (_) {}
  }
  const scriptTimeout = data.vendorNova3dPath ? 2400 : 900;
  const cbTimeout = data.vendorNova3dPath ? 2400 : 800;
  for (const code of data.scripts || []) {
    vm.runInContext(code, ctx, { timeout: scriptTimeout });
  }
  for (const fn of domReadyCbs.slice(0, 6)) {
    ctx.__cb = fn;
    vm.runInContext('__cb()', ctx, { timeout: cbTimeout });
  }
  function stepRafFrames(frameCount, stepMs, wallBudgetMs) {
    const t0 = Date.now();
    const limitMs = wallBudgetMs || (data.vendorNova3dPath ? 3200 : 1800);
    for (let f = 0; f < frameCount; f++) {
      if (rafCbs.length === 0) break;
      if (f >= 12 && (Date.now() - t0) >= limitMs) break;
      fakeNow += stepMs;
      const batch = rafCbs.splice(0, rafCbs.length);
      for (const fn of batch) {
        ctx.__raf = fn;
        ctx.__simTs = fakeNow;
        vm.runInContext('__raf(__simTs)', ctx, { timeout: cbTimeout });
      }
    }
  }
  // Phase 1: Drain 12 real pre-menu frames (catches double-nested rAF crashes like board[r][c] before Play!)
  stepRafFrames(12, 16.67);

  // Phase 2: Click Play/Start button to start gameplay
  const candidateBtns = ['playBtn', 'play-btn', 'btn-play', 'startBtn', 'start-btn', 'btn-start', 'start', 'play', 'btnPlay', 'btnStart'];
  for (const bid of (data.buttonIds || [])) {
    if (/play|start|jouer|begin|go/i.test(bid) && !candidateBtns.includes(bid)) candidateBtns.push(bid);
  }
  let clickedStart = false;
  for (const sid of candidateBtns) {
    if (!ids.has(sid)) continue;
    const b = doc.getElementById(sid);
    if (b && typeof b.click === 'function') {
      ctx.__sbtn = b;
      vm.runInContext('__sbtn.click()', ctx, { timeout: cbTimeout });
      clickedStart = true;
      break;
    }
  }
  if (!clickedStart && createdButtons.length > 0) {
    const dyn = createdButtons.find(b => /jouer|play|start|démarrer|commencer|lancer/i.test(String(b.textContent || '') + ' ' + String(b.className || '')));
    if (dyn && typeof dyn.click === 'function') {
      ctx.__sbtn = dyn;
      vm.runInContext('__sbtn.click()', ctx, { timeout: cbTimeout });
      clickedStart = true;
    }
  }
  if (!clickedStart && (data.buttonIds || []).length > 0) {
    const b = doc.getElementById(data.buttonIds[0]);
    if (b && typeof b.click === 'function') {
      ctx.__sbtn = b;
      vm.runInContext('__sbtn.click()', ctx, { timeout: cbTimeout });
    }
  }

  function probeGravityState() {
    const out = { y: null, counter: null, interval: null };
    try {
      vm.runInContext(`
        __gProbe = { y: null, counter: null, interval: null };
        for (const p of ['currentPiece','activePiece','piece','current','curPiece','player']) {
          try {
            const v = eval(p);
            if (v && typeof v === 'object' && typeof v.y === 'number') { __gProbe.y = v.y; break; }
          } catch (_) {}
        }
        for (const c of ['dropCounter','fallTimer','dropTimer','gravityTimer','fallCounter']) {
          try {
            const v = eval(c);
            if (typeof v === 'number' && !Number.isNaN(v)) { __gProbe.counter = v; break; }
          } catch (_) {}
        }
        for (const iv of ['dropInterval','fallInterval','dropSpeed','gravityInterval']) {
          try {
            const v = eval(iv);
            if (typeof v === 'number' && v > 0) { __gProbe.interval = v; break; }
          } catch (_) {}
        }
      `, ctx, { timeout: 150 });
      if (ctx.__gProbe) return ctx.__gProbe;
    } catch (_) {}
    return out;
  }

  const gStart = probeGravityState();
  // Phase 3: Simulate 150 real 60fps frames (~2.5 seconds of gameplay!) to verify gravity & deltaTime units
  stepRafFrames(150, 16.67);
  const gEnd = probeGravityState();
  if (
    gEnd.interval !== null && gEnd.interval >= 100 &&
    gEnd.counter !== null && gEnd.counter > 0 && gEnd.counter < gEnd.interval * 0.15 &&
    (gStart.y === null || gEnd.y === gStart.y)
  ) {
    throw new Error(
      "gravité figée (unité deltaTime incohérente) : dropCounter=" + gEnd.counter.toFixed(2) +
      " après 2,5 s face à dropInterval=" + gEnd.interval +
      " ms — passe dt en ms (dt * 1000) à update() ou utilise des secondes partout"
    );
  }
  if (
    gStart.y !== null && gEnd.y !== null && gEnd.y === gStart.y &&
    gEnd.interval !== null && gEnd.interval > 0 && gEnd.interval <= 1500 &&
    gEnd.counter !== null && gEnd.counter < gEnd.interval * 0.25
  ) {
    throw new Error(
      "la pièce ne descend pas automatiquement en 2,5 s (y bloqué à " + gEnd.y +
      ", dropCounter=" + gEnd.counter.toFixed(2) + "/" + gEnd.interval + ") — vérifie l'unité de dt dans update()"
    );
  }
  function checkBareLetsNaN() {
    for (const vname of (data.bareLets || [])) {
      if (!/^[A-Za-z_$][\w$]*$/.test(vname)) continue;
      ctx.__nanCheck = false;
      try {
        vm.runInContext('__nanCheck = (typeof ' + vname + ' === "number" && Number.isNaN(' + vname + '))', ctx, { timeout: 100 });
      } catch (_) { continue; }
      if (ctx.__nanCheck) {
        throw new Error("Variable '" + vname + "' vaut NaN (non initialisée à 0 dans init/reset) — la boucle reste figée");
      }
    }
  }
  // Check NaN BEFORE key simulation (catches uninitialized dropCounter += 16 -> NaN during idle loop!)
  checkBareLetsNaN();
  // Simulate common game/UI keyboard inputs (arrows, rotate, space) to catch crashes in key handlers!
  const simKeys = [
    { key: 'Enter', code: 'Enter' },
    { key: ' ', code: 'Space' },
    { key: 'ArrowLeft', code: 'ArrowLeft' },
    { key: 'ArrowRight', code: 'ArrowRight' },
    { key: 'ArrowUp', code: 'ArrowUp' },
    { key: 'ArrowDown', code: 'ArrowDown' },
  ];
  for (const sk of simKeys) {
    for (const kfn of keyCbs.slice(0, 3)) {
      ctx.__kfn = kfn;
      ctx.__kev = { key: sk.key, code: sk.code, repeat: false, preventDefault(){}, stopPropagation(){}, target: bodyEl };
      vm.runInContext('__kfn(__kev)', ctx, { timeout: 600 });
    }
    stepRafFrames(3, 16.67, 400);
    for (const ufn of keyUpCbs.slice(0, 3)) {
      ctx.__ufn = ufn;
      ctx.__uev = { key: sk.key, code: sk.code, preventDefault(){}, stopPropagation(){}, target: bodyEl };
      vm.runInContext('__ufn(__uev)', ctx, { timeout: 600 });
    }
  }
  stepRafFrames(12, 16.67, 500);
  checkBareLetsNaN();
  if (data.requireCanvasDraw && canvasDrawCalls === 0) {
    throw new Error("le canvas n'est jamais dessiné (aucun rendu Canvas 2D actif après démarrage)");
  }
  process.stdout.write('OK');
} catch (err) {
  const msg = String(err && err.message ? err.message : err);
  if (/Script execution timed out/i.test(msg)) {
    process.stderr.write('TIMEOUT: boucle infinie détectée au chargement du script (>600 ms)');
  } else {
    let loc = '';
    const st = String(err && err.stack ? err.stack : '');
    const frames = [...st.matchAll(/evalmachine\.<anonymous>:(\d+)/g)].map(m => parseInt(m[1], 10));
    if (frames.length) {
      const ln = frames[0];
      const caller = frames.length > 1 && frames[1] !== ln ? ' <- appelé depuis L' + frames[1] : '';
      const lines = ((data.scripts || [])[0] || '').split(/\r?\n/);
      const codeLine = (ln >= 1 && ln <= lines.length) ? lines[ln - 1].trim().slice(0, 100) : '';
      let modInfo = '';
      for (let i = Math.min(ln - 1, lines.length - 1); i >= 0; i--) {
        const mm = /^\s*__m\["([^"]+)"\]\s*=\s*\(__e,\s*__r\)\s*=>\s*\{/.exec(lines[i]);
        if (mm) {
          modInfo = mm[1] + ' L' + (ln - i - 1) + ' [bundle L' + ln + ']';
          break;
        }
      }
      loc = ' (' + (modInfo || ('script L' + ln)) + caller + (codeLine ? ' : ' + codeLine : '') + ')';
    }
    process.stderr.write('RUNTIME: ' + (err && err.name ? err.name + ': ' : '') + msg.slice(0, 140) + loc);
  }
  process.exit(1);
}
"""



def _map_bundle_line(html: str, line_no: int) -> str:
    """Map an error line inside inline HTML or an ES Module bundle back to the exact module filename."""
    if not html or line_no <= 0:
        return ""
    lines = html.splitlines()
    idx = min(line_no - 1, len(lines) - 1)
    for i in range(idx, -1, -1):
        m = re.match(r'^\s*__m\["([^"]+)"\]\s*=\s*\(__e,\s*__r\)\s*=>\s*\{', lines[i])
        if m:
            return f"{m.group(1)} L{max(1, idx - i)}"
    return f"HTML L{line_no}"


def _lightpanda_runtime_issue(html: str) -> str:
    """Run the real Lightpanda 1.0.x Zig headless browser (real V8 + real DOM, ~100ms, ~40 MiB) on HTML."""
    import base64
    import http.server
    import threading
    lp_bin = "/usr/local/bin/lightpanda"
    if not os.path.isfile(lp_bin):
        return ""

    # Pure-ASCII init script: enforce about:srcdoc iframe security rules (localStorage/sessionStorage/pushState)
    # and gently polyfill headless-only missing media/WebAudio APIs without touching Lightpanda's real DOM/V8.
    inject_js = (
        "(function(){"
        "var _nStkN=0;var _nLogStk=function(msg,ln,stk){try{if(_nStkN>=3)return;_nStkN++;var p=JSON.stringify({msg:String(msg||'').slice(0,220),line:ln||0,stack:String(stk||'').slice(0,900)});console.warn('__NOVA_STACK__='+btoa(unescape(encodeURIComponent(p))));}catch(_){}};"
        "window.addEventListener('error',function(e){_nLogStk(e.message||(e.error&&e.error.message)||'',e.lineno||0,(e.error&&e.error.stack)||'');});"
        "window.addEventListener('unhandledrejection',function(e){var r=e.reason||{};_nLogStk(r.message||String(r),0,r.stack||'');});"
        "for (const s of ['localStorage','sessionStorage']){"
        "try{Object.defineProperty(window,s,{configurable:true,get:function(){var e=new Error('SecurityError: '+s+' unavailable in sandboxed iframe (wrap in try/catch)');e.name='SecurityError';throw e;}});}catch(_){}"
        "}"
        "if(window.history){for (const h of ['pushState','replaceState']){try{window.history[h]=function(){var e=new Error('SecurityError: history.'+h+' unavailable in sandboxed iframe origin null (wrap in try/catch)');e.name='SecurityError';throw e;};}catch(_){}}}"
        "var _mkP=function(v){return {value:v||0,setValueAtTime:function(){return this;},linearRampToValueAtTime:function(){return this;},exponentialRampToValueAtTime:function(){return this;},setTargetAtTime:function(){return this;},cancelScheduledValues:function(){return this;}};};"
        "var _mkN=function(c){return {context:c,connect:function(){return this;},disconnect:function(){},start:function(){},stop:function(){},frequency:_mkP(440),detune:_mkP(0),gain:_mkP(1),Q:_mkP(1),pan:_mkP(0),threshold:_mkP(-24),knee:_mkP(30),ratio:_mkP(12),attack:_mkP(0.003),release:_mkP(0.25),type:'sine',buffer:null,loop:false,curve:null,oversample:'none'};};"
        "function _AC(){this.state='running';this.sampleRate=44100;this.currentTime=0;this.destination=_mkN(this);}"
        "_AC.prototype.createOscillator=function(){return _mkN(this);};"
        "_AC.prototype.createGain=function(){return _mkN(this);};"
        "_AC.prototype.createBiquadFilter=function(){return _mkN(this);};"
        "_AC.prototype.createDynamicsCompressor=function(){return _mkN(this);};"
        "_AC.prototype.createStereoPanner=function(){return _mkN(this);};"
        "_AC.prototype.createWaveShaper=function(){return _mkN(this);};"
        "_AC.prototype.createAnalyser=function(){var n=_mkN(this);n.fftSize=256;n.frequencyBinCount=128;n.getByteFrequencyData=function(){};n.getByteTimeDomainData=function(){};return n;};"
        "_AC.prototype.createBuffer=function(ch,len,sr){var l=Math.max(1,Math.min(65536,(len|0)||1024));return {numberOfChannels:ch||1,length:l,sampleRate:sr||44100,duration:l/(sr||44100),getChannelData:function(){return new Float32Array(l);}};};"
        "_AC.prototype.createBufferSource=function(){return _mkN(this);};"
        "_AC.prototype.resume=function(){this.state='running';return Promise.resolve();};"
        "_AC.prototype.suspend=function(){this.state='suspended';return Promise.resolve();};"
        "_AC.prototype.close=function(){this.state='closed';return Promise.resolve();};"
        "if(typeof window.AudioContext==='undefined'||!window.AudioContext.prototype||!window.AudioContext.prototype.createStereoPanner){window.AudioContext=_AC;window.webkitAudioContext=_AC;}"
        "if(typeof window.MediaSource==='undefined'){window.MediaSource=Object.assign(function(){this.readyState='closed';this.sourceBuffers=[];this.addEventListener=function(){};this.addSourceBuffer=function(){return {updating:false,appendBuffer:function(){},remove:function(){},addEventListener:function(){}};};this.endOfStream=function(){};},{isTypeSupported:function(){return true;}});}"
        "if(typeof HTMLCanvasElement!=='undefined'&&HTMLCanvasElement.prototype&&!HTMLCanvasElement.prototype.captureStream){HTMLCanvasElement.prototype.captureStream=function(){return {id:'nova-mock-stream',active:true,getTracks:function(){return [];},getVideoTracks:function(){return [];},getAudioTracks:function(){return [];},addTrack:function(){},removeTrack:function(){}};};}"
        "if(typeof window.VideoDecoder==='undefined'){window.VideoDecoder=Object.assign(function(){this.state='unconfigured';this.configure=function(){this.state='configured';};this.decode=function(){};this.flush=function(){return Promise.resolve();};this.close=function(){this.state='closed';};},{isConfigSupported:function(){return Promise.resolve({supported:true});}});}"
        "if(typeof window.AudioDecoder==='undefined'){window.AudioDecoder=Object.assign(function(){this.state='unconfigured';this.configure=function(){this.state='configured';};this.decode=function(){};this.flush=function(){return Promise.resolve();};this.close=function(){this.state='closed';};},{isConfigSupported:function(){return Promise.resolve({supported:true});}});}"
        "if(typeof window.TextDecoder==='undefined'){window.TextDecoder=function(){};window.TextDecoder.prototype.decode=function(u){var s='',a=new Uint8Array(u.buffer||u,u.byteOffset||0,u.byteLength||u.length||0);for(var i=0;i<a.length;i++)s+=String.fromCharCode(a[i]);try{return decodeURIComponent(escape(s));}catch(_){return s;}};}"
        "var _nRafC=0;window.requestAnimationFrame=function(cb){if(_nRafC>=12)return 0;_nRafC++;var t=_nRafC*33.34;return setTimeout(function(){cb(t);},5);};window.cancelAnimationFrame=function(id){clearTimeout(id);};"
        "setTimeout(function(){try{var b=document.body;if(!b)return;var els=b.querySelectorAll('*');for(var i=0;i<els.length;i++){var el=els[i];if(/^(SCRIPT|STYLE|NOSCRIPT|TEMPLATE)$/i.test(el.tagName))continue;if(el.hidden||(el.closest&&el.closest('[hidden]')))continue;if(el.children.length===0){var tx=(el.textContent||'').trim();if(/(?:^|[^A-Za-z0-9_])NaN(?:[^A-Za-z0-9_]|$)/.test(tx)){throw new Error('HUD affiche NaN ('+(el.id?'#'+el.id:el.tagName)+': '+tx.slice(0,48)+') - cle JSON WASM/JS incoherente ou variable non initialisee');}}}}catch(e){if(e&&/HUD affiche NaN/.test(e.message))throw e;}},210);"
        "if(typeof window.WebGL2RenderingContext==='undefined'){window.WebGL2RenderingContext=function(){};}"
        "if(typeof window.WebGLRenderingContext==='undefined'){window.WebGLRenderingContext=function(){};}"
        "function _mk2d(cv){var _g={addColorStop:function(){}};var c={canvas:cv,fillStyle:'#000',strokeStyle:'#000',lineWidth:1,font:'12px sans-serif',textAlign:'left',textBaseline:'alphabetic',globalAlpha:1,globalCompositeOperation:'source-over',shadowColor:'transparent',shadowBlur:0,shadowOffsetX:0,shadowOffsetY:0,imageSmoothingEnabled:true};var m={createLinearGradient:function(){return _g;},createRadialGradient:function(){return _g;},createPattern:function(){return {};},measureText:function(t){return {width:String(t||'').length*7};},getImageData:function(x,y,w,h){w=Math.max(1,w|0);h=Math.max(1,h|0);return {width:w,height:h,data:new Uint8ClampedArray(w*h*4)};},createImageData:function(w,h){w=Math.max(1,w|0);h=Math.max(1,h|0);return {width:w,height:h,data:new Uint8ClampedArray(w*h*4)};}};return new Proxy(c,{get:function(t,k){if(k in t)return t[k];if(k in m)return m[k];if(typeof k==='string')return function(){};}});}"
        "function _mkGL(cv){var g={canvas:cv,drawingBufferWidth:(cv&&cv.width)||800,drawingBufferHeight:(cv&&cv.height)||600,VERSION:7938,SHADING_LANGUAGE_VERSION:35724,VENDOR:7936,RENDERER:7937,MAX_TEXTURE_SIZE:3379,MAX_CUBE_MAP_TEXTURE_SIZE:34076,MAX_RENDERBUFFER_SIZE:34024,MAX_VIEWPORT_DIMS:3386,MAX_VERTEX_ATTRIBS:34921,MAX_VERTEX_UNIFORM_VECTORS:36347,MAX_FRAGMENT_UNIFORM_VECTORS:36349,MAX_VARYING_VECTORS:36348,MAX_TEXTURE_IMAGE_UNITS:34930,MAX_VERTEX_TEXTURE_IMAGE_UNITS:35660,MAX_COMBINED_TEXTURE_IMAGE_UNITS:35661,MAX_SAMPLES:36183,VIEWPORT:2978,SCISSOR_BOX:3088,ACTIVE_UNIFORMS:35718,ACTIVE_ATTRIBUTES:35721,LINK_STATUS:35714,COMPILE_STATUS:35713,FRAMEBUFFER_COMPLETE:36053,VERTEX_SHADER:35633,FRAGMENT_SHADER:35632,TEXTURE_2D:3553,TEXTURE_CUBE_MAP:34067,ARRAY_BUFFER:34962,ELEMENT_ARRAY_BUFFER:34963,STATIC_DRAW:35044,DYNAMIC_DRAW:35048,FLOAT:5126,UNSIGNED_BYTE:5121,UNSIGNED_SHORT:5123,UNSIGNED_INT:5125,RGBA:6408,RGB:6407,DEPTH_TEST:2929,BLEND:3042,CULL_FACE:2884,TRIANGLES:4,COLOR_BUFFER_BIT:16384,DEPTH_BUFFER_BIT:256,STENCIL_BUFFER_BIT:1024,SRC_ALPHA:770,ONE_MINUS_SRC_ALPHA:771,LEQUAL:515,LESS:513,BACK:1029,FRONT:1028,CCW:2305,CW:2304,NEAREST:9728,LINEAR:9729,CLAMP_TO_EDGE:33071,REPEAT:10497,UNPACK_FLIP_Y_WEBGL:37440,UNPACK_PREMULTIPLY_ALPHA_WEBGL:37441,UNPACK_COLORSPACE_CONVERSION_WEBGL:37443,HIGH_FLOAT:36338,MEDIUM_FLOAT:36337,LOW_FLOAT:36336,HIGH_INT:36341,MEDIUM_INT:36340,LOW_INT:36339,getContextAttributes:function(){return {alpha:true,antialias:true,depth:true,stencil:true,premultipliedAlpha:true,preserveDrawingBuffer:false,powerPreference:'default'};},getParameter:function(p){if(p===7938)return 'WebGL 2.0 (Nova Headless)';if(p===35724)return 'WebGL GLSL ES 3.00';if(p===7936||p===7937)return 'Nova Headless';if(p===3386)return new Int32Array([4096,4096]);if(p===2978||p===3088)return new Int32Array([0,0,800,600]);if(p===3379||p===34076||p===34024)return 4096;if(p===36347||p===36349)return 256;return 16;},getShaderPrecisionFormat:function(){return {rangeMin:127,rangeMax:127,precision:23};},getExtension:function(n){if(n==='WEBGL_lose_context')return {loseContext:function(){},restoreContext:function(){}};if(n==='EXT_blend_minmax')return {MIN_EXT:32775,MAX_EXT:32776};if(n==='EXT_texture_filter_anisotropic'||n==='WEBKIT_EXT_texture_filter_anisotropic')return {MAX_TEXTURE_MAX_ANISOTROPY_EXT:34047,TEXTURE_MAX_ANISOTROPY_EXT:34046};if(n==='OES_vertex_array_object')return {createVertexArrayOES:function(){return {};},bindVertexArrayOES:function(){},deleteVertexArrayOES:function(){}};return null;},getSupportedExtensions:function(){return [];},getShaderParameter:function(){return true;},getProgramParameter:function(pr,p){if(p===35718||p===35721)return 0;return true;},getShaderInfoLog:function(){return '';},getProgramInfoLog:function(){return '';},createProgram:function(){return {};},createShader:function(){return {};},createBuffer:function(){return {};},createTexture:function(){return {};},createFramebuffer:function(){return {};},createRenderbuffer:function(){return {};},createVertexArray:function(){return {};},createQuery:function(){return {};},createSampler:function(){return {};},getAttribLocation:function(){return 0;},getUniformLocation:function(){return {};},getUniformBlockIndex:function(){return 0;},getActiveUniform:function(){return {name:'u',size:1,type:5126};},getActiveAttrib:function(){return {name:'a',size:1,type:5126};},checkFramebufferStatus:function(){return 36053;},isContextLost:function(){return false;},getError:function(){return 0;},readPixels:function(){},finish:function(){},flush:function(){}};return new Proxy(g,{getPrototypeOf:function(){return window.WebGL2RenderingContext.prototype;},get:function(t,k){if(k in t)return t[k];if(typeof k==='string'){if(/^[A-Z0-9_]+$/.test(k))return 0;return function(){};}}});}"
        "if(typeof HTMLCanvasElement!=='undefined'&&HTMLCanvasElement.prototype){var _og=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(t,o){var r=null;try{if(typeof _og==='function')r=_og.call(this,t,o);}catch(_){}if(r)return r;if(t==='webgl2'||t==='webgl'||t==='experimental-webgl')return _mkGL(this);if(t==='2d')return _mk2d(this);return null;};}"
        "window.addEventListener('load',function(){setTimeout(function(){var ids=['btnPlay','playBtn','play-btn','startBtn','start-btn','btnStart'];for(var i=0;i<ids.length;i++){var b=document.getElementById(ids[i]);if(b&&typeof b.click==='function'){b.click();break;}}},15);});"
        "})();"
    )

    served_html = _rewrite_three_src_for_local_server(html or "")
    body_bytes = served_html.encode("utf-8", errors="replace")
    vendor_three_bytes = _load_vendored_three_bytes() if "/__nova_vendor/three.min.js" in served_html else b""
    vendor_nova3d_bytes = _load_vendored_nova3d_bytes() if "/__nova_vendor/nova3d.min.js" in served_html else b""

    class _OneShotHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/__nova_vendor/nova3d.min.js" and vendor_nova3d_bytes:
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(vendor_nova3d_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(vendor_nova3d_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if self.path == "/__nova_vendor/three.min.js" and vendor_three_bytes:
                self.send_response(200)
                self.send_header("Content-Type", "application/javascript; charset=utf-8")
                self.send_header("Content-Length", str(len(vendor_three_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(vendor_three_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body_bytes)))
                self.end_headers()
                try:
                    self.wfile.write(body_bytes)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                self.send_response(204)
                self.end_headers()

        def log_message(self, *args):
            pass

    srv = http.server.HTTPServer(("127.0.0.1", 0), _OneShotHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        proc = subprocess.run(
            [
                lp_bin, "fetch",
                "--v8-max-heap-mb", "128",
                "--watchdog-ms", "2500",
                "--wait-until", "done",
                "--wait-ms", "320",
                "--log-level", "warn",
                "--inject-script", inject_js,
                f"http://127.0.0.1:{port}/",
            ],
            capture_output=True,
            text=True,
            timeout=6.0,
            cwd="/tmp",
            env={"LANG": "C.UTF-8", "HOME": "/tmp"},
        )
    except subprocess.TimeoutExpired:
        return "boucle infinie détectée dans le navigateur headless Lightpanda (>6 s)"
    except Exception:
        return ""
    finally:
        try:
            srv.shutdown()
            srv.server_close()
        except Exception:
            pass

    stderr = (proc.stderr or "").strip()
    if "watchdog" in stderr.lower() and "terminat" in stderr.lower():
        return "boucle infinie détectée dans le JavaScript (watchdog Lightpanda >2,5 s)"

    # Precompute vendor <script data-nova-vendor=...> ranges and user inline <script> start line
    _html_lines = html.splitlines()
    _vendor_ranges: list[tuple[int, int]] = []
    for _vm in re.finditer(r"<script\b[^>]*data-nova-vendor=[^>]*>[\s\S]*?</script>", html, re.I):
        _vs = html[:_vm.start()].count("\n") + 1
        _ve = html[:_vm.end()].count("\n") + 1
        _vendor_ranges.append((_vs, _ve))
    _user_sc_start: int | None = None
    _best_sc_len = -1
    for _um in re.finditer(r"<script(?![^>]*\b(?:src|data-nova-vendor)=)[^>]*>([\s\S]*?)</script>", html, re.I):
        if len(_um.group(1)) > _best_sc_len:
            _best_sc_len = len(_um.group(1))
            _user_sc_start = html[:_um.start(1)].count("\n") + 1

    def _in_vendor(lno: int) -> bool:
        return any(a <= lno <= b for a, b in _vendor_ranges)

    def _fmt_user_loc(lno: int, fn_name: str = "") -> str:
        if lno <= 0:
            return ""
        mapped = _map_bundle_line(html, lno)
        # Prefer script-relative line when inside user inline <script> (immune to bundled vendor offset!)
        if mapped.startswith("HTML L") and _user_sc_start and lno >= _user_sc_start and not _in_vendor(lno):
            sc_lno = lno - _user_sc_start + 1
            loc_s = f"script L{sc_lno}"
        else:
            loc_s = mapped or f"L{lno}"
        if fn_name:
            loc_s += f" dans {fn_name}()"
        if 1 <= lno <= len(_html_lines) and not _in_vendor(lno):
            code_ln = _html_lines[lno - 1].strip()
            if code_ln and len(code_ln) <= 140:
                loc_s += f" — code : {code_ln}"
        return f" ({loc_s})"

    # Extract captured __NOVA_STACK__ base64 payloads from Lightpanda console.warn logs
    _stack_infos: list[dict] = []
    for ln in stderr.splitlines():
        ms = re.search(r"__NOVA_STACK__=([A-Za-z0-9+/=]+)", ln)
        if ms:
            try:
                _b = ms.group(1)
                _dec = base64.b64decode(_b + "=" * (-len(_b) % 4)).decode("utf-8", errors="replace")
                _obj = json.loads(_dec)
                if isinstance(_obj, dict):
                    _stack_infos.append(_obj)
            except Exception:
                pass

    def _resolve_from_stack(msg_hint: str, orig_lno: int) -> tuple[int, str]:
        for si in _stack_infos:
            stk = str(si.get("stack") or "")
            if not stk:
                continue
            if msg_hint and si.get("msg") and msg_hint[:30].lower() not in str(si.get("msg")).lower() and str(si.get("msg"))[:30].lower() not in msg_hint.lower():
                continue
            for fm in re.finditer(r"(?:at\s+(?:([A-Za-z0-9_$.]+)\s+\()?)(?:https?://127\.0\.0\.1:\d+/?[^:\s)]*):(\d+):\d+", stk):
                fn_nm = (fm.group(1) or "").strip()
                fln = int(fm.group(2))
                if fln > 0 and not _in_vendor(fln):
                    return fln, fn_nm
        return orig_lno, ""

    page_errs: list[tuple[int, str]] = []
    for ln in stderr.splitlines():
        if "$scope=page_error" in ln or "uncaught exception" in ln.lower():
            mm = re.search(r'(?:message|reason)="([^"]+)"', ln)
            if mm:
                msg = mm.group(1)
            else:
                mb = re.search(r'\b(?:message|reason)=([A-Za-z0-9+/=]{12,})', ln)
                if mb:
                    try:
                        _raw_b64 = mb.group(1); msg = base64.b64decode(_raw_b64 + "=" * (-len(_raw_b64) % 4)).decode("utf-8", errors="replace")
                    except Exception:
                        msg = mb.group(1)
                else:
                    msg = ln[:180]
            is_inject = "url=inject_script" in ln
            lm = re.search(r"\bline=(\d+)", ln)
            loc = ""
            if lm and not is_inject:
                lno = int(lm.group(1))
                if _in_vendor(lno) or lno <= 0:
                    resolved_lno, resolved_fn = _resolve_from_stack(msg, lno)
                else:
                    resolved_lno, resolved_fn = lno, ""
                loc = _fmt_user_loc(resolved_lno, resolved_fn)
            prio = 1 if is_inject else 0
            page_errs.append((prio, f"erreur JavaScript à l'exécution (Lightpanda V8) : {msg[:180]}{loc}"))
    if page_errs:
        page_errs.sort(key=lambda t: t[0])
        return page_errs[0][1]
    return ""

def _js_runtime_issue(doc: Document, has_three: bool = False) -> str:
    """Runs inline non-module scripts in an isolated Node VM (600-900ms limit, 128MB heap, no FS/net) to catch infinite loops and startup ReferenceError/TypeError."""
    runnable = [s for kind, s in doc.scripts if s.strip() and (kind != "module" or not re.search(r"(?m)^\s*(?:import|export)\s+", s))]
    if not runnable:
        return ""
    bare_lets = set()
    joined_js = "\n".join(runnable)
    for m in re.finditer(r"\blet\s+([^;\n{}()]+);", joined_js):
        for part in m.group(1).split(","):
            p = part.strip()
            if "=" not in p and re.fullmatch(r"[A-Za-z_$][\w$]*", p):
                bare_lets.add(p)
    has_canvas = "canvas" in doc.tags
    is_webgl = has_three or bool(re.search(r"THREE\.WebGLRenderer|getContext\(\s*['\"]webgl", joined_js))
    require_canvas_draw = has_canvas and not is_webgl and len(joined_js) > 800
    vendor_three_path = ""
    vendor_nova3d_path = ""
    if has_three:
        for cand in (_NOVA_VENDOR_THREE_PATH, "/opt/ai-platform/data/vendor/three.min.js"):
            if cand and os.path.isfile(cand):
                vendor_three_path = cand
                break
        if "NOVA3D" in joined_js:
            for cand in (_NOVA_VENDOR_NOVA3D_PATH, "/opt/ai-platform/data/vendor/nova3d.min.js"):
                if cand and os.path.isfile(cand):
                    vendor_nova3d_path = cand
                    break
    payload = json.dumps({
        "ids": sorted(doc.ids),
        "idsWithChildren": sorted(doc.ids_with_children),
        "classes": sorted(doc.classes),
        "tags": sorted(doc.tags),
        "buttonIds": doc.button_ids[:12],
        "bareLets": sorted(bare_lets),
        "requireCanvasDraw": require_canvas_draw,
        "vendorThreePath": vendor_three_path,
        "vendorNova3dPath": vendor_nova3d_path,
        "scripts": runnable,
    })
    try:
        proc = subprocess.run(
            ["/usr/local/bin/node", "--max-old-space-size=128", "-e", _RUNTIME_SMOKE_JS],
            input=payload,
            capture_output=True,
            text=True,
            timeout=7.5 if vendor_nova3d_path else 4.5,
            cwd="/tmp",
            env={"LANG": "C.UTF-8"},
        )
    except subprocess.TimeoutExpired:
        return "boucle infinie détectée dans le JavaScript (délai d'exécution dépassé)"
    except FileNotFoundError:
        return ""
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        if err.startswith("TIMEOUT:"):
            return err.split(":", 1)[1].strip()
        if err.startswith("RUNTIME:"):
            return "erreur JavaScript à l'exécution : " + err.split(":", 1)[1].strip()[:260]
        return "erreur JavaScript à l'exécution : " + err[:160]
    return ""

def _repair_llm_json(raw_json: str) -> str:
    """Repair common LLM JSON glitches: unescaped newlines/tabs inside strings and trailing commas."""
    out = []
    in_str = False
    esc = False
    for ch in raw_json:
        if in_str:
            if esc:
                out.append(ch)
                esc = False
            elif ch == "\\":
                out.append(ch)
                esc = True
            elif ch == '"':
                out.append(ch)
                in_str = False
            elif ch == "\n":
                out.append("\\n")
            elif ch == "\r":
                continue
            elif ch == "\t":
                out.append("\\t")
            else:
                out.append(ch)
        else:
            if ch == '"':
                in_str = True
            out.append(ch)
    fixed = "".join(out)
    # Remove trailing commas before } or ]
    fixed = re.sub(r",(\s*[}\]])", r"\1", fixed)
    return fixed


def _parse_block_edits(raw: str) -> dict | None:
    """Fallback parser for <<<EDIT start-end>>> ... <<<END>>> or SEARCH/REPLACE blocks."""
    edits = []
    for m in re.finditer(r"<<<EDIT\s+(\d+)\s*[-:.]+\s*(\d+)>>>\r?\n([\s\S]*?)\r?\n<<<END>>>", raw or ""):
        edits.append({"start": int(m.group(1)), "end": int(m.group(2)), "new": m.group(3)})
    if not edits:
        for m in re.finditer(r"<<<<<<<\s*SEARCH\r?\n([\s\S]*?)\r?\n=======\r?\n([\s\S]*?)\r?\n>>>>>>>\s*REPLACE", raw or ""):
            edits.append({"old": m.group(1), "new": m.group(2)})
    if edits:
        return {"edits": edits, "summary": "Modifications ciblées appliquées."}
    return None


def apply_edits(raw, source, max_span=260):
    """Edit exact, unique spans in the original document, or reject the whole proposal."""
    text = (raw or "").strip().lstrip("\ufeff")
    if text.startswith("~~~"):
        text = text[3:].removeprefix("json").strip().removesuffix("~~~").strip()
    if text.startswith(chr(96)*3):
        text = text[3:].removeprefix("json").strip().removesuffix(chr(96)*3).strip()
    obj = None
    candidates = [text]
    m_fence = re.search(r"```(?:json)?\s*(\{[\s\S]*\})\s*```", raw or "", re.I)
    if m_fence:
        candidates.append(m_fence.group(1))
    if "{" in text and "}" in text:
        candidates.append(text[text.find("{"):text.rfind("}") + 1])
    for cand in candidates:
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            break
        except ValueError:
            try:
                obj = json.loads(_repair_llm_json(cand))
                break
            except ValueError:
                continue
    if obj is None:
        obj = _parse_block_edits(raw or "")
    if obj is None:
        raise ValueError("JSON incomplet ou invalide")
    edits = obj.get("edits") if isinstance(obj,dict) else None
    if not isinstance(edits,list) or not 1 <= len(edits) <= 24:
        raise ValueError("propose 1 à 24 modifications ciblées")
    src_lines = source.splitlines(keepends=True)
    line_offsets = []
    _pos = 0
    for _sl in src_lines:
        line_offsets.append(_pos)
        _pos += len(_sl)

    spans = []
    for edit in edits:
        if not isinstance(edit, dict):
            raise ValueError("chaque modification doit être un objet JSON")
        # Mode A: exact 1-based inclusive line-range edit {"start": L1, "end": L2, "new": "..."}
        if isinstance(edit.get("start"), int) and isinstance(edit.get("end"), int) and isinstance(edit.get("new"), str):
            l1, l2 = edit["start"], edit["end"]
            new_norm = edit["new"].replace("\r\n", "\n")
            if "[REDACTED_SECRET]" in new_norm:
                raise ValueError("un contenu protégé ne peut pas être remplacé")
            if l1 < 1 or l2 < l1 or l2 > len(src_lines):
                raise ValueError(f"plage de lignes invalide ({l1}-{l2} sur {len(src_lines)})")
            if (l2 - l1) > max_span:
                raise ValueError(f"edit trop large (>{max_span} lignes), découpe en plusieurs edits ciblés")
            # Strip accidental " 123| " line-number prefix if model echoed it
            new_lines_clean = [re.sub(r"^\s*\d{1,5}\| ?", "", ln) for ln in new_norm.splitlines()]
            new_clean = "\n".join(new_lines_clean)
            s0 = line_offsets[l1 - 1]
            s1 = line_offsets[l2 - 1] + len(src_lines[l2 - 1].rstrip("\r\n"))
            orig_seg = source[s0:s1]
            if "[REDACTED_SECRET]" in orig_seg:
                raise ValueError("un contenu protégé ne peut pas être remplacé")
            for _tag in ("</script>", "</style>", "</body>", "</html>"):
                if _tag in orig_seg.lower() and _tag not in new_clean.lower():
                    raise ValueError(f"plage {l1}-{l2} supprime la balise critique {_tag} ; ajuste 'end' avant {_tag}")
            spans.append((s0, s1, new_clean))
            continue
        # Mode B: exact unique string edit {"old": "...", "new": "..."}
        if not all(isinstance(edit.get(k), str) for k in ("old", "new")):
            raise ValueError("chaque modification requiert (start, end, new) ou (old, new)")
        old, new = edit["old"], edit["new"]
        if "[REDACTED_SECRET]" in old or "[REDACTED_SECRET]" in new:
            raise ValueError("un contenu protégé ne peut pas être remplacé")
        old_norm = old.replace("\r\n", "\n")
        new_norm = new.replace("\r\n", "\n")
        if not old_norm.strip():
            raise ValueError("le texte à modifier ne peut pas être vide")
        if source.count(old_norm) == 1:
            start = source.index(old_norm)
            spans.append((start, start + len(old_norm), new_norm))
        elif source.count(old_norm) > 1:
            raise ValueError("le texte à modifier doit exister exactement une fois : " + old_norm[:68])
        else:
            old_lines = [l.strip() for l in old_norm.splitlines()]
            k = len(old_lines)
            hits = []
            if k >= 1 and any(old_lines):
                for idx in range(0, len(src_lines) - k + 1):
                    if all(src_lines[idx + j].strip() == old_lines[j] for j in range(k)):
                        s0 = line_offsets[idx]
                        s1 = line_offsets[idx + k - 1] + len(src_lines[idx + k - 1].rstrip("\r\n"))
                        hits.append((s0, s1))
            if len(hits) != 1 and k >= 2:
                # Secondary fuzzy match: collapse internal horizontal whitespace on non-empty lines
                norm_old = [re.sub(r"[ \t]+", " ", l).strip() for l in old_norm.splitlines() if l.strip()]
                if norm_old:
                    src_nonempty = [(idx, re.sub(r"[ \t]+", " ", src_lines[idx]).strip()) for idx in range(len(src_lines)) if src_lines[idx].strip()]
                    nk = len(norm_old)
                    fhits = []
                    for pos in range(0, len(src_nonempty) - nk + 1):
                        if all(src_nonempty[pos + j][1] == norm_old[j] for j in range(nk)):
                            i0 = src_nonempty[pos][0]
                            i1 = src_nonempty[pos + nk - 1][0]
                            s0 = line_offsets[i0]
                            s1 = line_offsets[i1] + len(src_lines[i1].rstrip("\r\n"))
                            fhits.append((s0, s1))
                    if len(fhits) == 1:
                        hits = fhits
            if len(hits) != 1:
                # Tertiary anchor match: unique first-2 & last-2 non-empty lines within max_span with >= 70% token overlap
                norm_old = [re.sub(r"[ \t]+", " ", l).strip() for l in old_norm.splitlines() if l.strip()]
                if len(norm_old) >= 4:
                    src_ne = [(idx, re.sub(r"[ \t]+", " ", src_lines[idx]).strip()) for idx in range(len(src_lines)) if src_lines[idx].strip()]
                    head2 = norm_old[:2]
                    tail2 = norm_old[-2:]
                    old_toks = set(re.findall(r"[A-Za-z0-9_]+", old_norm))
                    ahits = []
                    for p0 in range(0, len(src_ne) - 3):
                        if src_ne[p0][1] == head2[0] and src_ne[p0 + 1][1] == head2[1]:
                            for p1 in range(p0 + 2, min(len(src_ne) - 1, p0 + max_span)):
                                if src_ne[p1][1] == tail2[0] and src_ne[p1 + 1][1] == tail2[1]:
                                    i0 = src_ne[p0][0]
                                    i1 = src_ne[p1 + 1][0]
                                    s0 = line_offsets[i0]
                                    s1 = line_offsets[i1] + len(src_lines[i1].rstrip("\r\n"))
                                    seg_toks = set(re.findall(r"[A-Za-z0-9_]+", source[s0:s1]))
                                    overlap = len(old_toks & seg_toks) / max(1, len(old_toks))
                                    if overlap >= 0.70:
                                        ahits.append((s0, s1))
                                    break
                    if len(ahits) == 1:
                        hits = ahits
            if len(hits) != 1:
                raise ValueError("le texte à modifier doit exister exactement une fois : " + old_norm[:68])
            orig_seg = source[hits[0][0]:hits[0][1]]
            for _tag in ("</script>", "</style>", "</body>", "</html>"):
                if _tag in orig_seg.lower() and _tag not in new_norm.lower():
                    raise ValueError(f"le remplacement supprime la balise critique {_tag}")
            spans.append((hits[0][0], hits[0][1], new_norm))
    end = len(source)
    html = source
    for start, stop, new in sorted(spans, reverse=True):
        if stop > end:
            raise ValueError("deux modifications se chevauchent")
        html = html[:start]+new+html[stop:]
        end = start
    if html == source:
        raise ValueError("aucune modification effective")
    return html, str(obj.get("summary") or "Modifications ciblées appliquées à index.html.")[:4000]

WRITE_VERB_RE = re.compile(
    r"\b(cr[ée]e[rz]?|fais[- ]?moi|fait[- ]?moi|ajoute[rz]?|modifie[rz]?|corrige[rz]?|fix(?:e|er)?|"
    r"remplace[rz]?|supprime[rz]?|efface[rz]?|retire[rz]?|mets?\s+(?:à|a)\s+jour|mets?[- ]?(?:le|la|les|l['’])|"
    r"int[èe]gre[rz]?|r[ée]cup[èe]re[rz]?|am[ée]liore[rz]?|refais|refaire|[ée]cris|[ée]crire|"
    r"impl[ée]mente[rz]?|d[ée]veloppe[rz]?|change[rz]?|d[ée]place[rz]?|anime[rz]?|adapte[rz]?|"
    r"transforme[rz]?|g[ée]n[èe]re[rz]?|installe[rz]?|compile[rz]?|patche[rz]?|coder|code[- ]moi|construis|construire|"
    r"reproduis|reproduire|redessine[rz]?|dessine[rz]?|reparts?\s+de\s+z[ée]ro)\b",
    re.IGNORECASE,
)

QUESTION_HINT_RE = re.compile(
    r"(?:\b(?:o[ùu]\s+(?:est|sont|se\s+trouve)|chemin|dossier|r[ée]pertoire|emplacement|"
    r"trouve\s+pas|introuvable|sur\s+mon\s+pc|en\s+local|explique(?:[- ]moi)?|c['’]est\s+quoi|"
    r"comment\s+(?:ça|ca|cela)?\s*(?:marche|fonctionne|ouvrir|trouver|acc[ée]der)|pourquoi|"
    r"quel(?:le)?s?\s+(?:est|sont|fichier|fichiers|dossier|chemin)|liste\s+les\s+fichiers|"
    r"qu['’]est[- ]ce\s+qu|est[- ]ce\s+que)\b|\?\s*$)",
    re.IGNORECASE,
)


def is_dev_question_only(text: str) -> bool:
    """True when the user is asking a read-only question/path lookup in Dev mode (must NOT rewrite files)."""
    s = (text or "").strip()
    if not s or len(s) > 280:
        return False
    if WRITE_VERB_RE.search(s):
        return False
    return bool(QUESTION_HINT_RE.search(s))


_WEB_SECTION = re.compile(
    r"(?im)^[ \t]*={3,}[ \t]*(?:(FILE|PATCH|DELETE)[ \t]*:[ \t]*([^\r\n=]*?)|"
    r"(END[ \t]+FILES?))[ \t]*={3,}[ \t]*\r?$"
)
_PATCH_MARK = re.compile(
    r"(?im)^[ \t]*(?:(<{3,7}[ \t]*SEARCH)|(={3,7}(?:[ \t]*REPLACE)?)|"
    r"((?:>{3,7}[ \t]*(?:END[ \t]*PATCH|REPLACE)|={3,7}[ \t]*END[ \t]+PATCH)(?:[ \t]*={3,7})?))[ \t]*\r?$"
)
_WEB_EXTS = (".html", ".htm", ".css", ".js", ".mjs", ".svg", ".json", ".md")
_SENSITIVE_FILE_RE = re.compile(r"(?:^|/)(?:\.env(?:\..*)?|[^/]*\.(?:key|pem|p12|pfx)|id_rsa|id_ed25519)$", re.I)


def _norm_rel_web_path(base_dir: str, spec: str) -> str:
    clean = (spec or "").strip().split("#", 1)[0].split("?", 1)[0].strip().replace("\\", "/")
    if not clean or clean.startswith(("http://", "https://", "//", "data:", "blob:", "javascript:")):
        return ""
    joined = clean[1:] if clean.startswith("/") else (f"{base_dir}/{clean}" if base_dir else clean)
    parts: list[str] = []
    for seg in joined.split("/"):
        if not seg or seg == ".":
            continue
        if seg == "..":
            if not parts:
                return ""
            parts.pop()
        else:
            parts.append(seg)
    return "/".join(parts)


def _web_sections(raw: str):
    """Use one set of boundaries for files, edits and deletions. Ignore the final summary."""
    text = (raw or "").replace("\r\n", "\n")
    previous = None
    for marker in _WEB_SECTION.finditer(text):
        if previous:
            yield (*previous[:2], text[previous[2]:marker.start()].strip("\n"))
        if marker[3]:
            return
        path = marker[2].strip().strip("`'\"").replace("\\", "/")
        while path.startswith("./"):
            path = path[2:]
        if (len(path) > 160 or ":" in path or any(p in {"", ".", "..", ".git"} for p in path.split("/"))
                or _SENSITIVE_FILE_RE.search(path) or not path.lower().endswith(_WEB_EXTS)):
            path = ""
        previous = marker[1].upper(), path, marker.end()
    if previous:
        yield (*previous[:2], text[previous[2]:].strip("\n"))


def _unfence(body: str) -> str:
    fence = re.fullmatch(r"[ \t]*```[\w.-]*[ \t]*\n(.*?)\n[ \t]*```[ \t]*", body, re.S)
    return fence[1] if fence else body


def parse_multifile_response(raw: str) -> dict[str, str]:
    return {path: _unfence(body).rstrip() + "\n"
            for kind, path, body in _web_sections(raw)
            if kind == "FILE" and path and _unfence(body).strip()}


def parse_multifile_deletes(raw: str) -> list[str]:
    return list(dict.fromkeys(path for kind, path, _ in _web_sections(raw)
                              if kind == "DELETE" and path.lower().endswith(_WEB_EXTS[:-2])))


def _read_patches(raw: str):
    patches: dict[str, list[tuple[str, str]]] = {}
    errors: list[str] = []
    bad_paths: set[str] = set()
    for kind, path, body in _web_sections(raw):
        if not path:
            errors.append(f"{kind} : chemin relatif interdit ou non pris en charge")
            continue
        if kind == "FILE" and not _unfence(body).strip():
            errors.append(f"FILE `{path}` vide")
        if kind != "PATCH":
            continue
        # A partial hunk must never be silently combined with the next one.
        body = _unfence(body)
        marks = list(_PATCH_MARK.finditer(body))
        pos = 0
        if not marks or len(marks) % 3:
            bad_paths.add(path)
        else:
            for start, sep, end in zip(marks[::3], marks[1::3], marks[2::3]):
                if not (start[1] and sep[2] and end[3]) or body[pos:start.start()].strip():
                    bad_paths.add(path)
                    break
                old = body[start.end()+1:sep.start()].removesuffix("\n")
                new = body[sep.end()+1:end.start()].removesuffix("\n")
                patches.setdefault(path, []).append((old, new))
                pos = end.end()
            if body[pos:].strip():
                bad_paths.add(path)
    for path in sorted(bad_paths):
        patches.pop(path, None)
        errors.append(f"PATCH `{path}` incomplet ou mal formé (<<< SEARCH / === REPLACE / >>> END PATCH)")
    return patches, errors


def parse_multifile_patches(raw: str) -> dict[str, list[tuple[str, str]]]:
    return _read_patches(raw)[0]


def split_truncated_web_response(raw: str) -> tuple[str, str]:
    """If the stream stopped inside a section, keep the prefix, including all earlier FILE blocks."""
    last = None
    for m in _WEB_SECTION.finditer(raw):
        if m[3]:
            return raw, ""
        last = m
    if not last:
        return "", "bloc manquant"
    return raw[:last.start()], last[2].strip()[:160] or "bloc manquant"


def apply_multifile_patches(
    raw: str,
    existing_files: dict[str, str],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Apply `=== PATCH: path ===` hunks onto existing_files. Returns (patched_files_map, applied_paths, errors)."""
    patches, errors = _read_patches(raw)
    patched: dict[str, str] = {}
    applied: list[str] = []
    for rel, hunks in patches.items():
        if rel not in existing_files:
            errors.append(f"PATCH impossible : fichier `{rel}` absent du projet (utilise `=== FILE: {rel} ===`)")
            continue
        cur = existing_files[rel]
        file_ok = True
        for idx, (old_blk, new_blk) in enumerate(hunks, 1):
            hits_exact = cur.find(old_blk)
            if not old_blk.strip() or old_blk == new_blk:
                errors.append(f"PATCH `{rel}` bloc #{idx} : SEARCH vide ou modification identique")
                file_ok = False
                break
            if hits_exact >= 0:
                if cur.find(old_blk, hits_exact + 1) >= 0:
                    errors.append(f"PATCH `{rel}` bloc #{idx} ambigu : ajoute des lignes de contexte uniques")
                    file_ok = False
                    break
                cur = cur.replace(old_blk, new_blk, 1)
                continue
            # Whitespace-trimmed line sequence fallback when unique
            src_lines = cur.splitlines()
            old_lines = [l.strip() for l in old_blk.splitlines() if l.strip()]
            hits = []
            for i in range(len(src_lines)):
                if src_lines[i].strip() != old_lines[0]:
                    continue
                j = i
                k = 0
                while j < len(src_lines) and k < len(old_lines):
                    if not src_lines[j].strip():
                        j += 1
                        continue
                    if src_lines[j].strip() != old_lines[k]:
                        break
                    j += 1
                    k += 1
                if k == len(old_lines):
                    hits.append((i, j))
            if len(hits) == 1:
                a, b = hits[0]
                cur = "\n".join(src_lines[:a] + new_blk.splitlines() + src_lines[b:]) + ("\n" if cur.endswith("\n") else "")
            else:
                errors.append(f"PATCH `{rel}` bloc #{idx} introuvable ({len(hits)} correspondance(s)) — vérifie le texte exact ou renvoie `=== FILE: {rel} ===`")
                file_ok = False
                break
        if file_ok:
            patched[rel] = cur
            applied.append(rel)
    return patched, applied, errors


def web_repair_excerpt(files: dict[str, str], error: str, previous: str = "", wider: bool = False) -> str:
    """Return copyable source near a parser error or a failed search, never a numbered dump."""
    parts = []
    patches = parse_multifile_patches(previous) if "PATCH" in error else {}
    for path, src in files.items():
        loc = re.search(re.escape(path) + r" ligne (\d+)", error)
        miss = re.search(r"PATCH `" + re.escape(path) + r"`(?: bloc #(\d+))?", error)
        if not (loc or miss):
            continue
        lines = src.splitlines()
        center = int(loc[1]) - 1 if loc else 0
        if miss and path in patches:
            hunks = patches[path]
            number = min(len(hunks), int(miss[1] or "1"))
            # A file is patched transactionally. Include earlier edits too if one failed.
            old = hunks[number - 1][0].strip().splitlines()
            if old:
                from difflib import get_close_matches
                anchor = old[0].strip()
                matches = get_close_matches(anchor[:240], [s.strip()[:240] for s in lines], n=1, cutoff=.48)
                if matches:
                    center = next(i for i, line in enumerate(lines) if line.strip()[:240] == matches[0])
            changes = "\n".join(f"Remplacer {a[:240]} par {b[:900]}" for a, b in hunks)
            parts.append(f"Intentions non appliquées pour {path} (recaler sur la source réelle) :\n{changes[:2400]}")
        center = max(0, min(len(lines) - 1, center))
        radius = (36 if wider else 12) if loc else (40 if wider else 18)
        limit = 9600 if wider else 4600
        lo, hi = max(0, center - radius), min(len(lines), center + radius + 1)
        while hi - lo > 1 and len("\n".join(lines[lo:hi])) > limit:
            if center - lo > hi - center - 1:
                lo += 1
            else:
                hi -= 1
        excerpt = "\n".join(lines[lo:hi])
        if len(excerpt) > limit:
            return ""
        parts.append(f"Source réelle de {path} (lignes {lo+1} à {hi}) :\n{excerpt}")
    return "\n\n".join(parts)[:14500]


def compute_reachable_web_files(files: dict[str, str], entry: str = "index.html") -> set[str]:
    """Computes the set of relative web files reachable from entry HTML via <link>, <script>, and ES Module imports."""
    if entry not in files:
        return set(files.keys())
    imp_re = re.compile(r'(?m)^[ \t]*(?:import(?:\s+[\s\S]*?\s+from)?|export\s+(?:\*|\{[^}]+\})\s+from)\s+["\']([^"\']+)["\']')
    no_comment_re = re.compile(r'(`(?:\\.|[^`\\])*`|\'(?:\\.|[^\'\\])*\'|"(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/')
    seen: set[str] = {entry}
    queue: list[str] = [entry]
    while queue:
        cur = queue.pop(0)
        txt = files.get(cur) or ""
        low = cur.lower()
        base_dir = cur.rsplit("/", 1)[0] if "/" in cur else ""
        if low.endswith((".html", ".htm")):
            for m in re.finditer(r'(?is)<(?:link|script)\b[^>]*\b(?:href|src)\s*=\s*["\']([^"\']+)["\']', txt):
                ref = m.group(1).strip()
                if ref.startswith(("http://", "https://", "//", "data:", "#")):
                    continue
                rel = _norm_rel_web_path(base_dir, ref)
                if rel and rel in files and rel not in seen:
                    seen.add(rel)
                    queue.append(rel)
        elif low.endswith((".js", ".mjs")):
            clean = no_comment_re.sub(lambda m: m.group(1) if m.group(1) is not None else "", txt)
            for im in imp_re.finditer(clean):
                spec = im.group(1).strip()
                if spec.startswith(("http://", "https://", "//")):
                    continue
                target = _norm_rel_web_path(base_dir, spec)
                cand = target if target in files else (f"{target}.js" if f"{target}.js" in files else "")
                if cand and cand not in seen:
                    seen.add(cand)
                    queue.append(cand)
    return seen



_TW_UTILITY_RE = re.compile(
    r"^(?:"
    r"(?:(?:sm|md|lg|xl|2xl|hover|focus|dark|active):)+"
    r"(?:grid-cols-\d+|flex|hidden|block|inline-flex|bg-[a-z]+(?:-\d+)?(?:/\d+)?|text-[a-z]+(?:-\d+)?|border-[a-z]+(?:-\d+)?(?:/\d+)?|p[xytrbl]?-\d+|m[xytrbl]?-\d+|gap-\d+)"
    r"|(?:bg|text|border|ring|from|to|via)-(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-(?:50|100|200|300|400|500|600|700|800|900|950)(?:/\d+)?"
    r"|(?:bg|border|text)-(?:black|white)/\d+"
    r"|grid-cols-(?:1|2|3|4|5|6|12)|col-span-\d+|space-[xy]-\d+"
    r"|rounded-(?:xl|2xl|3xl|full)|backdrop-blur(?:-\w+)?"
    r"|tracking-(?:tight|wide|wider|widest)|font-(?:medium|semibold|bold|extrabold)"
    r"|max-w-(?:sm|md|lg|xl|2xl|3xl|4xl|5xl|6xl|7xl)"
    r"|px-(?:3|4|5|6|8|10|12)|py-(?:2|3|4|6|8|10|12|16|20|24)"
    r")$"
)


def extract_css_design_inventory(files: dict[str, str], max_classes: int = 160) -> tuple[list[str], list[str]]:
    """Extract defined CSS class selectors and :root variables from project CSS / <style> blocks."""
    css_parts = [v for k, v in sorted(files.items()) if k.lower().endswith(".css")]
    for k, v in sorted(files.items()):
        if k.lower().endswith((".html", ".htm")):
            for sm in re.finditer(r"<style[^>]*>(.*?)</style>", v, re.I | re.S):
                css_parts.append(sm.group(1))
    all_css = "\n".join(css_parts)
    if not all_css:
        return [], []
    no_cmt = re.sub(r"/\*.*?\*/", "", all_css, flags=re.S)
    raw_cls = re.findall(r"(?<![0-9a-zA-Z_-])\.((?:[a-zA-Z_-]|\\.)(?:[a-zA-Z0-9_-]|\\.)*)", no_cmt)
    seen: list[str] = []
    seen_set: set[str] = set()
    for c in raw_cls:
        clean = re.sub(r"\\(.)", r"\1", c)
        if clean.lower() in ("css", "js", "html", "svg", "png", "jpg", "webp", "woff2", "json"):
            continue
        if clean not in seen_set:
            seen_set.add(clean)
            seen.append(clean)
    vars_found = list(dict.fromkeys(re.findall(r"(--[a-zA-Z0-9_-]+)\s*:", no_cmt)))[:40]
    return seen[:max_classes], vars_found


def _check_undefined_tailwind_classes(files: dict[str, str]) -> str:
    """Catch offline Tailwind utility class hallucinations in HTML/JS when css/style.css defines custom semantic classes."""
    all_css = "\n".join(v for k, v in sorted(files.items()) if k.lower().endswith(".css"))
    for k, v in sorted(files.items()):
        if k.lower().endswith((".html", ".htm")):
            for sm in re.finditer(r"<style[^>]*>(.*?)</style>", v, re.I | re.S):
                all_css += "\n" + sm.group(1)
    if "--tw-" in all_css or len(all_css) > 120000:
        return ""
    defined_list, _ = extract_css_design_inventory(files, max_classes=1000)
    defined_set = set(defined_list)
    if len(defined_set) > 500:
        return ""
    undef_tw: list[str] = []
    undef_seen: set[str] = set()
    class_attr_re = re.compile(r"""(?:class|className)\s*=\s*(?:"([^"]{1,600})"|'([^']{1,600})'|`([^`]{1,600})`)""")
    for rel, content in sorted(files.items()):
        if not rel.lower().endswith((".html", ".htm", ".js", ".mjs")):
            continue
        for m in class_attr_re.finditer(content):
            raw_val = m.group(1) or m.group(2) or m.group(3) or ""
            cleaned = re.sub(r"\$\{[^}]*\}", " ", raw_val)
            for tok in cleaned.split():
                if tok in defined_set or tok in undef_seen:
                    continue
                if _TW_UTILITY_RE.match(tok):
                    undef_seen.add(tok)
                    undef_tw.append(tok)
    if len(undef_tw) >= 6:
        sample_tw = ", ".join(undef_tw[:10])
        sample_real = ", ".join("." + c for c in defined_list[:18]) if defined_list else "classes custom dans css/style.css"
        return (
            f"Incohérence CSS/JS hors-ligne : {len(undef_tw)} classes Tailwind inexistantes dans le CSS ({sample_tw}) — "
            f"Tailwind CDN est bloqué en Preview. Utilise UNIQUEMENT les classes réelles définies dans css/style.css ({sample_real}) "
            f"ou ajoute les styles manquants dans css/style.css"
        )
    return ""


def validate_multifile_web(files: dict[str, str]) -> str:
    """Validates a multi-file ES Module web project and reports ALL issues at once (missing refs + syntax + imports)."""
    if not files:
        return "aucun fichier généré dans la réponse (format attendu : === FILE: chemin ===)"
    errors: list[str] = []
    if "index.html" not in files:
        errors.append("fichier d'entrée index.html manquant")
    else:
        html = files["index.html"]
        trimmed = re.sub(r"(?:\s*<!--[\s\S]*?-->\s*)+$", "", html or "")
        if not re.search(r"</body\s*>\s*</html\s*>\s*$", trimmed, re.I):
            errors.append("index.html tronqué : balises </body></html> manquantes")
        for m in re.finditer(r'(?is)<link\b[^>]*\bhref\s*=\s*["\']([^"\']+)["\'][^>]*>', html):
            tag = m.group(0).lower()
            href = m.group(1).strip()
            if "stylesheet" not in tag or href.startswith(("http://", "https://", "//", "data:")):
                continue
            rel = _norm_rel_web_path("", href)
            if rel and rel not in files:
                errors.append(f"index.html référence une feuille CSS absente : {href} (attendu: {rel})")
        for m in re.finditer(r'(?is)<script\b[^>]*\bsrc\s*=\s*["\']([^"\']+)["\'][^>]*>', html):
            src_ref = m.group(1).strip()
            if src_ref.startswith(("http://", "https://", "//", "data:")):
                continue
            rel = _norm_rel_web_path("", src_ref)
            if rel and rel not in files:
                errors.append(f"index.html référence un script absent : {src_ref} (attendu: {rel})")

    imp_re = re.compile(r'(?m)^[ \t]*(?:import(?:\s+[\s\S]*?\s+from)?|export\s+(?:\*|\{[^}]+\})\s+from)\s+["\']([^"\']+)["\']')
    lazy_re = re.compile(
        r"(?im)(?://|/\*)\s*(?:TODO\b|FIXME\b|XXX\b|\.\.\.|…"
        r"|NOTE\s*:[^\n]{0,80}(?:complet|tronqu|simplifi|omis|manquant|reste|placeholder|r[ée]sum|pour\s+rester)"
        r"|(?:le\s+)?reste\s+du\s+code|code\s+complet\s+(?:ici|omis|à|non)"
        r"|[àa]\s+compl[ée]ter|placeholder|implement\s+here|omitted\s+for\s+brevity)"
    )
    no_comment_re = re.compile(r'(`(?:\\.|[^`\\])*`|\'(?:\\.|[^\'\\])*\'|"(?:\\.|[^"\\])*")|//[^\n]*|/\*[\s\S]*?\*/')
    no_str_re = re.compile(r'`(?:\\.|[^`\\])*`|\'(?:\\.|[^\'\\])*\'|"(?:\\.|[^"\\])*"')

    for rel, content in sorted(files.items()):
        low = rel.lower()
        if not low.endswith((".js", ".mjs")):
            continue
        if lazy_re.search(content):
            lm = lazy_re.search(content)
            errors.append(f"{rel} : code incomplet ou placeholder détecté ({lm.group(0).strip()[:70]})")
        proc = subprocess.run(
            ["/usr/local/bin/node", "--check", "--input-type=module"],
            input=content, capture_output=True, text=True, timeout=5,
            cwd="/tmp", env={"LANG": "C.UTF-8"},
        )
        if proc.returncode:
            line = re.search(r"\[stdin\]:(\d+)", proc.stderr)
            issue = re.search(r"SyntaxError: [^\n]+", proc.stderr)
            errors.append(f"{rel} ligne {line[1] if line else '?'} : {issue[0][:120] if issue else 'syntaxe ES Module invalide'}")
            continue

        no_comments = no_comment_re.sub(lambda m: m.group(1) if m.group(1) is not None else "", content)
        no_str = no_str_re.sub("''", no_comments)
        dlg_m = re.search(r"(?:(?<![.\w$])|\b(?:window|self|globalThis)\.)(alert|confirm|prompt)\s*\(", no_str)
        if dlg_m:
            pref = no_str[max(0, dlg_m.start() - 16):dlg_m.start()]
            if not re.search(r"\b(?:function|class|get|set)\s*$", pref):
                errors.append(f"{rel} : {dlg_m.group(1)}() est bloqué dans l'iframe Preview sandboxée (utilise un toast ou une modale HTML interne)")

        base_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        for im in imp_re.finditer(no_comments):
            spec = im.group(1).strip()
            if spec.startswith(("http://", "https://", "//")):
                errors.append(f"{rel} : import externe interdit ({spec}) — pour Three.js utilise <script src=\"https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js\"></script> dans index.html et le global THREE")
                continue
            target = _norm_rel_web_path(base_dir, spec)
            if not target:
                errors.append(f"{rel} : import invalide ({spec})")
                continue
            if target not in files and f"{target}.js" not in files:
                errors.append(f"{rel} importe '{spec}' (résolu en '{target}') qui n'existe pas dans les fichiers générés")

    # Static ES Module named/default import <-> export consistency check (catches all mismatches in 1 pass!)
    _mod_exports: dict[str, set[str]] = {}
    _mod_star_reexports: dict[str, list[str]] = {}
    _mod_clean: dict[str, str] = {}
    for rel, content in sorted(files.items()):
        if not rel.lower().endswith((".js", ".mjs")):
            continue
        clean = no_comment_re.sub(lambda m: m.group(1) if m.group(1) is not None else "", content)
        _mod_clean[rel] = clean
        ex: set[str] = set()
        for m in re.finditer(r"(?m)^[ \t]*export\s+(?:async\s+)?(?:function\*?|class|const|let|var)\s+([A-Za-z_$][\w$]*)", clean):
            ex.add(m.group(1))
        for m in re.finditer(r"(?m)^[ \t]*export\s+(?:const|let|var)\s*\{([^}]+)\}\s*=", clean):
            for item in m.group(1).split(","):
                t = item.strip().split("=")[0].strip()
                if ":" in t:
                    t = t.split(":", 1)[1].strip()
                t = t.lstrip(".")
                if re.fullmatch(r"[A-Za-z_$][\w$]*", t):
                    ex.add(t)
        for m in re.finditer(r"(?m)^[ \t]*export\s*\{([^}]+)\}(?:\s*from\s*[\"'][^\"']+[\"'])?", clean):
            for item in m.group(1).split(","):
                item = item.strip()
                if not item:
                    continue
                nm = re.match(r"([A-Za-z_$][\w$]*)(?:\s+as\s+([A-Za-z_$][\w$]*))?$", item)
                if nm:
                    ex.add(nm.group(2) or nm.group(1))
        if re.search(r"(?m)^[ \t]*export\s+default\b", clean):
            ex.add("default")
        _mod_exports[rel] = ex
        base_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        stars: list[str] = []
        for m in re.finditer(r'(?m)^[ \t]*export\s+\*\s+from\s+["\']([^"\']+)["\']', clean):
            t = _norm_rel_web_path(base_dir, m.group(1).strip())
            cand = t if t in files else (f"{t}.js" if f"{t}.js" in files else "")
            if cand:
                stars.append(cand)
        _mod_star_reexports[rel] = stars

    for _ in range(4):
        changed = False
        for rel, stars in _mod_star_reexports.items():
            for st in stars:
                add = _mod_exports.get(st, set()) - {"default"}
                before = len(_mod_exports[rel])
                _mod_exports[rel].update(add)
                if len(_mod_exports[rel]) > before:
                    changed = True
        if not changed:
            break

    _named_imp_re = re.compile(r'(?m)^[ \t]*import\s+([\s\S]*?)\s+from\s+["\']([^"\']+)["\']')
    for rel, clean in sorted(_mod_clean.items()):
        base_dir = rel.rsplit("/", 1)[0] if "/" in rel else ""
        for im in _named_imp_re.finditer(clean):
            clause = im.group(1).strip()
            spec = im.group(2).strip()
            if spec.startswith(("http://", "https://", "//")):
                continue
            target = _norm_rel_web_path(base_dir, spec)
            cand = target if target in _mod_exports else (f"{target}.js" if f"{target}.js" in _mod_exports else "")
            if not cand:
                continue
            t_ex = _mod_exports[cand]
            bm = re.search(r"\{([^}]+)\}", clause)
            if bm:
                for item in bm.group(1).split(","):
                    item = item.strip()
                    if not item:
                        continue
                    nm = re.match(r"([A-Za-z_$][\w$]*)(?:\s+as\s+([A-Za-z_$][\w$]*))?$", item)
                    if nm and nm.group(1) not in t_ex:
                        avail = ", ".join(sorted(t_ex)[:10]) or "aucun"
                        errors.append(
                            f"{rel} importe '{nm.group(1)}' depuis {cand} qui ne l'exporte pas (exports disponibles : {avail})"
                        )
            before_brace = clause.split("{", 1)[0].strip().rstrip(",").strip()
            if before_brace and not before_brace.startswith("*") and re.fullmatch(r"[A-Za-z_$][\w$]*", before_brace):
                if "default" not in t_ex:
                    avail = ", ".join(sorted(t_ex)[:10]) or "aucun"
                    errors.append(
                        f"{rel} utilise un import par défaut '{before_brace}' depuis {cand} qui n'a pas d'export default (exports disponibles : {avail})"
                    )

    if "index.html" in files:
        cdn_err = _check_external_cdn_scripts(files["index.html"])
        if cdn_err:
            errors.append(cdn_err)
        all_css = "\n".join(v for k, v in sorted(files.items()) if k.lower().endswith(".css"))
        hud_err = _check_hud_midscreen_trap(files["index.html"], extra_css=all_css)
        if hud_err:
            errors.append(hud_err)
    all_js = [v for k, v in sorted(files.items()) if k.lower().endswith((".js", ".mjs"))]
    if all_js:
        cv_err = _check_canvas_visual_traps(all_js)
        if cv_err:
            errors.append(cv_err)
    tw_err = _check_undefined_tailwind_classes(files)
    if tw_err:
        errors.append(tw_err)

    if errors:
        return " ; ".join(errors[:8])
    return ""
