"""Nova v2.1.0 Universal Visual Preview Renderer.

Generates a sleek, self-contained, zero-backdrop-filter visual preview page (`nova-preview.html`)
for ANY non-HTML project (Rust, TypeScript, Python, C/C++, PHP, Shell, Video/FFmpeg, CLI),
including:
- True 24-bit ANSI TrueColor / 256-color / 16-color terminal output rendering (e.g. half-block 3D frames!)
- Inline embedded visual outputs (images / SVG / MP4 / WebM generated in project)
- Tree-sitter AST interactive file & symbol overview
- Build / Test status badge, command execution log, and copyable Windows PowerShell run command
"""
from __future__ import annotations

import base64
import html as html_lib
import os
import re
from typing import Any, Callable

from ast_intel import extract_ast_outline

ANSI_SGR_RE = re.compile(r"\x1b\[([0-9;]*)m")
ANSI_OTHER_RE = re.compile(r"\x1b(?:\[[0-9;?]*[A-Za-ln-z]|\][^\x07\x1b]*(?:\x07|\x1b\\))")

ANSI_16_FG = {
    30: "#1e293b", 31: "#f87171", 32: "#34d399", 33: "#fbbf24",
    34: "#60a5fa", 35: "#c084fc", 36: "#22d3ee", 37: "#e2e8f0",
    90: "#64748b", 91: "#fca5a5", 92: "#6ee7b7", 93: "#fde047",
    94: "#93c5fd", 95: "#d8b4fe", 96: "#67e8f9", 97: "#ffffff",
}
ANSI_16_BG = {k + 10: v for k, v in ANSI_16_FG.items()}


def _ansi_256_to_rgb(n: int) -> str:
    n = max(0, min(255, n))
    if n < 16:
        base = [
            "#000000", "#800000", "#008000", "#808000", "#000080", "#800080", "#008080", "#c0c0c0",
            "#808080", "#ff0000", "#00ff00", "#ffff00", "#0000ff", "#ff00ff", "#00ffff", "#ffffff",
        ]
        return base[n]
    if n < 232:
        n -= 16
        r = (n // 36) * 51
        g = ((n // 6) % 6) * 51
        b = (n % 6) * 51
        return f"rgb({r},{g},{b})"
    v = 8 + (n - 232) * 10
    return f"rgb({v},{v},{v})"


def ansi_to_html(raw: str, max_chars: int = 120_000) -> str:
    """Safely convert 24-bit TrueColor / 256-color / 16-color ANSI text to escaped HTML spans."""
    text = (raw or "")[:max_chars]
    # Remove cursor/clear-screen control sequences except SGR color sequences
    text = ANSI_OTHER_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")

    out: list[str] = []
    fg = ""
    bg = ""
    bold = False
    pos = 0
    for m in ANSI_SGR_RE.finditer(text):
        chunk = text[pos:m.start()]
        if chunk:
            esc = html_lib.escape(chunk)
            if fg or bg or bold:
                styles = []
                if fg:
                    styles.append(f"color:{fg}")
                if bg:
                    styles.append(f"background:{bg}")
                if bold:
                    styles.append("font-weight:700")
                out.append(f'<span style="{";".join(styles)}">{esc}</span>')
            else:
                out.append(esc)
        pos = m.end()
        codes_str = m.group(1).strip()
        codes = [int(x) for x in codes_str.split(";") if x.isdigit()] if codes_str else [0]
        i = 0
        while i < len(codes):
            c = codes[i]
            if c == 0:
                fg, bg, bold = "", "", False
            elif c == 1:
                bold = True
            elif c == 22:
                bold = False
            elif c == 39:
                fg = ""
            elif c == 49:
                bg = ""
            elif c in ANSI_16_FG:
                fg = ANSI_16_FG[c]
            elif c in ANSI_16_BG:
                bg = ANSI_16_BG[c]
            elif c == 38 and i + 1 < len(codes):
                if codes[i + 1] == 2 and i + 4 < len(codes):
                    r, g, b = min(255, codes[i + 2]), min(255, codes[i + 3]), min(255, codes[i + 4])
                    fg = f"rgb({r},{g},{b})"
                    i += 4
                elif codes[i + 1] == 5 and i + 2 < len(codes):
                    fg = _ansi_256_to_rgb(codes[i + 2])
                    i += 2
            elif c == 48 and i + 1 < len(codes):
                if codes[i + 1] == 2 and i + 4 < len(codes):
                    r, g, b = min(255, codes[i + 2]), min(255, codes[i + 3]), min(255, codes[i + 4])
                    bg = f"rgb({r},{g},{b})"
                    i += 4
                elif codes[i + 1] == 5 and i + 2 < len(codes):
                    bg = _ansi_256_to_rgb(codes[i + 2])
                    i += 2
            i += 1

    tail = text[pos:]
    if tail:
        esc = html_lib.escape(tail)
        if fg or bg or bold:
            styles = []
            if fg:
                styles.append(f"color:{fg}")
            if bg:
                styles.append(f"background:{bg}")
            if bold:
                styles.append("font-weight:700")
            out.append(f'<span style="{";".join(styles)}">{esc}</span>')
        else:
            out.append(esc)
    return "".join(out)


def _detect_stack_and_run_cmd(rels: list[str]) -> tuple[str, str]:
    lows = [r.lower() for r in rels]
    if "cargo.toml" in lows:
        return "Rust (Cargo)", "cargo run --release"
    rs = [r for r in rels if r.lower().endswith(".rs")]
    if rs:
        return "Rust (rustc)", f"rustc --edition=2021 -O {rs[0]} -o app.exe; .\\app.exe"
    ts = [r for r in rels if r.lower().endswith((".ts", ".tsx")) and not r.lower().endswith((".test.ts", ".spec.ts"))]
    if ts:
        return "TypeScript / Bun", f"bun run {ts[0]}"
    py = [r for r in rels if r.lower().endswith(".py") and not os.path.basename(r).startswith("test_")]
    if py:
        return "Python 3", f"python {py[0]}"
    cpp = [r for r in rels if r.lower().endswith((".cpp", ".cc", ".c"))]
    if cpp:
        comp = "g++" if cpp[0].endswith((".cpp", ".cc")) else "gcc"
        return "C / C++", f"{comp} -O2 {cpp[0]} -o app.exe; .\\app.exe"
    php = [r for r in rels if r.lower().endswith(".php")]
    if php:
        return "PHP 8", f"php {php[0]}"
    js = [r for r in rels if r.lower().endswith((".js", ".mjs"))]
    if js:
        return "Node / JS", f"node {js[0]}"
    return "Polyglotte", ""




def _render_markdown_safe_html(md_text: str) -> str:
    """Safe zero-XSS Markdown -> styled dark HTML renderer (headings, bold, inline code, fenced code, lists, pipe tables)."""
    lines = (md_text or "").replace("\r\n", "\n").splitlines()
    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    in_ul = False
    table_rows: list[list[str]] = []

    def _inline(s: str) -> str:
        esc = html_lib.escape(s)
        esc = re.sub(r"`([^`]+)`", r"<code style='background:#161e2e;border:1px solid #26324a;border-radius:4px;padding:1px 5px;font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#93c5fd'>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<strong style='color:#f1f5f9'>\1</strong>", esc)
        return esc

    def _flush_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def _flush_table():
        nonlocal table_rows
        if not table_rows:
            return
        hdr = table_rows[0]
        body = [r for r in table_rows[1:] if not all(re.fullmatch(r"[-:\s]+", c) for c in r)]
        ths = "".join(f"<th style='text-align:left;padding:6px 10px;border-bottom:1px solid #26324a;color:#93c5fd;font-size:11.5px'>{_inline(c)}</th>" for c in hdr)
        trs = []
        for r in body:
            tds = "".join(f"<td style='padding:6px 10px;border-bottom:1px solid #1e293b;color:#cbd5e1;font-size:12px'>{_inline(c)}</td>" for c in r)
            trs.append(f"<tr>{tds}</tr>")
        out.append(f"<div style='overflow-x:auto;margin:10px 0'><table style='width:100%;border-collapse:collapse;background:#0a0f18;border:1px solid #1e293b;border-radius:8px'><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>")
        table_rows = []

    for raw in lines[:240]:
        s = raw.strip()
        if s.startswith("```"):
            _flush_ul(); _flush_table()
            if in_code:
                out.append(f"<pre style='background:#080c14;border:1px solid #1e293b;border-radius:8px;padding:10px 12px;overflow-x:auto;font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#e2e8f0;margin:8px 0'>{html_lib.escape(chr(10).join(code_buf))}</pre>")
                code_buf = []; in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_buf.append(raw)
            continue
        if "|" in s and s.startswith("|") and s.endswith("|"):
            _flush_ul()
            cells = [c.strip() for c in s.strip("|").split("|")]
            table_rows.append(cells)
            continue
        _flush_table()
        if not s:
            _flush_ul()
            continue
        m_h = re.match(r"^(#{1,3})\s+(.+)$", s)
        if m_h:
            _flush_ul()
            lvl = len(m_h.group(1))
            sz = {1: "16px", 2: "14px", 3: "13px"}[lvl]
            col = {1: "#f8fafc", 2: "#93c5fd", 3: "#a5b4fc"}[lvl]
            out.append(f"<div style='font-size:{sz};font-weight:700;color:{col};margin:12px 0 6px'>{_inline(m_h.group(2))}</div>")
            continue
        if re.match(r"^[-*•]\s+", s):
            if not in_ul:
                out.append("<ul style='margin:4px 0 8px 18px;padding:0;color:#cbd5e1;font-size:12.5px;line-height:1.55'>")
                in_ul = True
            out.append(f"<li style='margin:2px 0'>{_inline(re.sub(r'^[-*•]\s+', '', s))}</li>")
            continue
        _flush_ul()
        out.append(f"<p style='margin:4px 0;color:#cbd5e1;font-size:12.5px;line-height:1.58'>{_inline(s)}</p>")

    _flush_ul(); _flush_table()
    if in_code and code_buf:
        out.append(f"<pre style='background:#080c14;border:1px solid #1e293b;border-radius:8px;padding:10px 12px;overflow-x:auto;font-family:ui-monospace,Consolas,monospace;font-size:11.5px;color:#e2e8f0'>{html_lib.escape(chr(10).join(code_buf))}</pre>")
    return "".join(out)


def _extract_security_dashboard_html(terminal_output: str, md_reports: list[tuple[str, str]] | None = None) -> str:
    """Build an interactive SVG Security Score Gauge + Header Matrix + Markdown Report cards when applicable."""
    blocks: list[str] = []
    txt = terminal_output or ""
    m_sc = re.search(r"Security Score:\s*(\d{1,3})/100\s*\(Grade\s*([A-F][+]?)\)", txt)
    if m_sc:
        score = max(0, min(100, int(m_sc.group(1))))
        grade = m_sc.group(2)
        color = "#10b981" if score >= 85 else ("#38bdf8" if score >= 75 else ("#f59e0b" if score >= 55 else "#ef4444"))
        circ = 2 * 3.14159 * 42
        dash = round(circ * score / 100.0, 2)
        m_tgt = re.search(r"Target:\s*(\S+)", txt)
        m_http = re.search(r"HTTP Status:\s*(\d+)\s*\|\s*Total TTFB:\s*(\d+)\s*ms", txt)
        m_ips = re.search(r"Resolved IPs:\s*(.+)", txt)
        tgt_s = html_lib.escape(m_tgt.group(1) if m_tgt else "Cible auditée")
        http_s = f"HTTP {m_http.group(1)} · {m_http.group(2)} ms" if m_http else "Audit réseau"
        ips_s = html_lib.escape((m_ips.group(1) if m_ips else "").strip()[:90])

        rows_html = []
        for hm in re.finditer(r"^\[(PASS|WARN)\]\s*([^:]+):\s*(.*)$", txt, re.M):
            st_ok = hm.group(1) == "PASS"
            badge_c = "#10b981" if st_ok else "#f59e0b"
            badge_bg = "rgba(16,185,129,.12)" if st_ok else "rgba(245,158,11,.12)"
            rows_html.append(
                f"<tr><td><span style='display:inline-block;padding:2px 7px;border-radius:99px;font-size:10px;font-weight:700;"
                f"color:{badge_c};background:{badge_bg};border:1px solid {badge_c}44'>{hm.group(1)}</span></td>"
                f"<td style='font-weight:600;color:#e5e9f0'>{html_lib.escape(hm.group(2).strip())}</td>"
                f"<td style='font-family:monospace;font-size:11px;color:#94a3b8;word-break:break-all'>{html_lib.escape(hm.group(3).strip()[:140])}</td></tr>"
            )
        tbl = (
            "<table style='width:100%;border-collapse:collapse;margin-top:12px;font-size:12px'>"
            "<thead><tr style='text-align:left;color:#64748b;border-bottom:1px solid #1e293b'>"
            "<th style='padding:6px 4px;width:64px'>Statut</th><th style='padding:6px 4px;width:190px'>Contrôle</th><th style='padding:6px 4px'>Valeur observée</th></tr></thead>"
            "<tbody>" + "".join(rows_html) + "</tbody></table>"
        ) if rows_html else ""
        blocks.append(
            f"<section style='background:#0f141e;border:1px solid #1f2a3d;border-radius:14px;padding:18px;margin-bottom:16px'>"
            f"<div style='display:flex;align-items:center;gap:18px;flex-wrap:wrap'>"
            f"<svg width='104' height='104' viewBox='0 0 104 104' style='flex-shrink:0'>"
            f"<circle cx='52' cy='52' r='42' fill='none' stroke='#1e293b' stroke-width='9'/>"
            f"<circle cx='52' cy='52' r='42' fill='none' stroke='{color}' stroke-width='9' stroke-linecap='round' "
            f"stroke-dasharray='{dash} {circ:.2f}' transform='rotate(-90 52 52)'/>"
            f"<text x='52' y='50' text-anchor='middle' fill='{color}' font-size='22' font-weight='800' font-family='system-ui,sans-serif'>{html_lib.escape(grade)}</text>"
            f"<text x='52' y='68' text-anchor='middle' fill='#94a3b8' font-size='11' font-family='monospace'>{score}/100</text>"
            f"</svg>"
            f"<div style='flex:1;min-width:220px'>"
            f"<div style='font-size:11px;letter-spacing:.12em;text-transform:uppercase;color:#38bdf8;font-weight:700'>Audit Sécurité &amp; Réseau en direct</div>"
            f"<div style='font-size:16px;font-weight:700;color:#f1f5f9;margin:4px 0;word-break:break-all'>{tgt_s}</div>"
            f"<div style='font-size:12px;color:#94a3b8;font-family:monospace'>{html_lib.escape(http_s)}"
            + (f" · IP: {ips_s}" if ips_s else "")
            + "</div></div></div>" + tbl + "</section>"
        )

    for rel_md, md_txt in (md_reports or [])[:2]:
        rendered_md = _render_markdown_safe_html(md_txt[:9000])
        blocks.append(
            f"<section style='background:#0f141e;border:1px solid #1f2a3d;border-radius:14px;padding:16px 18px;margin-bottom:16px'>"
            f"<div style='font-size:12px;font-weight:700;color:#818cf8;margin-bottom:8px;font-family:monospace'>📄 {html_lib.escape(rel_md)}</div>"
            f"<div style='max-height:460px;overflow:auto'>{rendered_md}</div>"
            f"</section>"
        )
    return "".join(blocks)

def render_universal_preview_html(
    *,
    project_id: str,
    verdict: str,
    stack_label: str,
    run_cmd: str,
    summary: str,
    last_cmd: str,
    last_exit: int | None,
    terminal_output: str,
    executed_cmds: list[str],
    ast_cards: list[dict[str, Any]],
    media_items: list[dict[str, str]] | None = None,
    md_reports: list[tuple[str, str]] | None = None,
) -> str:
    """Build a crisp, self-contained visual preview HTML page for any non-web project."""
    ok_state = (verdict == "PASS") and (last_exit in (0, None))
    badge_cls = "ok" if ok_state else "fail"
    badge_txt = f"PASS · exit={last_exit if last_exit is not None else 0}" if ok_state else f"FAIL · exit={last_exit}"

    ansi_rendered = ansi_to_html(terminal_output or "(Aucune sortie terminal capturée)")
    has_ansi_blocks = "▀" in (terminal_output or "") or "\x1b[38;2;" in (terminal_output or "")
    term_cls = "term-box ansi-art" if has_ansi_blocks else "term-box"

    sec_dash_html = _extract_security_dashboard_html(terminal_output, md_reports=md_reports)
    media_html_parts: list[str] = []
    for mi in (media_items or [])[:4]:
        kind = mi.get("kind", "image")
        name = html_lib.escape(mi.get("name", "media"))
        uri = mi.get("uri", "")
        if kind == "video":
            media_html_parts.append(
                f'<div class="media-card"><div class="media-title">{name}</div>'
                f'<video controls playsinline src="{uri}"></video></div>'
            )
        else:
            media_html_parts.append(
                f'<div class="media-card"><div class="media-title">{name}</div>'
                f'<img src="{uri}" alt="{name}"></div>'
            )
    media_section = ""
    if media_html_parts:
        media_section = (
            '<section class="card"><h2>Rendu Média Généré</h2>'
            '<div class="media-grid">' + "".join(media_html_parts) + "</div></section>"
        )

    cmds_html = ""
    if executed_cmds:
        dedup_cmds: list[tuple[str, int]] = []
        for raw_c in executed_cmds:
            clean_c = str(raw_c).replace("`", "").strip()
            if dedup_cmds and dedup_cmds[-1][0] == clean_c:
                dedup_cmds[-1] = (clean_c, dedup_cmds[-1][1] + 1)
            else:
                dedup_cmds.append((clean_c, 1))
        li_items = "".join(
            f"<li><code>{html_lib.escape(c)}</code>"
            + (f" <span style='color:#64748b;font-size:11px'>(×{n})</span>" if n > 1 else "")
            + "</li>"
            for c, n in dedup_cmds[-12:]
        )
        cmds_html = f'<section class="card"><h2>Commandes Exécutées (dev-sandbox v3)</h2><ul class="cmd-list">{li_items}</ul></section>'

    ast_html_parts: list[str] = []
    for ac in ast_cards[:8]:
        path_esc = html_lib.escape(ac.get("path", ""))
        lang_esc = html_lib.escape(ac.get("language", ""))
        lines_cnt = int(ac.get("total_lines") or 0)
        items = ac.get("items") or []
        sym_html = "".join(f"<li><code>{html_lib.escape(it)}</code></li>" for it in items[:28]) or "<li><em>(aucun symbole)</em></li>"
        ast_html_parts.append(
            f'<details class="ast-item" open><summary><strong>{path_esc}</strong> '
            f'<span class="meta-tag">{lang_esc} · {lines_cnt} lignes · {len(items)} symboles</span></summary>'
            f'<ul class="sym-list">{sym_html}</ul></details>'
        )
    ast_section = ""
    if ast_html_parts:
        ast_section = (
            '<section class="card"><h2>Architecture &amp; Symboles (Tree-sitter AST)</h2>'
            + "".join(ast_html_parts)
            + "</section>"
        )

    run_section = ""
    if run_cmd:
        run_esc = html_lib.escape(run_cmd)
        run_section = (
            '<section class="card run-card"><div><div class="run-lbl">Lancer sur ton PC (PowerShell)</div>'
            f'<code id="run-cmd-code">{run_esc}</code></div>'
            '<button id="copy-run-btn" class="btn" type="button">Copier</button></section>'
        )

    sum_clean = html_lib.escape((summary or "").strip()[:1400]).replace("\n", "<br>")
    last_cmd_esc = html_lib.escape(last_cmd or "dev-sandbox")

    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Nova Visual Preview — {html_lib.escape(project_id)}</title>
  <style>
    :root {{
      --bg: #080b12; --surf: #101522; --card: #141a2b; --border: #24304b;
      --text: #f1f5f9; --muted: #94a3b8; --accent: #6366f1; --ok: #10b981; --fail: #ef4444;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
      background: var(--bg); color: var(--text); min-height: 100vh; padding: 18px;
      display: flex; flex-direction: column; gap: 14px;
    }}
    header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 10px;
      background: var(--surf); border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px;
    }}
    .title-wrap {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }}
    h1 {{ font-size: 1.05rem; font-weight: 800; letter-spacing: -0.02em; }}
    .pill {{
      font-size: 0.76rem; font-weight: 700; padding: 4px 10px; border-radius: 999px;
      border: 1px solid var(--border); background: var(--card); color: var(--muted);
    }}
    .pill.ok {{ border-color: rgba(16,185,129,0.5); color: #6ee7b7; background: rgba(16,185,129,0.12); }}
    .pill.fail {{ border-color: rgba(239,68,68,0.5); color: #fca5a5; background: rgba(239,68,68,0.12); }}
    .pill.stack {{ border-color: rgba(99,102,241,0.5); color: #c7d2fe; background: rgba(99,102,241,0.14); }}
    .card {{
      background: var(--surf); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px;
      display: flex; flex-direction: column; gap: 10px;
    }}
    .card h2 {{ font-size: 0.88rem; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }}
    .term-head {{
      display: flex; justify-content: space-between; align-items: center; font-size: 0.8rem; color: var(--muted);
    }}
    .term-box {{
      background: #05070c; border: 1px solid #1e293b; border-radius: 9px; padding: 12px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 12px; line-height: 1.45; white-space: pre-wrap; word-break: break-word;
      overflow-x: auto; max-height: 440px; overflow-y: auto; color: #e2e8f0;
    }}
    .term-box.ansi-art {{
      font-size: 10px; line-height: 1.05; white-space: pre; letter-spacing: 0;
    }}
    .summary {{ font-size: 0.9rem; line-height: 1.5; color: #dbeafe; }}
    .run-card {{ flex-direction: row; justify-content: space-between; align-items: center; flex-wrap: wrap; }}
    .run-lbl {{ font-size: 0.75rem; color: var(--muted); margin-bottom: 4px; }}
    .run-card code {{ font-family: ui-monospace, Consolas, monospace; font-size: 0.86rem; color: #67e8f9; }}
    .btn {{
      background: var(--accent); color: #fff; border: none; border-radius: 8px;
      padding: 7px 14px; font-weight: 600; font-size: 0.82rem; cursor: pointer;
    }}
    .cmd-list, .sym-list {{ list-style: none; display: flex; flex-direction: column; gap: 4px; }}
    .cmd-list code, .sym-list code {{
      font-family: ui-monospace, Consolas, monospace; font-size: 0.8rem; color: #cbd5e1;
      background: var(--card); padding: 3px 7px; border-radius: 6px; display: inline-block;
    }}
    .ast-item {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; }}
    .ast-item summary {{ cursor: pointer; font-size: 0.86rem; margin-bottom: 6px; }}
    .meta-tag {{ color: var(--muted); font-size: 0.76rem; margin-left: 6px; }}
    .media-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; }}
    .media-card {{ background: #05070c; border: 1px solid var(--border); border-radius: 10px; padding: 10px; }}
    .media-title {{ font-size: 0.8rem; color: var(--muted); margin-bottom: 6px; }}
    .media-card img, .media-card video {{ width: 100%; border-radius: 6px; display: block; max-height: 360px; object-fit: contain; }}
  </style>
</head>
<body>
  <header>
    <div class="title-wrap">
      <h1>Rendu Visuel · {html_lib.escape(project_id)}</h1>
      <span class="pill stack">{html_lib.escape(stack_label)}</span>
    </div>
    <span class="pill {badge_cls}">{badge_txt}</span>
  </header>

  {sec_dash_html}
  {media_section}

  <section class="card">
    <div class="term-head">
      <h2>Sortie Live &amp; Rendu Terminal (ANSI TrueColor)</h2>
      <code>{last_cmd_esc}</code>
    </div>
    <pre class="{term_cls}">{ansi_rendered}</pre>
  </section>

  {run_section}

  <section class="card">
    <h2>Synthèse Nova</h2>
    <div class="summary">{sum_clean or "Mission terminée."}</div>
  </section>

  {cmds_html}
  {ast_section}

  <script>
    (() => {{
      const btn = document.getElementById('copy-run-btn');
      const code = document.getElementById('run-cmd-code');
      if (btn && code) {{
        btn.addEventListener('click', () => {{
          if (navigator.clipboard && navigator.clipboard.writeText) {{
            navigator.clipboard.writeText(code.textContent || '').then(() => {{
              btn.textContent = 'Copié ✓';
              setTimeout(() => {{ btn.textContent = 'Copier'; }}, 1500);
            }}).catch(() => {{}});
          }}
        }});
      }}
    }})();
  </script>
</body>
</html>
"""


def build_and_write_universal_preview(
    *,
    project_id: str,
    files_touched: list[str],
    verdict: str,
    summary: str,
    last_cmd: str,
    last_exit: int | None,
    last_output: str,
    executed_cmds: list[str],
    call_rust: Callable[[str, dict[str, Any], float], tuple[int, dict[str, Any]]],
) -> dict[str, Any] | None:
    """Build `nova-preview.html` for any non-web project, add to `.gitignore`, and return bundled preview info."""
    pref = f"projects/{project_id}/"
    rels: list[str] = []
    for f in files_touched:
        r = f[len(pref):] if f.startswith(pref) else f
        r = r.strip().lstrip("/")
        if r and r != "nova-preview.html" and r not in rels:
            rels.append(r)

    stack_label, run_cmd = _detect_stack_and_run_cmd(rels)

    # Extract Tree-sitter AST outlines for touched source files
    ast_cards: list[dict[str, Any]] = []
    for rel in rels[:8]:
        sc, rd = call_rust("/tools/fs/read", {"path": f"{pref}{rel}", "max_bytes": 160000}, 8.0)
        if sc == 200 and rd.get("ok"):
            outl = extract_ast_outline(rel, rd.get("output") or "", max_items=30)
            ast_cards.append({
                "path": rel,
                "language": outl.get("language", ""),
                "total_lines": outl.get("total_lines", 0),
                "items": outl.get("items", []),
            })

    # Detect any generated SVG/image/video artifacts in the project folder
    media_items: list[dict[str, str]] = []
    sc_ls, ls_res = call_rust("/tools/fs/list", {"path": f"projects/{project_id}", "max_depth": 3}, 6.0)
    if sc_ls == 200 and ls_res.get("ok"):
        for ln in (ls_res.get("output") or "").splitlines():
            p = ln.strip()
            if not p.startswith(pref) or p.endswith("/"):
                continue
            rel_m = p[len(pref):]
            low = rel_m.lower()
            if low.endswith(".svg"):
                sc_s, rd_s = call_rust("/tools/fs/read", {"path": p, "max_bytes": 120000}, 6.0)
                if sc_s == 200 and rd_s.get("ok"):
                    b64 = base64.b64encode((rd_s.get("output") or "").encode("utf-8")).decode("ascii")
                    media_items.append({"kind": "image", "name": rel_m, "uri": f"data:image/svg+xml;base64,{b64}"})

    md_reports: list[tuple[str, str]] = []
    for rel in rels[:6]:
        if rel.lower().endswith('.md'):
            sc_m, rd_m = call_rust('/tools/fs/read', {'path': f'{pref}{rel}', 'max_bytes': 24000}, 6.0)
            if sc_m == 200 and rd_m.get('ok'):
                md_reports.append((rel, rd_m.get('output') or ''))

    preview_html = render_universal_preview_html(
        project_id=project_id,
        verdict=verdict,
        stack_label=stack_label,
        run_cmd=run_cmd,
        summary=summary,
        last_cmd=last_cmd,
        last_exit=last_exit,
        terminal_output=last_output,
        executed_cmds=executed_cmds,
        ast_cards=ast_cards,
        media_items=media_items,
        md_reports=md_reports,
    )

    # Keep nova-preview.html ignored by Git so it never pollutes user diffs or commits
    sc_gi, rd_gi = call_rust("/tools/fs/read", {"path": f"{pref}.gitignore", "max_bytes": 16000}, 5.0)
    gi_txt = (rd_gi.get("output") or "") if (sc_gi == 200 and rd_gi.get("ok")) else ""
    if "nova-preview.html" not in gi_txt.splitlines():
        new_gi = (gi_txt.rstrip() + "\nnova-preview.html\n").lstrip("\n")
        call_rust("/tools/fs/write", {"path": f"{pref}.gitignore", "content": new_gi, "run_lint": False}, 8.0)

    sc_w, res_w = call_rust(
        "/tools/fs/write",
        {"path": f"{pref}nova-preview.html", "content": preview_html, "run_lint": False},
        10.0,
    )
    if sc_w != 200 or not res_w.get("ok"):
        return None

    sc_p, res_p = call_rust(
        "/tools/projects/preview",
        {"project_id": project_id, "entry": "nova-preview.html"},
        12.0,
    )
    if sc_p != 200:
        return None
    d = res_p.get("data") if isinstance(res_p.get("data"), dict) else res_p
    return {
        "entry": "nova-preview.html",
        "html_files": d.get("html_files") or ["nova-preview.html"],
        "bytes": int(d.get("bytes") or len(preview_html)),
        "inlined_assets": d.get("inlined_assets") or [],
        "blocked_external": d.get("blocked_external") or [],
    }
