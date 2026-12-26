use std::collections::HashSet;
use crate::security::{safe_workspace_path, validate_project_id};
use axum::http::StatusCode;
use regex::Regex;
use serde::Serialize;
use std::path::Path;
use std::sync::OnceLock;
use walkdir::WalkDir;

pub const PREVIEW_CSP: &str = "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data: blob: https:; media-src data: blob: https:; frame-src https:; font-src data: https:; connect-src 'none'; form-action 'none';";

#[derive(Debug, Clone, Serialize)]
pub struct PreviewBundle {
    pub project_id: String,
    pub entry: String,
    pub html_files: Vec<String>,
    pub bundled_html: String,
    pub bytes: usize,
    pub inlined_assets: Vec<String>,
    pub blocked_external: Vec<String>,
    pub csp: String,
}

fn base64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((triple >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

fn mime_for_ext(path: &str) -> Option<&'static str> {
    let low = path.to_ascii_lowercase();
    if low.ends_with(".svg") {
        Some("image/svg+xml")
    } else if low.ends_with(".png") {
        Some("image/png")
    } else if low.ends_with(".jpg") || low.ends_with(".jpeg") {
        Some("image/jpeg")
    } else if low.ends_with(".gif") {
        Some("image/gif")
    } else if low.ends_with(".webp") {
        Some("image/webp")
    } else if low.ends_with(".ico") {
        Some("image/x-icon")
    } else {
        None
    }
}

fn is_vendored_three_ref(raw: &str) -> bool {
    let clean = raw
        .trim()
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if clean.is_empty() {
        return false;
    }
    let file_name = clean.rsplit('/').next().unwrap_or(&clean);
    if matches!(
        clean.as_str(),
        "{{nova_vendor:three}}" | "{{nova_vendor:three.min.js}}" | "{{nova_vendor:three.js}}"
    ) || matches!(
        file_name,
        "three.min.js" | "three.js" | "three.umd.js" | "three.umd.min.js" | "three.cjs"
    ) {
        return true;
    }
    static BARE_THREE_RE: OnceLock<Regex> = OnceLock::new();
    let re = BARE_THREE_RE.get_or_init(|| {
        Regex::new(r"(?i)(?:jsdelivr\.net/npm|unpkg\.com|cdnjs\.cloudflare\.com/ajax/libs)/three(?:\.js)?(?:@[0-9.]+)?(?:/build/three(?:\.min)?\.js)?$").unwrap()
    });
    re.is_match(&clean)
}

fn load_vendored_three_js() -> Option<&'static str> {
    static THREE_CACHE: OnceLock<Option<String>> = OnceLock::new();
    THREE_CACHE
        .get_or_init(|| {
            let dir = std::env::var("NOVA_VENDOR_DIR")
                .unwrap_or_else(|_| "/opt/nova-vendor".to_string());
            let p = Path::new(&dir).join("three.min.js");
            std::fs::read_to_string(&p).ok().filter(|s| !s.is_empty())
        })
        .as_deref()
}

fn is_vendored_nova3d_ref(raw: &str) -> bool {
    let clean = raw
        .trim()
        .split(['?', '#'])
        .next()
        .unwrap_or("")
        .trim_end_matches('/')
        .to_ascii_lowercase();
    if clean.is_empty() {
        return false;
    }
    let file_name = clean.rsplit('/').next().unwrap_or(&clean);
    matches!(
        clean.as_str(),
        "{{nova_vendor:nova3d}}" | "{{nova_vendor:nova3d.min.js}}" | "{{nova_vendor:nova3d.js}}"
    ) || matches!(file_name, "nova3d.min.js" | "nova3d.js")
}

fn load_vendored_nova3d_js() -> Option<String> {
    let dir = std::env::var("NOVA_VENDOR_DIR")
        .unwrap_or_else(|_| "/opt/nova-vendor".to_string());
    let p = Path::new(&dir).join("nova3d.min.js");
    std::fs::read_to_string(&p).ok().filter(|s| !s.is_empty())
}

fn is_external_ref(r: &str) -> bool {
    let low = r.trim().to_ascii_lowercase();
    low.starts_with("http://") || low.starts_with("https://") || low.starts_with("//")
}

fn resolve_relative_asset(entry_dir: &str, raw_ref: &str) -> Option<String> {
    let clean = raw_ref
        .trim()
        .split('#')
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("")
        .trim();
    if clean.is_empty()
        || clean.starts_with("data:")
        || clean.starts_with("blob:")
        || clean.starts_with("javascript:")
        || is_external_ref(clean)
    {
        return None;
    }
    let clean = clean.trim_start_matches("./");
    if let Some(root_rel) = clean.strip_prefix('/') {
        Some(root_rel.to_string())
    } else if entry_dir.is_empty() {
        Some(clean.to_string())
    } else {
        Some(format!("{entry_dir}/{clean}"))
    }
}

fn inject_strict_csp(html: &str, csp: &str) -> String {

    static OLD_CSP_RE: OnceLock<Regex> = OnceLock::new();
    static HEAD_RE: OnceLock<Regex> = OnceLock::new();
    let old_csp = OLD_CSP_RE
        .get_or_init(|| Regex::new(r#"(?is)<meta[^>]*http-equiv\s*=\s*["']?content-security-policy["']?[^>]*>"#).unwrap());
    let cleaned = old_csp.replace_all(html, "").to_string();
    let csp_meta = format!(
        r#"<meta http-equiv="Content-Security-Policy" content="{csp}"><script data-nova-vendor="sandbox-compat">(function(){{try{{if(window.self!==window.top&&(location.origin==="null"||!location.origin)&&typeof Element!=="undefined"&&Element.prototype&&Element.prototype.requestPointerLock){{Element.prototype.requestPointerLock=function(){{return Promise.resolve();}};}}}}catch(_){{}}}})();</script>"#
    );

    let head_re = HEAD_RE.get_or_init(|| Regex::new(r"(?is)<head\b[^>]*>").unwrap());
    if let Some(m) = head_re.find(&cleaned) {
        let mut out = String::with_capacity(cleaned.len() + csp_meta.len() + 2);
        out.push_str(&cleaned[..m.end()]);
        out.push('\n');
        out.push_str(&csp_meta);
        out.push_str(&cleaned[m.end()..]);
        out
    } else {
        format!(
            "<!doctype html><html><head><meta charset=\"utf-8\">{csp_meta}</head><body>{cleaned}</body></html>"
        )
    }
}


fn normalize_module_rel(base_dir: &str, spec: &str) -> Option<String> {
    let clean = spec
        .trim()
        .split('#')
        .next()
        .unwrap_or("")
        .split('?')
        .next()
        .unwrap_or("")
        .trim();
    if clean.is_empty() || is_external_ref(clean) || clean.starts_with("data:") || clean.starts_with("blob:") {
        return None;
    }
    let joined = if let Some(root_rel) = clean.strip_prefix('/') {
        root_rel.to_string()
    } else if base_dir.is_empty() {
        clean.to_string()
    } else {
        format!("{base_dir}/{clean}")
    };
    let mut parts: Vec<&str> = Vec::new();
    let norm_joined = joined.replace('\\', "/");
    for seg in norm_joined.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop()?;
            }
            s => parts.push(s),
        }
    }
    if parts.is_empty() {
        return None;
    }
    Some(parts.join("/"))
}

fn resolve_module_file(proj_dir: &Path, base_dir: &str, spec: &str) -> Option<(String, std::path::PathBuf)> {
    let norm = normalize_module_rel(base_dir, spec)?;
    if let Ok(p) = safe_workspace_path(proj_dir, &norm, false)
        && p.is_file()
    {
        return Some((norm, p));
    }
    if !norm.to_ascii_lowercase().ends_with(".js") && !norm.to_ascii_lowercase().ends_with(".mjs") {
        let with_js = format!("{norm}.js");
        if let Ok(p) = safe_workspace_path(proj_dir, &with_js, false)
            && p.is_file()
        {
            return Some((with_js, p));
        }
    }
    None
}

fn rewrite_named_import_list(inner: &str) -> String {
    inner
        .split(',')
        .filter_map(|part| {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return None;
            }
            if let Some((orig, alias)) = trimmed.split_once(" as ") {
                let o = orig.trim();
                let a = alias.trim();
                if !o.is_empty() && !a.is_empty() {
                    return Some(format!("{o}: {a}"));
                }
            }
            Some(trimmed.to_string())
        })
        .collect::<Vec<_>>()
        .join(", ")
}

fn collect_and_transform_esm(
    proj_dir: &Path,
    rel: &str,
    cap_asset: usize,
    visited: &mut HashSet<String>,
    ordered: &mut Vec<(String, String)>,
    inlined_assets: &mut Vec<String>,
    blocked_external: &mut Vec<String>,
) -> bool {
    if visited.contains(rel) || ordered.len() >= 48 {
        return true;
    }
    let Ok(path) = safe_workspace_path(proj_dir, rel, false) else {
        return false;
    };
    let Ok(meta) = std::fs::metadata(&path) else {
        return false;
    };
    if !meta.is_file() || meta.len() as usize > cap_asset {
        return false;
    }
    let Ok(raw_js) = std::fs::read_to_string(&path) else {
        return false;
    };
    visited.insert(rel.to_string());
    inlined_assets.push(rel.to_string());

    let mod_dir = Path::new(rel)
        .parent()
        .map(|d| d.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();

    let mut deps: Vec<String> = Vec::new();
    let mut dep_counter = 0usize;
    let mut exports: Vec<(String, String)> = Vec::new(); // (export_name, local_name)

    // 1. Rewrite `import ... from '...'` and side-effect `import '...'`
    static IMP_FROM_RE: OnceLock<Regex> = OnceLock::new();
    static IMP_SIDE_RE: OnceLock<Regex> = OnceLock::new();
    static REEXP_ALL_RE: OnceLock<Regex> = OnceLock::new();
    static REEXP_NAMED_RE: OnceLock<Regex> = OnceLock::new();

    let imp_from_re = IMP_FROM_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)import\s+([\s\S]*?)\s+from\s+["']([^"']+)["']\s*;?"#).unwrap()
    });
    let imp_side_re = IMP_SIDE_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)import\s+["']([^"']+)["']\s*;?"#).unwrap()
    });
    let reexp_all_re = REEXP_ALL_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+\*\s+from\s+["']([^"']+)["']\s*;?"#).unwrap()
    });
    let reexp_named_re = REEXP_NAMED_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+\{([^}]+)\}\s+from\s+["']([^"']+)["']\s*;?"#).unwrap()
    });

    let mut code = imp_from_re
        .replace_all(&raw_js, |caps: &regex::Captures| {
            let indent = &caps[1];
            let clause = caps[2].trim();
            let spec = caps[3].trim();
            if is_external_ref(spec) {
                blocked_external.push(spec.to_string());
                return format!("{indent}/* external import blocked: {spec} */");
            }
            let Some((dep_rel, _)) = resolve_module_file(proj_dir, &mod_dir, spec) else {
                return format!("{indent}/* unresolved import: {spec} */");
            };
            deps.push(dep_rel.clone());
            let req_call = format!("__r({:?})", dep_rel);

            if let Some(rest) = clause.strip_prefix('*') {
                let alias = rest.trim().strip_prefix("as").map(str::trim).unwrap_or("mod");
                return format!("{indent}const {alias} = {req_call};");
            }
            if clause.starts_with('{') && clause.ends_with('}') {
                let inner = &clause[1..clause.len() - 1];
                let mapped = rewrite_named_import_list(inner);
                return format!("{indent}const {{ {mapped} }} = {req_call};");
            }
            if let Some(brace_pos) = clause.find('{') {
                let def_name = clause[..brace_pos].trim().trim_end_matches(',').trim();
                let rest = clause[brace_pos..].trim();
                let inner = rest.trim_start_matches('{').trim_end_matches('}');
                let mapped = rewrite_named_import_list(inner);
                dep_counter += 1;
                let tmp = format!("__imp{dep_counter}");
                return format!("{indent}const {tmp} = {req_call}; const {def_name} = {tmp}.default; const {{ {mapped} }} = {tmp};");
            }
            if let Some(star_pos) = clause.find('*') {
                let def_name = clause[..star_pos].trim().trim_end_matches(',').trim();
                let alias = clause[star_pos + 1..].trim().strip_prefix("as").map(str::trim).unwrap_or("mod");
                return format!("{indent}const {alias} = {req_call}; const {def_name} = {alias}.default;");
            }
            format!("{indent}const {clause} = {req_call}.default;")
        })
        .to_string();

    code = imp_side_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let spec = caps[2].trim();
            if is_external_ref(spec) {
                blocked_external.push(spec.to_string());
                return format!("{indent}/* external import blocked: {spec} */");
            }
            let Some((dep_rel, _)) = resolve_module_file(proj_dir, &mod_dir, spec) else {
                return format!("{indent}/* unresolved import: {spec} */");
            };
            deps.push(dep_rel.clone());
            format!("{indent}__r({:?});", dep_rel)
        })
        .to_string();

    code = reexp_all_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let spec = caps[2].trim();
            let Some((dep_rel, _)) = resolve_module_file(proj_dir, &mod_dir, spec) else {
                return format!("{indent}/* unresolved re-export: {spec} */");
            };
            deps.push(dep_rel.clone());
            format!("{indent}Object.assign(__e, __r({:?}));", dep_rel)
        })
        .to_string();

    code = reexp_named_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let inner = &caps[2];
            let spec = caps[3].trim();
            let Some((dep_rel, _)) = resolve_module_file(proj_dir, &mod_dir, spec) else {
                return format!("{indent}/* unresolved re-export: {spec} */");
            };
            deps.push(dep_rel.clone());
            dep_counter += 1;
            let tmp = format!("__re{dep_counter}");
            let mut assigns = vec![format!("const {tmp} = __r({:?});", dep_rel)];
            for part in inner.split(',') {
                let t = part.trim();
                if t.is_empty() {
                    continue;
                }
                let (orig, alias) = t
                    .split_once(" as ")
                    .map(|(a, b)| (a.trim(), b.trim()))
                    .unwrap_or((t, t));
                assigns.push(format!("__e[{alias:?}] = {tmp}[{orig:?}];"));
            }
            format!("{indent}{}", assigns.join(" "))
        })
        .to_string();

    // 2. Rewrite local exports
    static EXP_DEF_NAMED_RE: OnceLock<Regex> = OnceLock::new();
    static EXP_DEF_ANON_RE: OnceLock<Regex> = OnceLock::new();
    static EXP_FN_CLASS_RE: OnceLock<Regex> = OnceLock::new();
    static EXP_VAR_RE: OnceLock<Regex> = OnceLock::new();
    static EXP_DESTRUCT_RE: OnceLock<Regex> = OnceLock::new();
    static EXP_BLOCK_RE: OnceLock<Regex> = OnceLock::new();

    let exp_def_named_re = EXP_DEF_NAMED_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+default\s+((?:async\s+)?function\*?|class)\s+([A-Za-z_$][\w$]*)"#).unwrap()
    });
    let exp_def_anon_re = EXP_DEF_ANON_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+default\s+"#).unwrap()
    });
    let exp_fn_class_re = EXP_FN_CLASS_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+((?:async\s+)?function\*?|class)\s+([A-Za-z_$][\w$]*)"#).unwrap()
    });
    let exp_var_re = EXP_VAR_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+(const|let|var)\s+([A-Za-z_$][\w$]*)"#).unwrap()
    });
    let exp_destruct_re = EXP_DESTRUCT_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+(const|let|var)\s+(\{[^}]+\}|\[[^\]]+\])"#).unwrap()
    });
    let exp_block_re = EXP_BLOCK_RE.get_or_init(|| {
        Regex::new(r#"(?m)^([ \t]*)export\s+\{([^}]+)\}\s*;?"#).unwrap()
    });

    code = exp_def_named_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let kw = &caps[2];
            let name = &caps[3];
            exports.push(("default".to_string(), name.to_string()));
            format!("{indent}{kw} {name}")
        })
        .to_string();

    code = exp_def_anon_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            format!("{indent}__e.default = ")
        })
        .to_string();

    code = exp_fn_class_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let kw = &caps[2];
            let name = &caps[3];
            exports.push((name.to_string(), name.to_string()));
            format!("{indent}{kw} {name}")
        })
        .to_string();

    code = exp_var_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let kw = &caps[2];
            let name = &caps[3];
            exports.push((name.to_string(), name.to_string()));
            format!("{indent}{kw} {name}")
        })
        .to_string();

    code = exp_destruct_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let kw = &caps[2];
            let pat = &caps[3];
            let inner = &pat[1..pat.len() - 1];
            for item in inner.split(',') {
                let t = item.trim();
                if t.is_empty() {
                    continue;
                }
                let local = t
                    .split_once(':')
                    .map(|(_, r)| r)
                    .unwrap_or(t)
                    .split_once('=')
                    .map(|(l, _)| l)
                    .unwrap_or(t)
                    .trim()
                    .trim_start_matches("...");
                if !local.is_empty() && local.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '$') {
                    exports.push((local.to_string(), local.to_string()));
                }
            }
            format!("{indent}{kw} {pat}")
        })
        .to_string();

    code = exp_block_re
        .replace_all(&code, |caps: &regex::Captures| {
            let indent = &caps[1];
            let inner = &caps[2];
            for part in inner.split(',') {
                let t = part.trim();
                if t.is_empty() {
                    continue;
                }
                let (local, exported) = t
                    .split_once(" as ")
                    .map(|(a, b)| (a.trim(), b.trim()))
                    .unwrap_or((t, t));
                if !local.is_empty() && !exported.is_empty() {
                    exports.push((exported.to_string(), local.to_string()));
                }
            }
            format!("{indent}/* export block registered */")
        })
        .to_string();

    if !exports.is_empty() {
        code.push('\n');
        let mut seen_exp = HashSet::new();
        for (exp_name, local_name) in exports {
            if seen_exp.insert(exp_name.clone()) {
                code.push_str(&format!(
                    "Object.defineProperty(__e, {exp_name:?}, {{ enumerable: true, configurable: true, get: () => {local_name} }});\n"
                ));
            }
        }
    }

    // Recursively process dependencies before pushing this module
    for dep in deps {
        collect_and_transform_esm(proj_dir, &dep, cap_asset, visited, ordered, inlined_assets, blocked_external);
    }
    ordered.push((rel.to_string(), code));
    true
}

fn bundle_es_module_entry(
    proj_dir: &Path,
    entry_rel: &str,
    cap_asset: usize,
    inlined_assets: &mut Vec<String>,
    blocked_external: &mut Vec<String>,
) -> Option<String> {
    let mut visited = HashSet::new();
    let mut ordered: Vec<(String, String)> = Vec::new();
    if !collect_and_transform_esm(
        proj_dir,
        entry_rel,
        cap_asset,
        &mut visited,
        &mut ordered,
        inlined_assets,
        blocked_external,
    ) || ordered.is_empty()
    {
        return None;
    }
    let mut out = String::from(
        "(() => {\n\"use strict\";\nconst __m = Object.create(null);\nconst __c = Object.create(null);\nfunction __r(id) {\n  if (__c[id]) return __c[id];\n  const e = Object.create(null);\n  __c[id] = e;\n  if (__m[id]) __m[id](e, __r);\n  return e;\n}\n",
    );
    for (id, body) in &ordered {
        let safe_body = body.replace("</script", "<\\/script");
        out.push_str(&format!("__m[{id:?}] = (__e, __r) => {{\n{safe_body}\n}};\n"));
    }
    out.push_str(&format!("__r({entry_rel:?});\n}})();"));
    Some(out)
}

pub fn list_project_html_files(proj_dir: &Path) -> Vec<String> {
    let ignored = [".git", "node_modules", "target", "vendor", ".venv", "__pycache__"];
    let mut files = Vec::new();
    for entry in WalkDir::new(proj_dir)
        .max_depth(5)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            !ignored.contains(&name.as_ref())
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(proj_dir) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        let low = rel_str.to_ascii_lowercase();
        if low.ends_with(".html") || low.ends_with(".htm") {
            files.push(rel_str);
            if files.len() >= 40 {
                break;
            }
        }
    }
    files.sort_by(|a, b| {
        let score = |s: &str| -> (usize, usize) {
            if s.eq_ignore_ascii_case("index.html") {
                (0, s.len())
            } else if s.eq_ignore_ascii_case("public/index.html") {
                (1, s.len())
            } else {
                (2, s.len())
            }
        };
        score(a).cmp(&score(b)).then_with(|| a.cmp(b))
    });
    files
}

pub fn bundle_project_preview(
    workspace: &Path,
    project_id: &str,
    requested_entry: Option<&str>,
    max_total_bytes: usize,
) -> Result<PreviewBundle, StatusCode> {
    let clean_proj = validate_project_id(project_id)?;
    let proj_rel = format!("projects/{clean_proj}");
    let proj_dir = safe_workspace_path(workspace, &proj_rel, true)?;
    if !proj_dir.is_dir() {
        return Err(StatusCode::NOT_FOUND);
    }

    let html_files = list_project_html_files(&proj_dir);
    let entry_rel = match requested_entry.map(str::trim).filter(|s| !s.is_empty()) {
        Some(e) => e.trim_start_matches("./").to_string(),
        None => html_files.first().cloned().ok_or(StatusCode::NOT_FOUND)?,
    };

    let low_entry = entry_rel.to_ascii_lowercase();
    if !low_entry.ends_with(".html") && !low_entry.ends_with(".htm") {
        return Err(StatusCode::BAD_REQUEST);
    }

    let entry_path = safe_workspace_path(&proj_dir, &entry_rel, false)?;
    let meta = std::fs::metadata(&entry_path).map_err(|_| StatusCode::NOT_FOUND)?;
    if meta.len() > 3_145_728 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let mut html = std::fs::read_to_string(&entry_path).map_err(|_| StatusCode::NOT_FOUND)?;

    let entry_dir = Path::new(&entry_rel)
        .parent()
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();

    let cap_total = max_total_bytes.clamp(32_768, 8_388_608);
    let cap_asset = 3_145_728usize;
    let mut inlined_assets = Vec::new();
    let mut blocked_external = Vec::new();

    // 1. Inline local <link rel="stylesheet" href="..."> & strip external stylesheets
    static LINK_RE: OnceLock<Regex> = OnceLock::new();
    static HREF_RE: OnceLock<Regex> = OnceLock::new();
    let link_re = LINK_RE.get_or_init(|| Regex::new(r#"(?is)<link\b[^>]*>"#).unwrap());
    let href_re = HREF_RE.get_or_init(|| Regex::new(r#"(?is)\bhref\s*=\s*(?:"([^"]+)"|'([^']+)')"#).unwrap());

    html = link_re
        .replace_all(&html, |caps: &regex::Captures| {
            let tag = &caps[0];
            if !tag.to_ascii_lowercase().contains("stylesheet") {
                return tag.to_string();
            }
            let Some(hc) = href_re.captures(tag) else {
                return tag.to_string();
            };
            let href = hc.get(1).or_else(|| hc.get(2)).map(|m| m.as_str()).unwrap_or("");
            if is_external_ref(href) {
                blocked_external.push(href.to_string());
                return "<!-- external stylesheet blocked by Nova Preview CSP -->".to_string();
            }
            if let Some(rel) = resolve_relative_asset(&entry_dir, href)
                && let Ok(p) = safe_workspace_path(&proj_dir, &rel, false)
                && let Ok(m) = std::fs::metadata(&p)
                && m.len() as usize <= cap_asset
                && let Ok(css) = std::fs::read_to_string(&p)
            {
                inlined_assets.push(rel.clone());
                let safe_css = css.replace("</style", "<\\/style");
                return format!("<style data-nova-inline=\"{rel}\">\n{safe_css}\n</style>");
            }
            tag.to_string()
        })
        .to_string();

    // 2. Inline local <script src="..."></script> (classic OR recursive ES Modules) & strip external scripts
    static SCRIPT_RE: OnceLock<Regex> = OnceLock::new();
    static ESM_SYNTAX_RE: OnceLock<Regex> = OnceLock::new();
    let script_re = SCRIPT_RE.get_or_init(|| {
        Regex::new(r#"(?is)<script\b[^>]*\bsrc\s*=\s*(?:"([^"]+)"|'([^']+)')[^>]*>\s*</script>"#).unwrap()
    });
    let esm_syntax_re = ESM_SYNTAX_RE.get_or_init(|| {
        Regex::new(r#"(?m)^[ \t]*(?:import|export)\s+"#).unwrap()
    });
    let wants_nova3d = html.contains("NOVA3D")
        && !html.contains("nova3d.min.js")
        && !html.contains("NOVA_VENDOR:nova3d");
    let mut nova3d_inlined = false;
    html = script_re
        .replace_all(&html, |caps: &regex::Captures| {
            let full_tag = &caps[0];
            let src = caps.get(1).or_else(|| caps.get(2)).map(|m| m.as_str()).unwrap_or("");
            if is_vendored_nova3d_ref(src)
                && let Some(n3d_js) = load_vendored_nova3d_js()
            {
                nova3d_inlined = true;
                inlined_assets.push("vendor/nova3d.min.js".to_string());
                let safe_n3d = n3d_js.replace("</script", "<\\/script");
                return format!("<script data-nova-vendor=\"nova3d.min.js\">\n{safe_n3d}\n</script>");
            }
            if is_vendored_three_ref(src)
                && let Some(vendor_js) = load_vendored_three_js()
            {
                inlined_assets.push("vendor/three.min.js".to_string());
                let safe_js = vendor_js.replace("</script", "<\\/script");
                if wants_nova3d && !nova3d_inlined
                    && let Some(n3d_js) = load_vendored_nova3d_js()
                {
                    nova3d_inlined = true;
                    inlined_assets.push("vendor/nova3d.min.js".to_string());
                    let safe_n3d = n3d_js.replace("</script", "<\\/script");
                    return format!(
                        "<script data-nova-vendor=\"three.min.js\">\n{safe_js}\n</script>\n<script data-nova-vendor=\"nova3d.min.js\">\n{safe_n3d}\n</script>"
                    );
                }
                return format!("<script data-nova-vendor=\"three.min.js\">\n{safe_js}\n</script>");
            }
            if is_external_ref(src) {
                blocked_external.push(src.to_string());
                return "<!-- external script blocked by Nova Preview CSP -->".to_string();
            }
            if let Some(rel) = resolve_relative_asset(&entry_dir, src)
                && let Ok(p) = safe_workspace_path(&proj_dir, &rel, false)
                && let Ok(m) = std::fs::metadata(&p)
                && m.len() as usize <= cap_asset
                && let Ok(js) = std::fs::read_to_string(&p)
            {
                let is_mod = full_tag.to_ascii_lowercase().contains("type=\"module\"")
                    || full_tag.to_ascii_lowercase().contains("type='module'")
                    || full_tag.to_ascii_lowercase().contains("type=module")
                    || esm_syntax_re.is_match(&js);
                if is_mod
                    && let Some(bundled_js) =
                        bundle_es_module_entry(&proj_dir, &rel, cap_asset, &mut inlined_assets, &mut blocked_external)
                {
                    return format!("<script data-nova-esm-bundle=\"{rel}\">\n{bundled_js}\n</script>");
                }
                inlined_assets.push(rel.clone());
                let safe_js = js.replace("</script", "<\\/script");
                return format!("<script data-nova-inline=\"{rel}\">\n{safe_js}\n</script>");
            }
            caps[0].to_string()
        })
        .to_string();

    // 3. Inline local <img src="..."> (SVG/PNG/JPG/GIF/WebP/ICO) as data: URIs
    static IMG_RE: OnceLock<Regex> = OnceLock::new();
    let img_re = IMG_RE
        .get_or_init(|| Regex::new(r#"(?is)(<img\b[^>]*\bsrc\s*=\s*)(?:"([^"]+)"|'([^']+)')"#).unwrap());
    html = img_re
        .replace_all(&html, |caps: &regex::Captures| {
            let prefix = &caps[1];
            let src = caps.get(2).or_else(|| caps.get(3)).map(|m| m.as_str()).unwrap_or("");
            if src.trim().to_ascii_lowercase().starts_with("https://") {
                return caps[0].to_string();
            }
            if is_external_ref(src) {
                blocked_external.push(src.to_string());
                return format!("{prefix}\"\"");
            }
            if let Some(rel) = resolve_relative_asset(&entry_dir, src)
                && let Some(mime) = mime_for_ext(&rel)
                && let Ok(p) = safe_workspace_path(&proj_dir, &rel, false)
                && let Ok(m) = std::fs::metadata(&p)
                && m.len() as usize <= cap_asset
                && let Ok(raw) = std::fs::read(&p)
            {
                inlined_assets.push(rel);
                let b64 = base64_encode(&raw);
                return format!("{prefix}\"data:{mime};base64,{b64}\"");
            }
            caps[0].to_string()
        })
        .to_string();

    // 4. Inline local CSS url(...) references (e.g. background: url('assets/ref-1.jpg'))
    static CSS_URL_RE: OnceLock<Regex> = OnceLock::new();
    let css_url_re = CSS_URL_RE
        .get_or_init(|| Regex::new(r#"(?is)\burl\(\s*(?:"([^"]+)"|'([^']+)'|([^)'"\s]+))\s*\)"#).unwrap());
    html = css_url_re
        .replace_all(&html, |caps: &regex::Captures| {
            let raw_ref = caps
                .get(1)
                .or_else(|| caps.get(2))
                .or_else(|| caps.get(3))
                .map(|m| m.as_str())
                .unwrap_or("");
            if raw_ref.starts_with('#') || raw_ref.starts_with("data:") || raw_ref.starts_with("blob:") {
                return caps[0].to_string();
            }
            if raw_ref.trim().to_ascii_lowercase().starts_with("https://") {
                return caps[0].to_string();
            }
            if is_external_ref(raw_ref) {
                blocked_external.push(raw_ref.to_string());
                return "none".to_string();
            }
            if let Some(rel) = resolve_relative_asset(&entry_dir, raw_ref)
                && let Some(mime) = mime_for_ext(&rel)
                && let Ok(p) = safe_workspace_path(&proj_dir, &rel, false)
                && let Ok(m) = std::fs::metadata(&p)
                && m.len() as usize <= cap_asset
                && let Ok(raw) = std::fs::read(&p)
            {
                inlined_assets.push(rel);
                let b64 = base64_encode(&raw);
                return format!("url(\"data:{mime};base64,{b64}\")");
            }
            caps[0].to_string()
        })
        .to_string();

    // 5. Inline local SVG <image href="..."> / xlink:href="..."
    static SVG_IMG_RE: OnceLock<Regex> = OnceLock::new();
    let svg_img_re = SVG_IMG_RE.get_or_init(|| {
        Regex::new(r#"(?is)(<image\b[^>]*\b(?:xlink:)?href\s*=\s*)(?:"([^"]+)"|'([^']+)')"#).unwrap()
    });
    html = svg_img_re
        .replace_all(&html, |caps: &regex::Captures| {
            let prefix = &caps[1];
            let src = caps.get(2).or_else(|| caps.get(3)).map(|m| m.as_str()).unwrap_or("");
            if src.trim().to_ascii_lowercase().starts_with("https://") {
                return caps[0].to_string();
            }
            if is_external_ref(src) {
                blocked_external.push(src.to_string());
                return format!("{prefix}\"\"");
            }
            if let Some(rel) = resolve_relative_asset(&entry_dir, src)
                && let Some(mime) = mime_for_ext(&rel)
                && let Ok(p) = safe_workspace_path(&proj_dir, &rel, false)
                && let Ok(m) = std::fs::metadata(&p)
                && m.len() as usize <= cap_asset
                && let Ok(raw) = std::fs::read(&p)
            {
                inlined_assets.push(rel);
                let b64 = base64_encode(&raw);
                return format!("{prefix}\"data:{mime};base64,{b64}\"");
            }
            caps[0].to_string()
        })
        .to_string();

    // Resolve only local WebAssembly assets. Keep JS eval, network access and
    // all other sandbox permissions unchanged. Never expand unbounded repeats.
    static WASM_REF: OnceLock<Regex> = OnceLock::new();
    let wasm_ref = WASM_REF.get_or_init(|| {
        Regex::new(r"\{\{NOVA_WASM:([a-zA-Z0-9_./-]{1,160}\.wasm)\}\}").unwrap()
    });
    let mut has_wasm = false;
    // 2b. Inline <script>{{NOVA_VENDOR:three}}</script> or bare {{NOVA_VENDOR:three}} marker
    if html.contains("{{NOVA_VENDOR:") {
        static VENDOR_THREE_TAG_RE: OnceLock<Regex> = OnceLock::new();
        let vt_re = VENDOR_THREE_TAG_RE.get_or_init(|| {
            Regex::new(r#"(?is)<script[^>]*>\s*\{\{NOVA_VENDOR:three(?:\.min\.js|\.js)?\}\}\s*</script>"#).unwrap()
        });
        if let Some(vendor_js) = load_vendored_three_js() {
            let safe_js = vendor_js.replace("</script", "<\\/script");
            let mut replaced_vendor = false;
            html = vt_re
                .replace_all(&html, |_: &regex::Captures| {
                    replaced_vendor = true;
                    format!("<script data-nova-vendor=\"three.min.js\">\n{safe_js}\n</script>")
                })
                .into_owned();
            if html.contains("{{NOVA_VENDOR:three}}") {
                html = html.replace("{{NOVA_VENDOR:three}}", &safe_js);
                replaced_vendor = true;
            }
            if html.contains("{{NOVA_VENDOR:three.min.js}}") {
                html = html.replace("{{NOVA_VENDOR:three.min.js}}", &safe_js);
                replaced_vendor = true;
            }
            if replaced_vendor && !inlined_assets.iter().any(|a| a == "vendor/three.min.js") {
                inlined_assets.push("vendor/three.min.js".to_string());
            }
        }
    }

    // 2b. Inline <script>{{NOVA_VENDOR:three}}</script> or bare {{NOVA_VENDOR:three}} marker
    if html.contains("{{NOVA_VENDOR:") {
        static VENDOR_THREE_TAG_RE: OnceLock<Regex> = OnceLock::new();
        let vt_re = VENDOR_THREE_TAG_RE.get_or_init(|| {
            Regex::new(r#"(?is)<script\b[^>]*>\s*\{\{NOVA_VENDOR:three(?:\.min\.js|\.js)?\}\}\s*</script>"#).unwrap()
        });
        if let Some(vendor_js) = load_vendored_three_js() {
            let safe_js = vendor_js.replace("</script", "<\\/script");
            let mut replaced_vendor = false;
            html = vt_re
                .replace_all(&html, |_: &regex::Captures| {
                    replaced_vendor = true;
                    format!("<script data-nova-vendor=\"three.min.js\">\n{safe_js}\n</script>")
                })
                .into_owned();
            if html.contains("{{NOVA_VENDOR:three}}") {
                html = html.replace("{{NOVA_VENDOR:three}}", &safe_js);
                replaced_vendor = true;
            }
            if html.contains("{{NOVA_VENDOR:three.min.js}}") {
                html = html.replace("{{NOVA_VENDOR:three.min.js}}", &safe_js);
                replaced_vendor = true;
            }
            if replaced_vendor && !inlined_assets.iter().any(|a| a == "vendor/three.min.js") {
                inlined_assets.push("vendor/three.min.js".to_string());
            }
        }
        if html.contains("NOVA_VENDOR:nova3d")
            && let Some(n3d_js) = load_vendored_nova3d_js()
        {
            let safe_n3d = n3d_js.replace("</script", "<\\/script");
            static VENDOR_N3D_TAG_RE: OnceLock<Regex> = OnceLock::new();
            let vn_re = VENDOR_N3D_TAG_RE.get_or_init(|| {
                Regex::new(r#"(?is)<script\b[^>]*>\s*\{\{NOVA_VENDOR:nova3d(?:\.min\.js|\.js)?\}\}\s*</script>"#).unwrap()
            });
            html = vn_re
                .replace_all(&html, |_: &regex::Captures| {
                    nova3d_inlined = true;
                    format!("<script data-nova-vendor=\"nova3d.min.js\">\n{safe_n3d}\n</script>")
                })
                .into_owned();
            if html.contains("{{NOVA_VENDOR:nova3d}}") {
                html = html.replace("{{NOVA_VENDOR:nova3d}}", &safe_n3d);
                nova3d_inlined = true;
            }
            if nova3d_inlined && !inlined_assets.iter().any(|a| a == "vendor/nova3d.min.js") {
                inlined_assets.push("vendor/nova3d.min.js".to_string());
            }
        }
    }
    if wants_nova3d && !nova3d_inlined
        && let Some(n3d_js) = load_vendored_nova3d_js()
        && let Some(pos) = html.find("<script data-nova-vendor=\"three.min.js\">")
        && let Some(end_rel) = html[pos..].find("</script>")
    {
        let ins_at = pos + end_rel + "</script>".len();
        let safe_n3d = n3d_js.replace("</script", "<\\/script");
        let tag = format!("\n<script data-nova-vendor=\"nova3d.min.js\">\n{safe_n3d}\n</script>");
        html.insert_str(ins_at, &tag);
        inlined_assets.push("vendor/nova3d.min.js".to_string());
    }

    if html.contains("{{NOVA_WASM:") {
        let mut expanded = String::new();
        let mut last = 0;
        for (i, caps) in wasm_ref.captures_iter(&html).enumerate() {
            if i >= 8 {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            let token = caps.get(0).unwrap();
            let rel = resolve_relative_asset(&entry_dir, &caps[1]).ok_or(StatusCode::BAD_REQUEST)?;
            let path = safe_workspace_path(&proj_dir, &rel, false)?;
            let meta = std::fs::metadata(&path).map_err(|_| StatusCode::NOT_FOUND)?;
            if !meta.is_file() || meta.len() > cap_asset as u64 {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            let raw = std::fs::read(path).map_err(|_| StatusCode::NOT_FOUND)?;
            if !raw.starts_with(b"\0asm\x01\0\0\0") {
                return Err(StatusCode::UNPROCESSABLE_ENTITY);
            }
            expanded.push_str(&html[last..token.start()]);
            expanded.push_str(&base64_encode(&raw));
            if expanded.len() > cap_total {
                return Err(StatusCode::PAYLOAD_TOO_LARGE);
            }
            last = token.end();
            inlined_assets.push(rel);
            has_wasm = true;
        }
        expanded.push_str(&html[last..]);
        html = expanded;
    }
    let csp = if has_wasm {
        PREVIEW_CSP.replacen("script-src 'unsafe-inline'", "script-src 'unsafe-inline' 'wasm-unsafe-eval'", 1)
    } else {
        PREVIEW_CSP.to_owned()
    };
    let bundled = inject_strict_csp(&html, &csp);
    if bundled.len() > cap_total {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }

    Ok(PreviewBundle {
        project_id: clean_proj,
        entry: entry_rel,
        html_files,
        bytes: bundled.len(),
        bundled_html: bundled,
        inlined_assets,
        blocked_external,
        csp,
    })
}


#[derive(Debug, Clone, Serialize)]
pub struct ExportedFile {
    pub path: String,
    pub encoding: String,
    pub content: String,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ProjectExportBundle {
    pub project_id: String,
    pub files: Vec<ExportedFile>,
    pub total_bytes: usize,
    pub skipped_count: usize,
}

fn is_sensitive_export_path(rel: &str) -> bool {
    let low = rel.to_ascii_lowercase();
    let name = low.rsplit('/').next().unwrap_or(&low);
    name == ".env"
        || name.starts_with(".env.")
        || name.ends_with(".key")
        || name.ends_with(".pem")
        || name.ends_with(".p12")
        || name.ends_with(".pfx")
        || name == "id_rsa"
        || name == "id_ed25519"
        || name == "secrets.json"
        || name == "credentials.json"
}

pub fn export_project_files(workspace: &Path, project_id: &str) -> Result<ProjectExportBundle, StatusCode> {
    let clean_proj = validate_project_id(project_id)?;
    let proj_rel = format!("projects/{clean_proj}");
    let proj_dir = safe_workspace_path(workspace, &proj_rel, true)?;
    if !proj_dir.is_dir() {
        return Err(StatusCode::NOT_FOUND);
    }

    let ignored = [".git", "node_modules", "target", "vendor", ".venv", "__pycache__", ".pytest_cache"];
    let mut files = Vec::new();
    let mut total_bytes = 0usize;
    let mut skipped_count = 0usize;
    const MAX_FILES: usize = 250;
    const MAX_FILE_BYTES: usize = 3_145_728;
    const MAX_TOTAL_BYTES: usize = 12_000_000;

    for entry in WalkDir::new(&proj_dir)
        .max_depth(8)
        .into_iter()
        .filter_entry(|e| {
            if e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy();
            !ignored.contains(&name.as_ref())
        })
        .flatten()
    {
        if !entry.file_type().is_file() {
            continue;
        }
        let Ok(rel_p) = entry.path().strip_prefix(&proj_dir) else {
            continue;
        };
        let rel = rel_p.to_string_lossy().replace('\\', "/");
        if is_sensitive_export_path(&rel) {
            skipped_count += 1;
            continue;
        }
        let Ok(meta) = std::fs::metadata(entry.path()) else {
            skipped_count += 1;
            continue;
        };
        let sz = meta.len() as usize;
        if sz > MAX_FILE_BYTES || files.len() >= MAX_FILES || total_bytes + sz > MAX_TOTAL_BYTES {
            skipped_count += 1;
            continue;
        }
        let Ok(raw) = std::fs::read(entry.path()) else {
            skipped_count += 1;
            continue;
        };
        total_bytes += raw.len();
        if let Ok(txt) = std::str::from_utf8(&raw)
            && !raw.contains(&0)
        {
            files.push(ExportedFile {
                path: rel,
                encoding: "utf8".to_string(),
                content: txt.to_string(),
                bytes: raw.len(),
            });
        } else {
            files.push(ExportedFile {
                path: rel,
                encoding: "base64".to_string(),
                content: base64_encode(&raw),
                bytes: raw.len(),
            });
        }
    }
    files.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(ProjectExportBundle {
        project_id: clean_proj,
        files,
        total_bytes,
        skipped_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preview_wasm_is_opt_in_and_local() {
        let dir = std::env::temp_dir().join(format!("nova_wasm_{}", uuid::Uuid::new_v4()));
        let proj = dir.join("projects").join("core");
        std::fs::create_dir_all(&proj).unwrap();
        let preview = || bundle_project_preview(&dir, "core", None, 1_572_864);
        std::fs::write(proj.join("index.html"), "<head></head>").unwrap();
        assert_eq!(preview().unwrap().csp, PREVIEW_CSP);
        std::fs::write(proj.join("index.html"), "<head></head>{{NOVA_WASM:mod.wasm}}").unwrap();
        assert!(preview().is_err());
        std::fs::write(proj.join("mod.wasm"), b"bad").unwrap();
        assert!(preview().is_err());
        std::fs::write(proj.join("mod.wasm"), b"\0asm\x01\0\0\0").unwrap();
        let b = preview().unwrap();
        assert!(b.bundled_html.contains("AGFzbQEAAAA="));
        assert!(b.bundled_html.contains(&b.csp));
        assert_eq!(b.csp.replace(" 'wasm-unsafe-eval'", ""), PREVIEW_CSP);
        assert_eq!(b.inlined_assets, vec!["mod.wasm"]);
        std::fs::write(proj.join("index.html"), "{{NOVA_WASM:../mod.wasm}}").unwrap();
        assert!(preview().is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preview_bundles_local_css_js_svg_and_injects_csp() {
        let dir = std::env::temp_dir().join(format!("nova_prev_{}", uuid::Uuid::new_v4()));
        let proj = dir.join("projects").join("heart_demo");
        std::fs::create_dir_all(&proj).unwrap();
        std::fs::write(proj.join("style.css"), "body{background:#050608;color:#fff}").unwrap();
        std::fs::write(proj.join("app.js"), "console.log('heart ready');").unwrap();
        std::fs::write(proj.join("heart.svg"), "<svg xmlns='http://www.w3.org/2000/svg'><path d='M10 10'/></svg>").unwrap();
        std::fs::write(
            proj.join("index.html"),
            r#"<!doctype html><html><head><link rel="stylesheet" href="style.css"><script src="https://evil.cdn/x.js"></script></head><body><img src="heart.svg"><script src="app.js"></script></body></html>"#,
        )
        .unwrap();

        let b = bundle_project_preview(&dir, "heart_demo", None, 1_572_864).unwrap();
        assert_eq!(b.entry, "index.html");
        assert!(b.bundled_html.contains("Content-Security-Policy"));
        assert!(b.bundled_html.contains("default-src 'none'"));
        assert!(b.bundled_html.contains("body{background:#050608;color:#fff}"));
        assert!(b.bundled_html.contains("console.log('heart ready');"));
        assert!(b.bundled_html.contains("data:image/svg+xml;base64,"));
        assert!(!b.bundled_html.contains("https://evil.cdn/x.js"));
        assert_eq!(b.blocked_external, vec!["https://evil.cdn/x.js"]);
        assert_eq!(b.inlined_assets.len(), 3);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preview_inlines_css_url_and_svg_image_keeps_hash_refs() {
        let dir = std::env::temp_dir().join(format!("nova_prev_css_{}", uuid::Uuid::new_v4()));
        let assets = dir.join("projects").join("mascot").join("assets");
        std::fs::create_dir_all(&assets).unwrap();
        std::fs::write(assets.join("ref-1.jpg"), [0xFFu8, 0xD8, 0xFF, 0xE0, 0x00, 0x10]).unwrap();
        std::fs::write(
            dir.join("projects").join("mascot").join("index.html"),
            r#"<!doctype html><html><head><style>.bot{background:url('assets/ref-1.jpg') no-repeat center/cover;fill:url(#heartFill);}</style></head><body><svg><image href="assets/ref-1.jpg"/></svg></body></html>"#,
        )
        .unwrap();

        let b = bundle_project_preview(&dir, "mascot", None, 1_572_864).unwrap();
        assert!(b.bundled_html.contains("url(\"data:image/jpeg;base64,"));
        assert!(b.bundled_html.contains("href=\"data:image/jpeg;base64,"));
        assert!(b.bundled_html.contains("fill:url(#heartFill)"));
        assert_eq!(b.inlined_assets.len(), 2);

        // Traversal attempt blocked
        assert_eq!(
            bundle_project_preview(&dir, "mascot", Some("../../etc/passwd.html"), 1_572_864).unwrap_err(),
            StatusCode::FORBIDDEN
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_preview_bundles_nested_es_modules() {
        let dir = std::env::temp_dir().join(format!("nova_prev_esm_{}", uuid::Uuid::new_v4()));
        let proj = dir.join("projects").join("gridforge_test");
        std::fs::create_dir_all(proj.join("css")).unwrap();
        std::fs::create_dir_all(proj.join("js").join("core")).unwrap();
        std::fs::write(proj.join("css").join("style.css"), "body{background:#111;}").unwrap();
        std::fs::write(
            proj.join("js").join("config.js"),
            "export const TILE = 32;\nexport let speed = 1;\nexport function setSpeed(v) { speed = v; }\n",
        )
        .unwrap();
        std::fs::write(
            proj.join("js").join("core").join("grid.js"),
            "import { TILE, speed as spd } from '../config.js';\nexport default class Grid { constructor() { this.t = TILE * spd; } }\n",
        )
        .unwrap();
        std::fs::write(
            proj.join("js").join("main.js"),
            "import Grid from './core/grid.js';\nimport { setSpeed } from './config.js';\nsetSpeed(2);\nconst g = new Grid();\nconsole.log(g.t);\n",
        )
        .unwrap();
        std::fs::write(
            proj.join("index.html"),
            r#"<!doctype html><html><head><link rel="stylesheet" href="./css/style.css"></head><body><canvas id="c"></canvas><script type="module" src="./js/main.js"></script></body></html>"#,
        )
        .unwrap();

        let b = bundle_project_preview(&dir, "gridforge_test", None, 1_572_864).unwrap();
        assert!(b.bundled_html.contains("data-nova-esm-bundle=\"js/main.js\""));
        assert!(b.bundled_html.contains("__m[\"js/config.js\"]"));
        assert!(b.bundled_html.contains("__m[\"js/core/grid.js\"]"));
        assert!(b.bundled_html.contains("__m[\"js/main.js\"]"));
        assert!(b.bundled_html.contains("body{background:#111;}"));
        assert!(b.inlined_assets.contains(&"css/style.css".to_string()));
        assert!(b.inlined_assets.contains(&"js/config.js".to_string()));
        assert!(b.inlined_assets.contains(&"js/core/grid.js".to_string()));
        assert!(b.inlined_assets.contains(&"js/main.js".to_string()));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_export_project_files_text_and_binary_ignores_sensitive() {
        let dir = std::env::temp_dir().join(format!("nova_exp_{}", uuid::Uuid::new_v4()));
        let proj = dir.join("projects").join("demo_exp");
        std::fs::create_dir_all(proj.join("assets")).unwrap();
        std::fs::write(proj.join("index.html"), "<h1>ok</h1>").unwrap();
        std::fs::write(proj.join("assets").join("pic.jpg"), [0xFFu8, 0xD8, 0xFF, 0xE0, 0x00]).unwrap();
        std::fs::write(proj.join(".env"), "SECRET=123").unwrap();

        let exp = export_project_files(&dir, "demo_exp").unwrap();
        assert_eq!(exp.project_id, "demo_exp");
        assert_eq!(exp.files.len(), 2);
        assert_eq!(exp.skipped_count, 1);
        assert!(exp.files.iter().any(|f| f.path == "index.html" && f.encoding == "utf8"));
        assert!(exp.files.iter().any(|f| f.path == "assets/pic.jpg" && f.encoding == "base64"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_is_vendored_three_ref_matches_core_only() {
        assert!(is_vendored_three_ref("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js"));
        assert!(is_vendored_three_ref("https://unpkg.com/three@0.160.0/build/three.min.js?foo=1"));
        assert!(is_vendored_three_ref("https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"));
        assert!(is_vendored_three_ref("vendor/three.min.js"));
        assert!(is_vendored_three_ref("{{NOVA_VENDOR:three}}"));
        assert!(is_vendored_three_ref("{{NOVA_VENDOR:three.min.js}}"));
        assert!(!is_vendored_three_ref("https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js"));
        assert!(!is_vendored_three_ref("https://cdn.tailwindcss.com"));
        assert!(!is_vendored_three_ref("./js/main.js"));
    }
}
