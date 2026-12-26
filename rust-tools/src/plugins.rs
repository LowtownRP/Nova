use crate::security::safe_workspace_path;
use chrono::Utc;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, VecDeque},
    path::{Path, PathBuf},
    sync::Arc,
};
use tokio::sync::RwLock;
use walkdir::WalkDir;
use wasmtime::{Config, Engine, Instance, Module, Store, StoreLimits, StoreLimitsBuilder};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HookManifest {
    pub id: String,
    pub phase: String,
    pub kind: String,
    pub enabled: bool,
    pub description: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PluginManifest {
    pub name: String,
    pub version: String,
    pub kind: String,
    pub enabled: bool,
    pub description: String,
    #[serde(default)]
    pub hooks: Vec<String>,
    #[serde(default)]
    pub capabilities: Vec<String>,
    #[serde(default)]
    pub entrypoint: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExternalPluginsConfig {
    #[serde(default)]
    pub plugins: Vec<PluginManifest>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ActivityEvent {
    pub id: String,
    pub timestamp: String,
    pub kind: String,
    pub tool: String,
    pub status: String,
    pub summary: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecurityFinding {
    pub severity: String,
    pub rule: String,
    pub location: String,
    pub evidence: String,
    pub remediation: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SecurityAuditReport {
    pub generated_at: String,
    pub target: String,
    pub scanned_files: usize,
    pub counts: BTreeMap<String, usize>,
    pub findings: Vec<SecurityFinding>,
    pub markdown: String,
}

pub struct HookRegistry {
    pub hooks: Vec<HookManifest>,
    pub plugins: Vec<PluginManifest>,
    pub activity: RwLock<VecDeque<ActivityEvent>>,
    pub audit_file: PathBuf,
}

fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut freq = [0usize; 256];
    for &b in s.as_bytes() {
        freq[b as usize] += 1;
    }
    let len = s.len() as f64;
    let mut ent = 0.0;
    for &c in &freq {
        if c > 0 {
            let p = (c as f64) / len;
            ent -= p * p.log2();
        }
    }
    ent
}

struct WasmStoreData {
    limits: StoreLimits,
}

pub fn run_wasm_auditor_module(module_path: &Path, input_json: &[u8]) -> Result<Value, String> {
    let mut cfg = Config::new();
    cfg.consume_fuel(true);
    let engine = Engine::new(&cfg).map_err(|e| format!("wasmtime engine error: {e}"))?;
    let module = Module::from_file(&engine, module_path)
        .map_err(|e| format!("wasm module load error ({}): {e}", module_path.display()))?;

    let limits = StoreLimitsBuilder::new()
        .memory_size(16 * 1024 * 1024)
        .instances(1)
        .build();
    let mut store = Store::new(&engine, WasmStoreData { limits });
    store.limiter(|d| &mut d.limits);
    store
        .set_fuel(25_000_000)
        .map_err(|e| format!("wasm fuel error: {e}"))?;

    // Zero imports: guarantees no WASI, no filesystem, no network access inside WASM
    let instance = Instance::new(&mut store, &module, &[])
        .map_err(|e| format!("wasm instantiate error: {e}"))?;
    let memory = instance
        .get_memory(&mut store, "memory")
        .ok_or_else(|| "wasm module missing exported 'memory'".to_string())?;
    let alloc = instance
        .get_typed_func::<i32, i32>(&mut store, "alloc")
        .map_err(|e| format!("wasm missing alloc: {e}"))?;
    let audit = instance
        .get_typed_func::<(i32, i32), i64>(&mut store, "audit")
        .map_err(|e| format!("wasm missing audit: {e}"))?;

    let in_len = i32::try_from(input_json.len()).map_err(|_| "input too large".to_string())?;
    let in_ptr = alloc
        .call(&mut store, in_len)
        .map_err(|e| format!("wasm alloc call failed: {e}"))?;
    if in_ptr <= 0 {
        return Err("wasm alloc returned null".into());
    }
    memory
        .write(&mut store, in_ptr as usize, input_json)
        .map_err(|e| format!("wasm memory write failed: {e}"))?;

    let packed = audit
        .call(&mut store, (in_ptr, in_len))
        .map_err(|e| format!("wasm audit call failed: {e}"))? as u64;
    let out_ptr = (packed >> 32) as usize;
    let out_len = (packed & 0xffff_ffff) as usize;
    if out_ptr == 0 || out_len == 0 || out_len > 4 * 1024 * 1024 {
        return Err("wasm returned empty or oversized output".into());
    }
    let mut out_buf = vec![0u8; out_len];
    memory
        .read(&store, out_ptr, &mut out_buf)
        .map_err(|e| format!("wasm memory read failed: {e}"))?;
    serde_json::from_slice(&out_buf).map_err(|e| format!("wasm invalid JSON output: {e}"))
}

/// Generates a compact repository map (filtered tree + main symbol signatures for Python, Rust, JS/TS, PHP, Shell).
pub fn generate_repo_map(workspace: &Path, rel: &str, max_files: usize) -> Result<(String, Value), String> {
    let root = safe_workspace_path(workspace, rel, true)
        .map_err(|_| "Chemin invalide ou hors workspace".to_string())?;

    let py_re = Regex::new(r"^\s*(async\s+def|def|class)\s+[A-Za-z_][A-Za-z0-9_]*[^\n]*").unwrap();
    let rs_re = Regex::new(
        r"^\s*(pub(\([^)]*\))?\s+)?(async\s+)?(fn|struct|enum|trait|impl)\s+[A-Za-z_][A-Za-z0-9_<>:,\s]*",
    )
    .unwrap();
    let js_re = Regex::new(
        r"^\s*(export\s+)?(default\s+)?(async\s+)?(function|class|interface|type)\s+[A-Za-z_$][A-Za-z0-9_$]*|^\s*(export\s+)?(const|let)\s+[A-Za-z_$][A-Za-z0-9_$]*\s*=\s*(async\s*)?\([^)]*\)\s*=>",
    )
    .unwrap();
    let php_re = Regex::new(
        r"^\s*(namespace\s+[A-Za-z0-9_\\]+|(?:abstract\s+|final\s+)?(?:class|interface|trait)\s+[A-Za-z_][A-Za-z0-9_]*|(?:(?:public|protected|private|static|abstract|final)\s+)*function\s+&?[A-Za-z_][A-Za-z0-9_]*\s*\([^)]*\))",
    )
    .unwrap();
    let sh_re = Regex::new(r"^\s*(?:function\s+[A-Za-z_][A-Za-z0-9_-]*|[A-Za-z_][A-Za-z0-9_-]*\s*\(\)\s*\{)").unwrap();

    let cap_files = max_files.clamp(10, 300);
    let mut entries_json = Vec::new();
    let mut md = format!(
        "# Repo Map — {}\n\n",
        if rel.is_empty() { "/workspace" } else { rel }
    );
    let mut total_files = 0usize;
    let mut total_symbols = 0usize;
    let mut truncated = false;

    let mut paths: Vec<PathBuf> = WalkDir::new(&root)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            let n = e.file_name().to_string_lossy();
            !matches!(
                n.as_ref(),
                ".git" | "target" | "node_modules" | ".venv" | "__pycache__" | "vendor" | ".pytest_cache" | "dist" | "build"
            )
        })
        .flatten()
        .filter(|e| e.file_type().is_file())
        .map(|e| e.into_path())
        .collect();
    paths.sort();

    for path in paths {
        if total_files >= cap_files {
            truncated = true;
            break;
        }
        total_files += 1;
        let rel_display = path
            .strip_prefix(&root)
            .unwrap_or(&path)
            .display()
            .to_string()
            .replace('\\', "/");
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let matcher = match ext.as_str() {
            "py" => Some(&py_re),
            "rs" => Some(&rs_re),
            "js" | "mjs" | "cjs" | "ts" | "tsx" | "jsx" => Some(&js_re),
            "php" => Some(&php_re),
            "sh" | "bash" => Some(&sh_re),
            _ => None,
        };

        let mut symbols = Vec::new();
        if let Some(re) = matcher
            && path.metadata().map(|m| m.len() <= 262_144).unwrap_or(false)
            && let Ok(content) = std::fs::read_to_string(&path)
            && !content.contains('\0')
        {
            for (idx, line) in content.lines().enumerate() {
                if re.is_match(line) {
                    let sig: String = line.trim().chars().take(110).collect();
                    symbols.push(json!({"line": idx + 1, "signature": sig}));
                    total_symbols += 1;
                    if symbols.len() >= 40 {
                        break;
                    }
                }
            }
        }

        md.push_str(&format!("- `{rel_display}`\n"));
        for s in &symbols {
            md.push_str(&format!(
                "  - L{}: `{}`\n",
                s["line"].as_u64().unwrap_or(0),
                s["signature"].as_str().unwrap_or("")
            ));
        }
        entries_json.push(json!({
            "path": rel_display,
            "ext": ext,
            "symbols": symbols
        }));
        if md.len() >= 60_000 {
            truncated = true;
            break;
        }
    }

    if total_files == 0 {
        md.push_str("_Aucun fichier source trouvé._\n");
    }

    let data = json!({
        "target": rel,
        "total_files": total_files,
        "total_symbols": total_symbols,
        "truncated": truncated,
        "files": entries_json
    });
    Ok((md, data))
}

impl HookRegistry {
    pub fn load(audit_dir: &Path, config_path: Option<&Path>) -> Arc<Self> {
        let hooks = vec![
            HookManifest {
                id: "path-guard".into(),
                phase: "before_tool".into(),
                kind: "native".into(),
                enabled: true,
                description: "Bloque toute écriture dans .git/hooks et .git/config".into(),
            },
            HookManifest {
                id: "script_post_patch_lint".into(),
                phase: "after_patch".into(),
                kind: "sandbox".into(),
                enabled: true,
                description: "Exécute py_compile / node --check / cargo check / php -l / bash -n / JSON / YAML après fs/patch".into(),
            },
            HookManifest {
                id: "audit-jsonl".into(),
                phase: "after_tool".into(),
                kind: "native".into(),
                enabled: true,
                description: "Journalise chaque appel d'outil, diff et commande hors /workspace (/var/lib/nova-audit)".into(),
            },
        ];

        let mut plugins = vec![
            PluginManifest {
                name: "workspace_stats".into(),
                version: "0.5.0".into(),
                kind: "native".into(),
                enabled: true,
                description: "Statistiques du workspace ou d'un projet (fichiers, extensions, lignes)".into(),
                hooks: vec!["after_tool".into()],
                capabilities: vec!["fs:read".into()],
                entrypoint: Some("native::workspace_stats".into()),
            },
            PluginManifest {
                name: "security_quick_scan".into(),
                version: "0.5.0".into(),
                kind: "native".into(),
                enabled: true,
                description: "Audit défensif complet (Python/Rust/JS/PHP/Web/Docker/Config : secrets, SQLi, LFI/RFI, unserialize, XSS, cmd injection, SSRF, CORS/TLS)".into(),
                hooks: vec!["after_tool".into()],
                capabilities: vec!["fs:read".into()],
                entrypoint: Some("native::security_audit".into()),
            },
            PluginManifest {
                name: "security_audit".into(),
                version: "0.5.0".into(),
                kind: "native".into(),
                enabled: true,
                description: "Alias structuré d'audit défensif complet (incluant PHP/Web/Docker) avec export Markdown & JSON".into(),
                hooks: vec!["after_tool".into()],
                capabilities: vec!["fs:read".into()],
                entrypoint: Some("native::security_audit".into()),
            },
        ];

        if let Some(cfg_path) = config_path
            && let Ok(raw) = std::fs::read_to_string(cfg_path)
            && let Ok(ext) = serde_json::from_str::<ExternalPluginsConfig>(&raw)
        {
            plugins.extend(ext.plugins);
        }

        Arc::new(Self {
            hooks,
            plugins,
            activity: RwLock::new(VecDeque::with_capacity(250)),
            audit_file: audit_dir.join("events.jsonl"),
        })
    }

    pub fn before_write_guard(&self, rel_path: &str) -> Result<(), String> {
        let norm = rel_path.replace('\\', "/");
        let lower = norm.trim_start_matches("./").to_ascii_lowercase();
        if lower.contains("/.git/hooks")
            || lower.starts_with(".git/hooks")
            || lower == ".git/config"
            || lower.ends_with("/.git/config")
        {
            return Err(format!("Bloqué par hook path-guard: {rel_path}"));
        }
        Ok(())
    }

    pub async fn record_event(
        &self,
        kind: &str,
        tool: &str,
        status: &str,
        summary: String,
        detail: Option<String>,
        path: Option<String>,
    ) {
        let ev = ActivityEvent {
            id: uuid::Uuid::new_v4().to_string(),
            timestamp: Utc::now().to_rfc3339(),
            kind: kind.to_string(),
            tool: tool.to_string(),
            status: status.to_string(),
            summary,
            detail,
            path,
        };
        {
            let mut q = self.activity.write().await;
            if q.len() >= 250 {
                q.pop_front();
            }
            q.push_back(ev.clone());
        }
        if let Some(parent) = self.audit_file.parent() {
            let _ = tokio::fs::create_dir_all(parent).await;
        }
        if let Ok(line) = serde_json::to_string(&ev)
            && let Ok(mut f) = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.audit_file)
                .await
        {
            use tokio::io::AsyncWriteExt;
            let _ = f.write_all(format!("{line}\n").as_bytes()).await;
        }
    }

    pub async fn recent_activity(&self, kind_filter: Option<&str>, limit: usize) -> Vec<ActivityEvent> {
        let q = self.activity.read().await;
        q.iter()
            .rev()
            .filter(|e| kind_filter.is_none_or(|k| e.kind == k))
            .take(limit.clamp(1, 250))
            .cloned()
            .collect()
    }

    pub fn run_security_audit(&self, workspace: &Path, rel: &str) -> Result<SecurityAuditReport, String> {
        let root = safe_workspace_path(workspace, rel, true)
            .map_err(|_| "Chemin invalide ou hors workspace".to_string())?;

        let rules: [(&str, &str, Regex, &str); 18] = [
            (
                "CRITICAL",
                "secret.private_key_or_token",
                Regex::new(r"(-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16}|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,})").unwrap(),
                "Révoquer immédiatement le secret exposé et le déplacer dans une variable d'environnement ou un gestionnaire de secrets.",
            ),
            (
                "HIGH",
                "sqli.string_interpolation",
                Regex::new(r#"(?i)\b(?:SELECT\s+[^;\n]{1,80}\bFROM\b|INSERT\s+INTO\b|UPDATE\s+[a-zA-Z_][a-zA-Z0-9_.]*\s+SET\b|DELETE\s+FROM\b)[^\n]*(?:\+\s*[a-zA-Z_]|%s|\{[^}]+\}|f['"])"#).unwrap(),
                "Utiliser des requêtes paramétrées / préparées (placeholders) au lieu d'interpoler des chaînes.",
            ),
            (
                "HIGH",
                "php.sqli_concat",
                Regex::new(r#"(?i)\b(?:SELECT\s+[^;\n]{1,80}\bFROM\b|INSERT\s+INTO\b|UPDATE\s+[a-zA-Z_][a-zA-Z0-9_.]*\s+SET\b|DELETE\s+FROM\b)[^\n]*(?:\.\s*\$|\$_(?:GET|POST|REQUEST|COOKIE)\[|['"][^'"]*\$[a-zA-Z_][a-zA-Z0-9_]*)"#).unwrap(),
                "Utiliser PDO::prepare() / mysqli::prepare() avec paramètres liés (bindParam/execute) au lieu de concaténer des variables PHP.",
            ),
            (
                "HIGH",
                "php.lfi_rfi",
                Regex::new(r"(?i)\b(include|include_once|require|require_once)\s*\(?[^;\n]*\$").unwrap(),
                "Ne jamais inclure un chemin issu d'une entrée utilisateur ; utiliser une table de correspondance (liste blanche) stricte.",
            ),
            (
                "HIGH",
                "php.unsafe_unserialize",
                Regex::new(r"(?i)\bunserialize\s*\(").unwrap(),
                "Remplacer unserialize() par json_decode(), ou passer ['allowed_classes' => false] si incontournable.",
            ),
            (
                "HIGH",
                "php.cmd_or_code_exec",
                Regex::new(r#"(?i)\b(system|shell_exec|passthru|proc_open|popen)\s*\(|preg_replace\s*\([^,]*\/[a-zA-Z]*e[a-zA-Z]*['"]"#).unwrap(),
                "Éviter l'exécution shell/eval/preg_replace /e en PHP ; utiliser des API natives et escapeshellarg() si indispensable.",
            ),
            (
                "HIGH",
                "php.xss_echo",
                Regex::new(r"(?i)\b(echo|print)\b[^;\n]*\$_(GET|POST|REQUEST|COOKIE)\b").unwrap(),
                "Échapper systématiquement les sorties HTML avec htmlspecialchars($val, ENT_QUOTES | ENT_SUBSTITUTE, 'UTF-8').",
            ),
            (
                "MEDIUM",
                "php.weak_cookie_session",
                Regex::new(r"(?i)(session\.cookie_(httponly|secure)\s*=\s*(0|false|off)|display_errors\s*=\s*(1|on|true)|setcookie\s*\([^)]*\))").unwrap(),
                "Activer Secure, HttpOnly et SameSite=Strict sur les cookies/sessions et désactiver display_errors en production.",
            ),
            (
                "HIGH",
                "cmd_injection.eval_exec_shell",
                Regex::new(r"(?:^|[^.\w])(eval|exec)\s*\(|\b(os\.system|child_process\.exec)\s*\(|shell\s*=\s*True").unwrap(),
                "Éviter eval/exec/shell=True ; passer une liste d'arguments contrôlés sans shell.",
            ),
            (
                "HIGH",
                "xss.unsafe_dom_sink",
                Regex::new(r"(innerHTML\s*=|dangerouslySetInnerHTML|document\.write\s*\(|\|\s*safe\b)").unwrap(),
                "Utiliser textContent ou un échappement/sanitiseur HTML strict.",
            ),
            (
                "HIGH",
                "deserialization.unsafe",
                Regex::new(r"\b(pickle\.loads|marshal\.loads)\s*\(|\byaml\.load\s*\([^)]*\)").unwrap(),
                "Remplacer par JSON ou yaml.safe_load() sans désérialisation d'objets arbitraires.",
            ),
            (
                "HIGH",
                "ssrf.unvalidated_fetch",
                Regex::new(r"\b(requests\.(get|post)|httpx\.(get|post)|urllib\.request\.urlopen|file_get_contents|curl_exec)\s*\(\s*\$?[a-zA-Z_][a-zA-Z0-9_]*").unwrap(),
                "Valider le schéma, résoudre le DNS et bloquer les IP privées/loopback/link-local avant toute requête sortante.",
            ),
            (
                "HIGH",
                "path_traversal.dynamic_open",
                Regex::new(r"\b(open|os\.path\.join|fs\.readFileSync|file_get_contents|fopen)\s*\([^)]*(request\.|req\.|params|query|user_|\$_(GET|POST|REQUEST)|\.\.)").unwrap(),
                "Canonicaliser le chemin et vérifier qu'il reste strictement sous le répertoire autorisé.",
            ),
            (
                "MEDIUM",
                "tls.verify_disabled",
                Regex::new(r"(?i)(verify\s*=\s*False|rejectUnauthorized\s*:\s*false|CURLOPT_SSL_VERIFYPEER\s*,\s*(false|0))").unwrap(),
                "Activer la vérification TLS par défaut.",
            ),
            (
                "MEDIUM",
                "cors.wildcard_or_weak_headers",
                Regex::new(r#"(?i)(Access-Control-Allow-Origin['":\s=]+\*|allow_origins\s*=\s*\[\s*['"]\*['"]\s*\]|CSRF_COOKIE_SECURE\s*=\s*False)"#).unwrap(),
                "Restreindre les origines CORS à une liste blanche explicite et activer les cookies sécurisés.",
            ),
            (
                "MEDIUM",
                "config.debug_enabled",
                Regex::new(r"(?i)\bDEBUG\s*=\s*True\b|app\.run\([^)]*debug\s*=\s*True|APP_DEBUG\s*=\s*true").unwrap(),
                "Désactiver DEBUG en production.",
            ),
            (
                "MEDIUM",
                "docker.unsafe_practice",
                Regex::new(r"(?i)(^\s*FROM\s+\S+:latest\b|^\s*USER\s+root\b|\bchmod\s+777\b|curl\s+[^\n]*\|\s*(sh|bash))").unwrap(),
                "Verrouiller la version d'image Docker (digest/tag fixe), utiliser un utilisateur non-root et éviter chmod 777 / curl|sh.",
            ),
            (
                "LOW",
                "rust.unsafe_block",
                Regex::new(r"\bunsafe\s*\{").unwrap(),
                "Auditer manuellement les invariants mémoire du bloc unsafe et documenter // SAFETY.",
            ),
        ];

        let assign_re = Regex::new(
            r#"(?i)(?:\$|\b)([a-z0-9_]*(?:secret|token|api_?key|passwd|password|auth)[a-z0-9_]*)['"]?\s*(?:[:=]|,)\s*['"]([^'"]{12,128})['"]"#,
        )
        .unwrap();

        let mut findings = Vec::new();
        let mut scanned_files = 0usize;

        for entry in WalkDir::new(&root)
            .follow_links(false)
            .into_iter()
            .filter_entry(|e| {
                let n = e.file_name().to_string_lossy();
                !matches!(n.as_ref(), ".git" | "target" | "node_modules" | ".venv" | ".pytest_cache" | "vendor" | "__pycache__" | "dist" | "build")
            })
            .flatten()
        {
            if !entry.file_type().is_file() {
                continue;
            }
            if !entry.metadata().map(|m| m.len() <= 262_144).unwrap_or(false) {
                continue;
            }
            let Ok(content) = std::fs::read_to_string(entry.path()) else {
                continue;
            };
            if content.contains('\0') {
                continue;
            }
            scanned_files += 1;
            let rel_display = entry
                .path()
                .strip_prefix(&root)
                .unwrap_or(entry.path())
                .display()
                .to_string();

            for (idx, line) in content.lines().enumerate() {
                let loc = format!("{rel_display}:{}", idx + 1);
                let trimmed = line.trim();

                if let Some(caps) = assign_re.captures(line) {
                    let val = caps.get(2).map(|m| m.as_str()).unwrap_or("");
                    let ent = shannon_entropy(val);
                    if ent >= 3.4 && !val.contains("example") && !val.contains("changeme") {
                        findings.push(SecurityFinding {
                            severity: "HIGH".into(),
                            rule: format!("secret.high_entropy (H={ent:.2})"),
                            location: loc.clone(),
                            evidence: trimmed.chars().take(120).collect(),
                            remediation: "Externaliser ce secret haute entropie dans .env ou un gestionnaire d'identifiants.".into(),
                        });
                    }
                }

                for (sev, rule_name, re, rem) in &rules {
                    if *rule_name == "deserialization.unsafe" && line.contains("SafeLoader") {
                        continue;
                    }
                    if *rule_name == "php.xss_echo"
                        && (line.contains("htmlspecialchars") || line.contains("htmlentities"))
                    {
                        continue;
                    }
                    if *rule_name == "php.weak_cookie_session"
                        && line.to_ascii_lowercase().contains("setcookie")
                        && line.to_ascii_lowercase().contains("httponly")
                        && line.to_ascii_lowercase().contains("secure")
                    {
                        continue;
                    }
                    if re.is_match(line) {
                        findings.push(SecurityFinding {
                            severity: (*sev).into(),
                            rule: (*rule_name).into(),
                            location: loc.clone(),
                            evidence: trimmed.chars().take(120).collect(),
                            remediation: (*rem).into(),
                        });
                        if findings.len() >= 150 {
                            break;
                        }
                    }
                }
                if findings.len() >= 150 {
                    break;
                }
            }
        }

        let mut counts = BTreeMap::new();
        for sev in ["CRITICAL", "HIGH", "MEDIUM", "LOW"] {
            counts.insert(sev.to_string(), 0usize);
        }
        for f in &findings {
            *counts.entry(f.severity.clone()).or_insert(0) += 1;
        }

        let mut md = format!(
            "# Rapport d'Audit Sécurité Défensif — Nova v0.5\n\n- **Cible** : `{}`\n- **Fichiers analysés** : {}\n- **Résumé** : CRITICAL={}, HIGH={}, MEDIUM={}, LOW={}\n\n",
            if rel.is_empty() { "/workspace" } else { rel },
            scanned_files,
            counts.get("CRITICAL").copied().unwrap_or(0),
            counts.get("HIGH").copied().unwrap_or(0),
            counts.get("MEDIUM").copied().unwrap_or(0),
            counts.get("LOW").copied().unwrap_or(0),
        );
        if findings.is_empty() {
            md.push_str("Aucun motif vulnérable détecté.\n");
        } else {
            md.push_str("| Gravité | Règle | Emplacement | Preuve | Correctif recommandé |\n|---|---|---|---|---|\n");
            for f in &findings {
                md.push_str(&format!(
                    "| **{}** | `{}` | `{}` | `{}` | {} |\n",
                    f.severity,
                    f.rule,
                    f.location,
                    f.evidence.replace('|', "\\|").replace('`', "'"),
                    f.remediation
                ));
            }
        }

        Ok(SecurityAuditReport {
            generated_at: Utc::now().to_rfc3339(),
            target: rel.to_string(),
            scanned_files,
            counts,
            findings,
            markdown: md,
        })
    }

    pub fn run_plugin(&self, name: &str, workspace: &Path, params: &Value) -> Result<(String, Option<Value>), String> {
        let rel = params.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let root = safe_workspace_path(workspace, rel, true)
            .map_err(|_| "Chemin invalide ou hors workspace".to_string())?;

        match name {
            "workspace_stats" => {
                let mut total_files = 0usize;
                let mut total_lines = 0usize;
                let mut by_ext: BTreeMap<String, usize> = BTreeMap::new();

                for entry in WalkDir::new(&root)
                    .follow_links(false)
                    .into_iter()
                    .filter_entry(|e| {
                        let n = e.file_name().to_string_lossy();
                        !matches!(n.as_ref(), ".git" | "target" | "node_modules" | ".venv" | ".pytest_cache" | "vendor" | "__pycache__" | "dist" | "build")
                    })
                    .flatten()
                {
                    if entry.file_type().is_file() {
                        total_files += 1;
                        let ext = entry
                            .path()
                            .extension()
                            .and_then(|e| e.to_str())
                            .unwrap_or("(no-ext)")
                            .to_string();
                        *by_ext.entry(ext).or_insert(0) += 1;
                        if entry.metadata().map(|m| m.len() <= 262_144).unwrap_or(false)
                            && let Ok(content) = std::fs::read_to_string(entry.path())
                        {
                            total_lines += content.lines().count();
                        }
                    }
                }
                let ext_summary: Vec<String> = by_ext.iter().map(|(k, v)| format!("{k}: {v}")).collect();
                Ok((
                    format!(
                        "Fichiers: {total_files} | Lignes: {total_lines} | Extensions: {}",
                        if ext_summary.is_empty() { "aucune".into() } else { ext_summary.join(", ") }
                    ),
                    Some(json!({"files": total_files, "lines": total_lines, "extensions": by_ext})),
                ))
            }
            "security_quick_scan" | "security_audit" => {
                let report = self.run_security_audit(workspace, rel)?;
                let data = serde_json::to_value(&report).ok();
                Ok((report.markdown, data))
            }
            other => {
                let Some(manifest) = self.plugins.iter().find(|p| p.name == other) else {
                    return Err(format!("Plugin inconnu: {other}"));
                };
                if manifest.kind == "wasm" {
                    let mod_path = manifest
                        .entrypoint
                        .as_deref()
                        .ok_or_else(|| "Entrypoint WASM manquant".to_string())?;
                    let mut files = Vec::new();
                    for entry in WalkDir::new(&root)
                        .follow_links(false)
                        .into_iter()
                        .filter_entry(|e| {
                            let n = e.file_name().to_string_lossy();
                            !matches!(n.as_ref(), ".git" | "target" | "node_modules" | ".venv" | ".pytest_cache" | "vendor" | "__pycache__" | "dist" | "build")
                        })
                        .flatten()
                    {
                        if entry.file_type().is_file()
                            && entry.metadata().map(|m| m.len() <= 131_072).unwrap_or(false)
                            && let Ok(content) = std::fs::read_to_string(entry.path())
                        {
                            let p = entry
                                .path()
                                .strip_prefix(&root)
                                .unwrap_or(entry.path())
                                .display()
                                .to_string();
                            files.push(json!({"path": p, "content": content}));
                            if files.len() >= 100 {
                                break;
                            }
                        }
                    }
                    let payload = serde_json::to_vec(&json!({"files": files}))
                        .map_err(|e| format!("JSON encode error: {e}"))?;
                    let wasm_out = run_wasm_auditor_module(Path::new(mod_path), &payload)?;
                    let pretty = serde_json::to_string_pretty(&wasm_out).unwrap_or_default();
                    return Ok((pretty, Some(wasm_out)));
                }
                Err(format!(
                    "Plugin '{}' (kind={}) géré via hook sandbox dédié.",
                    manifest.name, manifest.kind
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_php_audit_and_repo_map() {
        let dir = std::env::temp_dir().join(format!("nova_v04_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let php_src = r#"<?php
$api_secret = "Kp8mQ2xR7vN4wZ9bT1yC5hJ3sD6fL0";
$q = "SELECT * FROM users WHERE id = " . $_GET['id'];
include($_GET['page']);
$obj = unserialize($_POST['data']);
shell_exec("ls " . $_GET['dir']);
echo $_GET['msg'];
setcookie("sid", "123");
class AuthController {
    public function login($user) { return true; }
}
"#;
        std::fs::write(dir.join("vuln.php"), php_src).unwrap();
        std::fs::write(dir.join("Dockerfile"), "FROM ubuntu:latest\nUSER root\nRUN chmod 777 /tmp\n").unwrap();
        std::fs::write(dir.join("app.py"), "def hello(name: str):\n    return name\n").unwrap();

        let reg = HookRegistry::load(&dir, None);
        let report = reg.run_security_audit(&dir, "").unwrap();
        let rules: Vec<&str> = report.findings.iter().map(|f| f.rule.as_str()).collect();
        assert!(rules.iter().any(|r| r.starts_with("secret.high_entropy")));
        assert!(rules.contains(&"php.sqli_concat"));
        assert!(rules.contains(&"php.lfi_rfi"));
        assert!(rules.contains(&"php.unsafe_unserialize"));
        assert!(rules.contains(&"php.cmd_or_code_exec"));
        assert!(rules.contains(&"php.xss_echo"));
        assert!(rules.contains(&"php.weak_cookie_session"));
        assert!(rules.contains(&"docker.unsafe_practice"));

        let (md, data) = generate_repo_map(&dir, "", 50).unwrap();
        assert!(md.contains("AuthController"));
        assert!(md.contains("public function login"));
        assert!(md.contains("def hello"));
        assert!(data["total_symbols"].as_u64().unwrap_or(0) >= 3);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_exclusions_ignore_vendor_node_modules_target_git_and_binaries() {
        let dir = std::env::temp_dir().join(format!("nova_v05_excl_{}", uuid::Uuid::new_v4()));
        for sub in ["node_modules/pkg", "target/debug", "vendor/lib", ".git/objects"] {
            std::fs::create_dir_all(dir.join(sub)).unwrap();
            std::fs::write(dir.join(sub).join("leaked.php"), "<?php eval($_GET['x']); ?>").unwrap();
        }
        std::fs::write(dir.join("binary.bin"), b"\x00\x01\x02eval($_GET['x'])\xff\xfe").unwrap();
        std::fs::write(dir.join("nul_text.py"), "ok = 1\0eval(x)\n").unwrap();
        std::fs::write(dir.join("clean.py"), "def good_func():\n    return 1\n").unwrap();

        let reg = HookRegistry::load(&dir, None);
        let report = reg.run_security_audit(&dir, "").unwrap();
        assert_eq!(report.scanned_files, 1, "only clean.py should be scanned");
        assert!(report.findings.is_empty(), "excluded/binary files must produce 0 findings");

        let (md, data) = generate_repo_map(&dir, "", 50).unwrap();
        assert!(!md.contains("node_modules") && !md.contains("vendor") && !md.contains("target") && !md.contains(".git"));
        assert!(md.contains("good_func"));
        assert_eq!(data["total_symbols"].as_u64().unwrap_or(0), 1);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
