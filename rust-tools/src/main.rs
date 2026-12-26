use axum::extract::DefaultBodyLimit;
use axum::{
    extract::{Path as AxumPath, Query, State},
    http::{HeaderMap, StatusCode},
    routing::{delete, get, post},
    Json, Router,
};
use globset::Glob;
use rust_tools::{
    plugins::{generate_repo_map, ActivityEvent, HookManifest, HookRegistry, PluginManifest},
    preview::{bundle_project_preview, export_project_files},
    ssh_ops::{default_ssh_dir, list_public_targets, rollback_ssh_file, run_ssh_command, write_ssh_file},
    security::{
        atomic_write_file, check_bearer, safe_workspace_path, validate_and_resolve_public_url,
        validate_project_id,
    },
    web_search::search_web_free,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use similar::TextDiff;
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};
use tokio::{fs, process::Command};
use tower_http::{limit::RequestBodyLimitLayer, trace::TraceLayer};
use uuid::Uuid;
use walkdir::WalkDir;

#[derive(Clone)]
struct AppState {
    api_token: String,
    workspace: PathBuf,
    litellm_url: String,
    litellm_key: String,
    qdrant_url: String,
    sandbox_url: String,
    sandbox_key: String,
    embed_model: String,
    memory_collection: String,
    internal_http: reqwest::Client,
    registry: Arc<HookRegistry>,
}

#[derive(Deserialize)]
struct FileWriteReq {
    path: String,
    content: String,
    #[serde(default)]
    run_lint: bool,
}

#[derive(Deserialize)]
struct FileDeleteReq {
    path: String,
}

#[derive(Deserialize)]
struct ProjectPurgeBackupsReq {
    project_id: String,
    #[serde(default)]
    wipe_all: bool,
    #[serde(default)]
    recreate_empty: bool,
}

#[derive(Deserialize)]
struct FileWriteBinaryReq {
    path: String,
    content_base64: String,
}

#[derive(Deserialize)]
struct FileReadReq {
    path: String,
    #[serde(default)]
    start_line: Option<usize>,
    #[serde(default)]
    end_line: Option<usize>,
    #[serde(default = "default_read_bytes")]
    max_bytes: usize,
}

fn default_read_bytes() -> usize {
    131_072
}

#[derive(Deserialize)]
struct FileListReq {
    #[serde(default)]
    path: String,
    #[serde(default = "default_depth")]
    max_depth: usize,
    #[serde(default)]
    glob: Option<String>,
}

fn default_depth() -> usize {
    4
}

#[derive(Deserialize)]
struct RepoMapReq {
    #[serde(default)]
    path: String,
    #[serde(default = "default_repo_map_files")]
    max_files: usize,
}

fn default_repo_map_files() -> usize {
    120
}


#[derive(Deserialize)]
struct FileSearchReq {
    query: String,
    #[serde(default)]
    path: String,
    #[serde(default)]
    glob: Option<String>,
    #[serde(default)]
    offset: usize,
    #[serde(default = "default_max_results")]
    limit: usize,
}

fn default_max_results() -> usize {
    50
}

#[derive(Deserialize)]
struct FilePatchReq {
    path: String,
    #[serde(default)]
    old_text: Option<String>,
    #[serde(default)]
    new_text: Option<String>,
    #[serde(default)]
    replace_all: bool,
    #[serde(default)]
    unified_diff: Option<String>,
    #[serde(default = "default_true")]
    run_lint: bool,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct ExecReq {
    program: String,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    cwd: String,
    #[serde(default = "default_timeout")]
    timeout_secs: u64,
}

fn default_timeout() -> u64 {
    30
}

#[derive(Deserialize)]
struct WebFetchReq {
    url: String,
}

#[derive(Deserialize)]
struct MemoryUpsertReq {
    text: String,
    #[serde(default = "default_project")]
    project_id: String,
    #[serde(default)]
    tags: Vec<String>,
}

#[derive(Deserialize)]
struct MemorySearchReq {
    query: String,
    #[serde(default = "default_project")]
    project_id: String,
    #[serde(default = "default_limit")]
    limit: u64,
}

fn default_project() -> String {
    "default".to_string()
}

fn default_limit() -> u64 {
    5
}

#[derive(Deserialize)]
struct CreateProjectReq {
    name: String,
    #[serde(default = "default_true")]
    init_git: bool,
}

#[derive(Deserialize)]
struct ActivityQuery {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default = "default_activity_limit")]
    limit: usize,
}

fn default_activity_limit() -> usize {
    60
}

#[derive(Deserialize)]
struct WebSearchReq {
    query: String,
    #[serde(default = "default_search_max")]
    max_results: usize,
    #[serde(default = "default_search_lang")]
    lang: String,
}

fn default_search_max() -> usize {
    5
}

fn default_search_lang() -> String {
    "fr".to_string()
}

#[derive(Deserialize)]
struct SshExecReq {
    target: String,
    command: String,
    #[serde(default = "default_ssh_timeout")]
    timeout_secs: u64,
}

fn default_ssh_timeout() -> u64 {
    30
}

#[derive(Deserialize)]
struct SshWriteReq {
    target: String,
    remote_path: String,
    content: String,
}

#[derive(Deserialize)]
struct SshRollbackReq {
    target: String,
    remote_path: String,
    #[serde(default)]
    backup_path: Option<String>,
}

#[derive(Deserialize)]
struct PreviewReq {
    project_id: String,
    #[serde(default)]
    entry: Option<String>,
    #[serde(default = "default_preview_max")]
    max_total_bytes: usize,
}

fn default_preview_max() -> usize {
    8_388_608
}

#[derive(Serialize)]
struct ToolResp {
    ok: bool,
    output: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    diff: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    lint: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    meta: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

#[derive(Serialize)]
struct PluginsResp {
    ok: bool,
    hooks: Vec<HookManifest>,
    plugins: Vec<PluginManifest>,
    extension_points: Vec<&'static str>,
}

#[derive(Serialize)]
struct ActivityResp {
    ok: bool,
    events: Vec<ActivityEvent>,
}

fn ok_resp(output: String) -> Json<ToolResp> {
    Json(ToolResp {
        ok: true,
        output,
        diff: None,
        exit_code: None,
        lint: None,
        meta: None,
        data: None,
    })
}

fn make_unified_diff(rel_path: &str, before: &str, after: &str) -> String {
    TextDiff::from_lines(before, after)
        .unified_diff()
        .context_radius(3)
        .header(&format!("a/{rel_path}"), &format!("b/{rel_path}"))
        .to_string()
}

async fn run_post_patch_lint(st: &AppState, rel_path: &str) -> Option<Value> {
    let lower = rel_path.to_ascii_lowercase();

    // Native fast syntax validation for JSON & YAML (with exact line/column diagnostics)
    if lower.ends_with(".json") || lower.ends_with(".yml") || lower.ends_with(".yaml") {
        let target = safe_workspace_path(&st.workspace, rel_path, false).ok()?;
        let content = fs::read_to_string(&target).await.ok()?;
        let (ok, output) = if lower.ends_with(".json") {
            match serde_json::from_str::<Value>(&content) {
                Ok(_) => (true, String::new()),
                Err(e) => (false, format!("JSON syntax error: {e}")),
            }
        } else {
            match serde_yaml::from_str::<serde_yaml::Value>(&content) {
                Ok(_) => (true, String::new()),
                Err(e) => (false, format!("YAML syntax error: {e}")),
            }
        };
        let exit_code: i64 = if ok { 0 } else { 1 };
        st.registry
            .record_event(
                "lint",
                "hook/script_post_patch_lint",
                if ok { "ok" } else { "failed" },
                format!("post-patch lint {} (exit={exit_code})", rel_path),
                if output.is_empty() { None } else { Some(output.clone()) },
                Some(rel_path.to_string()),
            )
            .await;
        return Some(json!({
            "hook": "script_post_patch_lint",
            "ok": ok,
            "exit_code": exit_code,
            "output": output
        }));
    }

    let (program, args, cwd): (String, Vec<String>, String) = if lower.ends_with(".py") {
        ("python3".to_string(), vec!["-m".into(), "py_compile".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".js") || lower.ends_with(".mjs") {
        ("node".to_string(), vec!["--check".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".ts") || lower.ends_with(".tsx") {
        let mut parent = Path::new(rel_path).parent();
        let mut found_cwd = None;
        while let Some(p) = parent {
            if st.workspace.join(p).join("tsconfig.json").exists() {
                found_cwd = Some(p.to_string_lossy().replace('\\', "/"));
                break;
            }
            parent = p.parent();
        }
        if let Some(ts_cwd) = found_cwd {
            ("tsc".to_string(), vec!["--noEmit".into()], ts_cwd)
        } else {
            let loader = if lower.ends_with(".tsx") { "--loader=tsx" } else { "--loader=ts" };
            ("esbuild".to_string(), vec![rel_path.into(), loader.into(), "--log-level=error".into()], String::new())
        }
    } else if lower.ends_with(".php") {
        ("php".to_string(), vec!["-l".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".sh") || lower.ends_with(".bash") {
        ("bash".to_string(), vec!["-n".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".c") {
        ("gcc".to_string(), vec!["-fsyntax-only".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".cpp") || lower.ends_with(".cc") || lower.ends_with(".cxx") {
        ("g++".to_string(), vec!["-fsyntax-only".into(), rel_path.into()], String::new())
    } else if lower.ends_with(".rs") {
        let mut parent = Path::new(rel_path).parent();
        let mut found_cwd = None;
        while let Some(p) = parent {
            if st.workspace.join(p).join("Cargo.toml").exists() {
                found_cwd = Some(p.to_string_lossy().replace('\\', "/"));
                break;
            }
            parent = p.parent();
        }
        if let Some(cargo_cwd) = found_cwd {
            ("cargo".to_string(), vec!["check".into(), "--offline".into()], cargo_cwd)
        } else {
            ("rustc".to_string(), vec!["--edition=2021".into(), "--emit=metadata".into(), "-o".into(), "/tmp/nova_check.rmeta".into(), rel_path.into()], String::new())
        }
    } else {
        return None;
    };

    let resp = st
        .internal_http
        .post(format!("{}/exec", st.sandbox_url.trim_end_matches('/')))
        .bearer_auth(&st.sandbox_key)
        .json(&json!({
            "program": program,
            "args": args,
            "cwd": cwd,
            "timeout_secs": 30
        }))
        .send()
        .await
        .ok()?;

    let body: Value = resp.json().await.ok()?;
    let ok = body["ok"].as_bool().unwrap_or(false);
    let output = body["output"].as_str().unwrap_or("").to_string();
    let exit_code = body["exit_code"].as_i64().unwrap_or(-1);

    st.registry
        .record_event(
            "lint",
            "hook/script_post_patch_lint",
            if ok { "ok" } else { "failed" },
            format!("post-patch lint {} (exit={exit_code})", rel_path),
            if output.is_empty() { None } else { Some(output.clone()) },
            Some(rel_path.to_string()),
        )
        .await;

    Some(json!({
        "hook": "script_post_patch_lint",
        "ok": ok,
        "exit_code": exit_code,
        "output": output
    }))
}

async fn health() -> Json<ToolResp> {
    ok_resp("nova rust-tools v0.5 healthy".into())
}

async fn list_projects(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let projects_root = st.workspace.join("projects");
    let _ = fs::create_dir_all(&projects_root).await;
    let mut entries = fs::read_dir(&projects_root)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let mut list = Vec::new();
    while let Some(e) = entries.next_entry().await.map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)? {
        if e.file_type().await.map(|t| t.is_dir()).unwrap_or(false) {
            let name = e.file_name().to_string_lossy().to_string();
            let has_git = e.path().join(".git").exists();
            list.push(json!({"name": name, "path": format!("projects/{name}"), "git": has_git}));
        }
    }
    list.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    Ok(Json(json!({"ok": true, "projects": list})))
}

async fn create_project(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<CreateProjectReq>,
) -> Result<Json<Value>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let name = validate_project_id(&req.name)?;
    let rel = format!("projects/{name}");
    let target = safe_workspace_path(&st.workspace, &rel, false)?;
    fs::create_dir_all(&target)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let readme = target.join("README.md");
    if !readme.exists() {
        atomic_write_file(&readme, format!("# {name}\n\nProjet géré par Nova.\n").as_bytes()).await?;
    }

    if req.init_git && !target.join(".git").exists() {
        for args in [
            vec!["init"],
            vec!["add", "."],
            vec!["commit", "-m", "chore: initial Nova project baseline"],
        ] {
            let _ = st
                .internal_http
                .post(format!("{}/exec", st.sandbox_url.trim_end_matches('/')))
                .bearer_auth(&st.sandbox_key)
                .json(&json!({"program": "git", "args": args, "cwd": rel, "timeout_secs": 15}))
                .send()
                .await;
        }
    }

    st.registry
        .record_event("audit", "projects/create", "ok", format!("Projet créé: {name}"), None, Some(rel.clone()))
        .await;
    Ok(Json(json!({"ok": true, "name": name, "path": rel})))
}

async fn delete_project(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let clean = validate_project_id(&name)?;
    let rel = format!("projects/{clean}");
    let target = safe_workspace_path(&st.workspace, &rel, false)?;
    if !target.exists() {
        return Err(StatusCode::NOT_FOUND);
    }
    fs::remove_dir_all(&target)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    st.registry
        .record_event("audit", "projects/delete", "ok", format!("Projet supprimé: {clean}"), None, Some(rel))
        .await;
    Ok(Json(json!({"ok": true, "deleted": clean})))
}

async fn purge_project_backups(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ProjectPurgeBackupsReq>,
) -> Result<Json<Value>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let clean = validate_project_id(&req.project_id)?;
    let rel = format!("projects/{clean}");
    let target = safe_workspace_path(&st.workspace, &rel, false)?;
    let mut removed_git = false;
    let mut removed_target = false;
    let mut wiped_all = false;
    if req.wipe_all {
        if target.exists() {
            fs::remove_dir_all(&target)
                .await
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
            wiped_all = true;
            removed_git = true;
            removed_target = true;
        }
        if req.recreate_empty {
            fs::create_dir_all(&target)
                .await
                .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        }
    } else if target.exists() {
        let git_dir = target.join(".git");
        if git_dir.exists() && fs::remove_dir_all(&git_dir).await.is_ok() {
            removed_git = true;
        }
        let tgt_dir = target.join("target");
        if tgt_dir.exists() && fs::remove_dir_all(&tgt_dir).await.is_ok() {
            removed_target = true;
        }
    }
    st.registry
        .record_event(
            "audit",
            "projects/purge_backups",
            "ok",
            format!("Purge sauvegardes VPS {clean} (wipe_all={wiped_all}, git={removed_git}, target={removed_target})"),
            None,
            Some(rel),
        )
        .await;
    Ok(Json(json!({
        "ok": true,
        "project_id": clean,
        "wiped_all": wiped_all,
        "removed_git": removed_git,
        "removed_target": removed_target
    })))
}

async fn list_files(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileListReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let target = safe_workspace_path(&st.workspace, &req.path, true)?;
    let canon_ws = std::fs::canonicalize(&st.workspace).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let matcher = match &req.glob {
        Some(g) if !g.trim().is_empty() => {
            Some(Glob::new(g.trim()).map_err(|_| StatusCode::BAD_REQUEST)?.compile_matcher())
        }
        _ => None,
    };

    let max_depth = req.max_depth.clamp(1, 8);
    let mut items = Vec::new();
    for entry in WalkDir::new(&target)
        .max_depth(max_depth)
        .follow_links(false)
        .into_iter()
        .filter_entry(|e| {
            let n = e.file_name().to_string_lossy();
            !matches!(n.as_ref(), ".git" | "target" | "node_modules" | ".venv" | ".pytest_cache" | "vendor" | "__pycache__" | "dist" | "build")
        })
        .flatten()
    {
        if entry.path() == target {
            continue;
        }
        let rel = entry
            .path()
            .strip_prefix(&canon_ws)
            .unwrap_or(entry.path())
            .to_string_lossy()
            .replace('\\', "/");
        if let Some(m) = &matcher
            && !m.is_match(&rel)
        {
            continue;
        }
        let suffix = if entry.file_type().is_dir() { "/" } else { "" };
        items.push(format!("{rel}{suffix}"));
        if items.len() >= 500 {
            break;
        }
    }
    items.sort();
    Ok(ok_resp(items.join("\n")))
}

async fn search_files(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileSearchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    if req.query.trim().is_empty() {
        return Err(StatusCode::BAD_REQUEST);
    }
    let target = safe_workspace_path(&st.workspace, &req.path, true)?;
    let limit = req.limit.clamp(1, 200);

    let mut cmd = Command::new("rg");
    cmd.current_dir(&target)
        .arg("--line-number")
        .arg("--no-heading")
        .arg("--color=never")
        .arg("--max-filesize=512K")
        .arg("--glob=!{**/,}.git/**")
        .arg("--glob=!{**/,}target/**")
        .arg("--glob=!{**/,}node_modules/**")
        .arg("--glob=!{**/,}vendor/**")
        .arg("--glob=!{**/,}.venv/**")
        .arg("--glob=!{**/,}__pycache__/**")
        .arg("--glob=!{**/,}dist/**")
        .arg("--glob=!{**/,}build/**")
        .arg("--glob=!{**/,}.pytest_cache/**");
    if let Some(g) = &req.glob
        && !g.trim().is_empty()
    {
        cmd.arg("--glob").arg(g.trim());
    }
    cmd.arg("--").arg(&req.query).arg(".");

    let output = tokio::time::timeout(Duration::from_secs(15), cmd.output())
        .await
        .map_err(|_| StatusCode::GATEWAY_TIMEOUT)?
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let canon_ws = std::fs::canonicalize(&st.workspace).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let rel_root = target
        .strip_prefix(&canon_ws)
        .map(|p| p.to_string_lossy().replace('\\', "/"))
        .unwrap_or_default();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let all_lines: Vec<String> = stdout
        .lines()
        .take(2000)
        .map(|l| {
            let clean = l.strip_prefix("./").unwrap_or(l);
            if rel_root.is_empty() {
                clean.to_string()
            } else {
                format!("{rel_root}/{clean}")
            }
        })
        .collect();

    let total_matches = all_lines.len();
    let page: Vec<String> = all_lines.into_iter().skip(req.offset).take(limit).collect();
    let truncated = req.offset + page.len() < total_matches;
    let next_offset = if truncated { Some(req.offset + page.len()) } else { None };

    let result_text = if page.is_empty() {
        "Aucune correspondance trouvée.".to_string()
    } else {
        page.join("\n")
    };
    st.registry
        .record_event(
            "audit",
            "fs/search",
            "ok",
            format!("rg '{}' ({}/{} lignes)", req.query, page.len(), total_matches),
            None,
            Some(req.path),
        )
        .await;

    Ok(Json(ToolResp {
        ok: true,
        output: result_text,
        diff: None,
        exit_code: output.status.code(),
        lint: None,
        meta: Some(json!({
            "total_matches": total_matches,
            "offset": req.offset,
            "limit": limit,
            "truncated": truncated,
            "next_offset": next_offset
        })),
        data: None,
    }))
}

async fn write_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileWriteReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    if req.content.len() > 4_194_304 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    if st.registry.before_write_guard(&req.path).is_err() {
        return Err(StatusCode::FORBIDDEN);
    }
    let target = safe_workspace_path(&st.workspace, &req.path, false)?;
    let before = fs::read_to_string(&target).await.unwrap_or_default();
    atomic_write_file(&target, req.content.as_bytes()).await?;

    let diff = make_unified_diff(&req.path, &before, &req.content);
    st.registry
        .record_event(
            "diff",
            "fs/write",
            "ok",
            format!("Écriture atomique {}", req.path),
            Some(diff.clone()),
            Some(req.path.clone()),
        )
        .await;

    let lint = if req.run_lint {
        run_post_patch_lint(&st, &req.path).await
    } else {
        None
    };

    Ok(Json(ToolResp {
        ok: true,
        output: format!("Fichier écrit atomiquement: {} ({} octets)", req.path, req.content.len()),
        diff: Some(diff),
        exit_code: None,
        lint,
        meta: None,
        data: None,
    }))
}

fn decode_base64_strict(input: &str, max_bytes: usize) -> Result<Vec<u8>, StatusCode> {
    let clean: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.is_empty() || !clean.len().is_multiple_of(4) {
        return Err(StatusCode::BAD_REQUEST);
    }
    let est = (clean.len() / 4) * 3;
    if est > max_bytes + 3 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let mut out = Vec::with_capacity(est);
    let val = |b: u8| -> Option<u8> {
        match b {
            b'A'..=b'Z' => Some(b - b'A'),
            b'a'..=b'z' => Some(b - b'a' + 26),
            b'0'..=b'9' => Some(b - b'0' + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    };
    for idx in (0..clean.len()).step_by(4) {
        let chunk = &clean[idx..idx + 4];
        let is_last = idx + 4 == clean.len();
        let a = val(chunk[0]).ok_or(StatusCode::BAD_REQUEST)?;
        let b = val(chunk[1]).ok_or(StatusCode::BAD_REQUEST)?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] == b'=' {
            if !is_last || chunk[3] != b'=' {
                return Err(StatusCode::BAD_REQUEST);
            }
            break;
        }
        let c = val(chunk[2]).ok_or(StatusCode::BAD_REQUEST)?;
        out.push((b << 4) | (c >> 2));
        if chunk[3] == b'=' {
            if !is_last {
                return Err(StatusCode::BAD_REQUEST);
            }
            break;
        }
        let d = val(chunk[3]).ok_or(StatusCode::BAD_REQUEST)?;
        out.push((c << 6) | d);
        if out.len() > max_bytes {
            return Err(StatusCode::PAYLOAD_TOO_LARGE);
        }
    }
    if out.len() > max_bytes {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    Ok(out)
}

fn validate_image_asset_path_and_bytes(rel_path: &str, bytes: &[u8]) -> Result<(), StatusCode> {
    let norm = rel_path.trim().replace('\\', "/");
    let segs: Vec<&str> = norm.split('/').collect();
    if segs.len() < 3
        || segs[0] != "projects"
        || norm.contains("..")
        || segs.iter().any(|s| matches!(*s, ".git" | "node_modules" | "target" | ".venv"))
    {
        return Err(StatusCode::FORBIDDEN);
    }
    let low = norm.to_ascii_lowercase();
    let valid_magic = if low.ends_with(".jpg") || low.ends_with(".jpeg") {
        bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
    } else if low.ends_with(".png") {
        bytes.len() >= 8 && bytes[0..8] == [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]
    } else if low.ends_with(".webp") {
        bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP"
    } else if low.ends_with(".gif") {
        bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a")
    } else if low.ends_with(".ico") {
        bytes.len() >= 4 && bytes[0..4] == [0x00, 0x00, 0x01, 0x00]
    } else if low.ends_with(".wasm") {
        bytes.len() >= 4 && &bytes[0..4] == b"\x00asm"
    } else if low.ends_with(".glb") {
        bytes.len() >= 4 && &bytes[0..4] == b"glTF"
    } else if low.ends_with(".wav") {
        bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE"
    } else if low.ends_with(".ogg") {
        bytes.len() >= 4 && &bytes[0..4] == b"OggS"
    } else if low.ends_with(".mp3") {
        bytes.len() >= 3 && (&bytes[0..3] == b"ID3" || (bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0))
    } else if low.ends_with(".woff2") {
        bytes.len() >= 4 && &bytes[0..4] == b"wOF2"
    } else if low.ends_with(".ttf") {
        bytes.len() >= 4 && (bytes[0..4] == [0x00, 0x01, 0x00, 0x00] || &bytes[0..4] == b"true")
    } else if low.ends_with(".otf") {
        bytes.len() >= 4 && &bytes[0..4] == b"OTTO"
    } else if low.ends_with(".pdf") {
        bytes.len() >= 4 && &bytes[0..4] == b"%PDF"
    } else {
        return Err(StatusCode::UNSUPPORTED_MEDIA_TYPE);
    };
    if !valid_magic {
        return Err(StatusCode::BAD_REQUEST);
    }
    Ok(())
}

async fn write_binary_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileWriteBinaryReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    if st.registry.before_write_guard(&req.path).is_err() {
        return Err(StatusCode::FORBIDDEN);
    }
    let raw = decode_base64_strict(&req.content_base64, 3_145_728)?;
    validate_image_asset_path_and_bytes(&req.path, &raw)?;
    let target = safe_workspace_path(&st.workspace, &req.path, false)?;
    atomic_write_file(&target, &raw).await?;

    st.registry
        .record_event(
            "audit",
            "fs/write_binary",
            "ok",
            format!("Asset image écrit atomiquement {} ({} o)", req.path, raw.len()),
            None,
            Some(req.path.clone()),
        )
        .await;

    Ok(Json(ToolResp {
        ok: true,
        output: format!("Asset image écrit atomiquement: {} ({} octets)", req.path, raw.len()),
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({ "bytes": raw.len(), "path": req.path })),
        data: None,
    }))
}

async fn patch_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FilePatchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    if st.registry.before_write_guard(&req.path).is_err() {
        return Err(StatusCode::FORBIDDEN);
    }
    let target = safe_workspace_path(&st.workspace, &req.path, false)?;
    let before = fs::read_to_string(&target).await.map_err(|_| StatusCode::NOT_FOUND)?;

    let after = if let (Some(old_t), Some(new_t)) = (&req.old_text, &req.new_text) {
        if old_t.is_empty() {
            return Err(StatusCode::BAD_REQUEST);
        }
        let matches = before.matches(old_t).count();
        if matches == 0 || (matches > 1 && !req.replace_all) {
            return Err(StatusCode::CONFLICT);
        }
        if req.replace_all {
            before.replace(old_t, new_t)
        } else {
            before.replacen(old_t, new_t, 1)
        }
    } else if let Some(udiff) = &req.unified_diff {
        let tmp_copy = PathBuf::from(format!("/tmp/src_{}", Uuid::new_v4()));
        let tmp_patch = PathBuf::from(format!("/tmp/patch_{}.diff", Uuid::new_v4()));
        fs::write(&tmp_copy, &before)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        fs::write(&tmp_patch, udiff)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

        let apply = Command::new("patch")
            .arg("--batch")
            .arg("--no-backup-if-mismatch")
            .arg(&tmp_copy)
            .arg(&tmp_patch)
            .output()
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let _ = fs::remove_file(&tmp_patch).await;
        if !apply.status.success() {
            let _ = fs::remove_file(&tmp_copy).await;
            return Err(StatusCode::CONFLICT);
        }
        let patched = fs::read_to_string(&tmp_copy)
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
        let _ = fs::remove_file(&tmp_copy).await;
        patched
    } else {
        return Err(StatusCode::BAD_REQUEST);
    };

    atomic_write_file(&target, after.as_bytes()).await?;

    let diff = make_unified_diff(&req.path, &before, &after);
    st.registry
        .record_event(
            "diff",
            "fs/patch",
            "ok",
            format!("Patch atomique sur {}", req.path),
            Some(diff.clone()),
            Some(req.path.clone()),
        )
        .await;

    let lint = if req.run_lint {
        run_post_patch_lint(&st, &req.path).await
    } else {
        None
    };

    Ok(Json(ToolResp {
        ok: true,
        output: format!("Patch atomique appliqué sur {}", req.path),
        diff: Some(diff),
        exit_code: None,
        lint,
        meta: None,
        data: None,
    }))
}

async fn delete_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileDeleteReq>,
) -> Result<Json<Value>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let norm = req.path.trim().replace('\\', "/");
    let parts: Vec<&str> = norm.split('/').filter(|s| !s.is_empty()).collect();
    if parts.len() < 3 || parts[0] != "projects" || parts.contains(&".git") || parts.contains(&"..") {
        return Err(StatusCode::FORBIDDEN);
    }
    let proj_clean = validate_project_id(parts[1])?;
    let target = safe_workspace_path(&st.workspace, &norm, true)?;
    let meta = tokio::fs::symlink_metadata(&target)
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(StatusCode::FORBIDDEN);
    }
    fs::remove_file(&target)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    // Prune empty parent directories up to projects/<proj> (never deleting the project root itself)
    let proj_root = safe_workspace_path(&st.workspace, &format!("projects/{proj_clean}"), true)?;
    let mut cur = target.parent().map(|x| x.to_path_buf());
    while let Some(dir) = cur {
        if dir == proj_root || !dir.starts_with(&proj_root) {
            break;
        }
        if fs::remove_dir(&dir).await.is_err() {
            break;
        }
        cur = dir.parent().map(|x| x.to_path_buf());
    }
    st.registry
        .record_event("audit", "fs/delete", "ok", format!("Fichier supprimé: {norm}"), None, Some(norm.clone()))
        .await;
    Ok(Json(json!({"ok": true, "deleted": norm})))
}

async fn read_file(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<FileReadReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let target = safe_workspace_path(&st.workspace, &req.path, false)?;
    let meta = fs::metadata(&target).await.map_err(|_| StatusCode::NOT_FOUND)?;
    let cap_bytes = req.max_bytes.clamp(1024, 262_144);
    if meta.len() > 2_097_152 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let data = fs::read_to_string(&target).await.map_err(|_| StatusCode::NOT_FOUND)?;
    let lines: Vec<&str> = data.lines().collect();
    let total_lines = lines.len();

    let start = req.start_line.unwrap_or(1).max(1);
    let window = if req.start_line.is_none() && req.end_line.is_none() { 1_999 } else { 399 };
    let default_end = (start + window).min(total_lines);
    let end = req.end_line.unwrap_or(default_end).min(total_lines);

    let mut out = if start > end || total_lines == 0 {
        String::new()
    } else if req.start_line.is_some() || req.end_line.is_some() {
        lines[start - 1..end]
            .iter()
            .enumerate()
            .map(|(i, l)| format!("{}: {l}", start + i))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        lines[start - 1..end].join("\n")
    };

    let mut truncated = end < total_lines;
    if out.len() > cap_bytes {
        out = out.chars().take(cap_bytes).collect();
        truncated = true;
    }
    let next_start_line = if end < total_lines { Some(end + 1) } else { None };

    Ok(Json(ToolResp {
        ok: true,
        output: out,
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({
            "total_lines": total_lines,
            "start_line": start,
            "end_line": end,
            "truncated": truncated,
            "next_start_line": next_start_line,
            "max_bytes": cap_bytes
        })),
        data: None,
    }))
}

async fn web_fetch(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WebFetchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let (parsed, host, addrs) = validate_and_resolve_public_url(&req.url).await?;

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(15))
        .redirect(reqwest::redirect::Policy::none())
        .resolve_to_addrs(&host, &addrs)
        .user_agent("Nova-Tools/0.9.2")
        .build()
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let resp = client.get(parsed).send().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let http_status = resp.status().as_u16();
    let content_type = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let x_frame_options = resp
        .headers()
        .get("x-frame-options")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .trim()
        .to_string();
    let csp_hdr = resp
        .headers()
        .get("content-security-policy")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    let frame_ancestors = csp_hdr
        .split(';')
        .map(str::trim)
        .find(|d| d.to_ascii_lowercase().starts_with("frame-ancestors"))
        .unwrap_or("")
        .to_string();

    let mut block_reasons: Vec<String> = Vec::new();
    let xfo_up = x_frame_options.to_ascii_uppercase();
    if xfo_up.contains("DENY") || xfo_up.contains("SAMEORIGIN") {
        block_reasons.push(format!("X-Frame-Options: {x_frame_options}"));
    }
    let fa_low = frame_ancestors.to_ascii_lowercase();
    if !fa_low.is_empty() && (fa_low.contains("'none'") || (fa_low.contains("'self'") && !fa_low.contains('*'))) {
        block_reasons.push(format!("CSP {frame_ancestors}"));
    }
    let embeddable_iframe = block_reasons.is_empty() && (200..400).contains(&http_status);
    let ct_low = content_type.to_ascii_lowercase();
    let is_direct_media = ct_low.starts_with("video/")
        || ct_low.starts_with("audio/")
        || ct_low.contains("mpegurl")
        || ct_low.contains("dash+xml");

    let text = if is_direct_media {
        format!("[Flux média direct: {content_type}]")
    } else {
        resp.text().await.unwrap_or_default()
    };
    let truncated: String = text.chars().take(15_000).collect();

    st.registry
        .record_event(
            "audit",
            "web/fetch",
            if embeddable_iframe { "ok" } else { "warn" },
            format!("GET {} -> HTTP {} (embeddable_iframe={})", req.url, http_status, embeddable_iframe),
            None,
            None,
        )
        .await;
    Ok(Json(ToolResp {
        ok: true,
        output: truncated,
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({
            "http_status": http_status,
            "content_type": content_type,
            "x_frame_options": x_frame_options,
            "frame_ancestors": frame_ancestors,
            "embeddable_iframe": embeddable_iframe,
            "embed_block_reason": block_reasons.join("; "),
            "is_direct_media": is_direct_media,
        })),
        data: None,
    }))
}


fn grade_security_headers(
    is_https: bool,
    hdrs: &reqwest::header::HeaderMap,
) -> (u32, &'static str, Vec<Value>, Vec<String>) {
    let get_h = |k: &str| -> String {
        hdrs.get(k)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .trim()
            .to_string()
    };
    let mut score: i32 = 100;
    let mut checks: Vec<Value> = Vec::new();
    let mut findings: Vec<String> = Vec::new();

    if !is_https {
        score -= 25;
        findings.push("CRITICAL: Endpoint final non HTTPS (trafic en clair)".to_string());
    }
    checks.push(json!({"check": "https", "ok": is_https, "value": if is_https { "HTTPS" } else { "HTTP" }}));

    let specs: &[(&str, &str, i32, &str)] = &[
        ("strict-transport-security", "HSTS", 15, "Ajouter Strict-Transport-Security: max-age=31536000; includeSubDomains; preload"),
        ("content-security-policy", "CSP", 15, "Définir une Content-Security-Policy stricte (default-src 'self')"),
        ("x-content-type-options", "X-Content-Type-Options", 10, "Ajouter X-Content-Type-Options: nosniff"),
        ("x-frame-options", "Clickjacking (XFO/frame-ancestors)", 10, "Ajouter X-Frame-Options: DENY ou CSP frame-ancestors 'none'"),
        ("referrer-policy", "Referrer-Policy", 8, "Ajouter Referrer-Policy: strict-origin-when-cross-origin"),
        ("permissions-policy", "Permissions-Policy", 7, "Restreindre caméra/micro/géolocalisation via Permissions-Policy"),
        ("cross-origin-opener-policy", "COOP", 5, "Ajouter Cross-Origin-Opener-Policy: same-origin"),
    ];

    let csp_val = get_h("content-security-policy");
    for (hname, label, penalty, fix) in specs {
        let val = get_h(hname);
        let present = if *hname == "x-frame-options" {
            !val.is_empty() || csp_val.to_ascii_lowercase().contains("frame-ancestors")
        } else {
            !val.is_empty()
        };
        if !present {
            score -= penalty;
            findings.push(format!("MISSING {label} (-{penalty}): {fix}"));
        }
        checks.push(json!({
            "check": label,
            "header": hname,
            "ok": present,
            "value": if val.is_empty() { "(absent)".to_string() } else { val.chars().take(180).collect() }
        }));
    }

    for leak_hdr in ["server", "x-powered-by"] {
        let v = get_h(leak_hdr);
        let leaky = !v.is_empty() && v.chars().any(|c| c.is_ascii_digit());
        if leaky {
            score -= 5;
            findings.push(format!("INFO-LEAK {leak_hdr}: '{v}' expose une version serveur — masquer dans Nginx/reverse-proxy."));
        }
        if !v.is_empty() {
            checks.push(json!({"check": leak_hdr, "ok": !leaky, "value": v}));
        }
    }

    // Audit Set-Cookie flags (Secure / HttpOnly / SameSite)
    let mut insecure_cookies = 0usize;
    for cv in hdrs.get_all("set-cookie") {
        if let Ok(s) = cv.to_str() {
            let low = s.to_ascii_lowercase();
            let missing_sec = is_https && !low.contains("secure");
            let missing_http = !low.contains("httponly");
            let missing_ss = !low.contains("samesite");
            if missing_sec || missing_http || missing_ss {
                insecure_cookies += 1;
            }
        }
    }
    if insecure_cookies > 0 {
        score -= 10;
        findings.push(format!("COOKIE-FLAGS: {insecure_cookies} cookie(s) sans Secure/HttpOnly/SameSite."));
    }

    let final_score = score.clamp(0, 100) as u32;
    let grade = match final_score {
        95..=100 => "A+",
        85..=94 => "A",
        75..=84 => "B",
        60..=74 => "C",
        40..=59 => "D",
        _ => "F",
    };
    (final_score, grade, checks, findings)
}

async fn net_inspect(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WebFetchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let mut cur_url = req.url.trim().to_string();
    if !cur_url.starts_with("http://") && !cur_url.starts_with("https://") {
        cur_url = format!("https://{cur_url}");
    }

    let mut hops: Vec<Value> = Vec::new();
    let mut final_url = cur_url.clone();
    let mut final_status: u16 = 0;
    let mut final_ips: Vec<String> = Vec::new();
    let mut final_headers = reqwest::header::HeaderMap::new();
    let mut total_ms: u128 = 0;

    for hop_idx in 0..=5 {
        let (parsed, host, addrs) = validate_and_resolve_public_url(&cur_url).await?;
        let ips: Vec<String> = addrs.iter().map(|a| a.ip().to_string()).collect();
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(12))
            .redirect(reqwest::redirect::Policy::none())
            .resolve_to_addrs(&host, &addrs)
            .user_agent("Nova-NetInspect/3.0")
            .build()
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

        let t0 = std::time::Instant::now();
        let resp = client.get(parsed.clone()).send().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
        let elapsed_ms = t0.elapsed().as_millis();
        total_ms += elapsed_ms;
        let code = resp.status().as_u16();
        let loc = resp
            .headers()
            .get(reqwest::header::LOCATION)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.to_string());

        hops.push(json!({
            "hop": hop_idx,
            "url": parsed.as_str(),
            "host": host,
            "ips": ips,
            "http_status": code,
            "ttfb_ms": elapsed_ms,
            "location": loc,
        }));

        final_url = parsed.to_string();
        final_status = code;
        final_ips = ips;
        final_headers = resp.headers().clone();

        if (300..=399).contains(&code)
            && let Some(next_loc) = loc
            && hop_idx < 5
            && let Ok(next_parsed) = parsed.join(&next_loc)
        {
            cur_url = next_parsed.to_string();
            continue;
        }
        break;
    }

    let is_https = final_url.starts_with("https://");
    let (score, grade, checks, findings) = grade_security_headers(is_https, &final_headers);

    let mut report = format!(
        "=== NOVA NET & SECURITY INSPECT ===\nTarget: {final_url}\nHTTP Status: {final_status} | Total TTFB: {total_ms} ms | Hops: {}\nResolved IPs: {}\nSecurity Score: {score}/100 (Grade {grade})\n",
        hops.len(),
        final_ips.join(", "),
    );
    report.push_str("\n--- Security Headers ---\n");
    for c in &checks {
        let ok = c["ok"].as_bool().unwrap_or(false);
        let mark = if ok { "PASS" } else { "WARN" };
        report.push_str(&format!(
            "[{mark}] {}: {}\n",
            c["check"].as_str().unwrap_or(""),
            c["value"].as_str().unwrap_or("")
        ));
    }
    if !findings.is_empty() {
        report.push_str("\n--- Recommandations ---\n");
        for f in &findings {
            report.push_str(&format!("- {f}\n"));
        }
    }

    st.registry
        .record_event(
            "audit",
            "net/inspect",
            if score >= 75 { "ok" } else { "warn" },
            format!("NET_INSPECT {} -> HTTP {} · {}ms · Grade {} ({}/100)", final_url, final_status, total_ms, grade, score),
            None,
            None,
        )
        .await;

    Ok(Json(ToolResp {
        ok: true,
        output: report,
        diff: None,
        exit_code: Some(0),
        lint: None,
        meta: Some(json!({
            "final_url": final_url,
            "http_status": final_status,
            "ttfb_ms": total_ms,
            "ips": final_ips,
            "hops": hops,
            "security_score": score,
            "security_grade": grade,
            "checks": checks,
            "findings": findings,
        })),
        data: None,
    }))
}

async fn web_search(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<WebSearchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let out = search_web_free(&req.query, req.max_results, &req.lang).await;
    let mut lines = Vec::new();
    for (idx, item) in out.results.iter().enumerate() {
        lines.push(format!("{}. {} — {}
   {}", idx + 1, item.title, item.url, item.snippet));
    }
    let summary = if lines.is_empty() {
        if out.rate_limited {
            "Recherche web temporairement limitée par un moteur (rate-limit/anti-bot).".to_string()
        } else {
            "Aucun résultat trouvé pour cette requête.".to_string()
        }
    } else {
        lines.join("\n")
    };
    st.registry
        .record_event(
            "audit",
            "web/search",
            if out.results.is_empty() && out.rate_limited { "warn" } else { "ok" },
            format!("SEARCH '{}' -> {} résultat(s) ({})", out.query, out.results.len(), out.engines_used.join(",")),
            None,
            None,
        )
        .await;
    let data = serde_json::to_value(&out).unwrap_or(Value::Null);
    Ok(Json(ToolResp {
        ok: true,
        output: summary,
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({
            "strategy": out.strategy,
            "engines_used": out.engines_used,
            "count": out.results.len(),
            "rate_limited": out.rate_limited
        })),
        data: Some(data),
    }))
}

async fn project_preview(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<PreviewReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let bundle = bundle_project_preview(
        &st.workspace,
        &req.project_id,
        req.entry.as_deref(),
        req.max_total_bytes,
    )?;
    st.registry
        .record_event(
            "audit",
            "projects/preview",
            "ok",
            format!(
                "Preview {}/{} ({} o, {} asset(s) inlinés)",
                bundle.project_id,
                bundle.entry,
                bundle.bytes,
                bundle.inlined_assets.len()
            ),
            None,
            Some(format!("projects/{}/{}", bundle.project_id, bundle.entry)),
        )
        .await;
    let summary = format!(
        "Preview sandboxée prête : {} ({} octets, {} asset(s) inlinés, {} externe(s) bloqué(s))",
        bundle.entry,
        bundle.bytes,
        bundle.inlined_assets.len(),
        bundle.blocked_external.len()
    );
    let data = serde_json::to_value(&bundle).unwrap_or(Value::Null);
    Ok(Json(ToolResp {
        ok: true,
        output: summary,
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({
            "entry": bundle.entry,
            "bytes": bundle.bytes,
            "html_files": bundle.html_files,
            "blocked_external": bundle.blocked_external.len()
        })),
        data: Some(data),
    }))
}


#[derive(Deserialize)]
struct ProjectExportReq {
    project_id: String,
}

async fn project_export(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ProjectExportReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let bundle = export_project_files(&st.workspace, &req.project_id)?;
    let summary = format!(
        "Export projet {} ({} fichier(s), {} octets, {} ignoré(s))",
        bundle.project_id,
        bundle.files.len(),
        bundle.total_bytes,
        bundle.skipped_count
    );
    let data = serde_json::to_value(&bundle).unwrap_or(Value::Null);
    Ok(Json(ToolResp {
        ok: true,
        output: summary,
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({
            "file_count": bundle.files.len(),
            "total_bytes": bundle.total_bytes,
            "skipped_count": bundle.skipped_count
        })),
        data: Some(data),
    }))
}

async fn exec_run(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<ExecReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let cmd_preview = format!("{} {}", req.program, req.args.join(" "));
    let resp = st
        .internal_http
        .post(format!("{}/exec", st.sandbox_url.trim_end_matches('/')))
        .bearer_auth(&st.sandbox_key)
        .json(&json!({
            "program": req.program,
            "args": req.args,
            "cwd": req.cwd,
            "timeout_secs": req.timeout_secs.clamp(1, 180)
        }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let status_code = resp.status();
    if status_code == StatusCode::FORBIDDEN || status_code == StatusCode::BAD_REQUEST {
        st.registry
            .record_event("exec", "exec/run", "blocked", format!("Commande refusée: {cmd_preview}"), None, Some(req.cwd))
            .await;
        return Err(status_code);
    }
    if !status_code.is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    let body: Value = resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let ok = body["ok"].as_bool().unwrap_or(false);
    let output = body["output"].as_str().unwrap_or("").to_string();
    let exit_code = body["exit_code"].as_i64().map(|v| v as i32);

    st.registry
        .record_event(
            "exec",
            "exec/run",
            if ok { "ok" } else { "failed" },
            format!("$ {cmd_preview} (exit={})", exit_code.unwrap_or(-1)),
            Some(output.clone()),
            Some(req.cwd),
        )
        .await;

    Ok(Json(ToolResp {
        ok,
        output,
        diff: None,
        exit_code,
        lint: None,
        meta: None,
        data: None,
    }))
}

async fn compute_embedding(st: &AppState, text: &str) -> Result<Vec<f32>, StatusCode> {
    let resp = st
        .internal_http
        .post(format!("{}/embeddings", st.litellm_url.trim_end_matches('/')))
        .bearer_auth(&st.litellm_key)
        .json(&json!({ "model": st.embed_model, "input": text }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    if !resp.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    let body: Value = resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let arr = body["data"][0]["embedding"].as_array().ok_or(StatusCode::BAD_GATEWAY)?;
    let vec: Vec<f32> = arr.iter().filter_map(|v| v.as_f64().map(|f| f as f32)).collect();
    if vec.is_empty() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    Ok(vec)
}

async fn ensure_qdrant_collection(st: &AppState, dim: usize) -> Result<(), StatusCode> {
    let base = format!("{}/collections/{}", st.qdrant_url.trim_end_matches('/'), st.memory_collection);
    let check = st.internal_http.get(&base).send().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !check.status().is_success() {
        let create = st
            .internal_http
            .put(&base)
            .json(&json!({ "vectors": { "size": dim, "distance": "Cosine" } }))
            .send()
            .await
            .map_err(|_| StatusCode::BAD_GATEWAY)?;
        if !create.status().is_success() {
            return Err(StatusCode::BAD_GATEWAY);
        }
        // Create payload keyword index on project_id for strict fast filtering
        let _ = st
            .internal_http
            .put(format!("{base}/index"))
            .json(&json!({ "field_name": "project_id", "field_schema": "keyword" }))
            .send()
            .await;
    }
    Ok(())
}

async fn ssh_rollback_handler(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SshRollbackReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let ssh_dir = default_ssh_dir();
    let audit_dir = std::env::var("AUDIT_DIR").unwrap_or_else(|_| "/var/lib/nova-audit".to_string());
    let known_hosts = PathBuf::from(audit_dir).join("ssh_known_hosts");
    match rollback_ssh_file(&ssh_dir, &known_hosts, &req.target, &req.remote_path, req.backup_path.as_deref()).await {
        Ok(res) => {
            st.registry
                .record_event(
                    "ssh",
                    "ssh/rollback",
                    if res.exit_code == 0 { "ok" } else { "error" },
                    format!("ssh rollback {}:{} (exit={})", res.alias, req.remote_path, res.exit_code),
                    Some(res.alias.clone()),
                    None,
                )
                .await;
            Ok(Json(ToolResp {
                ok: res.exit_code == 0,
                output: res.output,
                diff: None,
                exit_code: Some(res.exit_code),
                lint: None,
                meta: None,
                data: Some(json!({ "alias": res.alias, "remote_path": req.remote_path })),
            }))
        }
        Err((sc, msg)) => Ok(Json(ToolResp {
            ok: false,
            output: msg,
            diff: None,
            exit_code: Some(sc.as_u16() as i32),
            lint: None,
            meta: None,
            data: Some(json!({ "http_status": sc.as_u16() })),
        })),
    }
}

async fn memory_upsert(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MemoryUpsertReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let project_id = validate_project_id(&req.project_id)?;
    let vec = compute_embedding(&st, &req.text).await?;
    ensure_qdrant_collection(&st, vec.len()).await?;

    let point_id = Uuid::new_v4().to_string();
    let url = format!(
        "{}/collections/{}/points?wait=true",
        st.qdrant_url.trim_end_matches('/'),
        st.memory_collection
    );
    let resp = st
        .internal_http
        .put(&url)
        .json(&json!({
            "points": [{
                "id": point_id,
                "vector": vec,
                "payload": {
                    "project_id": project_id,
                    "text": req.text,
                    "tags": req.tags
                }
            }]
        }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !resp.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    st.registry
        .record_event("audit", "memory/upsert", "ok", format!("Mémoire [{project_id}] ({point_id})"), None, None)
        .await;
    Ok(ok_resp(format!("Mémoire enregistrée [project={project_id}] (id={point_id})")))
}

async fn memory_search(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<MemorySearchReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let project_id = validate_project_id(&req.project_id)?;
    let vec = compute_embedding(&st, &req.query).await?;
    ensure_qdrant_collection(&st, vec.len()).await?;

    let url = format!(
        "{}/collections/{}/points/search",
        st.qdrant_url.trim_end_matches('/'),
        st.memory_collection
    );
    let resp = st
        .internal_http
        .post(&url)
        .json(&json!({
            "vector": vec,
            "limit": req.limit.clamp(1, 20),
            "with_payload": true,
            "filter": {
                "must": [{
                    "key": "project_id",
                    "match": { "value": project_id }
                }]
            }
        }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !resp.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    let body: Value = resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let hits = body["result"].as_array().cloned().unwrap_or_default();
    let lines: Vec<String> = hits
        .iter()
        .map(|h| {
            let score = h["score"].as_f64().unwrap_or(0.0);
            let text = h["payload"]["text"].as_str().unwrap_or("");
            format!("[project={project_id} score={score:.3}] {text}")
        })
        .collect();
    Ok(Json(ToolResp {
        ok: true,
        output: if lines.is_empty() {
            format!("Aucun souvenir trouvé pour le projet '{project_id}'.")
        } else {
            lines.join("\n")
        },
        diff: None,
        exit_code: None,
        lint: None,
        meta: Some(json!({"project_id": project_id, "count": hits.len()})),
        data: None,
    }))
}

async fn get_plugins(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<PluginsResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    Ok(Json(PluginsResp {
        ok: true,
        hooks: st.registry.hooks.clone(),
        plugins: st.registry.plugins.clone(),
        extension_points: vec!["before_tool", "after_patch", "after_tool", "native_plugin", "wasm_plugin", "sandbox_hook"],
    }))
}

async fn run_plugin(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(params): Json<Value>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let res = st.registry.run_plugin(&name, &st.workspace, &params);
    match res {
        Ok((out, data)) => {
            st.registry
                .record_event("plugin", &format!("plugins/{name}"), "ok", format!("Plugin {name} exécuté"), Some(out.clone()), None)
                .await;
            Ok(Json(ToolResp {
                ok: true,
                output: out,
                diff: None,
                exit_code: None,
                lint: None,
                meta: None,
                data,
            }))
        }
        Err(msg) => {
            st.registry
                .record_event("plugin", &format!("plugins/{name}"), "error", msg.clone(), None, None)
                .await;
            Ok(Json(ToolResp {
                ok: false,
                output: msg,
                diff: None,
                exit_code: None,
                lint: None,
                meta: None,
                data: None,
            }))
        }
    }
}

async fn repo_map(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<RepoMapReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let (md, data) = generate_repo_map(&st.workspace, &req.path, req.max_files)
        .map_err(|_| StatusCode::FORBIDDEN)?;
    st.registry
        .record_event(
            "audit",
            "fs/repo_map",
            "ok",
            format!("repo_map '{}' ({} fichiers, {} symboles)", req.path, data["total_files"], data["total_symbols"]),
            None,
            Some(req.path),
        )
        .await;
    Ok(Json(ToolResp {
        ok: true,
        output: md,
        diff: None,
        exit_code: None,
        lint: None,
        meta: None,
        data: Some(data),
    }))
}

async fn ssh_list_targets(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let ssh_dir = default_ssh_dir();
    let targets = list_public_targets(&ssh_dir);
    let summary = if targets.is_empty() {
        "Aucune cible VPS SSH enregistrée (ajoute-en une sur le VPS avec: sudo nova-vps-target.sh add <alias> <user>@<host> [port] [--rw]).".to_string()
    } else {
        targets
            .iter()
            .map(|t| {
                let mode = if t.allow_write { "RW" } else { "RO" };
                format!(
                    "- {} ({}@{}:{}, mode={}, key_ready={}) {}",
                    t.alias, t.user, t.host, t.port, mode, t.key_ready, t.description
                )
            })
            .collect::<Vec<_>>()
            .join("
")
    };
    Ok(Json(ToolResp {
        ok: true,
        output: summary,
        diff: None,
        exit_code: None,
        lint: None,
        meta: None,
        data: Some(json!({ "targets": targets })),
    }))
}

async fn ssh_exec_handler(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SshExecReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let ssh_dir = default_ssh_dir();
    let audit_dir = std::env::var("AUDIT_DIR").unwrap_or_else(|_| "/var/lib/nova-audit".to_string());
    let known_hosts = PathBuf::from(audit_dir).join("ssh_known_hosts");
    match run_ssh_command(&ssh_dir, &known_hosts, &req.target, &req.command, req.timeout_secs).await {
        Ok(res) => {
            st.registry
                .record_event(
                    "ssh",
                    "ssh/exec",
                    if res.exit_code == 0 { "ok" } else { "error" },
                    format!("ssh {} (exit={}): {}", res.alias, res.exit_code, req.command.chars().take(120).collect::<String>()),
                    Some(res.alias.clone()),
                    None,
                )
                .await;
            Ok(Json(ToolResp {
                ok: res.exit_code == 0,
                output: res.output,
                diff: None,
                exit_code: Some(res.exit_code),
                lint: None,
                meta: None,
                data: Some(json!({ "alias": res.alias, "truncated": res.truncated })),
            }))
        }
        Err((sc, msg)) => {
            st.registry
                .record_event(
                    "ssh",
                    "ssh/exec",
                    "blocked",
                    format!("ssh {} refusé (HTTP {}): {}", req.target, sc.as_u16(), msg),
                    None,
                    None,
                )
                .await;
            Ok(Json(ToolResp {
                ok: false,
                output: msg,
                diff: None,
                exit_code: Some(sc.as_u16() as i32),
                lint: None,
                meta: None,
                data: Some(json!({ "http_status": sc.as_u16() })),
            }))
        }
    }
}

async fn ssh_write_file_handler(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<SshWriteReq>,
) -> Result<Json<ToolResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let ssh_dir = default_ssh_dir();
    let audit_dir = std::env::var("AUDIT_DIR").unwrap_or_else(|_| "/var/lib/nova-audit".to_string());
    let known_hosts = PathBuf::from(audit_dir).join("ssh_known_hosts");
    match write_ssh_file(&ssh_dir, &known_hosts, &req.target, &req.remote_path, &req.content).await {
        Ok(res) => {
            st.registry
                .record_event(
                    "ssh",
                    "ssh/write_file",
                    if res.exit_code == 0 { "ok" } else { "error" },
                    format!("ssh write {}:{} (exit={})", res.alias, req.remote_path, res.exit_code),
                    Some(res.alias.clone()),
                    None,
                )
                .await;
            Ok(Json(ToolResp {
                ok: res.exit_code == 0,
                output: res.output,
                diff: None,
                exit_code: Some(res.exit_code),
                lint: None,
                meta: None,
                data: Some(json!({ "alias": res.alias, "remote_path": req.remote_path })),
            }))
        }
        Err((sc, msg)) => {
            st.registry
                .record_event(
                    "ssh",
                    "ssh/write_file",
                    "blocked",
                    format!("ssh write {}:{} refusé (HTTP {}): {}", req.target, req.remote_path, sc.as_u16(), msg),
                    None,
                    None,
                )
                .await;
            Ok(Json(ToolResp {
                ok: false,
                output: msg,
                diff: None,
                exit_code: Some(sc.as_u16() as i32),
                lint: None,
                meta: None,
                data: Some(json!({ "http_status": sc.as_u16() })),
            }))
        }
    }
}

async fn get_activity(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(q): Query<ActivityQuery>,
) -> Result<Json<ActivityResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let events = st.registry.recent_activity(q.kind.as_deref(), q.limit).await;
    Ok(Json(ActivityResp { ok: true, events }))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let api_token = std::env::var("TOOLS_API_KEY").expect("TOOLS_API_KEY requis");
    let workspace = PathBuf::from(std::env::var("WORKSPACE_DIR").unwrap_or_else(|_| "/workspace".to_string()));
    let audit_dir = PathBuf::from(std::env::var("AUDIT_DIR").unwrap_or_else(|_| "/var/lib/nova-audit".to_string()));
    let litellm_url = std::env::var("LITELLM_URL").unwrap_or_else(|_| "http://litellm:4000/v1".to_string());
    let litellm_key = std::env::var("TOOLS_LITELLM_KEY").unwrap_or_default();
    let qdrant_url = std::env::var("QDRANT_URL").unwrap_or_else(|_| "http://qdrant:6333".to_string());
    let sandbox_url = std::env::var("SANDBOX_URL").unwrap_or_else(|_| "http://dev-sandbox:8201".to_string());
    let sandbox_key = std::env::var("SANDBOX_API_KEY").expect("SANDBOX_API_KEY requis");
    let embed_model = std::env::var("EMBED_MODEL").unwrap_or_else(|_| "embed-local".to_string());
    let plugins_cfg = std::env::var("PLUGINS_CONFIG").ok().map(PathBuf::from);

    let internal_http = reqwest::Client::builder()
        .timeout(Duration::from_secs(130))
        .user_agent("Nova-Tools/0.9.2")
        .build()
        .expect("internal HTTP client");

    let registry = HookRegistry::load(&audit_dir, plugins_cfg.as_deref().map(Path::new));

    let state = Arc::new(AppState {
        api_token,
        workspace,
        litellm_url,
        litellm_key,
        qdrant_url,
        sandbox_url,
        sandbox_key,
        embed_model,
        memory_collection: "personal_memory".to_string(),
        internal_http,
        registry,
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/tools/projects", get(list_projects).post(create_project))
        .route("/tools/projects/{name}", delete(delete_project))
        .route("/tools/projects/purge_backups", post(purge_project_backups))
        .route("/tools/fs/list", post(list_files))
        .route("/tools/fs/repo_map", post(repo_map))
        .route("/tools/fs/search", post(search_files))
        .route("/tools/fs/write", post(write_file))
        .route("/tools/fs/write_binary", post(write_binary_file))
        .route("/tools/fs/patch", post(patch_file))
        .route("/tools/fs/read", post(read_file))
        .route("/tools/fs/delete", post(delete_file))
        .route("/tools/web/fetch", post(web_fetch))
        .route("/tools/web/search", post(web_search))
        .route("/tools/net/inspect", post(net_inspect))
        .route("/tools/projects/preview", post(project_preview))
        .route("/tools/projects/export", post(project_export))
        .route("/tools/exec/run", post(exec_run))
        .route("/tools/ssh/targets", get(ssh_list_targets).post(ssh_list_targets))
        .route("/tools/ssh/exec", post(ssh_exec_handler))
        .route("/tools/ssh/write_file", post(ssh_write_file_handler))
        .route("/tools/ssh/rollback", post(ssh_rollback_handler))
        .route("/tools/memory/upsert", post(memory_upsert))
        .route("/tools/memory/search", post(memory_search))
        .route("/tools/plugins", get(get_plugins))
        .route("/tools/plugins/{name}", post(run_plugin))
        .route("/tools/activity", get(get_activity))
        .layer(RequestBodyLimitLayer::new(8 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .layer(DefaultBodyLimit::max(8 * 1024 * 1024))
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8200));
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    tracing::info!("Nova rust-tools v0.9.2 listening on {}", addr);
    axum::serve(listener, app).await.unwrap();
}

#[cfg(test)]
mod binary_asset_tests {
    use super::*;

    #[test]
    fn test_base64_decode_and_image_magic() {
        // Minimal valid JPEG SOI + APP0 prefix
        let b64 = "/9j/4AAQ";
        let raw = decode_base64_strict(b64, 1024).unwrap();
        assert_eq!(&raw[0..3], &[0xFF, 0xD8, 0xFF]);
        assert!(validate_image_asset_path_and_bytes("projects/demo/assets/ref-1.jpg", &raw).is_ok());
        assert!(validate_image_asset_path_and_bytes("projects/demo/ref-1.jpg", &raw).is_ok());
        // Path outside projects/ or with traversal forbidden
        assert_eq!(
            validate_image_asset_path_and_bytes("outside/ref-1.jpg", &raw),
            Err(StatusCode::FORBIDDEN)
        );
        assert_eq!(
            validate_image_asset_path_and_bytes("projects/demo/../escape.jpg", &raw),
            Err(StatusCode::FORBIDDEN)
        );
        assert_eq!(
            validate_image_asset_path_and_bytes("projects/demo/.git/ref-1.jpg", &raw),
            Err(StatusCode::FORBIDDEN)
        );
        // Non-image extension rejected
        assert_eq!(
            validate_image_asset_path_and_bytes("projects/demo/assets/run.sh", &raw),
            Err(StatusCode::UNSUPPORTED_MEDIA_TYPE)
        );
        // Wrong magic bytes rejected
        assert_eq!(
            validate_image_asset_path_and_bytes("projects/cham/assets/fake.png", &raw),
            Err(StatusCode::BAD_REQUEST)
        );
    }
}
