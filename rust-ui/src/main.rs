use axum::{
    body::Body,
    extract::{ConnectInfo, Path as AxumPath, Query, State},
    http::{header, HeaderMap, HeaderValue, StatusCode},
    response::{Html, IntoResponse, Response},
    routing::{delete, get, post},
    Json, Router,
};
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures_util::{stream, StreamExt, TryStreamExt};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::{HashMap, VecDeque},
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::{Duration, Instant},
};
use subtle::ConstantTimeEq;
use tokio::sync::Mutex;
use tokio_postgres::NoTls;
use tower_http::{limit::RequestBodyLimitLayer, trace::TraceLayer};
use uuid::Uuid;

const INDEX_HTML: &str = include_str!("../static/index.html");

struct LoginRateLimiter {
    attempts: HashMap<String, VecDeque<Instant>>,
    max_failures: usize,
    window: Duration,
}

impl LoginRateLimiter {
    fn new(max_failures: usize, window: Duration) -> Self {
        Self {
            attempts: HashMap::new(),
            max_failures,
            window,
        }
    }

    fn is_blocked(&mut self, key: &str) -> bool {
        let now = Instant::now();
        let entry = self.attempts.entry(key.to_string()).or_default();
        while let Some(&front) = entry.front() {
            if now.duration_since(front) > self.window {
                entry.pop_front();
            } else {
                break;
            }
        }
        entry.len() >= self.max_failures
    }

    fn record_failure(&mut self, key: &str) {
        let now = Instant::now();
        let entry = self.attempts.entry(key.to_string()).or_default();
        entry.push_back(now);
    }

    fn clear(&mut self, key: &str) {
        self.attempts.remove(key);
    }
}

#[derive(Clone, Debug, Serialize)]
struct ProbeResult {
    requested_model: String,
    actual_model: String,
    actual_group: String,
    fallback_used: bool,
    status: String, // "active" | "fallback_local" | "unavailable"
    reason: String,
}

struct ModelStatusCache {
    fetched_at: Instant,
    payload: Value,
}

#[derive(Clone)]
struct UiState {
    access_token: String,
    cookie_secure: bool,
    eco_mode_default: bool,
    openrouter_hard_floor_usd: f64,
    litellm_url: String,
    litellm_key: String,
    crew_url: String,
    crew_key: String,
    tools_url: String,
    tools_key: String,
    status_file: PathBuf,
    chat_db_url: Option<String>,
    chat_db: Arc<Mutex<Option<Arc<tokio_postgres::Client>>>>,
    chat_db_schema_ok: Arc<AtomicBool>,
    http: reqwest::Client,
    stream_http: reqwest::Client,
    login_limiter: Arc<Mutex<LoginRateLimiter>>,
    model_status_cache: Arc<Mutex<Option<ModelStatusCache>>>,
}

#[derive(Deserialize)]
struct InternalUsageReq {
    #[serde(default = "default_proj")]
    project_id: String,
    #[serde(default = "default_usage_source")]
    source: String,
    #[serde(default)]
    job_id: Option<String>,
    requested_model: String,
    actual_model: String,
    #[serde(default = "default_free_tier")]
    cost_tier: String,
    #[serde(default = "default_local_privacy")]
    privacy_tier: String,
    #[serde(default)]
    tokens_in: i64,
    #[serde(default)]
    tokens_out: i64,
    #[serde(default)]
    estimated_cost_usd: f64,
}

fn default_usage_source() -> String {
    "mission".into()
}
fn default_free_tier() -> String {
    "free".into()
}
fn default_local_privacy() -> String {
    "local".into()
}

fn model_tier_meta(alias: &str, configured_model: &str) -> (&'static str, &'static str, f64) {
    let lower_cfg = configured_model.to_ascii_lowercase();
    match alias {
        "fast-local" | "embed-local" | "vision-local" => ("free", "local", 0.0),
        "coder-free" | "glm-free" => ("free", "zdr", 0.0),
        "nova-fast" | "audit-free" | "fast-free" | "gemini-free" | "openrouter-free" | "vision-free" => ("free", "free-standard", 0.0),
        "nova-architect" => ("paid", "zdr", 0.0015),
        "nova-coder" => ("paid", "zdr", 0.00022),
        "smart-cloud" => ("paid", "zdr", 0.006),
        "coder-open" => ("paid", "zdr", 0.00020),
        "audit-open" => ("paid", "zdr", 0.00090),
        "fast-cloud" => ("paid", "zdr", 0.00030),
        "nova-luna" => ("paid", "zdr", 0.00025),
        "glm-flash" => ("paid", "zdr", 0.00008),
        "gpt-6-pro" => ("paid", "zdr", 0.00120),
        "gemini-4" => ("paid", "zdr", 0.00180),
        "crew-autonomous" => {
            if lower_cfg.contains("nemotron") {
                ("free", "free-standard", 0.0)
            } else if lower_cfg.contains("ollama") {
                ("free", "local", 0.0)
            } else {
                ("free", "zdr", 0.0)
            }
        }
        _ if lower_cfg.starts_with("ollama") => ("free", "local", 0.0),
        _ if lower_cfg.contains("flint-v1.1:free") => ("free", "zdr", 0.0),
        _ if lower_cfg.contains("nemotron") && lower_cfg.ends_with(":free") => ("free", "free-standard", 0.0),
        _ if alias.ends_with("-free") || lower_cfg.ends_with(":free") => ("free", "free-standard", 0.0),
        _ => ("paid", "zdr", 0.001),
    }
}

fn is_sensitive_filename(path: &str) -> bool {
    let name = std::path::Path::new(path.trim())
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if name.is_empty() {
        return false;
    }
    name == ".env"
        || name.starts_with(".env.")
        || name.ends_with(".key")
        || name.ends_with(".pem")
        || name.ends_with(".p12")
        || name.ends_with(".pfx")
        || name.ends_with(".jks")
        || matches!(
            name.as_str(),
            "id_rsa" | "id_ed25519" | "id_ecdsa" | "secrets.json" | "credentials.json"
        )
}

fn classify_probe_error(code: u16, body: &str) -> (&'static str, String) {
    let lower = body.to_ascii_lowercase();
    let short: String = body.chars().take(150).collect();
    if code == 404 || lower.contains("not a valid model id") || lower.contains("no endpoints found") {
        (
            "removed_404",
            format!("Modèle absent/retiré du catalogue OpenRouter (HTTP {code}): {short}"),
        )
    } else if code == 429 || lower.contains("rate limit") || lower.contains("rate-limited") {
        (
            "rate_limited_429",
            format!("Modèle saturé / rate-limité upstream (HTTP {code}): {short}"),
        )
    } else {
        ("unavailable", format!("HTTP {code}: {short}"))
    }
}

fn free_failover_chain(alias: &str) -> Vec<&'static str> {
    match alias {
        "nova-fast" | "fast-free" => vec!["gemini-free", "openrouter-free", "coder-free", "fast-local"],
        "gemini-free" => vec!["nova-fast", "openrouter-free", "fast-local"],
        "coder-free" | "glm-free" => vec!["nova-fast", "openrouter-free", "fast-local"],
        "audit-free" => vec!["gemini-free", "nova-fast", "fast-local"],
        "openrouter-free" => vec!["nova-fast", "fast-local"],
        _ => vec![],
    }
}

fn default_nova_md_template(project: &str) -> String {
    format!(
        "# NOVA.md — Conventions du projet `{project}`\n\n\
         ## Stack technique\n\
         - Langage / framework : (ex. Python 3.12 / Rust / PHP / Node)\n\n\
         ## Commandes de vérification\n\
         - Tests : `pytest -q` (ou `cargo test` / `php -l`)\n\
         - Lint : (ex. `cargo clippy --all-targets -- -D warnings`)\n\n\
         ## Règles de développement\n\
         - Privilégier des patches ciblés et atomiques.\n\
         - Ne jamais commiter de secrets ni exposer `.env*` / `*.key`.\n\n\
         ## Chemins à éviter\n\
         - `vendor/`, `node_modules/`, `target/`, `.git/`, `.env*`\n"
    )
}

#[derive(Deserialize)]
struct SaveNovaMdReq {
    content: String,
}

#[derive(Deserialize)]
struct GenerateNovaMdReq {
    #[serde(default)]
    save: bool,
}

#[derive(Deserialize)]
struct GitCommitReq {
    message: String,
    #[serde(default)]
    files: Vec<String>,
    #[serde(default)]
    confirm: bool,
}

#[derive(Deserialize)]
struct ImportFileItem {
    path: String,
    content: String,
    #[serde(default)]
    encoding: Option<String>,
}

fn default_keep_nova_md() -> bool {
    true
}

#[derive(Deserialize)]
struct ProjectImportReq {
    files: Vec<ImportFileItem>,
    #[serde(default)]
    prune: bool,
    #[serde(default = "default_keep_nova_md")]
    keep_nova_md: bool,
    #[serde(default)]
    keep_paths: Vec<String>,
}

fn redact_secrets(input: &str) -> (String, usize) {
    static PATS: OnceLock<Vec<(Regex, &'static str)>> = OnceLock::new();
    let pats = PATS.get_or_init(|| {
        vec![
            (
                Regex::new(r"(?s)-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----")
                    .unwrap(),
                "[REDACTED_SECRET]",
            ),
            (
                Regex::new(r"\bBearer\s+[A-Za-z0-9._\-+/=]{16,}\b").unwrap(),
                "Bearer [REDACTED_SECRET]",
            ),
            (
                Regex::new(r"\b(?:sk-or-v1-[A-Za-z0-9]{16,}|sk-ant-[A-Za-z0-9\-_]{16,}|sk-[A-Za-z0-9\-_]{20,}|ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z\-_]{30,})\b")
                    .unwrap(),
                "[REDACTED_SECRET]",
            ),
            (
                Regex::new(r#"(?im)(^|[\s"'])([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|PRIVATE_KEY|ACCESS_KEY)[A-Z0-9_]*)(\s*[:=]\s*)(["']?)([^\s"'#,;]{6,})(["']?)"#)
                    .unwrap(),
                "${1}${2}${3}${4}[REDACTED_SECRET]${6}",
            ),
        ]
    });
    let mut out = input.to_string();
    let mut total = 0usize;
    for (re, repl) in pats {
        let count = re.find_iter(&out).count();
        if count > 0 {
            total += count;
            out = re.replace_all(&out, *repl).into_owned();
        }
    }
    (out, total)
}

fn enrich_credits_freshness(mut v: Value, hard_floor_usd: f64) -> Value {
    let available = v["available"].as_bool().unwrap_or(false);
    let age_secs: Option<i64> = v["updated_at"]
        .as_str()
        .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
        .map(|dt| (Utc::now() - dt.with_timezone(&Utc)).num_seconds().max(0));
    let stale = !available || age_secs.is_none_or(|a| a > 900);
    let rem = v["remaining_usd"]
        .as_f64()
        .or_else(|| v["last_known_remaining_usd"].as_f64());
    let floor_triggered = rem.is_some_and(|r| r < hard_floor_usd);
    if let Some(obj) = v.as_object_mut() {
        obj.insert("stale".into(), json!(stale));
        obj.insert("age_secs".into(), json!(age_secs));
        obj.insert("hard_floor_usd".into(), json!(hard_floor_usd));
        obj.insert("floor_triggered".into(), json!(floor_triggered));
    }
    v
}

async fn read_openrouter_credits(st: &UiState) -> Value {
    let credits_file = st
        .status_file
        .parent()
        .unwrap_or_else(|| std::path::Path::new("/var/lib/nova-status"))
        .join("openrouter_credits.json");
    let raw: Value = tokio::fs::read_to_string(&credits_file)
        .await
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({"available": false, "reason": "non initialisé"}));
    enrich_credits_freshness(raw, st.openrouter_hard_floor_usd)
}

async fn insert_usage_event(st: &UiState, req: &InternalUsageReq) {
    let Ok(db) = connect_chat_db(st).await else {
        return;
    };
    let proj = sanitize_project_id(&req.project_id).unwrap_or_else(|_| "default".into());
    let _ = db
        .execute(
            "INSERT INTO nova_usage_events
             (project_id, source, job_id, requested_model, actual_model, cost_tier, privacy_tier, tokens_in, tokens_out, estimated_cost_usd)
             VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)",
            &[
                &proj,
                &req.source,
                &req.job_id,
                &req.requested_model,
                &req.actual_model,
                &req.cost_tier,
                &req.privacy_tier,
                &req.tokens_in,
                &req.tokens_out,
                &req.estimated_cost_usd,
            ],
        )
        .await;
}

#[derive(Deserialize)]
struct LoginReq {
    token: String,
}

#[derive(Deserialize)]
struct FileQuery {
    path: String,
}

#[derive(Deserialize)]
struct TreeQuery {
    #[serde(default)]
    path: String,
    #[serde(default = "default_depth")]
    max_depth: usize,
}

fn default_depth() -> usize {
    4
}

#[derive(Deserialize)]
struct RepoMapQuery {
    #[serde(default)]
    path: String,
    #[serde(default = "default_repo_files")]
    max_files: usize,
}

fn default_repo_files() -> usize {
    120
}

#[derive(Deserialize)]
struct ActivityQuery {
    #[serde(default)]
    kind: Option<String>,
    #[serde(default = "default_limit")]
    limit: usize,
}

fn default_limit() -> usize {
    60
}

#[derive(Deserialize)]
struct ModelsStatusQuery {
    #[serde(default)]
    refresh: Option<String>,
    #[serde(default)]
    probe: Option<String>,
}

#[derive(Deserialize)]
struct ThreadsListQuery {
    #[serde(default)]
    project_id: Option<String>,
    #[serde(default)]
    mode: Option<String>,
}

#[derive(Deserialize)]
struct PreviewQuery {
    #[serde(default)]
    entry: Option<String>,
}

#[derive(Deserialize)]
struct CreateThreadReq {
    #[serde(default = "default_proj")]
    project_id: String,
    #[serde(default = "default_thread_title")]
    title: String,
    #[serde(default = "default_model_id")]
    model: String,
    #[serde(default = "default_thread_mode")]
    mode: String,
}

fn default_thread_mode() -> String {
    "dev".into()
}

fn normalize_thread_mode(raw: &str) -> &'static str {
    if raw.trim().eq_ignore_ascii_case("chat") {
        "chat"
    } else {
        "dev"
    }
}

fn default_proj() -> String {
    "default".into()
}
fn default_thread_title() -> String {
    "Nouvelle conversation".into()
}
fn default_model_id() -> String {
    "fast-local".into()
}

#[derive(Deserialize)]
struct AddThreadMessageReq {
    role: String,
    content: String,
    #[serde(default)]
    model_used: Option<String>,
    #[serde(default)]
    fallback_used: bool,
}

#[derive(Serialize)]
struct AuthStatus {
    authenticated: bool,
}

fn ct_token_eq(a: &str, b: &str) -> bool {
    !b.is_empty() && a.len() == b.len() && bool::from(a.as_bytes().ct_eq(b.as_bytes()))
}

fn extract_cookie<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    let raw = headers.get(header::COOKIE)?.to_str().ok()?;
    for part in raw.split(';') {
        let trimmed = part.trim();
        if let Some((k, v)) = trimmed.split_once('=')
            && k.trim() == name
        {
            return Some(v.trim());
        }
    }
    None
}

fn is_authorized(headers: &HeaderMap, expected: &str) -> bool {
    if expected.is_empty() {
        return false;
    }
    if let Some(auth) = headers.get(header::AUTHORIZATION).and_then(|v| v.to_str().ok())
        && let Some(tok) = auth.strip_prefix("Bearer ")
        && ct_token_eq(tok, expected)
    {
        return true;
    }
    if let Some(cookie_tok) = extract_cookie(headers, "nova_session")
        && ct_token_eq(cookie_tok, expected)
    {
        return true;
    }
    false
}

fn require_auth(headers: &HeaderMap, st: &UiState) -> Result<(), StatusCode> {
    if is_authorized(headers, &st.access_token) {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

fn client_ip_key(headers: &HeaderMap, addr: IpAddr) -> String {
    if let Some(xff) = headers.get("x-forwarded-for").and_then(|v| v.to_str().ok())
        && let Some(first) = xff.split(',').next()
    {
        let clean = first.trim();
        if !clean.is_empty() {
            return clean.to_string();
        }
    }
    addr.to_string()
}

fn sanitize_project_id(raw: &str) -> Result<String, StatusCode> {
    let p = raw.trim();
    if p.is_empty()
        || p.len() > 64
        || p.contains("..")
        || !p
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'.' || b == b'_' || b == b'-')
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    Ok(p.to_string())
}

async fn connect_chat_db(st: &UiState) -> Result<Arc<tokio_postgres::Client>, StatusCode> {
    {
        let guard = st.chat_db.lock().await;
        if let Some(existing) = guard.as_ref()
            && !existing.is_closed()
        {
            return Ok(Arc::clone(existing));
        }
    }
    let url = st
        .chat_db_url
        .as_deref()
        .ok_or(StatusCode::SERVICE_UNAVAILABLE)?;
    let (client, connection) = tokio_postgres::connect(url, NoTls)
        .await
        .map_err(|e| {
            tracing::error!("nova_chat DB connect error: {e}");
            StatusCode::SERVICE_UNAVAILABLE
        })?;
    tokio::spawn(async move {
        if let Err(e) = connection.await {
            tracing::warn!("nova_chat DB connection closed: {e}");
        }
    });
    if !st.chat_db_schema_ok.swap(true, Ordering::AcqRel) {
        let _ = client
            .batch_execute(
                "CREATE TABLE IF NOT EXISTS nova_threads (
                    id UUID PRIMARY KEY,
                    project_id TEXT NOT NULL DEFAULT 'default',
                    title TEXT NOT NULL,
                    model TEXT NOT NULL DEFAULT 'fast-local',
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS nova_thread_messages (
                    id BIGSERIAL PRIMARY KEY,
                    thread_id UUID NOT NULL REFERENCES nova_threads(id) ON DELETE CASCADE,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    model_used TEXT,
                    fallback_used BOOLEAN NOT NULL DEFAULT FALSE,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                CREATE TABLE IF NOT EXISTS nova_usage_events (
                    id BIGSERIAL PRIMARY KEY,
                    project_id TEXT NOT NULL DEFAULT 'default',
                    source TEXT NOT NULL DEFAULT 'chat',
                    job_id TEXT,
                    requested_model TEXT NOT NULL,
                    actual_model TEXT NOT NULL,
                    cost_tier TEXT NOT NULL DEFAULT 'free',
                    privacy_tier TEXT NOT NULL DEFAULT 'local',
                    tokens_in BIGINT NOT NULL DEFAULT 0,
                    tokens_out BIGINT NOT NULL DEFAULT 0,
                    estimated_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                );
                ALTER TABLE nova_threads ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'dev';
                CREATE INDEX IF NOT EXISTS idx_nova_threads_mode_proj ON nova_threads (mode, project_id, updated_at DESC);
                CREATE INDEX IF NOT EXISTS idx_nova_usage_project ON nova_usage_events (project_id, created_at DESC);",
            )
            .await;
    }
    let shared = Arc::new(client);
    *st.chat_db.lock().await = Some(Arc::clone(&shared));
    Ok(shared)
}

async fn health() -> Json<Value> {
    Json(json!({"ok": true, "service": "nova-ui", "version": "6.1.9"}))
}

async fn index() -> Html<&'static str> {
    Html(INDEX_HTML)
}

async fn openapi_doc(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    Ok(Json(json!({
        "service": "nova-ui",
        "version": "6.1.9",
        "eco_mode_default": st.eco_mode_default,
        "openrouter_hard_floor_usd": st.openrouter_hard_floor_usd,
        "tui_and_desktop_ready": true,
        "auth": ["Authorization: Bearer <UI_ACCESS_TOKEN>", "Cookie: nova_session=<UI_ACCESS_TOKEN>"],
        "endpoints": [
            {"method": "GET", "path": "/health", "auth": false},
            {"method": "POST", "path": "/api/auth/login", "auth": false, "rate_limited": true},
            {"method": "POST", "path": "/api/auth/logout", "auth": false},
            {"method": "GET", "path": "/api/auth/me", "auth": false},
            {"method": "GET", "path": "/api/models", "auth": true},
            {"method": "GET", "path": "/api/models/status", "auth": true, "query": "refresh=1, probe=free|all|paid_all"},
            {"method": "POST", "path": "/api/chat/stream", "auth": true, "stream": "SSE"},
            {"method": "GET", "path": "/api/threads", "auth": true, "query": "project_id=..."},
            {"method": "POST", "path": "/api/threads", "auth": true},
            {"method": "GET", "path": "/api/threads/{id}", "auth": true},
            {"method": "DELETE", "path": "/api/threads/{id}", "auth": true},
            {"method": "POST", "path": "/api/threads/{id}/messages", "auth": true},
            {"method": "GET", "path": "/api/projects", "auth": true},
            {"method": "POST", "path": "/api/projects", "auth": true},
            {"method": "DELETE", "path": "/api/projects/{name}", "auth": true},
            {"method": "GET", "path": "/api/projects/{name}/nova-md", "auth": true},
            {"method": "PUT", "path": "/api/projects/{name}/nova-md", "auth": true},
            {"method": "POST", "path": "/api/projects/{name}/nova-md/generate", "auth": true},
            {"method": "GET", "path": "/api/projects/{name}/git/status", "auth": true},
            {"method": "POST", "path": "/api/projects/{name}/git/commit", "auth": true},
            {"method": "POST", "path": "/api/projects/{name}/import", "auth": true},
            {"method": "GET", "path": "/api/projects/{name}/export", "auth": true},
            {"method": "GET", "path": "/api/projects/{name}/audit/export", "auth": true},
            {"method": "POST", "path": "/api/missions", "auth": true},
            {"method": "GET", "path": "/api/missions", "auth": true},
            {"method": "GET", "path": "/api/missions/{id}", "auth": true},
            {"method": "DELETE", "path": "/api/missions/{id}", "auth": true},
            {"method": "POST", "path": "/api/missions/clear", "auth": true},
            {"method": "POST", "path": "/api/missions/{id}/cancel", "auth": true},
            {"method": "POST", "path": "/api/missions/{id}/approve", "auth": true},
            {"method": "POST", "path": "/api/missions/{id}/rollback", "auth": true},
            {"method": "GET", "path": "/api/missions/{id}/events", "auth": true, "stream": "SSE"},
            {"method": "GET", "path": "/api/workspace/tree", "auth": true},
            {"method": "GET", "path": "/api/workspace/repo_map", "auth": true},
            {"method": "GET", "path": "/api/workspace/file?path=...", "auth": true},
            {"method": "POST", "path": "/api/workspace/search", "auth": true},
            {"method": "POST", "path": "/api/workspace/exec", "auth": true},
            {"method": "GET", "path": "/api/activity", "auth": true},
            {"method": "GET", "path": "/api/plugins", "auth": true},
            {"method": "POST", "path": "/api/plugins/{name}", "auth": true},
            {"method": "GET", "path": "/api/observability", "auth": true},
            {"method": "GET", "path": "/api/observability/projects", "auth": true},
            {"method": "GET", "path": "/api/diagnostic", "auth": true}
        ]
    })))
}

async fn auth_login(
    State(st): State<Arc<UiState>>,
    ConnectInfo(peer): ConnectInfo<SocketAddr>,
    headers: HeaderMap,
    Json(req): Json<LoginReq>,
) -> Response {
    let key = client_ip_key(&headers, peer.ip());
    {
        let mut lim = st.login_limiter.lock().await;
        if lim.is_blocked(&key) {
            let mut resp = (
                StatusCode::TOO_MANY_REQUESTS,
                Json(json!({"ok": false, "error": "Trop de tentatives. Réessaie dans 60s."})),
            )
                .into_response();
            resp.headers_mut()
                .insert(header::RETRY_AFTER, HeaderValue::from_static("60"));
            return resp;
        }
    }

    if !ct_token_eq(req.token.trim(), &st.access_token) {
        let mut lim = st.login_limiter.lock().await;
        lim.record_failure(&key);
        return (StatusCode::UNAUTHORIZED, Json(json!({"ok": false, "error": "Token invalide"}))).into_response();
    }

    {
        let mut lim = st.login_limiter.lock().await;
        lim.clear(&key);
    }

    let secure_attr = if st.cookie_secure { "; Secure" } else { "" };
    let cookie = format!(
        "nova_session={}; HttpOnly; SameSite=Strict; Path=/; Max-Age=86400{}",
        st.access_token, secure_attr
    );
    let mut resp = (StatusCode::OK, Json(json!({"ok": true}))).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn auth_logout(State(st): State<Arc<UiState>>) -> Response {
    let secure_attr = if st.cookie_secure { "; Secure" } else { "" };
    let cookie = format!("nova_session=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0{}", secure_attr);
    let mut resp = (StatusCode::OK, Json(json!({"ok": true}))).into_response();
    if let Ok(val) = HeaderValue::from_str(&cookie) {
        resp.headers_mut().insert(header::SET_COOKIE, val);
    }
    resp
}

async fn auth_me(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Json<AuthStatus> {
    Json(AuthStatus {
        authenticated: is_authorized(&headers, &st.access_token),
    })
}

async fn proxy_json(resp: reqwest::Response) -> Response {
    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    match resp.text().await {
        Ok(text) => (
            status,
            [(header::CONTENT_TYPE, HeaderValue::from_static("application/json"))],
            text,
        )
            .into_response(),
        Err(_) => StatusCode::BAD_GATEWAY.into_response(),
    }
}

async fn api_models(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .get(format!("{}/models", st.litellm_url.trim_end_matches('/')))
        .bearer_auth(&st.litellm_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn probe_alias(st: &UiState, alias: &str) -> ProbeResult {
    let url = format!("{}/chat/completions", st.litellm_url.trim_end_matches('/'));
    let res = st
        .http
        .post(url)
        .bearer_auth(&st.litellm_key)
        .json(&json!({
            "model": alias,
            "messages": [{"role": "user", "content": "OK"}],
            "max_tokens": 1,
            "temperature": 0
        }))
        .send()
        .await;

    match res {
        Ok(resp) if resp.status().is_success() => {
            let hdr_model = resp
                .headers()
                .get("x-litellm-model-name")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let hdr_group = resp
                .headers()
                .get("x-litellm-model-group")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_string();
            let fallbacks: u32 = resp
                .headers()
                .get("x-litellm-attempted-fallbacks")
                .and_then(|v| v.to_str().ok())
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let body: Value = resp.json().await.unwrap_or_default();
            let actual_model = if !hdr_model.is_empty() {
                hdr_model
            } else {
                body["model"].as_str().unwrap_or(alias).to_string()
            };
            let actual_group = if !hdr_group.is_empty() {
                hdr_group
            } else {
                alias.to_string()
            };
            let fallback_used = fallbacks > 0 || actual_group != alias;
            let (status, reason) = if fallback_used {
                let is_local = actual_group == "fast-local" || actual_model.starts_with("ollama");
                (
                    if is_local { "fallback_local" } else { "fallback_cloud" }.to_string(),
                    format!(
                        "Repli vers '{}' ({}) — vérifier OPENROUTER_API_KEY, quota ou data_collection=deny",
                        actual_group, actual_model
                    ),
                )
            } else {
                ("active".to_string(), format!("Actif ({actual_model})"))
            };
            ProbeResult {
                requested_model: alias.to_string(),
                actual_model,
                actual_group,
                fallback_used,
                status,
                reason,
            }
        }
        Ok(resp) => {
            let code = resp.status().as_u16();
            let txt = resp.text().await.unwrap_or_default();
            let (st_str, reason) = classify_probe_error(code, &txt);
            ProbeResult {
                requested_model: alias.to_string(),
                actual_model: String::new(),
                actual_group: String::new(),
                fallback_used: false,
                status: st_str.to_string(),
                reason,
            }
        }
        Err(e) => ProbeResult {
            requested_model: alias.to_string(),
            actual_model: String::new(),
            actual_group: String::new(),
            fallback_used: false,
            status: "unavailable".to_string(),
            reason: format!("Erreur réseau LiteLLM: {e}"),
        },
    }
}

async fn api_models_status(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<ModelsStatusQuery>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let force_refresh = q.refresh.as_deref().is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    let probe_mode_raw = q.probe.as_deref().unwrap_or("fast").to_ascii_lowercase();
    let probe_free_all = probe_mode_raw == "all" || probe_mode_raw == "free";
    let probe_paid_all = probe_mode_raw == "paid_all";

    if !force_refresh && !probe_free_all && !probe_paid_all {
        let cache = st.model_status_cache.lock().await;
        if let Some(c) = cache.as_ref()
            && c.fetched_at.elapsed() < Duration::from_secs(60)
        {
            return Ok(Json(c.payload.clone()));
        }
    }

    let litellm_base = st.litellm_url.trim_end_matches('/').trim_end_matches("/v1");
    let model_info: Value = st
        .http
        .get(format!("{litellm_base}/model/info"))
        .bearer_auth(&st.litellm_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?
        .json()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let entries = model_info["data"].as_array().cloned().unwrap_or_default();
    let crew_ok = st
        .http
        .get(format!("{}/health", st.crew_url.trim_end_matches('/')))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());

    let credits = read_openrouter_credits(&st).await;
    let floor_triggered = credits["floor_triggered"].as_bool().unwrap_or(false);

    // Zero-cost probing by default: probe only FREE OpenRouter aliases (coder-free, audit-free, fast-free).
    // Paid jokers are NEVER probed automatically to protect the remaining OpenRouter credit balance.
    let mut probed: HashMap<String, ProbeResult> = HashMap::new();
    let free_cloud_aliases: Vec<String> = entries
        .iter()
        .filter_map(|e| {
            let name = e["model_name"].as_str()?;
            let target = e["litellm_params"]["model"].as_str().unwrap_or("");
            let (cost_tier, _, _) = model_tier_meta(name, target);
            if target.starts_with("openrouter/") && cost_tier == "free" {
                Some(name.to_string())
            } else {
                None
            }
        })
        .collect();
    let paid_cloud_aliases: Vec<String> = entries
        .iter()
        .filter_map(|e| {
            let name = e["model_name"].as_str()?;
            let target = e["litellm_params"]["model"].as_str().unwrap_or("");
            let (cost_tier, _, _) = model_tier_meta(name, target);
            if target.starts_with("openrouter/") && cost_tier == "paid" {
                Some(name.to_string())
            } else {
                None
            }
        })
        .collect();

    if probe_free_all || probe_paid_all {
        for alias in &free_cloud_aliases {
            probed.insert(alias.clone(), probe_alias(&st, alias).await);
        }
    } else if free_cloud_aliases.iter().any(|a| a == "coder-free") {
        probed.insert("coder-free".to_string(), probe_alias(&st, "coder-free").await);
    } else if let Some(first) = free_cloud_aliases.first() {
        probed.insert(first.clone(), probe_alias(&st, first).await);
    }

    if probe_paid_all && !floor_triggered {
        for alias in &paid_cloud_aliases {
            probed.insert(alias.clone(), probe_alias(&st, alias).await);
        }
    }

    let openrouter_active = probed.values().any(|p| p.status == "active");

    let mut models_out = Vec::new();
    for e in &entries {
        let id = e["model_name"].as_str().unwrap_or("unknown");
        let target = e["litellm_params"]["model"].as_str().unwrap_or("");
        let (cost_tier, privacy_tier, _) = model_tier_meta(id, target);
        let eco_allowed = cost_tier == "free";
        let (kind, status, actual_model, fallback_used, reason) = if target.starts_with("ollama") {
            (
                "local",
                "active".to_string(),
                target.to_string(),
                false,
                "Modèle local Ollama CPU prêt (0 €)".to_string(),
            )
        } else if id == "crew-autonomous" {
            (
                "orchestrator",
                if crew_ok { "active" } else { "unavailable" }.to_string(),
                target.to_string(),
                false,
                if crew_ok {
                    "Orchestrateur Nova actif (défaut Éco -> coder-free)".to_string()
                } else {
                    "Orchestrateur indisponible".to_string()
                },
            )
        } else if let Some(p) = probed.get(id) {
            (
                "cloud",
                p.status.clone(),
                p.actual_model.clone(),
                p.fallback_used,
                p.reason.clone(),
            )
        } else if cost_tier == "paid" {
            if floor_triggered {
                (
                    "cloud",
                    "blocked_floor".to_string(),
                    target.to_string(),
                    false,
                    format!(
                        "Bloqué par plancher crédit (< ${:.2}) — joker payant désactivé sans override",
                        st.openrouter_hard_floor_usd
                    ),
                )
            } else {
                (
                    "cloud",
                    "standby_paid".to_string(),
                    target.to_string(),
                    false,
                    "Joker payant manuel non sondé (0 € dépensé au refresh)".to_string(),
                )
            }
        } else {
            (
                "cloud",
                if openrouter_active { "active" } else { "unknown" }.to_string(),
                target.to_string(),
                false,
                "Alias gratuit OpenRouter (utiliser ?probe=free pour sonder individuellement)".to_string(),
            )
        };

        models_out.push(json!({
            "id": id,
            "configured_model": target,
            "kind": kind,
            "cost_tier": cost_tier,
            "privacy_tier": privacy_tier,
            "eco_allowed": eco_allowed,
            "status": status,
            "actual_model": actual_model,
            "fallback_used": fallback_used,
            "reason": reason
        }));
    }

    let mut catalog_warnings: Vec<Value> = Vec::new();
    for m in &models_out {
        let st_str = m["status"].as_str().unwrap_or("");
        if matches!(st_str, "removed_404" | "rate_limited_429" | "unavailable")
            || (m["cost_tier"].as_str() == Some("free") && m["fallback_used"].as_bool().unwrap_or(false))
        {
            catalog_warnings.push(json!({
                "model": m["id"],
                "status": st_str,
                "reason": m["reason"]
            }));
        }
    }

    let payload = json!({
        "ok": true,
        "probed_at": Utc::now().to_rfc3339(),
        "probe_mode": if probe_paid_all { "paid_all" } else if probe_free_all { "free" } else { "fast" },
        "openrouter_active": openrouter_active,
        "eco_mode_default": st.eco_mode_default,
        "hard_floor_usd": st.openrouter_hard_floor_usd,
        "floor_triggered": floor_triggered,
        "catalog_warnings": catalog_warnings,
        "models": models_out
    });

    {
        let mut cache = st.model_status_cache.lock().await;
        *cache = Some(ModelStatusCache {
            fetched_at: Instant::now(),
            payload: payload.clone(),
        });
    }

    Ok(Json(payload))
}


struct ThinkStreamFilter {
    in_think: bool,
    carry: String,
}

impl ThinkStreamFilter {
    fn new() -> Self {
        Self {
            in_think: false,
            carry: String::new(),
        }
    }

    /// Strips `<think>...</think>` blocks safely across arbitrary SSE chunk boundaries.
    fn push(&mut self, chunk: &str) -> String {
        self.carry.push_str(chunk);
        let mut out = String::new();
        loop {
            if self.in_think {
                if let Some(pos) = self.carry.find("</think>") {
                    self.carry.drain(..pos + "</think>".len());
                    self.in_think = false;
                } else {
                    // Keep at most 8 trailing bytes in case `</think>` spans chunks
                    if self.carry.len() > 8 {
                        let cut = self.carry.len() - 8;
                        let safe_cut = self.carry.ceil_char_boundary(cut);
                        self.carry.drain(..safe_cut);
                    }
                    break;
                }
            } else if let Some(pos) = self.carry.find("<think>") {
                out.push_str(&self.carry[..pos]);
                self.carry.drain(..pos + "<think>".len());
                self.in_think = true;
            } else {
                // Hold trailing bytes that might be the start of `<think>`
                if let Some(lt) = self.carry.rfind('<')
                    && "<think>".starts_with(&self.carry[lt..])
                {
                    out.push_str(&self.carry[..lt]);
                    self.carry.drain(..lt);
                } else {
                    out.push_str(&self.carry);
                    self.carry.clear();
                }
                break;
            }
        }
        out
    }
}

fn filter_sse_chunk(
    raw_line: &str,
    filter: &mut ThinkStreamFilter,
    usage_out: &mut Option<(i64, i64)>,
) -> Option<String> {
    let Some(payload) = raw_line.strip_prefix("data: ") else {
        return Some(format!("{raw_line}\n"));
    };
    if payload == "[DONE]" {
        return Some("data: [DONE]\n\n".to_string());
    }
    let Ok(mut v) = serde_json::from_str::<Value>(payload) else {
        return Some(format!("{raw_line}\n\n"));
    };
    if let Some(u) = v.get("usage").and_then(|u| u.as_object()) {
        let pin = u.get("prompt_tokens").and_then(|x| x.as_i64()).unwrap_or(0);
        let pout = u.get("completion_tokens").and_then(|x| x.as_i64()).unwrap_or(0);
        if pin > 0 || pout > 0 {
            *usage_out = Some((pin, pout));
        }
    }
    if let Some(choices) = v.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for ch in choices {
            if let Some(delta) = ch.get_mut("delta").and_then(|d| d.as_object_mut()) {
                delta.remove("reasoning");
                delta.remove("reasoning_content");
                if let Some(txt) = delta.get("content").and_then(|c| c.as_str()).map(str::to_string) {
                    let clean = filter.push(&txt);
                    delta.insert("content".into(), Value::String(clean));
                }
            }
        }
    }
    Some(format!("data: {}\n\n", v))
}

async fn read_workspace_text(st: &UiState, rel_path: &str) -> Option<String> {
    let resp = st
        .http
        .post(format!("{}/tools/fs/read", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": rel_path}))
        .send()
        .await
        .ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let v: Value = resp.json().await.ok()?;
    if v["ok"].as_bool() != Some(true) {
        return None;
    }
    v["output"].as_str().map(str::to_string)
}

async fn api_chat_stream(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let requested_model = body["model"].as_str().unwrap_or("coder-free").to_string();
    let project_id = body
        .get("project_id")
        .and_then(|v| v.as_str())
        .and_then(|s| sanitize_project_id(s).ok())
        .unwrap_or_else(|| "default".to_string());
    let eco_mode = body
        .get("eco_mode")
        .and_then(|v| v.as_bool())
        .unwrap_or(st.eco_mode_default);
    let allow_paid_override = body
        .get("allow_paid_override")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let raw_context_files: Vec<String> = body
        .get("context_files")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();

    let (req_cost_tier, req_privacy_tier, _) = model_tier_meta(&requested_model, "");
    if req_cost_tier == "paid" {
        if eco_mode && !allow_paid_override {
            return Ok((
                StatusCode::PAYMENT_REQUIRED,
                Json(json!({
                    "ok": false,
                    "code": "eco_mode_blocked",
                    "requested_model": requested_model,
                    "error": format!("Mode Éco actif (0 €) : l'alias payant '{}' est bloqué. Désactive le mode Éco ou choisis coder-free / audit-free / fast-free / fast-local.", requested_model)
                })),
            )
                .into_response());
        }
        let credits = read_openrouter_credits(&st).await;
        if credits["floor_triggered"].as_bool().unwrap_or(false) && !allow_paid_override {
            let rem = credits["remaining_usd"]
                .as_f64()
                .or_else(|| credits["last_known_remaining_usd"].as_f64())
                .unwrap_or(0.0);
            return Ok((
                StatusCode::PAYMENT_REQUIRED,
                Json(json!({
                    "ok": false,
                    "code": "paid_floor_blocked",
                    "requested_model": requested_model,
                    "remaining_usd": rem,
                    "hard_floor_usd": st.openrouter_hard_floor_usd,
                    "error": format!("Plancher OpenRouter atteint (${rem:.2} < ${:.2}). Utilise un alias gratuit ou passe allow_paid_override=true.", st.openrouter_hard_floor_usd)
                })),
            )
                .into_response());
        }
    }

    // Load project NOVA.md & targeted @fichier attachments (strictly blocking .env*, *.key, *.pem)
    let nova_md_raw = read_workspace_text(&st, &format!("projects/{project_id}/NOVA.md"))
        .await
        .map(|s| s.chars().take(4000).collect::<String>())
        .filter(|s| !s.trim().is_empty());
    let nova_md_loaded = nova_md_raw.is_some();

    let mut ctx_attached: Vec<String> = Vec::new();
    let mut ctx_blocked: Vec<String> = Vec::new();
    let mut ctx_blocks: Vec<String> = Vec::new();
    let mut total_ctx_chars = 0usize;
    for raw in raw_context_files.iter().take(8) {
        let rel = raw.trim().trim_start_matches('@').trim();
        if rel.is_empty() || rel.contains("..") || rel.starts_with('/') {
            continue;
        }
        if is_sensitive_filename(rel) {
            ctx_blocked.push(rel.to_string());
            continue;
        }
        if ctx_attached.len() >= 6 || total_ctx_chars >= 24_000 {
            break;
        }
        let full_rel = if rel.starts_with(&format!("projects/{project_id}/")) {
            rel.to_string()
        } else {
            format!("projects/{project_id}/{rel}")
        };
        if let Some(txt) = read_workspace_text(&st, &full_rel).await {
            let chunk: String = txt.chars().take(6000).collect();
            total_ctx_chars += chunk.len();
            ctx_attached.push(rel.to_string());
            ctx_blocks.push(format!("=== @{rel} ===\n{chunk}"));
        }
    }

    let mut sys_prefix_parts = Vec::new();
    if let Some(md) = nova_md_raw {
        sys_prefix_parts.push(format!("Conventions du projet `{project_id}` (NOVA.md) :\n{md}"));
    }
    if !ctx_blocks.is_empty() {
        sys_prefix_parts.push(format!("Fichiers ciblés attachés (@fichier) :\n{}", ctx_blocks.join("\n\n")));
    }

    // Strip Nova-only fields and inject system context before forwarding to LiteLLM
    if let Some(obj) = body.as_object_mut() {
        obj.remove("eco_mode");
        obj.remove("allow_paid_override");
        obj.remove("context_files");
        if requested_model != "crew-autonomous" {
            obj.remove("project_id");
        }
        obj.insert("stream".into(), Value::Bool(true));
        if !obj.contains_key("stream_options") {
            obj.insert("stream_options".into(), json!({"include_usage": true}));
        }
        if !sys_prefix_parts.is_empty()
            && let Some(msgs) = obj.get_mut("messages").and_then(|m| m.as_array_mut())
        {
            msgs.insert(0, json!({"role": "system", "content": sys_prefix_parts.join("\n\n")}));
        }
    }

    let apply_redaction = |payload: &mut Value| -> usize {
        let mut count = 0usize;
        if let Some(msgs) = payload.get_mut("messages").and_then(|m| m.as_array_mut()) {
            for msg in msgs {
                if let Some(c) = msg.get("content").and_then(|v| v.as_str()).map(str::to_string) {
                    let (clean, n) = redact_secrets(&c);
                    count += n;
                    if let Some(mobj) = msg.as_object_mut() {
                        mobj.insert("content".into(), Value::String(clean));
                    }
                }
            }
        }
        count
    };

    let mut secrets_redacted = 0usize;
    if req_privacy_tier == "free-standard" {
        secrets_redacted += apply_redaction(&mut body);
    }

    // Bounded HTTP 429 retry + strictly-free failover (zero paid cascade, zero infinite loop)
    let mut candidates: Vec<String> = vec![requested_model.clone()];
    if req_cost_tier == "free" {
        for fb in free_failover_chain(&requested_model) {
            candidates.push(fb.to_string());
        }
    }

    let mut final_resp: Option<reqwest::Response> = None;
    let mut fallback_reason = String::new();
    let mut used_candidate = requested_model.clone();

    'outer: for (idx, cand) in candidates.iter().enumerate() {
        let mut req_body = body.clone();
        if let Some(obj) = req_body.as_object_mut() {
            obj.insert("model".into(), Value::String(cand.clone()));
        }
        let (_, cand_priv, _) = model_tier_meta(cand, "");
        if idx > 0 && cand_priv == "free-standard" && req_privacy_tier != "free-standard" {
            secrets_redacted += apply_redaction(&mut req_body);
        }
        for attempt in 0..2 {
            let r = st
                .stream_http
                .post(format!("{}/chat/completions", st.litellm_url.trim_end_matches('/')))
                .bearer_auth(&st.litellm_key)
                .json(&req_body)
                .send()
                .await
                .map_err(|_| StatusCode::BAD_GATEWAY)?;

            if r.status() == reqwest::StatusCode::PAYMENT_REQUIRED {
                return Ok((
                    StatusCode::PAYMENT_REQUIRED,
                    Json(json!({
                        "ok": false,
                        "code": "upstream_402",
                        "requested_model": requested_model,
                        "fallback_hint": "coder-free",
                        "error": "Crédit OpenRouter épuisé (HTTP 402) — aucune cascade payante lancée. Bascule sur coder-free ou fast-local."
                    })),
                )
                    .into_response());
            }
            if r.status().is_success() {
                used_candidate = cand.clone();
                final_resp = Some(r);
                break 'outer;
            }
            let code = r.status().as_u16();
            if code == 429 && attempt == 0 {
                fallback_reason = format!("HTTP 429 rate-limit sur {cand} (retry)");
                tokio::time::sleep(Duration::from_millis(1500)).await;
                continue;
            }
            if matches!(code, 404 | 429 | 500 | 502 | 503) && idx + 1 < candidates.len() {
                fallback_reason = format!("HTTP {code} sur {cand} -> bascule {}", candidates[idx + 1]);
                break;
            }
            return Ok(proxy_json(r).await);
        }
    }

    let Some(resp) = final_resp else {
        return Err(StatusCode::BAD_GATEWAY);
    };

    let actual_model = resp
        .headers()
        .get("x-litellm-model-name")
        .and_then(|v| v.to_str().ok())
        .unwrap_or(&used_candidate)
        .to_string();
    let actual_group = resp
        .headers()
        .get("x-litellm-model-group")
        .and_then(|v| v.to_str().ok())
        .unwrap_or(&used_candidate)
        .to_string();
    let attempted_fallbacks: u32 = resp
        .headers()
        .get("x-litellm-attempted-fallbacks")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let fallback_used = attempted_fallbacks > 0 || actual_group != requested_model || used_candidate != requested_model;
    let (actual_cost_tier, actual_privacy_tier, actual_cost_1k) = model_tier_meta(&actual_group, &actual_model);

    let meta_event = format!(
        "data: {}\n\n",
        json!({
            "nova_meta": {
                "requested_model": requested_model,
                "actual_model": actual_model,
                "actual_group": actual_group,
                "fallback_used": fallback_used,
                "fallback_reason": fallback_reason,
                "cost_tier": actual_cost_tier,
                "privacy_tier": actual_privacy_tier,
                "secrets_redacted": secrets_redacted,
                "nova_md_loaded": nova_md_loaded,
                "context_files_attached": ctx_attached,
                "context_files_blocked": ctx_blocked
            }
        })
    );

    let prefix = stream::once(async move { Ok::<Bytes, std::io::Error>(Bytes::from(meta_event)) });
    let upstream = resp.bytes_stream().map_err(std::io::Error::other);

    let st_log = st.clone();
    let proj_log = project_id.clone();
    let req_m_log = requested_model.clone();
    let act_m_log = actual_model.clone();
    let cost_t_log = actual_cost_tier.to_string();
    let priv_t_log = actual_privacy_tier.to_string();
    let (usage_tx, usage_rx) = tokio::sync::oneshot::channel::<(i64, i64)>();
    tokio::spawn(async move {
        if let Ok((tin, tout)) = usage_rx.await {
            let est_cost = if cost_t_log == "free" {
                0.0
            } else {
                (((tin + tout) as f64 / 1000.0) * actual_cost_1k * 1_000_000.0).round() / 1_000_000.0
            };
            insert_usage_event(
                &st_log,
                &InternalUsageReq {
                    project_id: proj_log,
                    source: "chat".into(),
                    job_id: None,
                    requested_model: req_m_log,
                    actual_model: act_m_log,
                    cost_tier: cost_t_log,
                    privacy_tier: priv_t_log,
                    tokens_in: tin,
                    tokens_out: tout,
                    estimated_cost_usd: est_cost,
                },
            )
            .await;
        }
    });

    let filtered = stream::unfold(
        (upstream, String::new(), ThinkStreamFilter::new(), None::<(i64, i64)>, Some(usage_tx)),
        |(mut strm, mut buf, mut tf, mut usage_acc, mut tx_opt)| async move {
            loop {
                if let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim_end_matches('\r').to_string();
                    buf.drain(..=pos);
                    if line.is_empty() {
                        continue;
                    }
                    if let Some(out) = filter_sse_chunk(&line, &mut tf, &mut usage_acc) {
                        return Some((Ok::<Bytes, std::io::Error>(Bytes::from(out)), (strm, buf, tf, usage_acc, tx_opt)));
                    }
                    continue;
                }
                match strm.next().await {
                    Some(Ok(bytes)) => {
                        buf.push_str(&String::from_utf8_lossy(&bytes));
                    }
                    Some(Err(e)) => {
                        if let Some(tx) = tx_opt.take() {
                            let _ = tx.send(usage_acc.unwrap_or((0, 0)));
                        }
                        return Some((Err(e), (strm, buf, tf, usage_acc, tx_opt)));
                    }
                    None => {
                        if !buf.trim().is_empty() {
                            let rem = std::mem::take(&mut buf);
                            if let Some(out) = filter_sse_chunk(rem.trim(), &mut tf, &mut usage_acc) {
                                return Some((Ok::<Bytes, std::io::Error>(Bytes::from(out)), (strm, buf, tf, usage_acc, tx_opt)));
                            }
                        }
                        if let Some(tx) = tx_opt.take() {
                            let _ = tx.send(usage_acc.unwrap_or((0, 0)));
                        }
                        return None;
                    }
                }
            }
        },
    );

    let combined = prefix.chain(filtered);

    let mut builder = Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("x-nova-cost-tier", actual_cost_tier)
        .header("x-nova-privacy-tier", actual_privacy_tier)
        .header("x-nova-secrets-redacted", secrets_redacted.to_string())
        .header("x-nova-md-loaded", if nova_md_loaded { "true" } else { "false" })
        .header("x-nova-context-attached", ctx_attached.join(","))
        .header("x-nova-context-blocked", ctx_blocked.join(","));
    if !fallback_reason.is_empty()
        && let Ok(v) = HeaderValue::from_str(&fallback_reason)
    {
        builder = builder.header("x-nova-fallback-reason", v);
    }
    if let Ok(v) = HeaderValue::from_str(&requested_model) {
        builder = builder.header("x-nova-requested-model", v);
    }
    if let Ok(v) = HeaderValue::from_str(&actual_model) {
        builder = builder.header("x-nova-actual-model", v);
    }
    builder = builder.header(
        "x-nova-fallback-used",
        if fallback_used { "true" } else { "false" },
    );
    Ok(builder.body(Body::from_stream(combined)).unwrap())
}

// --- Persistent Threads CRUD (PostgreSQL nova_chat) ---

async fn api_list_threads(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<ThreadsListQuery>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let db = connect_chat_db(&st).await?;
    let mode_filter = q
        .mode
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(normalize_thread_mode);
    let proj_filter = match q.project_id.as_deref().filter(|s| !s.trim().is_empty()) {
        Some(pid) => Some(sanitize_project_id(pid)?),
        None => None,
    };

    let rows = match (mode_filter, proj_filter.as_deref()) {
        (Some(m), Some(pid)) => db
            .query(
                "SELECT t.id, t.project_id, t.title, t.model, t.mode, t.created_at, t.updated_at,
                        (SELECT COUNT(*) FROM nova_thread_messages m WHERE m.thread_id = t.id) AS msg_count
                 FROM nova_threads t
                 WHERE t.mode = $1 AND t.project_id = $2
                 ORDER BY t.updated_at DESC
                 LIMIT 100",
                &[&m, &pid],
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
        (Some(m), None) => db
            .query(
                "SELECT t.id, t.project_id, t.title, t.model, t.mode, t.created_at, t.updated_at,
                        (SELECT COUNT(*) FROM nova_thread_messages m WHERE m.thread_id = t.id) AS msg_count
                 FROM nova_threads t
                 WHERE t.mode = $1
                 ORDER BY t.updated_at DESC
                 LIMIT 100",
                &[&m],
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
        (None, Some(pid)) => db
            .query(
                "SELECT t.id, t.project_id, t.title, t.model, t.mode, t.created_at, t.updated_at,
                        (SELECT COUNT(*) FROM nova_thread_messages m WHERE m.thread_id = t.id) AS msg_count
                 FROM nova_threads t
                 WHERE t.project_id = $1
                 ORDER BY t.updated_at DESC
                 LIMIT 100",
                &[&pid],
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
        (None, None) => db
            .query(
                "SELECT t.id, t.project_id, t.title, t.model, t.mode, t.created_at, t.updated_at,
                        (SELECT COUNT(*) FROM nova_thread_messages m WHERE m.thread_id = t.id) AS msg_count
                 FROM nova_threads t
                 ORDER BY t.updated_at DESC
                 LIMIT 100",
                &[],
            )
            .await
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?,
    };

    let threads: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let id: Uuid = r.get(0);
            let created: DateTime<Utc> = r.get(5);
            let updated: DateTime<Utc> = r.get(6);
            let count: i64 = r.get(7);
            json!({
                "id": id.to_string(),
                "project_id": r.get::<_, String>(1),
                "title": r.get::<_, String>(2),
                "model": r.get::<_, String>(3),
                "mode": r.get::<_, String>(4),
                "created_at": created.to_rfc3339(),
                "updated_at": updated.to_rfc3339(),
                "message_count": count
            })
        })
        .collect();
    Ok(Json(json!({"ok": true, "threads": threads})))
}

async fn api_create_thread(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(req): Json<CreateThreadReq>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let mode = normalize_thread_mode(&req.mode);
    let project_id = if mode == "chat" && (req.project_id.trim().is_empty() || req.project_id == "general") {
        "general".to_string()
    } else {
        sanitize_project_id(&req.project_id)?
    };
    let title: String = req.title.trim().chars().take(120).collect();
    let title = if title.is_empty() {
        "Nouvelle conversation".to_string()
    } else {
        title
    };
    let model: String = req.model.trim().chars().take(64).collect();
    let id = Uuid::new_v4();
    let db = connect_chat_db(&st).await?;
    let row = db
        .query_one(
            "INSERT INTO nova_threads (id, project_id, title, model, mode)
             VALUES ($1, $2, $3, $4, $5)
             RETURNING created_at, updated_at",
            &[&id, &project_id, &title, &model, &mode],
        )
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let created: DateTime<Utc> = row.get(0);
    let updated: DateTime<Utc> = row.get(1);
    Ok(Json(json!({
        "ok": true,
        "thread": {
            "id": id.to_string(),
            "project_id": project_id,
            "title": title,
            "model": model,
            "mode": mode,
            "created_at": created.to_rfc3339(),
            "updated_at": updated.to_rfc3339(),
            "message_count": 0
        }
    })))
}

async fn api_get_thread(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id_str): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let id = Uuid::parse_str(&id_str).map_err(|_| StatusCode::BAD_REQUEST)?;
    let db = connect_chat_db(&st).await?;
    let trow = db
        .query_opt(
            "SELECT id, project_id, title, model, mode, created_at, updated_at FROM nova_threads WHERE id = $1",
            &[&id],
        )
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?
        .ok_or(StatusCode::NOT_FOUND)?;

    let mrows = db
        .query(
            "SELECT id, role, content, model_used, fallback_used, created_at
             FROM nova_thread_messages
             WHERE thread_id = $1
             ORDER BY id ASC",
            &[&id],
        )
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let messages: Vec<Value> = mrows
        .into_iter()
        .map(|r| {
            let ts: DateTime<Utc> = r.get(5);
            json!({
                "id": r.get::<_, i64>(0),
                "role": r.get::<_, String>(1),
                "content": r.get::<_, String>(2),
                "model_used": r.get::<_, Option<String>>(3),
                "fallback_used": r.get::<_, bool>(4),
                "created_at": ts.to_rfc3339()
            })
        })
        .collect();

    let created: DateTime<Utc> = trow.get(5);
    let updated: DateTime<Utc> = trow.get(6);
    Ok(Json(json!({
        "ok": true,
        "thread": {
            "id": id.to_string(),
            "project_id": trow.get::<_, String>(1),
            "title": trow.get::<_, String>(2),
            "model": trow.get::<_, String>(3),
            "mode": trow.get::<_, String>(4),
            "created_at": created.to_rfc3339(),
            "updated_at": updated.to_rfc3339()
        },
        "messages": messages
    })))
}

async fn api_delete_thread(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id_str): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let id = Uuid::parse_str(&id_str).map_err(|_| StatusCode::BAD_REQUEST)?;
    let db = connect_chat_db(&st).await?;
    let affected = db
        .execute("DELETE FROM nova_threads WHERE id = $1", &[&id])
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    if affected == 0 {
        return Err(StatusCode::NOT_FOUND);
    }
    Ok(Json(json!({"ok": true, "deleted": id.to_string()})))
}

async fn api_add_thread_message(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id_str): AxumPath<String>,
    Json(req): Json<AddThreadMessageReq>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let id = Uuid::parse_str(&id_str).map_err(|_| StatusCode::BAD_REQUEST)?;
    if !matches!(req.role.as_str(), "user" | "assistant" | "system" | "mission") {
        return Err(StatusCode::BAD_REQUEST);
    }
    let db = connect_chat_db(&st).await?;
    let row = db
        .query_one(
            "INSERT INTO nova_thread_messages (thread_id, role, content, model_used, fallback_used)
             VALUES ($1, $2, $3, $4, $5)
             RETURNING id, created_at",
            &[&id, &req.role, &req.content, &req.model_used, &req.fallback_used],
        )
        .await
        .map_err(|_| StatusCode::NOT_FOUND)?;

    if req.role == "user" {
        let auto_title: String = req.content.trim().chars().take(60).collect();
        if !auto_title.is_empty() {
            let _ = db
                .execute(
                    "UPDATE nova_threads SET title = CASE WHEN title = 'Nouvelle conversation' THEN $2 ELSE title END, updated_at = NOW() WHERE id = $1",
                    &[&id, &auto_title],
                )
                .await;
        } else {
            let _ = db
                .execute("UPDATE nova_threads SET updated_at = NOW() WHERE id = $1", &[&id])
                .await;
        }
    } else {
        let _ = db
            .execute("UPDATE nova_threads SET updated_at = NOW() WHERE id = $1", &[&id])
            .await;
    }

    let msg_id: i64 = row.get(0);
    let ts: DateTime<Utc> = row.get(1);
    Ok(Json(json!({
        "ok": true,
        "message": {
            "id": msg_id,
            "thread_id": id.to_string(),
            "role": req.role,
            "content": req.content,
            "model_used": req.model_used,
            "fallback_used": req.fallback_used,
            "created_at": ts.to_rfc3339()
        }
    })))
}

// --- Projects / Missions / Workspace / Plugins / Observability ---

async fn api_list_projects(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .get(format!("{}/tools/projects", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_create_project(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/projects", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn purge_project_threads(st: &UiState, proj: &str) -> u64 {
    if let Ok(db) = connect_chat_db(st).await {
        if let Ok(n) = db
            .execute("DELETE FROM nova_threads WHERE project_id = $1", &[&proj])
            .await
        {
            return n;
        }
    }
    0
}

async fn api_delete_project(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let resp = st
        .http
        .delete(format!("{}/tools/projects/{proj}", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    // Zero-trace purge: clear Redis continuity + lessons, Qdrant memory, Cargo cache, and Postgres chat threads!
    let _ = st
        .http
        .post(format!("{}/v1/projects/{proj}/purge", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await;
    let _ = purge_project_threads(&st, &proj).await;
    Ok(proxy_json(resp).await)
}

// --- NOVA.md per-project conventions, Git Commit, Local Import, Audit Export & 1-Click Diagnostic ---

async fn api_get_nova_md(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let template = default_nova_md_template(&proj);
    let existing = read_workspace_text(&st, &format!("projects/{proj}/NOVA.md")).await;
    Ok(Json(json!({
        "ok": true,
        "project_id": proj,
        "exists": existing.is_some(),
        "content": existing.unwrap_or_default(),
        "template": template
    })))
}

async fn api_put_nova_md(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<SaveNovaMdReq>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    if req.content.len() > 16_384 {
        return Err(StatusCode::PAYLOAD_TOO_LARGE);
    }
    let resp = st
        .http
        .post(format!("{}/tools/fs/write", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({
            "path": format!("projects/{proj}/NOVA.md"),
            "content": req.content,
            "run_lint": false
        }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !resp.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    Ok(Json(json!({
        "ok": true,
        "project_id": proj,
        "path": format!("projects/{proj}/NOVA.md"),
        "bytes": req.content.len()
    })))
}

async fn api_generate_nova_md(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<GenerateNovaMdReq>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let scoped = format!("projects/{proj}");

    let rmap = st
        .http
        .post(format!("{}/tools/fs/repo_map", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": scoped, "max_files": 80}))
        .send()
        .await
        .ok()
        .filter(|r| r.status().is_success());
    let rmap_txt = match rmap {
        Some(r) => r
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v["output"].as_str().map(str::to_string))
            .unwrap_or_default(),
        None => String::new(),
    };
    let (safe_rmap, _) = redact_secrets(&rmap_txt);

    let prompt = format!(
        "Génère un fichier NOVA.md concis en français (< 40 lignes) pour le projet `{proj}` à partir de cette Repo Map.\n\
         Sections obligatoires : Stack technique, Commandes de test/lint, Règles clés, Chemins à éviter.\n\
         Réponds uniquement en Markdown propre (sans bloc de code englobant).\n\n\
         ### Repo Map\n{}",
        safe_rmap.chars().take(4500).collect::<String>()
    );

    // Strictly 0 € generation: coder-free (ZDR) -> fast-local
    let mut generated = default_nova_md_template(&proj);
    let mut model_used = "template".to_string();
    for cand in ["coder-free", "fast-local"] {
        if let Ok(r) = st
            .http
            .post(format!("{}/chat/completions", st.litellm_url.trim_end_matches('/')))
            .bearer_auth(&st.litellm_key)
            .json(&json!({
                "model": cand,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0.1,
                "max_tokens": 700
            }))
            .send()
            .await
            && r.status().is_success()
            && let Ok(v) = r.json::<Value>().await
            && let Some(txt) = v["choices"][0]["message"]["content"].as_str()
        {
            let mut f = ThinkStreamFilter::new();
            let clean = f.push(txt).trim().to_string();
            if !clean.is_empty() {
                generated = clean;
                model_used = v["model"].as_str().unwrap_or(cand).to_string();
                break;
            }
        }
    }

    if req.save {
        let _ = st
            .http
            .post(format!("{}/tools/fs/write", st.tools_url.trim_end_matches('/')))
            .bearer_auth(&st.tools_key)
            .json(&json!({
                "path": format!("projects/{proj}/NOVA.md"),
                "content": generated,
                "run_lint": false
            }))
            .send()
            .await;
    }

    Ok(Json(json!({
        "ok": true,
        "project_id": proj,
        "saved": req.save,
        "model_used": model_used,
        "cost_tier": "free",
        "content": generated
    })))
}

async fn run_tools_git(st: &UiState, proj: &str, args: &[&str]) -> Result<Value, StatusCode> {
    let resp = st
        .http
        .post(format!("{}/tools/exec/run", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({
            "program": "git",
            "args": args,
            "cwd": format!("projects/{proj}"),
            "timeout_secs": 20
        }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !resp.status().is_success() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    resp.json::<Value>().await.map_err(|_| StatusCode::BAD_GATEWAY)
}

async fn api_project_git_status(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let wt = run_tools_git(&st, &proj, &["rev-parse", "--is-inside-work-tree"]).await?;
    if wt["ok"].as_bool() != Some(true) {
        return Ok(Json(json!({
            "ok": true,
            "project_id": proj,
            "is_git": false,
            "branch": null,
            "files": [],
            "diff_stat": ""
        })));
    }
    let br = run_tools_git(&st, &proj, &["rev-parse", "--abbrev-ref", "HEAD"]).await?;
    let st_out = run_tools_git(&st, &proj, &["status", "--porcelain=v1", "-uall"]).await?;
    let stat_out = run_tools_git(&st, &proj, &["diff", "--stat"]).await?;

    let branch = br["output"]
        .as_str()
        .unwrap_or("main")
        .lines()
        .next()
        .unwrap_or("main")
        .trim()
        .to_string();
    let mut files: Vec<Value> = Vec::new();
    for line in st_out["output"].as_str().unwrap_or("").lines() {
        let trimmed = line.trim_end();
        if trimmed.len() >= 4 && !trimmed.starts_with("--- stderr ---") {
            let code = trimmed[..2].trim().to_string();
            let path = trimmed[3..].trim().to_string();
            files.push(json!({
                "status": code,
                "path": path,
                "sensitive": is_sensitive_filename(&path)
            }));
        }
    }
    Ok(Json(json!({
        "ok": true,
        "project_id": proj,
        "is_git": true,
        "branch": branch,
        "files": files,
        "diff_stat": stat_out["output"].as_str().unwrap_or("").trim()
    })))
}

async fn api_project_git_commit(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<GitCommitReq>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    if !req.confirm {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "Confirmation explicite requise (confirm: true)."})),
        )
            .into_response());
    }
    let clean_msg: String = req
        .message
        .lines()
        .next()
        .unwrap_or("")
        .trim()
        .chars()
        .filter(|c| !c.is_control())
        .take(200)
        .collect();
    if clean_msg.is_empty() {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "Message de commit requis."})),
        )
            .into_response());
    }

    // Collect candidate files (excluding sensitive .env*, *.key, *.pem!)
    let mut to_stage: Vec<String> = Vec::new();
    let mut skipped_sensitive: Vec<String> = Vec::new();
    if req.files.is_empty() {
        let st_out = run_tools_git(&st, &proj, &["status", "--porcelain=v1", "-uall"]).await?;
        for line in st_out["output"].as_str().unwrap_or("").lines() {
            if line.len() >= 4 && !line.starts_with("--- stderr ---") {
                let p = line[3..].trim().to_string();
                if is_sensitive_filename(&p) {
                    skipped_sensitive.push(p);
                } else {
                    to_stage.push(p);
                }
            }
        }
    } else {
        for f in &req.files {
            let p = f.trim();
            if p.is_empty() || p.contains("..") || p.starts_with('/') {
                continue;
            }
            if is_sensitive_filename(p) {
                skipped_sensitive.push(p.to_string());
            } else {
                to_stage.push(p.to_string());
            }
        }
    }

    if to_stage.is_empty() {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({
                "ok": false,
                "error": "Aucun fichier non sensible à commiter.",
                "skipped_sensitive": skipped_sensitive
            })),
        )
            .into_response());
    }

    let mut add_args: Vec<&str> = vec!["add", "--"];
    for f in &to_stage {
        add_args.push(f.as_str());
    }
    let add_res = run_tools_git(&st, &proj, &add_args).await?;
    if add_res["ok"].as_bool() != Some(true) {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "Échec git add", "detail": add_res["output"]})),
        )
            .into_response());
    }

    let commit_res = run_tools_git(&st, &proj, &["commit", "-m", &clean_msg]).await?;
    if commit_res["ok"].as_bool() != Some(true) {
        return Ok((
            StatusCode::BAD_REQUEST,
            Json(json!({"ok": false, "error": "Échec git commit", "detail": commit_res["output"]})),
        )
            .into_response());
    }
    let rev = run_tools_git(&st, &proj, &["rev-parse", "--short", "HEAD"]).await?;
    let sha = rev["output"].as_str().unwrap_or("").trim().to_string();

    Ok((
        StatusCode::OK,
        Json(json!({
            "ok": true,
            "project_id": proj,
            "commit_sha": sha,
            "message": clean_msg,
            "files_committed": to_stage,
            "skipped_sensitive": skipped_sensitive,
            "output": commit_res["output"]
        })),
    )
        .into_response())
}

async fn api_project_import(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(req): Json<ProjectImportReq>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    const MAX_IMPORT_FILES: usize = 250;
    const MAX_IMPORT_BYTES: usize = 12_000_000;
    let is_valid_rel = |raw: &str| -> Option<String> {
        let rel = raw.replace('\\', "/");
        let rel = rel.trim().trim_start_matches("./");
        if rel.is_empty()
            || rel.starts_with('/')
            || rel.contains("..")
            || rel.split('/').any(|seg| matches!(seg, ".git" | "node_modules" | "target" | ".venv"))
        {
            return None;
        }
        Some(rel.to_string())
    };

    let mut imported: Vec<String> = Vec::new();
    let mut skipped: Vec<Value> = Vec::new();
    let mut keep_set: std::collections::HashSet<String> = std::collections::HashSet::new();
    for kp in &req.keep_paths {
        if let Some(rel) = is_valid_rel(kp)
            && !is_sensitive_filename(&rel)
        {
            keep_set.insert(rel);
        }
    }
    let mut total_bytes = 0usize;
    let mut cap_reached = false;

    for (idx, item) in req.files.iter().enumerate() {
        let Some(rel) = is_valid_rel(&item.path) else {
            skipped.push(json!({"path": item.path, "reason": "chemin exclu ou invalide"}));
            continue;
        };
        if is_sensitive_filename(&rel) {
            skipped.push(json!({"path": rel, "reason": "fichier sensible (.env*/.key/.pem) bloqué"}));
            continue;
        }
        // Always preserve every valid PC file path in keep_set so prune NEVER deletes valid PC files skipped by cap!
        keep_set.insert(rel.clone());
        if idx >= MAX_IMPORT_FILES {
            skipped.push(json!({"path": rel, "reason": "plafond d'import (250 fichiers) atteint"}));
            continue;
        }
        if cap_reached || total_bytes + item.content.len() > MAX_IMPORT_BYTES {
            cap_reached = true;
            skipped.push(json!({"path": rel, "reason": "plafond d'import (12 MiB) atteint"}));
            continue;
        }
        total_bytes += item.content.len();
        let is_b64 = item.encoding.as_deref().is_some_and(|e| e.eq_ignore_ascii_case("base64"));
        let resp = if is_b64 {
            st.http
                .post(format!("{}/tools/fs/write_binary", st.tools_url.trim_end_matches('/')))
                .bearer_auth(&st.tools_key)
                .json(&json!({
                    "path": format!("projects/{proj}/{rel}"),
                    "content_base64": item.content
                }))
                .send()
                .await
        } else {
            st.http
                .post(format!("{}/tools/fs/write", st.tools_url.trim_end_matches('/')))
                .bearer_auth(&st.tools_key)
                .json(&json!({
                    "path": format!("projects/{proj}/{rel}"),
                    "content": item.content,
                    "run_lint": false
                }))
                .send()
                .await
        };
        if resp.is_ok_and(|r| r.status().is_success()) {
            imported.push(rel);
        } else {
            skipped.push(json!({"path": rel, "reason": "erreur écriture workspace"}));
        }
    }

    let mut deleted: Vec<String> = Vec::new();
    let mut wiped_clean = false;
    let mut vps_backups_purged = false;
    let mut threads_purged: u64 = 0;
    let truly_empty_pc = req.files.is_empty() && keep_set.is_empty();
    if req.prune {
        if let Ok(list_resp) = st
            .http
            .post(format!("{}/tools/fs/list", st.tools_url.trim_end_matches('/')))
            .bearer_auth(&st.tools_key)
            .json(&json!({"path": format!("projects/{proj}"), "max_depth": 6}))
            .send()
            .await
            && list_resp.status().is_success()
            && let Ok(list_val) = list_resp.json::<Value>().await
        {
            let prefix = format!("projects/{proj}/");
            let raw_out = list_val["output"].as_str().unwrap_or("");
            for line in raw_out.lines() {
                let entry = line.trim();
                if entry.is_empty() || entry.ends_with('/') {
                    continue;
                }
                let Some(rel) = entry.strip_prefix(&prefix) else {
                    continue;
                };
                // On empty PC folder (0 files left), delete EVERYTHING including NOVA.md so ZERO trace remains on VPS!
                let keep_md = req.keep_nova_md && !truly_empty_pc && rel.eq_ignore_ascii_case("NOVA.md");
                if keep_set.contains(rel) || is_sensitive_filename(rel) || keep_md {
                    continue;
                }
                let del_resp = st
                    .http
                    .post(format!("{}/tools/fs/delete", st.tools_url.trim_end_matches('/')))
                    .bearer_auth(&st.tools_key)
                    .json(&json!({"path": format!("projects/{proj}/{rel}")}))
                    .send()
                    .await;
                if del_resp.is_ok_and(|r| r.status().is_success()) {
                    deleted.push(rel.to_string());
                }
            }
        }
        if truly_empty_pc {
            // Empty PC folder -> ZERO-TRACE VPS wipe: remove .git, target, NOVA.md, hidden files + Redis/Qdrant/Cargo/Postgres!
            let _ = st
                .http
                .post(format!("{}/tools/projects/purge_backups", st.tools_url.trim_end_matches('/')))
                .bearer_auth(&st.tools_key)
                .json(&json!({"project_id": proj, "wipe_all": true, "recreate_empty": true}))
                .send()
                .await;
            let _ = st
                .http
                .post(format!("{}/v1/projects/{proj}/purge", st.crew_url.trim_end_matches('/')))
                .bearer_auth(&st.crew_key)
                .send()
                .await;
            threads_purged = purge_project_threads(&st, &proj).await;
            wiped_clean = true;
            vps_backups_purged = true;
        } else if !deleted.is_empty() {
            // Partial PC deletions -> remove .git & target backups on VPS so ZERO deleted file survives in Git history/stashes!
            let _ = st
                .http
                .post(format!("{}/tools/projects/purge_backups", st.tools_url.trim_end_matches('/')))
                .bearer_auth(&st.tools_key)
                .json(&json!({"project_id": proj, "wipe_all": false, "recreate_empty": false}))
                .send()
                .await;
            vps_backups_purged = true;
        }
    }

    Ok(Json(json!({
        "ok": true,
        "project_id": proj,
        "imported_count": imported.len(),
        "imported": imported,
        "deleted_count": deleted.len(),
        "deleted": deleted,
        "wiped_clean": wiped_clean,
        "vps_backups_purged": vps_backups_purged,
        "threads_purged": threads_purged,
        "skipped": skipped
    })))
}

async fn api_project_audit_export(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let scoped = format!("projects/{proj}");

    let sec = st
        .http
        .post(format!("{}/tools/plugins/security_audit", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": scoped}))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?
        .json::<Value>()
        .await
        .unwrap_or_default();

    let wasm = st
        .http
        .post(format!("{}/tools/plugins/wasm_custom_auditor", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": scoped}))
        .send()
        .await
        .ok();
    let wasm_txt = match wasm {
        Some(r) => r
            .json::<Value>()
            .await
            .ok()
            .and_then(|v| v["output"].as_str().map(str::to_string))
            .unwrap_or_default(),
        None => String::new(),
    };

    let ts = Utc::now().to_rfc3339();
    let md = format!(
        "# Rapport d'Audit Nova — `{proj}`\n\n\
         - **Généré le** : `{ts}`\n\
         - **Version Nova** : `6.1.9`\n\
         - **Périmètre** : `/workspace/projects/{proj}`\n\n\
         ## 1. Security Audit (défensif)\n\n\
         {}\n\n\
         ## 2. WASM Custom Auditor\n\n\
         {}\n",
        sec["output"].as_str().unwrap_or("(aucune sortie)"),
        if wasm_txt.is_empty() { "(indisponible)" } else { &wasm_txt }
    );

    let disp = format!("attachment; filename=\"nova-audit-{proj}.md\"");
    let mut resp = (StatusCode::OK, md).into_response();
    resp.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/markdown; charset=utf-8"),
    );
    if let Ok(v) = HeaderValue::from_str(&disp) {
        resp.headers_mut().insert(header::CONTENT_DISPOSITION, v);
    }
    Ok(resp)
}

async fn api_diagnostic(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let obs = api_observability(State(st.clone()), headers.clone()).await?.0;
    let models_st = api_models_status(
        State(st.clone()),
        headers,
        Query(ModelsStatusQuery {
            refresh: Some("0".into()),
            probe: Some("free".into()),
        }),
    )
    .await?
    .0;

    let free_models: Vec<Value> = models_st["models"]
        .as_array()
        .cloned()
        .unwrap_or_default()
        .into_iter()
        .filter(|m| m["cost_tier"].as_str() == Some("free") && m["id"].as_str() != Some("embed-local"))
        .map(|m| {
            json!({
                "id": m["id"],
                "status": m["status"],
                "privacy_tier": m["privacy_tier"],
                "actual_model": m["actual_model"],
                "fallback_used": m["fallback_used"]
            })
        })
        .collect();

    let all_services_ok = obs["services"]
        .as_object()
        .is_some_and(|s| s.values().all(|v| v.as_bool() == Some(true)));

    Ok(Json(json!({
        "ok": all_services_ok,
        "version": "1.0.0",
        "checked_at": Utc::now().to_rfc3339(),
        "services": obs["services"],
        "free_models": free_models,
        "catalog_warnings": models_st["catalog_warnings"],
        "openrouter_credits": obs["openrouter_credits"],
        "backups": {
            "status": obs["autoupdate"]["status"],
            "last_run": obs["autoupdate"]["last_run"],
            "postgres_backup": obs["autoupdate"]["postgres_backup"],
            "nova_chat_backup": obs["autoupdate"]["nova_chat_backup"],
            "qdrant_snapshots": obs["autoupdate"]["qdrant_snapshots"]
        },
        "web_search": {"strategy": "option_a_rust_tools", "engines": ["bing-rss", "bing-news-rss", "wikipedia-fr", "wikipedia-en", "mdn"]},
        "host_clone_command_hint": "/usr/local/bin/nova-project-git.sh clone <https://github.com/user/repo.git> <nom_projet>"
    })))
}

async fn api_chat_assist(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(mut body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    if let Some(obj) = body.as_object_mut()
        && !obj.contains_key("eco_mode")
    {
        obj.insert("eco_mode".into(), json!(st.eco_mode_default));
    }
    let is_stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let resp = st
        .stream_http
        .post(format!("{}/v1/chat/assist", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    let mut builder = Response::builder().status(status);
    for hname in [
        "content-type",
        "x-nova-agent",
        "x-nova-mode",
        "x-nova-requested-model",
        "x-nova-actual-model",
        "x-nova-fallback-used",
        "x-nova-cost-tier",
        "x-nova-privacy-tier",
        "x-nova-secrets-redacted",
        "x-nova-web-search-used",
        "x-nova-write-tools-enabled",
    ] {
        if let Some(val) = resp.headers().get(hname) {
            builder = builder.header(hname, val.clone());
        }
    }
    if is_stream && status.is_success() {
        builder = builder.header("cache-control", "no-cache");
        let stream = resp.bytes_stream().map(|res| {
            res.map_err(std::io::Error::other)
        });
        return Ok(builder.body(Body::from_stream(stream)).unwrap());
    }
    let bytes = resp.bytes().await.unwrap_or_default();
    Ok(builder.body(Body::from(bytes)).unwrap())
}

async fn api_web_search(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/web/search", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}


async fn api_project_export(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let resp = st
        .http
        .post(format!("{}/tools/projects/export", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({ "project_id": proj }))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    let sc = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    if !sc.is_success() {
        return Err(sc);
    }
    let v: Value = resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let d = v.get("data").cloned().unwrap_or(Value::Null);
    Ok(Json(json!({
        "ok": true,
        "project_id": d["project_id"],
        "files": d["files"],
        "total_bytes": d["total_bytes"],
        "skipped_count": d["skipped_count"]
    })))
}

async fn api_project_preview(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Query(q): Query<PreviewQuery>,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let proj = sanitize_project_id(&name)?;
    let mut payload = json!({ "project_id": proj });
    if let Some(entry) = q.entry.as_deref().filter(|s| !s.trim().is_empty()) {
        payload["entry"] = json!(entry.trim());
    }
    let resp = st
        .http
        .post(format!("{}/tools/projects/preview", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&payload)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;

    let sc = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    if !sc.is_success() {
        return Err(sc);
    }
    let v: Value = resp.json().await.map_err(|_| StatusCode::BAD_GATEWAY)?;
    let d = v.get("data").cloned().unwrap_or(Value::Null);
    Ok(Json(json!({
        "ok": true,
        "project_id": d["project_id"],
        "entry": d["entry"],
        "html_files": d["html_files"],
        "bundled_html": d["bundled_html"],
        "bytes": d["bytes"],
        "inlined_assets": d["inlined_assets"],
        "blocked_external": d["blocked_external"],
        "csp": d["csp"]
    })))
}

async fn api_create_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/v1/missions", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_list_missions(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .get(format!("{}/v1/missions", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_get_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .get(format!("{}/v1/missions/{id}", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_delete_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    if id.is_empty()
        || id.len() > 64
        || !id.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let resp = st
        .http
        .delete(format!("{}/v1/missions/{id}", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_clear_missions(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/v1/missions/clear", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_cancel_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/v1/missions/{id}/cancel", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_approve_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/v1/missions/{id}/approve", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_rollback_mission(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/v1/missions/{id}/rollback", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_mission_events(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(id): AxumPath<String>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .stream_http
        .get(format!("{}/v1/missions/{id}/events", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    if !resp.status().is_success() {
        return Ok(proxy_json(resp).await);
    }
    let stream = resp.bytes_stream().map_err(std::io::Error::other);
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap())
}

async fn api_workspace_tree(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<TreeQuery>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/fs/list", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": q.path, "max_depth": q.max_depth}))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_workspace_repo_map(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<RepoMapQuery>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/fs/repo_map", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": q.path, "max_files": q.max_files}))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_workspace_file(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<FileQuery>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/fs/read", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&json!({"path": q.path}))
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_workspace_search(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/fs/search", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_workspace_exec(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/exec/run", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_activity(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Query(q): Query<ActivityQuery>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let mut url = format!("{}/tools/activity?limit={}", st.tools_url.trim_end_matches('/'), q.limit);
    if let Some(k) = q.kind {
        url.push_str(&format!("&kind={k}"));
    }
    let resp = st
        .http
        .get(url)
        .bearer_auth(&st.tools_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_plugins(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .get(format!("{}/tools/plugins", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_run_plugin(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    AxumPath(name): AxumPath<String>,
    Json(body): Json<Value>,
) -> Result<Response, StatusCode> {
    require_auth(&headers, &st)?;
    let resp = st
        .http
        .post(format!("{}/tools/plugins/{name}", st.tools_url.trim_end_matches('/')))
        .bearer_auth(&st.tools_key)
        .json(&body)
        .send()
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?;
    Ok(proxy_json(resp).await)
}

async fn api_observability(State(st): State<Arc<UiState>>, headers: HeaderMap) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;

    let litellm_base = st.litellm_url.trim_end_matches('/').trim_end_matches("/v1");
    let ui_budget = match st
        .http
        .get(format!("{litellm_base}/key/info"))
        .bearer_auth(&st.litellm_key)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => {
            let v: Value = r.json().await.unwrap_or_default();
            json!({
                "key_alias": v["info"]["key_alias"],
                "spend": v["info"]["spend"],
                "max_budget": v["info"]["max_budget"]
            })
        }
        _ => json!({"key_alias": "rust-ui", "error": "indisponible"}),
    };

    let crew_budget = match st
        .http
        .get(format!("{}/v1/budget", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or(json!({"error": "parse"})),
        _ => json!({"key_alias": "crew-orchestrator", "error": "indisponible"}),
    };

    let crew_ok = st
        .http
        .get(format!("{}/health", st.crew_url.trim_end_matches('/')))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());
    let tools_ok = st
        .http
        .get(format!("{}/health", st.tools_url.trim_end_matches('/')))
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());
    let litellm_ok = st
        .http
        .get(format!("{}/models", st.litellm_url.trim_end_matches('/')))
        .bearer_auth(&st.litellm_key)
        .send()
        .await
        .is_ok_and(|r| r.status().is_success());
    let threads_db_ok = connect_chat_db(&st).await.is_ok();

    let autoupdate: Value = tokio::fs::read_to_string(&st.status_file)
        .await
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_else(|| json!({"status": "unknown"}));

    let openrouter_credits = read_openrouter_credits(&st).await;
    let gemini_quota = match st
        .http
        .get(format!("{}/v1/gemini/usage", st.crew_url.trim_end_matches('/')))
        .bearer_auth(&st.crew_key)
        .send()
        .await
    {
        Ok(r) if r.status().is_success() => r.json::<Value>().await.unwrap_or_else(|_| json!({"ok": false})),
        _ => json!({"ok": false, "provider": "google-ai-studio-free"}),
    };

    let enrich_budget = |mut b: Value| -> Value {
        let spend = b["spend"].as_f64().unwrap_or(0.0);
        if let Some(max_b) = b["max_budget"].as_f64()
            && let Some(obj) = b.as_object_mut()
        {
            obj.insert("remaining_budget".into(), json!((max_b - spend).max(0.0)));
        }
        b
    };
    let ui_budget = enrich_budget(ui_budget);
    let crew_budget = enrich_budget(crew_budget);
    let total_spend = ui_budget["spend"].as_f64().unwrap_or(0.0) + crew_budget["spend"].as_f64().unwrap_or(0.0);
    let total_max = ui_budget["max_budget"].as_f64().unwrap_or(0.0) + crew_budget["max_budget"].as_f64().unwrap_or(0.0);
    let total_rem = (total_max - total_spend).max(0.0);

    Ok(Json(json!({
        "ok": true,
        "version": "1.0.0",
        "eco_mode_default": st.eco_mode_default,
        "openrouter_hard_floor_usd": st.openrouter_hard_floor_usd,
        "services": {
            "nova_ui": true,
            "crew_orchestrator": crew_ok,
            "rust_tools": tools_ok,
            "litellm": litellm_ok,
            "threads_db": threads_db_ok
        },
        "budgets": [ui_budget, crew_budget],
        "openrouter_credits": openrouter_credits,
        "gemini_quota": gemini_quota,
        "litellm_cost_summary": {
            "total_spend_usd": (total_spend * 1_000_000.0).round() / 1_000_000.0,
            "total_max_budget_usd": total_max,
            "total_remaining_usd": (total_rem * 1_000_000.0).round() / 1_000_000.0
        },
        "autoupdate": autoupdate
    })))
}

async fn api_internal_usage(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
    Json(req): Json<InternalUsageReq>,
) -> Result<Json<Value>, StatusCode> {
    let ok = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "))
        .is_some_and(|tok| ct_token_eq(tok, &st.crew_key));
    if !ok {
        return Err(StatusCode::UNAUTHORIZED);
    }
    insert_usage_event(&st, &req).await;
    Ok(Json(json!({"ok": true})))
}

async fn api_observability_projects(
    State(st): State<Arc<UiState>>,
    headers: HeaderMap,
) -> Result<Json<Value>, StatusCode> {
    require_auth(&headers, &st)?;
    let db = connect_chat_db(&st).await?;

    let rows = db
        .query(
            "SELECT project_id,
                    COUNT(*) AS calls_count,
                    COUNT(*) FILTER (WHERE source = 'mission') AS missions_count,
                    COUNT(*) FILTER (WHERE source = 'chat') AS chat_count,
                    COUNT(*) FILTER (WHERE cost_tier = 'free') AS free_calls,
                    COUNT(*) FILTER (WHERE cost_tier = 'paid') AS paid_calls,
                    COALESCE(SUM(tokens_in), 0)::BIGINT AS tokens_in,
                    COALESCE(SUM(tokens_out), 0)::BIGINT AS tokens_out,
                    COALESCE(SUM(estimated_cost_usd), 0.0)::DOUBLE PRECISION AS estimated_cost_usd,
                    MAX(created_at) AS last_activity_at
             FROM nova_usage_events
             GROUP BY project_id
             ORDER BY last_activity_at DESC",
            &[],
        )
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let mut total_calls = 0i64;
    let mut total_tokens_in = 0i64;
    let mut total_tokens_out = 0i64;
    let mut total_cost = 0.0f64;
    let projects: Vec<Value> = rows
        .into_iter()
        .map(|r| {
            let calls: i64 = r.get(1);
            let tin: i64 = r.get(6);
            let tout: i64 = r.get(7);
            let cost: f64 = r.get(8);
            let last: Option<DateTime<Utc>> = r.get(9);
            total_calls += calls;
            total_tokens_in += tin;
            total_tokens_out += tout;
            total_cost += cost;
            json!({
                "project_id": r.get::<_, String>(0),
                "calls_count": calls,
                "missions_count": r.get::<_, i64>(2),
                "chat_count": r.get::<_, i64>(3),
                "free_calls": r.get::<_, i64>(4),
                "paid_calls": r.get::<_, i64>(5),
                "tokens_in": tin,
                "tokens_out": tout,
                "estimated_cost_usd": (cost * 1_000_000.0).round() / 1_000_000.0,
                "last_activity_at": last.map(|dt| dt.to_rfc3339())
            })
        })
        .collect();

    let recent_rows = db
        .query(
            "SELECT project_id, source, job_id, requested_model, actual_model, cost_tier, privacy_tier,
                    tokens_in, tokens_out, estimated_cost_usd, created_at
             FROM nova_usage_events
             ORDER BY id DESC
             LIMIT 20",
            &[],
        )
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;

    let recent_events: Vec<Value> = recent_rows
        .into_iter()
        .map(|r| {
            let ts: DateTime<Utc> = r.get(10);
            json!({
                "project_id": r.get::<_, String>(0),
                "source": r.get::<_, String>(1),
                "job_id": r.get::<_, Option<String>>(2),
                "requested_model": r.get::<_, String>(3),
                "actual_model": r.get::<_, String>(4),
                "cost_tier": r.get::<_, String>(5),
                "privacy_tier": r.get::<_, String>(6),
                "tokens_in": r.get::<_, i64>(7),
                "tokens_out": r.get::<_, i64>(8),
                "estimated_cost_usd": r.get::<_, f64>(9),
                "created_at": ts.to_rfc3339()
            })
        })
        .collect();

    Ok(Json(json!({
        "ok": true,
        "totals": {
            "calls_count": total_calls,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
            "estimated_cost_usd": (total_cost * 1_000_000.0).round() / 1_000_000.0
        },
        "projects": projects,
        "recent_events": recent_events
    })))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();

    let access_token = std::env::var("UI_ACCESS_TOKEN").expect("UI_ACCESS_TOKEN requis");
    let cookie_secure = std::env::var("UI_COOKIE_SECURE")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(false);
    let eco_mode_default = std::env::var("ECO_MODE_DEFAULT")
        .map(|v| v.eq_ignore_ascii_case("true") || v == "1")
        .unwrap_or(true);
    let openrouter_hard_floor_usd = std::env::var("OPENROUTER_HARD_FLOOR_USD")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(1.00);
    let litellm_url = std::env::var("LITELLM_URL").unwrap_or_else(|_| "http://litellm:4000/v1".into());
    let litellm_key = std::env::var("UI_LITELLM_KEY").unwrap_or_default();
    let crew_url = std::env::var("CREW_URL").unwrap_or_else(|_| "http://crew-orchestrator:8100".into());
    let crew_key = std::env::var("CREW_API_KEY").expect("CREW_API_KEY requis");
    let tools_url = std::env::var("TOOLS_URL").unwrap_or_else(|_| "http://rust-tools:8200".into());
    let tools_key = std::env::var("TOOLS_API_KEY").expect("TOOLS_API_KEY requis");
    let status_file = PathBuf::from(
        std::env::var("STATUS_FILE").unwrap_or_else(|_| "/var/lib/nova-status/autoupdate_status.json".into()),
    );
    let chat_db_url = std::env::var("NOVA_CHAT_DB_URL").ok().filter(|s| !s.trim().is_empty());

    let http = reqwest::Client::builder()
        .timeout(Duration::from_secs(60))
        .user_agent("Nova-UI/1.0.0")
        .build()
        .expect("http client");
    let stream_http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .user_agent("Nova-UI/1.0.0")
        .build()
        .expect("stream http client");

    let state = Arc::new(UiState {
        access_token,
        cookie_secure,
        eco_mode_default,
        openrouter_hard_floor_usd,
        litellm_url,
        litellm_key,
        crew_url,
        crew_key,
        tools_url,
        tools_key,
        status_file,
        chat_db_url,
        chat_db: Arc::new(Mutex::new(None)),
        chat_db_schema_ok: Arc::new(AtomicBool::new(false)),
        http,
        stream_http,
        login_limiter: Arc::new(Mutex::new(LoginRateLimiter::new(5, Duration::from_secs(60)))),
        model_status_cache: Arc::new(Mutex::new(None)),
    });

    let app = Router::new()
        .route("/health", get(health))
        .route("/", get(index))
        .route("/api/openapi", get(openapi_doc))
        .route("/api/auth/login", post(auth_login))
        .route("/api/auth/logout", post(auth_logout))
        .route("/api/auth/me", get(auth_me))
        .route("/api/models", get(api_models))
        .route("/api/models/status", get(api_models_status))
        .route("/api/chat/stream", post(api_chat_stream))
        .route("/api/chat/assist", post(api_chat_assist))
        .route("/api/web/search", post(api_web_search))
        .route("/api/threads", get(api_list_threads).post(api_create_thread))
        .route("/api/threads/{id}", get(api_get_thread).delete(api_delete_thread))
        .route("/api/threads/{id}/messages", post(api_add_thread_message))
        .route("/api/projects", get(api_list_projects).post(api_create_project))
        .route("/api/projects/{name}", delete(api_delete_project))
        .route("/api/projects/{name}/nova-md", get(api_get_nova_md).put(api_put_nova_md))
        .route("/api/projects/{name}/nova-md/generate", post(api_generate_nova_md))
        .route("/api/projects/{name}/git/status", get(api_project_git_status))
        .route("/api/projects/{name}/git/commit", post(api_project_git_commit))
        .route("/api/projects/{name}/import", post(api_project_import))
        .route("/api/projects/{name}/export", get(api_project_export))
        .route("/api/projects/{name}/audit/export", get(api_project_audit_export))
        .route("/api/projects/{name}/preview", get(api_project_preview))
        .route("/api/missions", get(api_list_missions).post(api_create_mission))
        .route("/api/missions/clear", post(api_clear_missions))
        .route("/api/missions/{id}", get(api_get_mission).delete(api_delete_mission))
        .route("/api/missions/{id}/cancel", post(api_cancel_mission))
        .route("/api/missions/{id}/approve", post(api_approve_mission))
        .route("/api/missions/{id}/rollback", post(api_rollback_mission))
        .route("/api/missions/{id}/events", get(api_mission_events))
        .route("/api/workspace/tree", get(api_workspace_tree))
        .route("/api/workspace/repo_map", get(api_workspace_repo_map))
        .route("/api/workspace/file", get(api_workspace_file))
        .route("/api/workspace/search", post(api_workspace_search))
        .route("/api/workspace/exec", post(api_workspace_exec))
        .route("/api/activity", get(api_activity))
        .route("/api/plugins", get(api_plugins))
        .route("/api/plugins/{name}", post(api_run_plugin))
        .route("/api/observability", get(api_observability))
        .route("/api/observability/projects", get(api_observability_projects))
        .route("/api/diagnostic", get(api_diagnostic))
        .route("/api/internal/usage", post(api_internal_usage))
        .layer(RequestBodyLimitLayer::new(28 * 1024 * 1024))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 3000));
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    tracing::info!("Nova UI v1.0.0 listening on {}", addr);
    axum::serve(listener, app.into_make_service_with_connect_info::<SocketAddr>())
        .await
        .unwrap();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normalize_thread_mode_v08() {
        assert_eq!(normalize_thread_mode("chat"), "chat");
        assert_eq!(normalize_thread_mode("CHAT"), "chat");
        assert_eq!(normalize_thread_mode("dev"), "dev");
        assert_eq!(normalize_thread_mode("anything_else"), "dev");
    }

    #[test]
    fn test_constant_time_auth_rate_limiter_and_project_id() {
        let mut h = HeaderMap::new();
        assert!(!is_authorized(&h, "secret123"));
        h.insert(header::AUTHORIZATION, HeaderValue::from_static("Bearer secret123"));
        assert!(is_authorized(&h, "secret123"));

        let mut hc = HeaderMap::new();
        hc.insert(header::COOKIE, HeaderValue::from_static("a=1; nova_session=secret123"));
        assert!(is_authorized(&hc, "secret123"));
        assert!(!is_authorized(&hc, "wrong"));

        let mut lim = LoginRateLimiter::new(3, Duration::from_secs(60));
        assert!(!lim.is_blocked("1.2.3.4"));
        lim.record_failure("1.2.3.4");
        lim.record_failure("1.2.3.4");
        assert!(!lim.is_blocked("1.2.3.4"));
        lim.record_failure("1.2.3.4");
        assert!(lim.is_blocked("1.2.3.4"));
        lim.clear("1.2.3.4");
        assert!(!lim.is_blocked("1.2.3.4"));

        assert!(sanitize_project_id("demo_1").is_ok());
        assert!(sanitize_project_id("../escape").is_err());
    }

    #[test]
    fn test_think_stream_filter_across_chunks() {
        let mut f = ThinkStreamFilter::new();
        let mut out = String::new();
        for part in ["Bon", "<thi", "nk>secret chain", " of thought</th", "ink>jour!"] {
            out.push_str(&f.push(part));
        }
        assert_eq!(out, "Bonjour!");
        assert!(!out.contains("<think>"));
    }

    #[test]
    fn test_secret_redaction_and_tiers_and_stale_credits() {
        let sample = concat!("Authorization: Bearer abcdef1234567890XYZ\nOPENROUTER_API_KEY=", "sk-or-v1-", "1234567890abcdef1234567890\nDB_PASSWORD=\"super_secret_pw\"\n-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0\n-----END PRIVATE KEY-----\n");
        let (clean, count) = redact_secrets(sample);
        assert!(count >= 4, "expected >=4 redactions, got {count}");
        assert!(!clean.contains("abcdef1234567890XYZ"));
        assert!(!clean.contains("sk-or-v1-"));
        assert!(!clean.contains("super_secret_pw"));
        assert!(!clean.contains("MIIEvQIBADANBgkqhkiG9w0"));
        assert!(clean.contains("[REDACTED_SECRET]"));

        assert_eq!(model_tier_meta("coder-free", "").0, "free");
        assert_eq!(model_tier_meta("coder-free", "").1, "zdr");
        assert_eq!(model_tier_meta("audit-free", "").1, "free-standard");
        assert_eq!(model_tier_meta("smart-cloud", "").0, "paid");

        let stale_old = enrich_credits_freshness(
            json!({"available": true, "remaining_usd": 0.5, "updated_at": "2020-01-01T00:00:00Z"}),
            1.0,
        );
        assert_eq!(stale_old["stale"], true);
        assert_eq!(stale_old["floor_triggered"], true);
    }

    #[test]
    fn test_probe_error_classification_and_sensitive_files() {
        assert_eq!(classify_probe_error(404, "No endpoints found").0, "removed_404");
        assert_eq!(classify_probe_error(429, "Rate limit exceeded").0, "rate_limited_429");
        assert_eq!(classify_probe_error(500, "internal").0, "unavailable");

        assert!(is_sensitive_filename(".env"));
        assert!(is_sensitive_filename("config/.env.production"));
        assert!(is_sensitive_filename("keys/nova.key"));
        assert!(is_sensitive_filename("tls/server.pem"));
        assert!(!is_sensitive_filename("src/main.rs"));

        assert_eq!(
            model_tier_meta("crew-autonomous", "openrouter/nvidia/nemotron-3.5-lightning:free").1,
            "free-standard"
        );
        assert_eq!(
            model_tier_meta("crew-autonomous", "ollama_chat/qwen2.5-3b-lxc").1,
            "local"
        );
    }
}
