use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    routing::{get, post},
    Json, Router,
};
use rust_tools::security::{check_bearer, safe_workspace_path};
use serde::{Deserialize, Serialize};
use std::{
    net::SocketAddr,
    path::{Path, PathBuf},
    process::Stdio,
    sync::Arc,
    time::Duration,
};
use tokio::process::Command;
use tower_http::trace::TraceLayer;

#[derive(Clone)]
struct SandboxState {
    api_token: String,
    workspace: PathBuf,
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
    45
}

#[derive(Serialize)]
struct ExecResp {
    ok: bool,
    exit_code: i32,
    output: String,
}

fn is_safe_tmp_path(p: &str) -> bool {
    if !p.starts_with("/tmp/") || p.contains("..") || p.contains('\0') {
        return false;
    }
    let rest = &p["/tmp/".len()..];
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '/' | '_' | '-' | '.'))
}

fn check_no_network_or_escape(a: &str) -> Result<(), StatusCode> {
    let low = a.to_ascii_lowercase();
    if low.contains("..")
        || low.starts_with("http://")
        || low.starts_with("https://")
        || low.starts_with("ftp://")
        || low.starts_with("rtmp://")
        || low.starts_with("rtsp://")
        || low.starts_with("tcp://")
        || low.starts_with("udp://")
        || low.starts_with("file:///etc")
        || low.starts_with("file:///proc")
        || low.starts_with("file:///root")
    {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(())
}

/// Validates file-like positional args against `safe_workspace_path` (or safe `/tmp/...` when allow_tmp is true).
fn check_arg_paths_ex(
    workspace: &Path,
    cwd: &Path,
    args: &[String],
    allow_tmp: bool,
) -> Result<(), StatusCode> {
    for a in args {
        if a.is_empty() {
            continue;
        }
        check_no_network_or_escape(a)?;
        // Handle --flag=/path style values
        if let Some((_, rhs)) = a.split_once('=') {
            if a.starts_with('-')
                && (rhs.starts_with('/') || rhs.contains(".."))
                && !(allow_tmp && is_safe_tmp_path(rhs))
            {
                return Err(StatusCode::FORBIDDEN);
            }
            continue;
        }
        if a.starts_with('-') {
            continue;
        }
        if a.starts_with('/') {
            if allow_tmp && is_safe_tmp_path(a) {
                continue;
            }
            return Err(StatusCode::FORBIDDEN);
        }
        let candidate = cwd.join(a);
        if std::fs::symlink_metadata(&candidate).is_ok() {
            let rel_from_ws = candidate
                .strip_prefix(workspace)
                .map_err(|_| StatusCode::FORBIDDEN)?
                .to_string_lossy()
                .to_string();
            safe_workspace_path(workspace, &rel_from_ws, true)?;
        }
    }
    Ok(())
}

fn check_arg_paths(workspace: &Path, cwd: &Path, args: &[String]) -> Result<(), StatusCode> {
    check_arg_paths_ex(workspace, cwd, args, false)
}

fn validate_command(
    workspace: &Path,
    program: &str,
    args: &[String],
    cwd: &Path,
) -> Result<(String, Vec<String>), StatusCode> {
    if args.iter().any(|a| a.contains('\0')) {
        return Err(StatusCode::BAD_REQUEST);
    }

    match program {
        "git" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            let allowed = [
                "status", "diff", "log", "show", "branch", "init", "add", "commit",
                "checkout", "rev-parse", "ls-files", "ls-tree", "reset", "restore",
                "clean", "tag", "stash",
            ];
            if !allowed.contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            if args.iter().any(|a| {
                a.starts_with("--exec-path")
                    || a.starts_with("--git-dir")
                    || a.starts_with("--work-tree")
                    || a == "-c"
                    || a.starts_with("-c=")
                    || a == "--upload-pack"
                    || a == "--receive-pack"
            }) {
                return Err(StatusCode::FORBIDDEN);
            }
            let mut full = vec!["-c".to_string(), "core.hooksPath=/dev/null".to_string()];
            full.extend(args.iter().cloned());
            Ok(("git".to_string(), full))
        }
        "cargo" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            let allowed = [
                "check", "test", "clippy", "fmt", "build", "run", "doc", "metadata", "--version",
            ];
            if !allowed.contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
            Ok(("cargo".to_string(), args.to_vec()))
        }
        "rustc" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" || first == "-V" {
                return Ok(("rustc".to_string(), vec!["--version".to_string()]));
            }
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("rustc".to_string(), args.to_vec()))
        }
        "bun" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" || first == "-v" {
                return Ok(("bun".to_string(), vec!["--version".to_string()]));
            }
            if ["run", "test", "build", "eval"].contains(&first) {
                if first != "eval" {
                    check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
                }
                return Ok(("bun".to_string(), args.to_vec()));
            }
            if first == "-e" || first == "--eval" {
                return Ok(("bun".to_string(), args.to_vec()));
            }
            if first.starts_with('-') {
                return Err(StatusCode::FORBIDDEN);
            }
            safe_workspace_path(cwd, first, false)?;
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("bun".to_string(), args.to_vec()))
        }
        "tsc" => {
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("tsc".to_string(), args.to_vec()))
        }
        "biome" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if !["check", "lint", "format", "ci", "--version"].contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
            Ok(("biome".to_string(), args.to_vec()))
        }
        "esbuild" => {
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("esbuild".to_string(), args.to_vec()))
        }
        "ruff" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if !["check", "format", "--version"].contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
            Ok(("ruff".to_string(), args.to_vec()))
        }
        "pytest" => {
            if args.iter().any(|a| a == "-o" || a.starts_with("--override-ini")) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("pytest".to_string(), args.to_vec()))
        }
        "python3" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" {
                return Ok(("python3".to_string(), vec!["--version".to_string()]));
            }
            if first == "-c" && args.len() >= 2 {
                return Ok(("python3".to_string(), args.to_vec()));
            }
            if first == "-m" {
                let mod_name = args.get(1).map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
                if ![
                    "pytest", "unittest", "py_compile", "json.tool", "base64", "zlib", "gzip",
                ]
                .contains(&mod_name)
                {
                    return Err(StatusCode::FORBIDDEN);
                }
                check_arg_paths_ex(workspace, cwd, &args[2..], true)?;
                return Ok(("python3".to_string(), args.to_vec()));
            }
            if first.starts_with('-') {
                return Err(StatusCode::FORBIDDEN);
            }
            safe_workspace_path(cwd, first, false)?;
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("python3".to_string(), args.to_vec()))
        }
        "node" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" || first == "-v" {
                return Ok(("node".to_string(), vec!["--version".to_string()]));
            }
            if first == "-e" || first == "--eval" {
                return Ok(("node".to_string(), args.to_vec()));
            }
            if first == "--check" || first == "--test" || first == "--experimental-strip-types" {
                if let Some(script) = args.get(1)
                    && !script.starts_with('-')
                {
                    safe_workspace_path(cwd, script, false)?;
                }
                check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
                return Ok(("node".to_string(), args.to_vec()));
            }
            if first.starts_with('-') {
                return Err(StatusCode::FORBIDDEN);
            }
            safe_workspace_path(cwd, first, false)?;
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("node".to_string(), args.to_vec()))
        }
        "npm" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if !["test", "run", "--version"].contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            Ok(("npm".to_string(), args.to_vec()))
        }
        "php" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" || first == "-v" {
                return Ok(("php".to_string(), vec!["--version".to_string()]));
            }
            if first == "-l" && args.len() == 2 {
                let target = &args[1];
                safe_workspace_path(cwd, target, false)?;
                check_arg_paths(workspace, cwd, &args[1..])?;
                return Ok(("php".to_string(), args.to_vec()));
            }
            if first == "-r" && args.len() == 2 {
                return Ok(("php".to_string(), args.to_vec()));
            }
            if !first.starts_with('-') {
                safe_workspace_path(cwd, first, false)?;
                check_arg_paths_ex(workspace, cwd, args, true)?;
                return Ok(("php".to_string(), args.to_vec()));
            }
            Err(StatusCode::FORBIDDEN)
        }
        "ffmpeg" | "ffprobe" | "mediainfo" => {
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok((program.to_string(), args.to_vec()))
        }
        "gcc" | "g++" => {
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok((program.to_string(), args.to_vec()))
        }
        "make" => {
            if args.iter().any(|a| a == "-C" || a.starts_with("--directory")) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok(("make".to_string(), args.to_vec()))
        }
        "openssl" => {
            let sub = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            let allowed = [
                "version", "enc", "dgst", "rand", "base64", "pkey", "x509", "sha256",
                "aes-128-cbc", "aes-256-cbc", "aes-256-gcm", "list", "rsa", "ec", "verify", "asn1parse",
            ];
            if !allowed.contains(&sub) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
            Ok(("openssl".to_string(), args.to_vec()))
        }
        "nova-run" => {
            let bin = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if !bin.starts_with("/tmp/nova-bin/") || !is_safe_tmp_path(bin) {
                return Err(StatusCode::FORBIDDEN);
            }
            check_arg_paths_ex(workspace, cwd, &args[1..], true)?;
            Ok((bin.to_string(), args[1..].to_vec()))
        }
        "jq" | "file" | "xxd" | "sha256sum" | "wc" => {
            check_arg_paths_ex(workspace, cwd, args, true)?;
            Ok((program.to_string(), args.to_vec()))
        }
        "bash" => {
            let first = args.first().map(String::as_str).ok_or(StatusCode::BAD_REQUEST)?;
            if first == "--version" {
                return Ok(("bash".to_string(), vec!["--version".to_string()]));
            }
            if first == "-n" && args.len() == 2 {
                let target = &args[1];
                safe_workspace_path(cwd, target, false)?;
                check_arg_paths(workspace, cwd, &args[1..])?;
                return Ok(("bash".to_string(), args.to_vec()));
            }
            Err(StatusCode::FORBIDDEN)
        }
        _ => Err(StatusCode::FORBIDDEN),
    }
}

async fn health() -> Json<ExecResp> {
    Json(ExecResp {
        ok: true,
        exit_code: 0,
        output: "nova dev-sandbox v3.0 polyglot+sec+perf healthy".into(),
    })
}

async fn run_exec(
    State(st): State<Arc<SandboxState>>,
    headers: HeaderMap,
    Json(req): Json<ExecReq>,
) -> Result<Json<ExecResp>, StatusCode> {
    check_bearer(&headers, &st.api_token)?;
    let canon_ws = std::fs::canonicalize(&st.workspace).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let workdir = safe_workspace_path(&canon_ws, &req.cwd, true)?;
    let (prog, final_args) = validate_command(&canon_ws, &req.program, &req.args, &workdir)?;
    let timeout = Duration::from_secs(req.timeout_secs.clamp(1, 180));

    let _ = std::fs::create_dir_all("/tmp/nova-bin");
    let cargo_jobs = std::env::var("CARGO_BUILD_JOBS").unwrap_or_else(|_| "2".to_string());
    let cargo_target_dir = project_cargo_target_dir(&canon_ws, &workdir);

    let mut cmd = Command::new(&prog);
    cmd.args(&final_args)
        .current_dir(&workdir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true)
        .env_clear()
        .env("PATH", "/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin")
        .env("HOME", "/tmp")
        .env("TMPDIR", "/tmp")
        .env("CARGO_HOME", "/opt/caches/cargo")
        .env("CARGO_TARGET_DIR", &cargo_target_dir)
        .env("CARGO_NET_OFFLINE", "true")
        .env("CARGO_BUILD_JOBS", &cargo_jobs)
        .env("CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUSTFLAGS", "-C link-arg=-fuse-ld=mold")
        .env("RUSTUP_HOME", "/usr/local/rustup")
        .env("PIP_NO_INDEX", "1")
        .env("PIP_FIND_LINKS", "/opt/caches/pip")
        .env("npm_config_offline", "true")
        .env("npm_config_cache", "/opt/caches/npm")
        .env("BUN_INSTALL", "/tmp/.bun")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_AUTHOR_NAME", "Nova")
        .env("GIT_AUTHOR_EMAIL", "nova@local")
        .env("GIT_COMMITTER_NAME", "Nova")
        .env("GIT_COMMITTER_EMAIL", "nova@local");

    let child = cmd.spawn().map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let out = match tokio::time::timeout(timeout, child.wait_with_output()).await {
        Ok(Ok(o)) => o,
        Ok(Err(_)) => return Err(StatusCode::INTERNAL_SERVER_ERROR),
        Err(_) => {
            return Ok(Json(ExecResp {
                ok: false,
                exit_code: 124,
                output: format!("Timeout après {}s", timeout.as_secs()),
            }));
        }
    };

    let code = out.status.code().unwrap_or(-1);
    let mut combined = String::new();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stdout.is_empty() {
        combined.push_str(&stdout);
    }
    if !stderr.is_empty() {
        if !combined.is_empty() {
            combined.push_str("\n--- stderr ---\n");
        }
        combined.push_str(&stderr);
    }
    let truncated: String = combined.chars().take(32_000).collect();

    Ok(Json(ExecResp {
        ok: out.status.success(),
        exit_code: code,
        output: truncated,
    }))
}

#[tokio::main]
async fn main() {
    tracing_subscriber::fmt::init();
    let api_token = std::env::var("SANDBOX_API_KEY").expect("SANDBOX_API_KEY requis");
    let workspace = PathBuf::from(std::env::var("WORKSPACE_DIR").unwrap_or_else(|_| "/workspace".to_string()));
    let state = Arc::new(SandboxState { api_token, workspace });

    let app = Router::new()
        .route("/health", get(health))
        .route("/exec", post(run_exec))
        .layer(TraceLayer::new_for_http())
        .with_state(state);

    let addr = SocketAddr::from(([0, 0, 0, 0], 8201));
    let listener = tokio::net::TcpListener::bind(addr).await.unwrap();
    tracing::info!("Nova dev-sandbox v2.0 listening on {}", addr);
    axum::serve(listener, app).await.unwrap();
}

fn project_cargo_target_dir(canon_ws: &Path, workdir: &Path) -> String {
    let Ok(rel) = workdir.strip_prefix(canon_ws) else {
        return "/tmp/cargo-target".to_string();
    };
    let mut comps = rel.components();
    let (Some(std::path::Component::Normal(first)), Some(std::path::Component::Normal(proj))) =
        (comps.next(), comps.next())
    else {
        return "/tmp/cargo-target".to_string();
    };
    let Some(p) = proj.to_str() else {
        return "/tmp/cargo-target".to_string();
    };
    if first == "projects"
        && !p.is_empty()
        && p.len() <= 100
        && p.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return format!("/tmp/cargo-target/nova-{p}");
    }
    "/tmp/cargo-target".to_string()
}

#[cfg(test)]
mod tests {
    use super::project_cargo_target_dir;
    use std::path::Path;

    #[test]
    fn isolates_cargo_target_dir_per_project() {
        let ws = Path::new("/workspace");
        assert_eq!(
            project_cargo_target_dir(ws, Path::new("/workspace/projects/12345")),
            "/tmp/cargo-target/nova-12345"
        );
        assert_eq!(
            project_cargo_target_dir(ws, Path::new("/workspace/projects/app_1/subcrate")),
            "/tmp/cargo-target/nova-app_1"
        );
        assert_eq!(
            project_cargo_target_dir(ws, Path::new("/workspace/other/dir")),
            "/tmp/cargo-target"
        );
        assert_eq!(
            project_cargo_target_dir(ws, Path::new("/workspace/projects/bad.name")),
            "/tmp/cargo-target"
        );
    }
}
