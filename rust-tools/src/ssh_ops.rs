use axum::http::StatusCode;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::time::Duration;
use tokio::io::AsyncWriteExt;
use tokio::process::Command;

#[derive(Debug, Clone, Deserialize)]
pub struct SshTargetConfig {
    pub alias: String,
    pub host: String,
    #[serde(default = "default_ssh_port")]
    pub port: u16,
    pub user: String,
    pub key_file: String,
    #[serde(default)]
    pub allow_write: bool,
    #[serde(default)]
    pub description: String,
}

fn default_ssh_port() -> u16 {
    22
}

#[derive(Debug, Clone, Deserialize)]
struct SshTargetsRegistry {
    #[serde(default)]
    targets: Vec<SshTargetConfig>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PublicSshTarget {
    pub alias: String,
    pub host: String,
    pub port: u16,
    pub user: String,
    pub allow_write: bool,
    pub description: String,
    pub key_ready: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SshExecResult {
    pub alias: String,
    pub exit_code: i32,
    pub output: String,
    pub truncated: bool,
}

pub fn default_ssh_dir() -> PathBuf {
    PathBuf::from(std::env::var("NOVA_SSH_DIR").unwrap_or_else(|_| "/opt/nova-ssh".to_string()))
}

pub fn validate_alias(alias: &str) -> Result<&str, StatusCode> {
    let a = alias.trim();
    if a.is_empty() || a.len() > 48 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let bytes = a.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    Ok(a)
}

pub fn validate_ssh_host(host: &str) -> Result<&str, StatusCode> {
    let h = host.trim();
    if h.is_empty() || h.len() > 253 || h.starts_with('-') {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !h
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b':'))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    let low = h.to_ascii_lowercase();
    // Block cloud metadata & loopback targets from agent-driven SSH
    if low == "localhost"
        || low == "127.0.0.1"
        || low == "::1"
        || low == "0.0.0.0"
        || low.starts_with("169.254.")
        || low.starts_with("fe80:")
    {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(h)
}

pub fn validate_ssh_user(user: &str) -> Result<&str, StatusCode> {
    let u = user.trim();
    if u.is_empty() || u.len() > 64 || u.starts_with('-') {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !u
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    Ok(u)
}

pub fn resolve_key_path(ssh_dir: &Path, key_file: &str) -> Result<PathBuf, StatusCode> {
    let kf = key_file.trim();
    if kf.is_empty() || kf.contains('/') || kf.contains('\\') || kf.contains("..") {
        return Err(StatusCode::FORBIDDEN);
    }
    let p = ssh_dir.join(kf);
    let canon_dir = std::fs::canonicalize(ssh_dir).map_err(|_| StatusCode::NOT_FOUND)?;
    let canon_key = std::fs::canonicalize(&p).map_err(|_| StatusCode::NOT_FOUND)?;
    if !canon_key.starts_with(&canon_dir) || !canon_key.is_file() {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(canon_key)
}

pub fn load_targets(ssh_dir: &Path) -> Vec<SshTargetConfig> {
    let reg_path = ssh_dir.join("targets.json");
    let Ok(raw) = std::fs::read_to_string(&reg_path) else {
        return Vec::new();
    };
    let Ok(parsed) = serde_json::from_str::<SshTargetsRegistry>(&raw) else {
        return Vec::new();
    };
    parsed
        .targets
        .into_iter()
        .filter(|t| {
            validate_alias(&t.alias).is_ok()
                && validate_ssh_host(&t.host).is_ok()
                && validate_ssh_user(&t.user).is_ok()
                && t.port >= 1
        })
        .collect()
}

pub fn list_public_targets(ssh_dir: &Path) -> Vec<PublicSshTarget> {
    load_targets(ssh_dir)
        .into_iter()
        .map(|t| {
            let key_ready = resolve_key_path(ssh_dir, &t.key_file).is_ok();
            PublicSshTarget {
                alias: t.alias,
                host: t.host,
                port: t.port,
                user: t.user,
                allow_write: t.allow_write,
                description: t.description,
                key_ready,
            }
        })
        .collect()
}

pub fn is_catastrophic_remote_cmd(cmd: &str) -> bool {
    let low = cmd.to_ascii_lowercase();
    let normalized = low.split_whitespace().collect::<Vec<_>>().join(" ");
    let bad_patterns = [
        "rm -rf / ",
        "rm -rf /*",
        "rm -fr / ",
        "rm -fr /*",
        "rm -rf --no-preserve-root",
        "mkfs.",
        "mkfs ",
        "dd if=",
        ":(){ :|:& };:",
        "> /dev/sd",
        "> /dev/nvme",
        "> /dev/vd",
        "chmod -r 777 /",
        "chown -r ",
        "wipefs ",
        "shred /dev/",
        "drop database",
        "drop table",
        "truncate table",
        "flushall",
        "flushdb",
        "iptables -f",
        "ufw disable",
        "systemctl stop ssh",
        "systemctl disable ssh",
        "rm -rf /var/www",
        "rm -rf /etc",
        "rm -rf /home",
        "rm -rf /opt",
        "rm -rf /root",
        "docker system prune -af --volumes",
        "docker volume rm",
    ];
    if normalized == "rm -rf /" || normalized == "rm -fr /" {
        return true;
    }
    bad_patterns.iter().any(|p| normalized.contains(p))
}

pub fn is_mutating_remote_cmd(cmd: &str) -> bool {
    let low = cmd.to_ascii_lowercase();
    if low.contains('>') || low.contains("<<") {
        return true;
    }
    let write_tokens = [
        "rm ",
        "mv ",
        "cp ",
        "mkdir ",
        "rmdir ",
        "touch ",
        "chmod ",
        "chown ",
        "tee ",
        "sed -i",
        "apt ",
        "apt-get ",
        "yum ",
        "dnf ",
        "apk ",
        "systemctl start",
        "systemctl stop",
        "systemctl restart",
        "systemctl reload",
        "systemctl enable",
        "systemctl disable",
        "service ",
        "docker rm",
        "docker rmi",
        "docker stop",
        "docker kill",
        "docker restart",
        "docker compose up",
        "docker compose down",
        "docker compose restart",
        "docker-compose up",
        "docker-compose down",
        "reboot",
        "shutdown",
        "poweroff",
        "kill ",
        "pkill ",
        "killall ",
        "ufw ",
        "iptables ",
        "useradd ",
        "userdel ",
        "passwd ",
        "pm2 restart",
        "pm2 stop",
        "pm2 delete",
        "pm2 reload",
        "pm2 start",
        "nginx -s ",
        "caddy reload",
        "psql ",
        "mysql ",
        "mongosh ",
        "redis-cli ",
        "git reset",
        "git checkout",
        "git push",
        "git clean",
        "npm install",
        "npm ci",
        "pip install",
        "certbot ",
    ];
    write_tokens.iter().any(|tok| low.contains(tok))
}

pub fn is_protected_system_path(remote_path: &str) -> bool {
    let rp = remote_path.trim();
    let exact = [
        "/etc/passwd",
        "/etc/shadow",
        "/etc/group",
        "/etc/gshadow",
        "/etc/sudoers",
        "/etc/fstab",
        "/etc/ssh/sshd_config",
        "/root/.ssh/authorized_keys",
    ];
    if exact.iter().any(|p| rp == *p) {
        return true;
    }
    rp.starts_with("/boot/") || rp.starts_with("/proc/") || rp.starts_with("/sys/") || rp.starts_with("/dev/")
}

fn backup_slug(remote_path: &str) -> String {
    remote_path
        .trim_start_matches('/')
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | '_') { c } else { '_' })
        .collect::<String>()
}

fn shell_single_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\\''"))
}

pub async fn run_ssh_command(
    ssh_dir: &Path,
    known_hosts_path: &Path,
    alias: &str,
    command: &str,
    timeout_secs: u64,
) -> Result<SshExecResult, (StatusCode, String)> {
    let clean_alias = validate_alias(alias)
        .map_err(|s| (s, "Alias VPS invalide.".to_string()))?;
    let cmd = command.trim();
    if cmd.is_empty() || cmd.len() > 8192 || cmd.contains('\0') {
        return Err((StatusCode::BAD_REQUEST, "Commande SSH vide ou invalide.".to_string()));
    }
    if is_catastrophic_remote_cmd(cmd) {
        return Err((
            StatusCode::FORBIDDEN,
            "Commande destructrice bloquée par le garde-fou sécurité Nova SSH.".to_string(),
        ));
    }

    let targets = load_targets(ssh_dir);
    let target = targets
        .into_iter()
        .find(|t| t.alias == clean_alias)
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("Cible VPS '{clean_alias}' introuvable dans targets.json."),
            )
        })?;

    if !target.allow_write && is_mutating_remote_cmd(cmd) {
        return Err((
            StatusCode::FORBIDDEN,
            format!(
                "Cible '{clean_alias}' configurée en lecture seule (allow_write=false) : commande de modification refusée."
            ),
        ));
    }

    let key_path = resolve_key_path(ssh_dir, &target.key_file).map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Clé SSH introuvable ou invalide pour '{clean_alias}'."),
        )
    })?;

    let eff_timeout = timeout_secs.clamp(5, 60);
    let mut child = Command::new("ssh");
    child
        .arg("-o")
        .arg("BatchMode=yes")
        .arg("-o")
        .arg("ConnectTimeout=8")
        .arg("-o")
        .arg("ServerAliveInterval=10")
        .arg("-o")
        .arg("ServerAliveCountMax=2")
        .arg("-o")
        .arg("StrictHostKeyChecking=accept-new")
        .arg("-o")
        .arg(format!("UserKnownHostsFile={}", known_hosts_path.display()))
        .arg("-o")
        .arg("IdentitiesOnly=yes")
        .arg("-i")
        .arg(&key_path)
        .arg("-p")
        .arg(target.port.to_string())
        .arg("--")
        .arg(format!("{}@{}", target.user, target.host))
        .arg(cmd)
        .kill_on_drop(true);

    let out = tokio::time::timeout(Duration::from_secs(eff_timeout), child.output())
        .await
        .map_err(|_| {
            (
                StatusCode::GATEWAY_TIMEOUT,
                format!("Délai SSH dépassé ({eff_timeout}s) sur '{clean_alias}'."),
            )
        })?
        .map_err(|e| {
            (
                StatusCode::BAD_GATEWAY,
                format!("Impossible de lancer ssh : {e}"),
            )
        })?;

    let exit_code = out.status.code().unwrap_or(-1);
    let mut combined = String::from_utf8_lossy(&out.stdout).to_string();
    let err_txt = String::from_utf8_lossy(&out.stderr);
    if !err_txt.trim().is_empty() {
        if !combined.is_empty() && !combined.ends_with('\n') {
            combined.push('\n');
        }
        combined.push_str("--- stderr ---\n");
        combined.push_str(&err_txt);
    }

    const MAX_OUT: usize = 32_768;
    let truncated = combined.len() > MAX_OUT;
    if truncated {
        let mut end = MAX_OUT;
        while !combined.is_char_boundary(end) {
            end -= 1;
        }
        combined.truncate(end);
        combined.push_str("\n... [sortie SSH tronquée à 32 Ko]");
    }

    Ok(SshExecResult {
        alias: target.alias,
        exit_code,
        output: combined,
        truncated,
    })
}

pub async fn write_ssh_file(
    ssh_dir: &Path,
    known_hosts_path: &Path,
    alias: &str,
    remote_path: &str,
    content: &str,
) -> Result<SshExecResult, (StatusCode, String)> {
    let clean_alias = validate_alias(alias)
        .map_err(|s| (s, "Alias VPS invalide.".to_string()))?;
    let rp = remote_path.trim();
    if rp.is_empty()
        || rp.len() > 512
        || rp.contains('\0')
        || rp.contains('\n')
        || rp.contains('\r')
        || !rp.starts_with('/')
    {
        return Err((
            StatusCode::BAD_REQUEST,
            "Chemin distant invalide (chemin absolu Linux requis, ex: /etc/nginx/conf.d/app.conf).".to_string(),
        ));
    }
    if is_protected_system_path(rp) {
        return Err((
            StatusCode::FORBIDDEN,
            format!("Écriture refusée sur fichier système critique protégé ({rp}) par le garde-fou Nova Safe-Ops."),
        ));
    }
    if content.len() > 524_288 {
        return Err((
            StatusCode::PAYLOAD_TOO_LARGE,
            "Contenu trop volumineux (> 512 Ko).".to_string(),
        ));
    }

    let targets = load_targets(ssh_dir);
    let target = targets
        .into_iter()
        .find(|t| t.alias == clean_alias)
        .ok_or_else(|| {
            (
                StatusCode::NOT_FOUND,
                format!("Cible VPS '{clean_alias}' introuvable dans targets.json."),
            )
        })?;
    if !target.allow_write {
        return Err((
            StatusCode::FORBIDDEN,
            format!("Cible '{clean_alias}' en lecture seule (allow_write=false)."),
        ));
    }
    let key_path = resolve_key_path(ssh_dir, &target.key_file).map_err(|_| {
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Clé SSH introuvable pour '{clean_alias}'."),
        )
    })?;

    let q_path = shell_single_quote(rp);
    let q_tmp = shell_single_quote(&format!("{rp}.nova.tmp"));
    let slug = backup_slug(rp);
    let remote_cmd = format!(
        "set -e; mkdir -p /var/tmp/nova-backups \"$(dirname -- {q_path})\";          BAK='';          if [ -f {q_path} ]; then            TS=$(date -u +%Y%m%dT%H%M%SZ);            BAK=\"/var/tmp/nova-backups/{slug}.$TS.bak\";            cp -p {q_path} \"$BAK\";            ls -1t /var/tmp/nova-backups/{slug}.*.bak 2>/dev/null | tail -n +11 | xargs -r rm -f;          fi;          cat > {q_tmp};          if [ -f {q_path} ]; then chmod --reference={q_path} {q_tmp} 2>/dev/null || true; fi;          mv -f {q_tmp} {q_path};          if [ -n \"$BAK\" ]; then echo \"BACKUP=$BAK\"; else echo \"BACKUP=NEW_FILE\"; fi"
    );

    let mut cmd = Command::new("ssh");
    cmd.arg("-o")
        .arg("BatchMode=yes")
        .arg("-o")
        .arg("ConnectTimeout=8")
        .arg("-o")
        .arg("StrictHostKeyChecking=accept-new")
        .arg("-o")
        .arg(format!("UserKnownHostsFile={}", known_hosts_path.display()))
        .arg("-o")
        .arg("IdentitiesOnly=yes")
        .arg("-i")
        .arg(&key_path)
        .arg("-p")
        .arg(target.port.to_string())
        .arg("--")
        .arg(format!("{}@{}", target.user, target.host))
        .arg(remote_cmd)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|e| {
        (
            StatusCode::BAD_GATEWAY,
            format!("Impossible de lancer ssh : {e}"),
        )
    })?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(content.as_bytes()).await;
        let _ = stdin.shutdown().await;
    }
    let out = tokio::time::timeout(Duration::from_secs(30), child.wait_with_output())
        .await
        .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "Timeout écriture fichier SSH.".to_string()))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Erreur SSH: {e}")))?;

    let exit_code = out.status.code().unwrap_or(-1);
    let out_txt = String::from_utf8_lossy(&out.stdout).trim().to_string();
    let err_txt = String::from_utf8_lossy(&out.stderr).trim().to_string();
    Ok(SshExecResult {
        alias: target.alias,
        exit_code,
        output: if exit_code == 0 {
            format!("OK écriture atomique sur {rp} ({} octets). {out_txt}", content.len())
        } else {
            format!("Échec écriture {rp} (exit={exit_code}): {err_txt}")
        },
        truncated: false,
    })
}

pub async fn rollback_ssh_file(
    ssh_dir: &Path,
    known_hosts_path: &Path,
    alias: &str,
    remote_path: &str,
    backup_path: Option<&str>,
) -> Result<SshExecResult, (StatusCode, String)> {
    let clean_alias = validate_alias(alias).map_err(|s| (s, "Alias VPS invalide.".to_string()))?;
    let rp = remote_path.trim();
    if rp.is_empty() || rp.len() > 512 || rp.contains('\0') || rp.contains('\n') || !rp.starts_with('/') {
        return Err((StatusCode::BAD_REQUEST, "Chemin distant invalide.".to_string()));
    }
    if is_protected_system_path(rp) {
        return Err((StatusCode::FORBIDDEN, format!("Rollback refusé sur fichier système protégé ({rp}).")));
    }
    let targets = load_targets(ssh_dir);
    let target = targets.into_iter().find(|t| t.alias == clean_alias).ok_or_else(|| {
        (StatusCode::NOT_FOUND, format!("Cible VPS '{clean_alias}' introuvable dans targets.json."))
    })?;
    if !target.allow_write {
        return Err((StatusCode::FORBIDDEN, format!("Cible '{clean_alias}' en lecture seule (allow_write=false).")));
    }
    let key_path = resolve_key_path(ssh_dir, &target.key_file).map_err(|_| {
        (StatusCode::INTERNAL_SERVER_ERROR, format!("Clé SSH introuvable pour '{clean_alias}'."))
    })?;

    let q_path = shell_single_quote(rp);
    let slug = backup_slug(rp);
    let remote_cmd = if let Some(bp) = backup_path.map(str::trim).filter(|s| !s.is_empty()) {
        if !bp.starts_with("/var/tmp/nova-backups/") || bp.contains("..") || bp.contains('\n') || bp.contains('\0') {
            return Err((StatusCode::FORBIDDEN, "Chemin de backup hors /var/tmp/nova-backups/ refusé.".to_string()));
        }
        let q_bak = shell_single_quote(bp);
        format!("set -e; [ -f {q_bak} ] || {{ echo 'Backup introuvable'; exit 2; }}; cp -p {q_bak} {q_path}; echo \"RESTORED={bp}\"")
    } else {
        format!(
            "set -e; BAK=$(ls -1t /var/tmp/nova-backups/{slug}.*.bak 2>/dev/null | head -n 1);              [ -n \"$BAK\" ] && [ -f \"$BAK\" ] || {{ echo 'Aucun backup Nova trouvé pour {rp}'; exit 2; }};              cp -p \"$BAK\" {q_path}; echo \"RESTORED=$BAK\""
        )
    };

    let mut cmd = Command::new("ssh");
    cmd.arg("-o").arg("BatchMode=yes")
        .arg("-o").arg("ConnectTimeout=8")
        .arg("-o").arg("StrictHostKeyChecking=accept-new")
        .arg("-o").arg(format!("UserKnownHostsFile={}", known_hosts_path.display()))
        .arg("-o").arg("IdentitiesOnly=yes")
        .arg("-i").arg(&key_path)
        .arg("-p").arg(target.port.to_string())
        .arg("--").arg(format!("{}@{}", target.user, target.host))
        .arg(remote_cmd)
        .kill_on_drop(true);

    let out = tokio::time::timeout(Duration::from_secs(25), cmd.output())
        .await
        .map_err(|_| (StatusCode::GATEWAY_TIMEOUT, "Timeout rollback SSH.".to_string()))?
        .map_err(|e| (StatusCode::BAD_GATEWAY, format!("Erreur SSH: {e}")))?;

    let exit_code = out.status.code().unwrap_or(-1);
    let combined = format!(
        "{} {}",
        String::from_utf8_lossy(&out.stdout).trim(),
        String::from_utf8_lossy(&out.stderr).trim()
    ).trim().to_string();
    Ok(SshExecResult {
        alias: target.alias,
        exit_code,
        output: if exit_code == 0 {
            format!("OK rollback atomique de {rp} ({combined}).")
        } else {
            format!("Échec rollback {rp} (exit={exit_code}): {combined}")
        },
        truncated: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ssh_validators_and_guards() {
        assert!(validate_alias("prod-web_1").is_ok());
        assert!(validate_alias("-bad").is_err());
        assert!(validate_alias("a/b").is_err());

        assert!(validate_ssh_host("203.0.113.10").is_ok());
        assert!(validate_ssh_host("vps.example.com").is_ok());
        assert!(validate_ssh_host("127.0.0.1").is_err());
        assert!(validate_ssh_host("169.254.169.254").is_err());
        assert!(validate_ssh_host("-oProxyCommand=evil").is_err());

        assert!(is_catastrophic_remote_cmd("rm -rf /"));
        assert!(is_catastrophic_remote_cmd("sudo rm -rf /*"));
        assert!(is_catastrophic_remote_cmd("mkfs.ext4 /dev/sda1"));
        assert!(!is_catastrophic_remote_cmd("docker ps && df -h"));

        assert!(is_mutating_remote_cmd("systemctl restart nginx"));
        assert!(is_mutating_remote_cmd("echo hi > /tmp/x"));
        assert!(!is_mutating_remote_cmd("uname -a && uptime && docker ps"));
        assert!(is_catastrophic_remote_cmd("DROP DATABASE demo_app;"));
        assert!(is_catastrophic_remote_cmd("ufw disable"));
        assert!(is_catastrophic_remote_cmd("rm -rf /var/www"));
        assert!(is_mutating_remote_cmd("pm2 reload demo_app"));
        assert!(is_mutating_remote_cmd("nginx -s reload"));
        assert!(is_protected_system_path("/etc/ssh/sshd_config"));
        assert!(is_protected_system_path("/root/.ssh/authorized_keys"));
        assert!(is_protected_system_path("/etc/shadow"));
        assert!(!is_protected_system_path("/etc/nginx/sites-available/demo_app.conf"));
    }

    #[test]
    fn test_load_targets_and_key_confinement() {
        let dir = std::env::temp_dir().join(format!("nova_ssh_test_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("demo.ed25519"), "dummy-key").unwrap();
        std::fs::write(
            dir.join("targets.json"),
            r#"{"targets":[
                {"alias":"prod","host":"203.0.113.10","port":22,"user":"deploy","key_file":"demo.ed25519","allow_write":false,"description":"Prod RO"},
                {"alias":"bad_meta","host":"169.254.169.254","port":22,"user":"root","key_file":"demo.ed25519","allow_write":false,"description":"Blocked"}
            ]}"#,
        )
        .unwrap();

        let pub_list = list_public_targets(&dir);
        assert_eq!(pub_list.len(), 1);
        assert_eq!(pub_list[0].alias, "prod");
        assert!(pub_list[0].key_ready);
        assert!(resolve_key_path(&dir, "../etc/passwd").is_err());
        assert!(resolve_key_path(&dir, "demo.ed25519").is_ok());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
