use axum::http::{HeaderMap, StatusCode};
use std::{
    net::{IpAddr, SocketAddr},
    path::{Component, Path, PathBuf},
};
use subtle::ConstantTimeEq;
use url::Url;

pub fn check_bearer(headers: &HeaderMap, expected: &str) -> Result<(), StatusCode> {
    if expected.is_empty() {
        return Err(StatusCode::UNAUTHORIZED);
    }
    let auth = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let Some(token) = auth.strip_prefix("Bearer ") else {
        return Err(StatusCode::UNAUTHORIZED);
    };
    if token.len() == expected.len() && bool::from(token.as_bytes().ct_eq(expected.as_bytes())) {
        Ok(())
    } else {
        Err(StatusCode::UNAUTHORIZED)
    }
}

pub fn validate_project_id(id: &str) -> Result<String, StatusCode> {
    let trimmed = id.trim();
    if trimmed.is_empty() || trimmed.len() > 64 {
        return Err(StatusCode::BAD_REQUEST);
    }
    let bytes = trimmed.as_bytes();
    if !bytes[0].is_ascii_alphanumeric() {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'.' || *b == b'_' || *b == b'-')
    {
        return Err(StatusCode::BAD_REQUEST);
    }
    if trimmed.contains("..") {
        return Err(StatusCode::FORBIDDEN);
    }
    Ok(trimmed.to_string())
}

/// Resolves a relative path strictly inside `base` with anti-traversal and `canonicalize` anti-symlink protection.
pub fn safe_workspace_path(base: &Path, rel: &str, allow_root: bool) -> Result<PathBuf, StatusCode> {
    let canon_base = std::fs::canonicalize(base).map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let trimmed = rel.trim();
    if trimmed.is_empty() || trimmed == "." {
        return if allow_root {
            Ok(canon_base)
        } else {
            Err(StatusCode::BAD_REQUEST)
        };
    }

    let p = Path::new(trimmed);
    if p.is_absolute() {
        return Err(StatusCode::FORBIDDEN);
    }

    let mut clean_rel = PathBuf::new();
    for comp in p.components() {
        match comp {
            Component::Normal(seg) => clean_rel.push(seg),
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(StatusCode::FORBIDDEN);
            }
        }
    }
    if clean_rel.as_os_str().is_empty() {
        return if allow_root {
            Ok(canon_base)
        } else {
            Err(StatusCode::BAD_REQUEST)
        };
    }

    let mut cursor = canon_base.clone();
    let mut remaining = Vec::new();
    let mut found_nonexistent = false;

    for comp in clean_rel.components() {
        if let Component::Normal(seg) = comp {
            if found_nonexistent {
                remaining.push(seg.to_os_string());
                continue;
            }
            let next = cursor.join(seg);
            match std::fs::symlink_metadata(&next) {
                Ok(_) => {
                    let resolved = std::fs::canonicalize(&next).map_err(|_| StatusCode::FORBIDDEN)?;
                    if !resolved.starts_with(&canon_base) {
                        return Err(StatusCode::FORBIDDEN);
                    }
                    cursor = resolved;
                }
                Err(_) => {
                    found_nonexistent = true;
                    remaining.push(seg.to_os_string());
                }
            }
        }
    }

    if !cursor.starts_with(&canon_base) {
        return Err(StatusCode::FORBIDDEN);
    }
    for seg in remaining {
        cursor.push(seg);
    }
    Ok(cursor)
}

/// Atomic file write: writes to a temp file in the same directory, syncs, then renames atomically.
pub async fn atomic_write_file(target: &Path, content: &[u8]) -> Result<(), StatusCode> {
    let parent = target.parent().ok_or(StatusCode::INTERNAL_SERVER_ERROR)?;
    tokio::fs::create_dir_all(parent)
        .await
        .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)?;
    let tmp_name = format!(".nova_tmp_{}", uuid::Uuid::new_v4());
    let tmp_path = parent.join(tmp_name);

    let write_res = async {
        use tokio::io::AsyncWriteExt;
        let mut f = tokio::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .await?;
        f.write_all(content).await?;
        f.sync_all().await?;
        drop(f);
        tokio::fs::rename(&tmp_path, target).await?;
        Ok::<(), std::io::Error>(())
    }
    .await;

    if write_res.is_err() {
        let _ = tokio::fs::remove_file(&tmp_path).await;
        return Err(StatusCode::INTERNAL_SERVER_ERROR);
    }
    Ok(())
}

pub fn is_forbidden_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            let oct = v4.octets();
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_broadcast()
                || v4.is_documentation()
                || v4.is_multicast()
                || v4.is_unspecified()
                || oct[0] == 0
                || (oct[0] == 100 && (oct[1] & 0xc0) == 64)
                || (oct[0] == 198 && (oct[1] == 18 || oct[1] == 19))
                || oct[0] >= 240
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_forbidden_ip(IpAddr::V4(mapped));
            }
            let seg = v6.segments();
            v6.is_loopback()
                || v6.is_multicast()
                || v6.is_unspecified()
                || (seg[0] & 0xfe00) == 0xfc00
                || (seg[0] & 0xffc0) == 0xfe80
                || (seg[0] & 0xffc0) == 0xfec0
                || (seg[0] == 0x2001 && seg[1] == 0x0db8)
        }
    }
}

pub fn is_forbidden_hostname(host: &str) -> bool {
    let h = host.trim().trim_end_matches('.').to_ascii_lowercase();
    if h.is_empty() {
        return true;
    }
    if let Ok(ip) = h.trim_matches(|c| c == '[' || c == ']').parse::<IpAddr>() {
        return is_forbidden_ip(ip);
    }
    if !h.contains('.') {
        return true;
    }
    let blocked_suffixes = [
        ".localhost",
        ".local",
        ".internal",
        ".docker",
        ".lan",
        ".home",
        ".arpa",
        ".cluster.local",
    ];
    h == "localhost" || blocked_suffixes.iter().any(|s| h.ends_with(s))
}

pub async fn validate_and_resolve_public_url(
    raw_url: &str,
) -> Result<(Url, String, Vec<SocketAddr>), StatusCode> {
    let parsed = Url::parse(raw_url).map_err(|_| StatusCode::BAD_REQUEST)?;
    if parsed.scheme() != "https" && parsed.scheme() != "http" {
        return Err(StatusCode::BAD_REQUEST);
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(StatusCode::FORBIDDEN);
    }
    let host = parsed.host_str().ok_or(StatusCode::BAD_REQUEST)?.to_string();
    if is_forbidden_hostname(&host) {
        return Err(StatusCode::FORBIDDEN);
    }
    let port = parsed.port_or_known_default().ok_or(StatusCode::BAD_REQUEST)?;

    let resolved: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), port))
        .await
        .map_err(|_| StatusCode::BAD_GATEWAY)?
        .collect();
    if resolved.is_empty() {
        return Err(StatusCode::BAD_GATEWAY);
    }
    for addr in &resolved {
        if is_forbidden_ip(addr.ip()) {
            return Err(StatusCode::FORBIDDEN);
        }
    }
    Ok((parsed, host, resolved))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::{Ipv4Addr, Ipv6Addr};
    use std::os::unix::fs::symlink;

    #[test]
    fn test_ssrf_and_project_id() {
        assert!(is_forbidden_hostname("localhost"));
        assert!(is_forbidden_hostname("litellm"));
        assert!(is_forbidden_hostname("dev-sandbox"));
        assert!(is_forbidden_hostname("169.254.169.254"));
        assert!(is_forbidden_hostname("172.30.0.1"));
        assert!(!is_forbidden_hostname("example.com"));
        assert!(is_forbidden_ip(IpAddr::V4(Ipv4Addr::new(10, 0, 0, 1))));
        assert!(is_forbidden_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(!is_forbidden_ip(IpAddr::V4(Ipv4Addr::new(1, 1, 1, 1))));

        assert!(validate_project_id("demo_app-1").is_ok());
        assert!(validate_project_id("../escape").is_err());
        assert!(validate_project_id("a/b").is_err());
    }

    #[test]
    fn test_safe_workspace_path_and_symlink_escape() {
        let dir = std::env::temp_dir().join(format!("nova_ws_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/ok.txt"), "hello").unwrap();

        assert!(safe_workspace_path(&dir, "sub/ok.txt", false).is_ok());
        assert!(safe_workspace_path(&dir, "sub/new/a.py", false).is_ok());
        assert_eq!(safe_workspace_path(&dir, "../etc/passwd", false), Err(StatusCode::FORBIDDEN));

        let link_file = dir.join("evil_file");
        symlink("/etc/hosts", &link_file).unwrap();
        assert_eq!(safe_workspace_path(&dir, "evil_file", false), Err(StatusCode::FORBIDDEN));

        let link_dir = dir.join("evil_dir");
        symlink("/tmp", &link_dir).unwrap();
        assert_eq!(safe_workspace_path(&dir, "evil_dir/new.txt", false), Err(StatusCode::FORBIDDEN));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn test_atomic_write_leaves_no_temp_files() {
        let dir = std::env::temp_dir().join(format!("nova_atomic_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("file.txt");
        atomic_write_file(&target, b"v1").await.unwrap();
        atomic_write_file(&target, b"v2").await.unwrap();
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "v2");
        let entries: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().collect();
        assert_eq!(entries.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
