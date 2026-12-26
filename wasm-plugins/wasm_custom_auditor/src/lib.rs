use serde::{Deserialize, Serialize};
use std::slice;

#[derive(Deserialize)]
pub struct AuditFileInput {
    pub path: String,
    pub content: String,
}

#[derive(Deserialize)]
pub struct AuditRequest {
    pub files: Vec<AuditFileInput>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct WasmFinding {
    pub severity: String,
    pub rule: String,
    pub location: String,
    pub evidence: String,
    pub remediation: String,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AuditResponse {
    pub engine: String,
    pub scanned_files: usize,
    pub findings: Vec<WasmFinding>,
}

pub fn analyze_files(req: &AuditRequest) -> AuditResponse {
    let mut findings = Vec::new();
    for file in &req.files {
        for (idx, line) in file.content.lines().enumerate() {
            let trimmed = line.trim();
            let lower = trimmed.to_ascii_lowercase();
            let loc = format!("{}:{}", file.path, idx + 1);

            if trimmed.contains("-----BEGIN") && trimmed.contains("PRIVATE KEY") {
                findings.push(WasmFinding {
                    severity: "CRITICAL".into(),
                    rule: "wasm.private_key_material".into(),
                    location: loc.clone(),
                    evidence: trimmed.chars().take(120).collect(),
                    remediation: "Retirer la clé privée du dépôt et utiliser un coffre/env chiffré.".into(),
                });
            }
            if lower.contains("verify=false") || lower.contains("rejectunauthorized: false") {
                findings.push(WasmFinding {
                    severity: "HIGH".into(),
                    rule: "wasm.tls_verification_disabled".into(),
                    location: loc.clone(),
                    evidence: trimmed.chars().take(120).collect(),
                    remediation: "Activer la vérification des certificats TLS (verify=True).".into(),
                });
            }
            if lower.contains("pickle.loads(") || (lower.contains("yaml.load(") && !lower.contains("safeloader")) {
                findings.push(WasmFinding {
                    severity: "HIGH".into(),
                    rule: "wasm.unsafe_deserialization".into(),
                    location: loc.clone(),
                    evidence: trimmed.chars().take(120).collect(),
                    remediation: "Utiliser JSON ou yaml.safe_load() au lieu de pickle/yaml.load non sûr.".into(),
                });
            }
            if lower.contains("hashlib.md5(") || lower.contains("hashlib.sha1(") {
                findings.push(WasmFinding {
                    severity: "MEDIUM".into(),
                    rule: "wasm.weak_hash_algorithm".into(),
                    location: loc.clone(),
                    evidence: trimmed.chars().take(120).collect(),
                    remediation: "Remplacer MD5/SHA1 par SHA-256 ou Argon2id pour les mots de passe.".into(),
                });
            }
            if lower.contains("debug = true") || lower.contains("debug=true") {
                findings.push(WasmFinding {
                    severity: "MEDIUM".into(),
                    rule: "wasm.debug_enabled".into(),
                    location: loc,
                    evidence: trimmed.chars().take(120).collect(),
                    remediation: "Désactiver le mode DEBUG en production et le piloter via variable d'environnement.".into(),
                });
            }
        }
    }

    AuditResponse {
        engine: "wasmtime-sandbox/0.3".into(),
        scanned_files: req.files.len(),
        findings,
    }
}

/// Linear-memory allocator exported to the Wasmtime host (zero WASI, zero FS, zero network).
#[unsafe(no_mangle)]
pub extern "C" fn alloc(len: i32) -> i32 {
    if len <= 0 {
        return 0;
    }
    let mut buf = Vec::<u8>::with_capacity(len as usize);
    let ptr = buf.as_mut_ptr();
    std::mem::forget(buf);
    ptr as usize as i32
}

/// Pure sandboxed entrypoint: takes UTF-8 JSON AuditRequest at (ptr, len), returns packed (out_ptr << 32) | out_len.
#[unsafe(no_mangle)]
pub extern "C" fn audit(ptr: i32, len: i32) -> i64 {
    if ptr <= 0 || len <= 0 {
        return 0;
    }
    let input = unsafe { slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    let resp = match serde_json::from_slice::<AuditRequest>(input) {
        Ok(req) => analyze_files(&req),
        Err(_) => AuditResponse {
            engine: "wasmtime-sandbox/0.3".into(),
            scanned_files: 0,
            findings: vec![],
        },
    };
    let mut out = serde_json::to_vec(&resp).unwrap_or_default();
    let out_ptr = out.as_mut_ptr() as usize as u64;
    let out_len = out.len() as u64;
    std::mem::forget(out);
    ((out_ptr << 32) | (out_len & 0xffff_ffff)) as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_wasm_auditor_detects_vulns() {
        let req = AuditRequest {
            files: vec![AuditFileInput {
                path: "bad.py".into(),
                content: "import pickle, hashlib\nDEBUG = True\nrequests.get(u, verify=False)\npickle.loads(b)\nhashlib.md5(b'x')\n".into(),
            }],
        };
        let res = analyze_files(&req);
        assert_eq!(res.scanned_files, 1);
        assert_eq!(res.findings.len(), 4);
        assert!(res.findings.iter().any(|f| f.rule == "wasm.tls_verification_disabled"));
        assert!(res.findings.iter().any(|f| f.rule == "wasm.unsafe_deserialization"));
    }
}
