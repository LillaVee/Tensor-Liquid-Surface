//! A2 Option A — lab pour artifact (CLI product; not in Python Atomizer oracle).
//! Writes atomize JSON under `{surface}/atomizer_pours/{lang}/{id}.json`.
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};
use sha1::{Digest, Sha1};

fn safe_lang(lang: &str) -> String {
    let s: String = lang
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "unknown".into()
    } else {
        s
    }
}

fn pour_id(path: &str, fingerprint: Option<&str>) -> String {
    let mut h = Sha1::new();
    h.update(path.as_bytes());
    let ph = hex::encode(h.finalize());
    let ph10 = &ph[..10.min(ph.len())];
    match fingerprint {
        Some(fp) if fp.len() >= 8 => format!("{ph10}_{}", &fp[..8]),
        _ => format!("{ph10}_nofp"),
    }
}

/// Write full atomize result under surface. Returns pour_path or error string.
pub fn pour_atomize_result(surface: &Path, result: &Value) -> Result<PathBuf, String> {
    if !surface.is_dir() {
        return Err(format!("surface not a directory: {}", surface.display()));
    }
    let lang = result
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap_or("unbound");
    let lang = safe_lang(lang);
    let path = result
        .get("path")
        .and_then(|v| v.as_str())
        .unwrap_or("<memory>");
    let fp = result.get("fingerprint").and_then(|v| v.as_str());
    let id = pour_id(path, fp);

    let dir = surface.join("atomizer_pours").join(&lang);
    fs::create_dir_all(&dir).map_err(|e| format!("create_dir_all: {e}"))?;

    let out_path = dir.join(format!("{id}.json"));
    let text = serde_json::to_string_pretty(result).map_err(|e| format!("serialize: {e}"))?;
    fs::write(&out_path, text.as_bytes()).map_err(|e| format!("write: {e}"))?;

    // Sidecar: new_nodes only
    let side = dir.join(format!("{id}.new_nodes.json"));
    let nodes = result
        .get("new_nodes")
        .cloned()
        .unwrap_or_else(|| json!([]));
    let side_text =
        serde_json::to_string_pretty(&nodes).map_err(|e| format!("serialize nodes: {e}"))?;
    fs::write(&side, side_text.as_bytes()).map_err(|e| format!("write sidecar: {e}"))?;

    Ok(out_path)
}
