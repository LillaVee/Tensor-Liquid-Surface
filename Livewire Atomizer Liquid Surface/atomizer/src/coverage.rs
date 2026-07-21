//! Line-for-line port of livewire_atomizer.coverage (tables root via AtomizerPaths).
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::paths::AtomizerPaths;

pub const SCORE_MARGIN_MIN: i64 = 2;

#[derive(Debug, Clone)]
pub struct CoverageCtx {
    pub paths: AtomizerPaths,
    manifest: Value,
}

impl CoverageCtx {
    pub fn load(paths: AtomizerPaths) -> Result<Self, String> {
        let man_path = paths.manifest_path();
        let text = fs::read_to_string(&man_path)
            .map_err(|e| format!("load_manifest: {}: {e}", man_path.display()))?;
        let manifest: Value = serde_json::from_str(&text)
            .map_err(|e| format!("load_manifest json: {e}"))?;
        Ok(Self { paths, manifest })
    }

    pub fn manifest(&self) -> &Value {
        &self.manifest
    }

    pub fn symbol_tables(&self) -> &Path {
        self.paths.symbol_tables()
    }
}

pub fn load_manifest(ctx: &CoverageCtx) -> &Value {
    ctx.manifest()
}

pub fn lang_meta(ctx: &CoverageCtx, lang: &str) -> Map<String, Value> {
    let man = load_manifest(ctx);
    let langs = man
        .get("languages")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    if let Some(v) = langs.get(lang) {
        return v.as_object().cloned().unwrap_or_default();
    }
    let lower: BTreeMap<String, String> = langs
        .keys()
        .map(|k| (k.to_lowercase(), k.clone()))
        .collect();
    if let Some(key) = lower.get(&lang.to_lowercase()) {
        return langs
            .get(key)
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
    }
    Map::new()
}

pub fn case_insensitive(ctx: &CoverageCtx, lang: &str) -> bool {
    let meta = lang_meta(ctx, lang);
    if meta.get("case_insensitive").and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    matches!(
        lang.to_lowercase().as_str(),
        "sql" | "fortran" | "cobol" | "cmake" | "cypher" | "pascal" | "visual_basic"
    )
}

pub fn default_egress(ctx: &CoverageCtx, lang: &str) -> String {
    let meta = lang_meta(ctx, lang);
    if let Some(eg) = meta.get("default_egress").and_then(|v| v.as_str()) {
        if !eg.is_empty() {
            return eg.to_string();
        }
    }
    "reconstructive".into()
}

fn split_dotted_suffixes(raw: &str) -> Vec<String> {
    let mut parts = Vec::new();
    let bytes = raw.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' {
            let mut j = i + 1;
            while j < bytes.len() && bytes[j] != b'.' {
                j += 1;
            }
            parts.push(raw[i..j].to_lowercase());
            i = j;
        } else {
            i += 1;
        }
    }
    parts
}

fn multipart_pairs(man: &Value) -> Vec<(Vec<String>, String)> {
    let mut out: Vec<(Vec<String>, String)> = Vec::new();
    let langs = man
        .get("languages")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    for (lang, meta) in &langs {
        let meta = meta.as_object().cloned().unwrap_or_default();
        if let Some(mps) = meta.get("multipart_suffixes").and_then(|v| v.as_array()) {
            for mp in mps {
                if let Some(arr) = mp.as_array() {
                    if !arr.is_empty() {
                        let parts: Vec<String> = arr
                            .iter()
                            .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                            .collect();
                        if !parts.is_empty() {
                            out.push((parts, lang.clone()));
                        }
                    }
                }
            }
        }
    }
    if let Some(root_mp) = man.get("multipart_suffixes") {
        if let Some(obj) = root_mp.as_object() {
            for (key, lang_v) in obj {
                let lang = lang_v.as_str().unwrap_or("").to_string();
                if key.starts_with('.') {
                    let parts = split_dotted_suffixes(key);
                    if !parts.is_empty() {
                        out.push((parts, lang));
                    }
                } else {
                    out.push((vec![key.to_lowercase()], lang));
                }
            }
        } else if let Some(arr) = root_mp.as_array() {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    let parts = obj
                        .get("suffixes")
                        .or_else(|| obj.get("multipart"))
                        .and_then(|v| v.as_array())
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                                .collect::<Vec<_>>()
                        })
                        .unwrap_or_default();
                    let lang = obj
                        .get("language")
                        .or_else(|| obj.get("lang"))
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    if !parts.is_empty() && !lang.is_empty() {
                        out.push((parts, lang));
                    }
                } else if let Some(seq) = item.as_array() {
                    if seq.len() >= 2 {
                        if let Some(last) = seq.last().and_then(|v| v.as_str()) {
                            if !last.starts_with('.') {
                                let parts: Vec<String> = seq[..seq.len() - 1]
                                    .iter()
                                    .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                                    .collect();
                                out.push((parts, last.to_string()));
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// Path suffixes like Path.suffixes in Python (e.g. `.tar.gz` → [`.tar`, `.gz`]).
fn path_suffixes(path: &Path) -> Vec<String> {
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let mut out = Vec::new();
    let mut rest = name.as_str();
    while let Some(i) = rest.rfind('.') {
        if i == 0 {
            break;
        }
        let suf = rest[i..].to_lowercase();
        out.push(suf);
        rest = &rest[..i];
    }
    out.reverse();
    out
}

pub fn detect_languages(ctx: &CoverageCtx, path: &str) -> Vec<String> {
    let p = PathBuf::from(path);
    let name = p
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_string();
    let man = load_manifest(ctx);
    let langs_meta = man
        .get("languages")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();
    let mut found: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    let mut add = |lang: String| {
        if !lang.is_empty() && seen.insert(lang.clone()) {
            found.push(lang);
        }
    };

    for (lang, meta) in &langs_meta {
        let meta = meta.as_object().cloned().unwrap_or_default();
        if let Some(bns) = meta.get("basenames").and_then(|v| v.as_array()) {
            for bn in bns {
                if let Some(b) = bn.as_str() {
                    if name == b || name.to_lowercase() == b.to_lowercase() {
                        add(lang.clone());
                    }
                }
            }
        }
    }

    let suffixes = path_suffixes(&p);
    for (parts, lang) in multipart_pairs(man) {
        let n = parts.len();
        if n > 0 && suffixes.len() >= n && suffixes[suffixes.len() - n..] == parts[..] {
            add(lang);
        }
    }

    // Python Path.suffix — last suffix with leading dot
    let ext = p
        .extension()
        .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
        .unwrap_or_default();
    if !ext.is_empty() {
        for (lang, meta) in &langs_meta {
            let meta = meta.as_object().cloned().unwrap_or_default();
            let exts: HashSet<String> = meta
                .get("extensions")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(|s| s.to_lowercase()))
                        .collect()
                })
                .unwrap_or_default();
            if exts.contains(&ext) {
                add(lang.clone());
            }
        }
    }
    found
}

pub fn detect_language(ctx: &CoverageCtx, path: &str) -> Result<String, String> {
    let hits = detect_languages(ctx, path);
    if hits.is_empty() {
        let p = PathBuf::from(path);
        let ext = p
            .extension()
            .map(|e| format!(".{}", e.to_string_lossy().to_lowercase()))
            .filter(|s| s != ".")
            .unwrap_or_else(|| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_string()
            });
        return Err(format!("unsupported_extension:{ext} path={}", p.display()));
    }
    if hits.len() > 1 {
        return Err(format!(
            "ambiguous_languages:{} path={path}",
            hits.join(",")
        ));
    }
    Ok(hits[0].clone())
}
