//! Line-for-line port of livewire_atomizer.bind.resolve_bind
use std::collections::{BTreeMap, HashSet};

use serde_json::{json, Value};

use crate::coverage::{self, CoverageCtx};
use crate::score::{margin_winner, score_languages};

const MEMORY_PATHS: &[&str] = &["<memory>", "<actor>"];

pub fn resolve_bind(
    ctx: &CoverageCtx,
    path: Option<&str>,
    language: Option<&str>,
    source_text: Option<&str>,
    _carrier: Option<&[u8]>,
) -> Value {
    let p = path.unwrap_or("<memory>").to_string();
    let mut payload_error: Option<String> = None;
    let mut candidates: Vec<String> = Vec::new();
    let mut scores: BTreeMap<String, i64> = BTreeMap::new();
    let mut bind_status = "unbound".to_string();
    let mut bound_language: Option<String> = None;

    let man = coverage::load_manifest(ctx);
    let known: HashSet<String> = man
        .get("languages")
        .and_then(|v| v.as_object())
        .map(|o| o.keys().cloned().collect())
        .unwrap_or_default();

    if let Some(language) = language {
        let mut lang = language.to_string();
        if !known.contains(&lang) {
            let lower: BTreeMap<String, String> =
                known.iter().map(|k| (k.to_lowercase(), k.clone())).collect();
            if let Some(k) = lower.get(&lang.to_lowercase()) {
                lang = k.clone();
            }
        }
        candidates = vec![lang.clone()];
        if known.contains(&lang) {
            bind_status = "bound".into();
            bound_language = Some(lang);
        } else {
            bind_status = "unsupported".into();
            payload_error = Some(format!("unknown_language:{language}"));
        }
    } else if MEMORY_PATHS.contains(&p.as_str()) {
        candidates = vec!["python".into()];
        bind_status = "bound".into();
        bound_language = Some("python".into());
    } else {
        candidates = coverage::detect_languages(ctx, &p);

        if candidates.is_empty() {
            bind_status = "unsupported".into();
            if payload_error.is_none() {
                payload_error = Some(format!("unsupported_path:{p}"));
            }
        } else if candidates.len() == 1 {
            bind_status = "bound".into();
            bound_language = Some(candidates[0].clone());
        } else {
            scores = score_languages(ctx, source_text.unwrap_or(""), &candidates);
            if let Some(winner) = margin_winner(&scores) {
                bind_status = "bound".into();
                bound_language = Some(winner);
            } else {
                bind_status = "unbound".into();
                bound_language = None;
            }
        }
    }

    let mut egress = bound_language
        .as_ref()
        .map(|l| coverage::default_egress(ctx, l));

    if let Some(ref bl) = bound_language {
        if coverage::lang_meta(ctx, bl).is_empty() {
            bind_status = "unsupported".into();
            bound_language = None;
            egress = None;
        }
    }

    let mut out = json!({
        "bind_status": bind_status,
        "bound_language": bound_language,
        "candidates": candidates,
        "scores": scores,
        "language": if bind_status == "bound" { bound_language.clone() } else { None },
        "egress": if bind_status == "bound" { egress } else { None::<String> },
        "path": p,
    });
    if let Some(err) = payload_error {
        out.as_object_mut()
            .unwrap()
            .insert("payload_error".into(), Value::String(err));
    }
    out
}
