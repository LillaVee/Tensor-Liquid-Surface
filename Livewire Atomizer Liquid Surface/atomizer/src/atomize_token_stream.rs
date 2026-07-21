//! Line-for-line port of livewire_atomizer.atomize.atomize_token_stream
use regex::Regex;
use serde_json::{json, Value};

use crate::atomize_python::{identity_token, load_opcode_index};
use crate::coverage::{self, CoverageCtx};

fn prefixes(lang: &str) -> Vec<String> {
    vec![
        format!("{lang}.kw"),
        format!("{lang}.std"),
        format!("{lang}.ast"),
        format!("{lang}.builtin"),
        format!("{lang}.jdk"),
        "py.import".into(),
        "py.ast".into(),
        "py.builtin".into(),
        "js.builtin".into(),
        "js.ast".into(),
        "ts.builtin".into(),
        "ts.ast".into(),
        "java.jdk".into(),
        "java.ast".into(),
    ]
}

fn capitalize_like_py(name: &str) -> String {
    let mut c = name.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Approximate Python str.splitlines() for Atomizer inputs.
fn splitlines_py(s: &str) -> Vec<&str> {
    if s.is_empty() {
        return vec![];
    }
    let mut lines: Vec<&str> = s.split('\n').collect();
    if s.ends_with('\n') {
        if lines.last() == Some(&"") {
            lines.pop();
        }
    }
    lines
        .into_iter()
        .map(|l| l.strip_suffix('\r').unwrap_or(l))
        .collect()
}

pub fn atomize_token_stream(
    ctx: &CoverageCtx,
    source: &str,
    path: &str,
    lang: &str,
) -> Vec<Value> {
    let idx = load_opcode_index(ctx, lang);
    let prefs = prefixes(lang);
    let fold = coverage::case_insensitive(ctx, lang);
    let ident = Regex::new(r"[A-Za-z_$#][\w$]*").unwrap();
    let mut ops: Vec<Value> = Vec::new();

    let lines = {
        let v = splitlines_py(source);
        if v.is_empty() {
            vec![""]
        } else {
            v
        }
    };

    for (i, line) in lines.iter().enumerate() {
        let lineno = (i + 1) as i32;
        for m in ident.find_iter(line) {
            let surface = m.as_str();
            let mut name = surface.to_string();
            let mut hit: Option<String> = None;
            let mut casefolded = false;
            for pref in &prefs {
                let cand = format!("{pref}:{name}");
                if idx.contains_key(&cand) {
                    hit = Some(cand);
                    break;
                }
            }
            if hit.is_none() && fold {
                'outer: for pref in &prefs {
                    for cand_name in [
                        name.to_uppercase(),
                        name.to_lowercase(),
                        capitalize_like_py(&name),
                    ] {
                        let cand = format!("{pref}:{cand_name}");
                        if idx.contains_key(&cand) {
                            hit = Some(cand);
                            name = cand_name;
                            casefolded = true;
                            break 'outer;
                        }
                    }
                }
            }
            if let Some(hit) = hit {
                let sym = &idx[&hit];
                let kind = sym
                    .get("kind")
                    .and_then(|v| v.as_str())
                    .unwrap_or("token");
                let mut args = json!({"name": name});
                if casefolded {
                    let o = args.as_object_mut().unwrap();
                    o.insert("surface".into(), json!(surface));
                    o.insert("casefolded".into(), json!(true));
                }
                let deco = sym
                    .get("decompile")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&name)
                    .to_string();
                ops.push(json!({
                    "opcode": hit,
                    "id": identity_token(lang, path, lineno, m.start() as i32, kind),
                    "args": args,
                    "decompile": deco,
                }));
            } else {
                ops.push(json!({
                    "opcode": format!("{lang}.ast:Ident"),
                    "id": identity_token(lang, path, lineno, m.start() as i32, "Ident"),
                    "args": {"name": name},
                    "decompile": format!("<Ident:{name}>"),
                }));
            }
        }
    }
    if ops.is_empty() {
        ops.push(json!({
            "opcode": format!("{lang}.ast:Document"),
            "id": identity_token(lang, path, 1, 0, "Document"),
            "args": {},
            "decompile": "<Document>",
        }));
    }
    ops
}
