//! Exact port of livewire_atomizer.atomize atomize_html/css/json/markdown.
use regex::Regex;
use serde_json::{json, Number, Value};

use crate::atomize_python::{identity_token, load_opcode_index};
use crate::atomize_token_stream::atomize_token_stream;
use crate::coverage::CoverageCtx;

/// Approximate Python str.splitlines() (same helper shape as atomize_token_stream).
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

fn lines_or_empty(source: &str) -> Vec<&str> {
    let v = splitlines_py(source);
    if v.is_empty() {
        vec![""]
    } else {
        v
    }
}

pub fn atomize_html(ctx: &CoverageCtx, source: &str, path: &str) -> Vec<Value> {
    let idx = load_opcode_index(ctx, "html");
    let re = Regex::new(r"</?([A-Za-z][\w:-]*)").unwrap();
    let mut ops: Vec<Value> = Vec::new();
    for (i, line) in lines_or_empty(source).iter().enumerate() {
        let lineno = (i + 1) as i32;
        for caps in re.captures_iter(line) {
            let m = caps.get(0).unwrap();
            let tag = caps.get(1).unwrap().as_str().to_lowercase();
            let op = format!("html.kw:{tag}");
            if idx.contains_key(&op) {
                ops.push(json!({
                    "opcode": op,
                    "id": identity_token("html", path, lineno, m.start() as i32, "tag"),
                    "args": {"name": tag},
                    "decompile": tag,
                }));
            } else {
                ops.push(json!({
                    "opcode": "html.ast:Element",
                    "id": identity_token("html", path, lineno, m.start() as i32, "Element"),
                    "args": {"name": tag},
                    "decompile": format!("<Element:{tag}>"),
                }));
            }
        }
    }
    if ops.is_empty() {
        atomize_token_stream(ctx, source, path, "html")
    } else {
        ops
    }
}

pub fn atomize_css(ctx: &CoverageCtx, source: &str, path: &str) -> Vec<Value> {
    let idx = load_opcode_index(ctx, "css");
    let re = Regex::new(r"([a-zA-Z-]+)\s*:").unwrap();
    let mut ops: Vec<Value> = Vec::new();
    for (i, line) in lines_or_empty(source).iter().enumerate() {
        let lineno = (i + 1) as i32;
        for caps in re.captures_iter(line) {
            let m = caps.get(0).unwrap();
            let prop = caps.get(1).unwrap().as_str().to_lowercase();
            let op = format!("css.kw:{prop}");
            if idx.contains_key(&op) {
                ops.push(json!({
                    "opcode": op,
                    "id": identity_token("css", path, lineno, m.start() as i32, "prop"),
                    "args": {"name": prop},
                    "decompile": prop,
                }));
            }
        }
    }
    if ops.is_empty() {
        atomize_token_stream(ctx, source, path, "css")
    } else {
        ops
    }
}

fn number_decompile_py(n: &Number) -> String {
    if let Some(i) = n.as_i64() {
        return i.to_string();
    }
    if let Some(u) = n.as_u64() {
        return u.to_string();
    }
    if let Some(f) = n.as_f64() {
        return f.to_string();
    }
    n.to_string()
}

fn walk_json(ops: &mut Vec<Value>, path: &str, node: &Value, ln: i32) {
    match node {
        Value::Object(map) => {
            ops.push(json!({
                "opcode": "json.ast:Object",
                "id": identity_token("json", path, ln, 0, "Object"),
                "args": {},
                "decompile": "<Object>",
            }));
            for (k, v) in map {
                ops.push(json!({
                    "opcode": "json.ast:Member",
                    "id": identity_token("json", path, ln, 0, "Member"),
                    "args": {"name": k},
                    "decompile": format!("<Member:{k}>"),
                }));
                walk_json(ops, path, v, ln);
            }
        }
        Value::Array(arr) => {
            ops.push(json!({
                "opcode": "json.ast:Array",
                "id": identity_token("json", path, ln, 0, "Array"),
                "args": {},
                "decompile": "<Array>",
            }));
            for v in arr {
                walk_json(ops, path, v, ln);
            }
        }
        Value::Bool(b) => {
            ops.push(json!({
                "opcode": "json.ast:Boolean",
                "id": identity_token("json", path, ln, 0, "Boolean"),
                "args": {"value": b},
                "decompile": if *b { "true" } else { "false" },
            }));
        }
        Value::Null => {
            ops.push(json!({
                "opcode": "json.ast:Null",
                "id": identity_token("json", path, ln, 0, "Null"),
                "args": {},
                "decompile": "null",
            }));
        }
        Value::Number(n) => {
            let deco = number_decompile_py(n);
            ops.push(json!({
                "opcode": "json.ast:Number",
                "id": identity_token("json", path, ln, 0, "Number"),
                "args": {"value": n},
                "decompile": deco,
            }));
        }
        Value::String(s) => {
            let clipped: String = s.chars().take(80).collect();
            ops.push(json!({
                "opcode": "json.ast:String",
                "id": identity_token("json", path, ln, 0, "String"),
                "args": {"value": clipped},
                "decompile": "<String>",
            }));
        }
    }
}

pub fn atomize_json(ctx: &CoverageCtx, source: &str, path: &str) -> Vec<Value> {
    match serde_json::from_str::<Value>(source) {
        Ok(data) => {
            let mut ops: Vec<Value> = Vec::new();
            walk_json(&mut ops, path, &data, 1);
            if ops.is_empty() {
                atomize_token_stream(ctx, source, path, "json")
            } else {
                ops
            }
        }
        Err(_) => atomize_token_stream(ctx, source, path, "json"),
    }
}

pub fn atomize_markdown(ctx: &CoverageCtx, source: &str, path: &str) -> Vec<Value> {
    let re = Regex::new(r"(?m)^(#{1,6})\s+").unwrap();
    let mut ops: Vec<Value> = Vec::new();
    for caps in re.captures_iter(source) {
        let m = caps.get(0).unwrap();
        let level = caps.get(1).unwrap().as_str().len() as i32;
        let ln = (source[..m.start()].matches('\n').count() + 1) as i32;
        ops.push(json!({
            "opcode": "markdown.ast:Heading",
            "id": identity_token("markdown", path, ln, 0, "Heading"),
            "args": {"level": level},
            "decompile": format!("<Heading:{level}>"),
        }));
    }
    if source.contains("```") {
        ops.push(json!({
            "opcode": "markdown.ast:CodeBlock",
            "id": identity_token("markdown", path, 1, 0, "CodeBlock"),
            "args": {},
            "decompile": "<CodeBlock>",
        }));
    }
    if ops.is_empty() {
        atomize_token_stream(ctx, source, path, "markdown")
    } else {
        ops
    }
}
