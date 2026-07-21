//! Port of livewire_atomizer.atomize orchestration (python reconstructive path for A1b2).
use serde_json::{json, Value};

use crate::atomize_markup::{atomize_css, atomize_html, atomize_json, atomize_markdown};
use crate::atomize_python::atomize_python;
use crate::atomize_token_stream::atomize_token_stream;
use crate::bind::resolve_bind;
use crate::coverage::CoverageCtx;
use crate::fingerprint::fingerprint_canons;
use crate::move_lower::{insert_moves, MOVE_OP};
use crate::new_nodes::tag_new_nodes;
use crate::option_c_emit::emit_option_c;

pub fn supported_languages(ctx: &CoverageCtx) -> Vec<String> {
    let mut langs: Vec<String> = ctx
        .manifest()
        .get("languages")
        .and_then(|v| v.as_object())
        .map(|o| o.keys().cloned().collect())
        .unwrap_or_default();
    langs.sort();
    langs
}

fn empty_result(path: &str, bind: &Value, carrier: Option<Value>, pass: bool) -> Value {
    let mut out = json!({
        "ok": true,
        "pass": pass,
        "bind_status": bind.get("bind_status"),
        "bound_language": bind.get("bound_language"),
        "language": bind.get("language"),
        "candidates": bind.get("candidates").cloned().unwrap_or(json!([])),
        "scores": bind.get("scores").cloned().unwrap_or(json!({})),
        "egress": bind.get("egress"),
        "fingerprint": null,
        "opcodes": [],
        "atoms": [],
        "synonyms": [],
        "option_c": null,
        "carrier": carrier,
        "decompiled": "",
        "decompiled_side": "",
        "count": 0,
        "path": path,
        "new_nodes": [],
    });
    if let Some(err) = bind.get("payload_error") {
        out.as_object_mut()
            .unwrap()
            .insert("payload_error".into(), err.clone());
    }
    out
}

fn opcodes_to_atoms(opcodes: &[Value], bound: &str) -> (Vec<Value>, Vec<Value>) {
    let mut atoms = Vec::new();
    let mut synonyms = Vec::new();
    for op in opcodes {
        let atom_lang = op
            .get("atom_lang")
            .and_then(|v| v.as_str())
            .unwrap_or(bound);
        let canon = json!({
            "kind": "canon",
            "atom_lang": atom_lang,
            "opcode": op.get("opcode"),
            "id": op.get("id"),
            "args": op.get("args").cloned().unwrap_or(json!({})),
            "decompile": op.get("decompile"),
        });
        atoms.push(canon);
        let args = op.get("args").and_then(|v| v.as_object());
        if let Some(args) = args {
            if args.get("casefolded").and_then(|v| v.as_bool()) == Some(true)
                && args.get("surface").is_some()
            {
                let syn_id = format!(
                    "{}:syn:{}",
                    op.get("id").and_then(|v| v.as_str()).unwrap_or(""),
                    args.get("surface")
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                );
                let syn = json!({
                    "kind": "synonym",
                    "atom_lang": atom_lang,
                    "opcode": op.get("opcode"),
                    "id": syn_id,
                    "args": {"name": args.get("surface"), "jumps_to": op.get("id")},
                    "decompile": args.get("surface"),
                });
                synonyms.push(syn.clone());
                atoms.push(syn);
            }
        }
    }
    (atoms, synonyms)
}

fn insert_python_moves(atoms: Vec<Value>) -> Vec<Value> {
    let mut mapped = Vec::new();
    for a in &atoms {
        if a.get("kind").and_then(|v| v.as_str()) != Some("canon") {
            mapped.push(a.clone());
            continue;
        }
        let name = a
            .pointer("/args/name")
            .cloned()
            .filter(|v| !v.is_null());
        let names = if let Some(n) = name {
            json!([n])
        } else {
            json!([])
        };
        mapped.push(json!({
            "op": a.get("opcode").and_then(|v| v.as_str()).unwrap_or(""),
            "names": names,
            "surface_hint": "central",
            "_canon": a,
        }));
    }
    let moved = insert_moves(&mapped);
    let mut out = Vec::new();
    for row in moved {
        if row.get("kind").and_then(|v| v.as_str()) == Some("move")
            && row.get("op").and_then(|v| v.as_str()) == Some(MOVE_OP)
        {
            out.push(json!({
                "kind": "move",
                "atom_lang": "python",
                "opcode": MOVE_OP,
                "id": format!("move:{}:{}", row.get("surface").and_then(|v| v.as_str()).unwrap_or(""), out.len()),
                "args": {"surface": row.get("surface")},
                "decompile": format!("<MOVE_TO:{}>", row.get("surface").and_then(|v| v.as_str()).unwrap_or("")),
            }));
        } else if row.get("_canon").is_some() {
            out.push(row.get("_canon").cloned().unwrap());
        } else if matches!(
            row.get("kind").and_then(|v| v.as_str()),
            Some("canon") | Some("synonym") | Some("move")
        ) {
            out.push(row);
        }
    }
    out
}

pub fn decompile(opcodes: &[Value]) -> String {
    let mut lines = Vec::new();
    for row in opcodes {
        let deco = row.get("decompile").cloned().filter(|v| !v.is_null());
        let s = if let Some(d) = deco {
            d.as_str().unwrap_or(&d.to_string()).to_string()
        } else {
            let tok = row
                .get("id")
                .or_else(|| row.get("opcode"))
                .map(|v| v.as_str().unwrap_or(&v.to_string()).to_string())
                .unwrap_or_default();
            format!("<unresolved:{tok}>")
        };
        lines.push(s);
    }
    lines.join("\n")
}

pub fn atomize(
    ctx: &CoverageCtx,
    source: &str,
    path: &str,
    language: Option<&str>,
    carrier: Option<&[u8]>,
) -> Value {
    let bind = resolve_bind(ctx, Some(path), language, Some(source), carrier);
    if bind.get("bind_status").and_then(|v| v.as_str()) != Some("bound")
        || bind.get("language").and_then(|v| v.as_str()).is_none()
    {
        return empty_result(path, &bind, carrier.map(|c| json!(c)), true);
    }
    let bound = bind
        .get("language")
        .and_then(|v| v.as_str())
        .unwrap()
        .to_string();
    let egress = bind
        .get("egress")
        .and_then(|v| v.as_str())
        .unwrap_or("reconstructive")
        .to_string();

    if egress == "carrier" {
        // A1b2: carrier path not fully ported — empty + error if missing bytes
        if carrier.is_none() {
            let mut err = bind.clone();
            let o = err.as_object_mut().unwrap();
            o.insert("bind_status".into(), json!("unbound"));
            o.insert("language".into(), Value::Null);
            o.insert("bound_language".into(), Value::Null);
            o.insert("egress".into(), Value::Null);
            o.insert("payload_error".into(), json!("carrier_bytes_required"));
            return empty_result(path, &err, None, true);
        }
        let mut out = empty_result(path, &bind, carrier.map(|c| json!(c)), true);
        out.as_object_mut().unwrap().insert(
            "option_c".into(),
            json!({"schema":"option-c-axes","N":[],"R":[],"ABOVE":[],"REL":[],"TRAVEL":[],"D":[],"FOCUS":[]}),
        );
        return tag_new_nodes(ctx, out);
    }

    let opcodes = if bound == "python" {
        match atomize_python(ctx, source, path) {
            Ok(ops) => ops,
            Err(exc) => {
                let mut err = bind.clone();
                err.as_object_mut()
                    .unwrap()
                    .insert("payload_error".into(), json!(format!("atomize_failed:{exc}")));
                return empty_result(path, &err, carrier.map(|c| json!(c)), true);
            }
        }
    } else if bound == "html" {
        atomize_html(ctx, source, path)
    } else if bound == "css" {
        atomize_css(ctx, source, path)
    } else if bound == "json" {
        atomize_json(ctx, source, path)
    } else if bound == "markdown" {
        atomize_markdown(ctx, source, path)
    } else if bound == "razor" {
        let mut err = bind.clone();
        err.as_object_mut().unwrap().insert(
            "payload_error".into(),
            json!("atomize_failed:special_frontend_not_ported:razor"),
        );
        return empty_result(path, &err, carrier.map(|c| json!(c)), true);
    } else {
        // Default multilang path (Python _run_lang_atomizer else → atomize_token_stream)
        atomize_token_stream(ctx, source, path, &bound)
    };

    let count = opcodes.len();
    let (mut atoms, synonyms) = opcodes_to_atoms(&opcodes, &bound);
    if bound == "python" {
        atoms = insert_python_moves(atoms);
    }
    let option_c = emit_option_c(&atoms);
    let fp = fingerprint_canons(&atoms, &bound);
    let decompiled = decompile(&opcodes);
    let side = synonyms
        .iter()
        .filter_map(|s| s.get("decompile").and_then(|v| v.as_str()).map(|x| x.to_string()))
        .collect::<Vec<_>>()
        .join("\n");

    let mut out = json!({
        "ok": true,
        "pass": true,
        "bind_status": "bound",
        "bound_language": bound,
        "language": bound,
        "candidates": bind.get("candidates"),
        "scores": bind.get("scores"),
        "egress": egress,
        "fingerprint": fp,
        "opcodes": opcodes,
        "atoms": atoms,
        "synonyms": synonyms,
        "option_c": option_c,
        "carrier": carrier.map(|c| json!(c)),
        "decompiled": decompiled,
        "decompiled_side": side,
        "count": count,
        "path": path,
    });
    if let Some(err) = bind.get("payload_error") {
        out.as_object_mut()
            .unwrap()
            .insert("payload_error".into(), err.clone());
    }
    tag_new_nodes(ctx, out)
}
