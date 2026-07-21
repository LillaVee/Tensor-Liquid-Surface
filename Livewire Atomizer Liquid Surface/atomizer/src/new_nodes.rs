//! Line-for-line port of livewire_atomizer.new_nodes.tag_new_nodes (post-pass).
use serde_json::{json, Value};

use crate::atomize_python::load_opcode_index;
use crate::coverage::CoverageCtx;

const SCHEMA: &str = "livewire-node/v1";

fn attach_symbol(atom: &Value, idx: &std::collections::HashMap<String, Value>) -> Vec<Value> {
    let mut found = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut candidates = Vec::new();
    if let Some(op) = atom.get("opcode").and_then(|v| v.as_str()) {
        if !op.trim().is_empty() {
            candidates.push(op.trim().to_string());
        }
    }
    let args = atom.get("args").and_then(|v| v.as_object());
    if let Some(args) = args {
        if let Some(name) = args.get("name").and_then(|v| v.as_str()) {
            if !name.trim().is_empty() {
                let lang = atom
                    .get("atom_lang")
                    .and_then(|v| v.as_str())
                    .unwrap_or("");
                if !lang.is_empty() {
                    candidates.push(format!("{lang}.std:{}", name.trim()));
                    candidates.push(format!("{lang}.kw:{}", name.trim()));
                    candidates.push(format!("{lang}.builtin:{}", name.trim()));
                }
                if !name.starts_with("py.") {
                    candidates.push(format!("python.std:{}", name.trim()));
                    candidates.push(format!("py.builtin:{}", name.trim()));
                    candidates.push(format!("py.import:{}", name.trim()));
                }
            }
        }
    }
    for key in candidates {
        if let Some(row) = idx.get(&key) {
            if let Some(obj) = row.as_object() {
                let rid = obj
                    .get("opcode")
                    .and_then(|v| v.as_str())
                    .unwrap_or(&key)
                    .to_string();
                if seen.insert(rid.clone()) {
                    found.push(row.clone());
                }
            }
        }
    }
    found
}

pub fn tag_new_nodes(ctx: &CoverageCtx, result: Value) -> Value {
    let mut out = result;
    let bind = out
        .get("bind_status")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let lang = out
        .get("language")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());
    let egress = out.get("egress").and_then(|v| v.as_str()).unwrap_or("");

    if bind != "bound" || lang.as_deref().unwrap_or("").is_empty() || egress == "carrier" {
        out.as_object_mut()
            .unwrap()
            .insert("new_nodes".into(), json!([]));
        return out;
    }
    let lang = lang.unwrap();
    let path = out.get("path").and_then(|v| v.as_str()).map(|s| s.to_string());
    let idx = load_opcode_index(ctx, &lang);
    let mut nodes = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let atoms = out
        .get("atoms")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for atom in atoms {
        let Some(obj) = atom.as_object() else {
            continue;
        };
        let kind = obj.get("kind").and_then(|v| v.as_str());
        if kind == Some("move") || kind == Some("synonym") {
            continue;
        }
        if !(kind.is_none() || kind == Some("canon") || kind == Some("atom") || kind == Some("node"))
        {
            continue;
        }
        let nid = obj
            .get("id")
            .or_else(|| obj.get("opcode"))
            .and_then(|v| v.as_str())
            .map(|s| s.trim().to_string());
        let Some(nid) = nid else {
            continue;
        };
        if nid.is_empty() || !seen.insert(nid.clone()) {
            continue;
        }
        let symbols = attach_symbol(&atom, &idx);
        let payload = json!({
            "atom": atom,
            "opcode": obj.get("opcode"),
            "atom_lang": obj.get("atom_lang").and_then(|v| v.as_str()).unwrap_or(&lang),
            "args": obj.get("args"),
            "decompile": obj.get("decompile"),
            "symbols": symbols,
            "symbol_count": symbols.len(),
        });
        nodes.push(json!({
            "schema": SCHEMA,
            "id": nid,
            "kind": kind.unwrap_or("canon"),
            "path": path,
            "language": lang,
            "slot": obj.get("slot"),
            "identity_token": nid,
            "opcode": obj.get("opcode"),
            "payload": payload,
        }));
    }
    out.as_object_mut()
        .unwrap()
        .insert("new_nodes".into(), Value::Array(nodes));
    out
}
