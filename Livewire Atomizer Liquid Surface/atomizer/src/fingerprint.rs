//! Line-for-line port of livewire_atomizer.fingerprint
use serde_json::Value;
use sha2::{Digest, Sha256};

fn arg_names(args: &Value) -> Vec<String> {
    let Some(obj) = args.as_object() else {
        return vec![];
    };
    let mut out = Vec::new();
    if let Some(n) = obj.get("name") {
        if !n.is_null() {
            out.push(n.as_str().unwrap_or(&n.to_string()).to_string());
        }
    }
    if let Some(names) = obj.get("names") {
        if let Some(arr) = names.as_array() {
            out.extend(
                arr.iter()
                    .map(|x| x.as_str().unwrap_or(&x.to_string()).to_string()),
            );
        } else if !names.is_null() {
            out.push(names.as_str().unwrap_or(&names.to_string()).to_string());
        }
    }
    out.sort();
    out
}

fn pythonish_dumps(rows: &[Value]) -> String {
    let mut parts = Vec::new();
    for r in rows {
        let op = r.get("opcode").cloned().unwrap_or(Value::Null);
        let names = r
            .get("names")
            .cloned()
            .unwrap_or_else(|| Value::Array(vec![]));
        let names_s = serde_json::to_string(&names).unwrap_or_else(|_| "[]".into());
        let op_s = serde_json::to_string(&op).unwrap_or_else(|_| "null".into());
        parts.push(format!(r#"{{"names":{names_s},"opcode":{op_s}}}"#));
    }
    format!("[{}]", parts.join(","))
}

pub fn fingerprint_canons(atoms: &[Value], host_lang: &str) -> Option<String> {
    let mut rows: Vec<Value> = Vec::new();
    for atom in atoms {
        let Some(obj) = atom.as_object() else {
            continue;
        };
        if obj.get("kind").and_then(|v| v.as_str()) != Some("canon") {
            continue;
        }
        if obj.get("atom_lang").and_then(|v| v.as_str()) != Some(host_lang) {
            continue;
        }
        let names = arg_names(obj.get("args").unwrap_or(&Value::Null));
        rows.push(serde_json::json!({
            "opcode": obj.get("opcode"),
            "names": names,
        }));
    }
    if rows.is_empty() {
        return None;
    }
    let payload = pythonish_dumps(&rows);
    let mut h = Sha256::new();
    h.update(payload.as_bytes());
    Some(hex::encode(h.finalize()))
}
