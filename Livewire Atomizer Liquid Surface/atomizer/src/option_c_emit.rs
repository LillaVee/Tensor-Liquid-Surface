//! Line-for-line port of livewire_atomizer.option_c_emit
use serde_json::{json, Value};

pub fn emit_option_c(opcodes_or_atoms: &[Value]) -> Value {
    let mut canon_rows: Vec<&Value> = Vec::new();
    for row in opcodes_or_atoms {
        let Some(obj) = row.as_object() else {
            continue;
        };
        let kind = obj.get("kind").and_then(|v| v.as_str());
        let rid = obj.get("id");
        if rid.is_none() || rid == Some(&Value::Null) {
            continue;
        }
        if kind == Some("synonym") || kind == Some("move") {
            continue;
        }
        if kind.is_none() || kind == Some("canon") {
            canon_rows.push(row);
        }
    }
    let mut seen = std::collections::HashSet::new();
    let mut ids: Vec<String> = Vec::new();
    for row in &canon_rows {
        let i = row
            .get("id")
            .map(|v| v.as_str().unwrap_or(&v.to_string()).to_string())
            .unwrap_or_default();
        if seen.insert(i.clone()) {
            ids.push(i);
        }
    }
    let rel: Vec<Value> = if ids.len() >= 2 {
        (0..ids.len() - 1)
            .map(|i| json!({"src": ids[i], "dst": ids[i + 1]}))
            .collect()
    } else {
        vec![]
    };
    let mut travel: Vec<Value> = Vec::new();
    let mut prev_lang: Option<String> = None;
    let mut prev_id: Option<String> = None;
    for row in &canon_rows {
        let lang = row
            .get("atom_lang")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let rid = row
            .get("id")
            .map(|v| v.as_str().unwrap_or(&v.to_string()).to_string());
        if let (Some(pl), Some(l), Some(pid), Some(rid)) =
            (prev_lang.as_ref(), lang.as_ref(), prev_id.as_ref(), rid.as_ref())
        {
            if pl != l {
                travel.push(json!({
                    "src": pid,
                    "dst": rid,
                    "from_lang": pl,
                    "to_lang": l,
                    "via": "island",
                }));
            }
        }
        prev_lang = lang;
        prev_id = rid;
    }
    let focus = ids.first().cloned().map(|x| vec![x]).unwrap_or_default();
    json!({
        "schema": "option-c-axes",
        "N": ids,
        "R": [],
        "ABOVE": [],
        "REL": rel,
        "TRAVEL": travel,
        "D": [],
        "FOCUS": focus,
    })
}
