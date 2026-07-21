//! Line-for-line port of livewire_atomizer.move_lower (insert_moves + hint rules used by atomize).
use std::collections::HashSet;

use serde_json::{json, Value};

pub const MOVE_OP: &str = "MOVE_TO";

fn hint_to_surface(hint: &str) -> &'static str {
    match hint {
        "llm" => "LLM",
        "ui" => "UI",
        "central" => "CENTRAL",
        _ => "CENTRAL",
    }
}

fn hint_of(atom: &Value) -> String {
    let Some(obj) = atom.as_object() else {
        return "central".into();
    };
    let hint = obj
        .get("surface_hint")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_lowercase();
    if matches!(hint.as_str(), "llm" | "ui" | "central") {
        return hint;
    }
    // LLM_NAMES / UI_NAMES from ast_atomize — keep empty sets for parity on simple assign
    let op = obj
        .get("op")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_uppercase();
    if matches!(op.as_str(), "CALL" | "ASSIGN" | "EXPR" | "EMPTY") {
        return "central".into();
    }
    "central".into()
}

pub fn insert_moves(atoms: &[Value]) -> Vec<Value> {
    if atoms.is_empty() {
        return vec![json!({"op": MOVE_OP, "surface": "CENTRAL", "kind": "move"})];
    }
    let program_targets: HashSet<&str> = ["LLM", "UI", "CENTRAL"].into_iter().collect();
    let mut out = Vec::new();
    let mut current: Option<String> = None;
    for a in atoms {
        let hint = hint_of(a);
        let mut want = hint_to_surface(&hint).to_string();
        if !program_targets.contains(want.as_str()) {
            want = "CENTRAL".into();
        }
        if current.as_deref() != Some(want.as_str()) {
            current = Some(want.clone());
            out.push(json!({"op": MOVE_OP, "surface": want, "kind": "move"}));
        }
        if a.is_object() {
            out.push(a.clone());
        } else {
            out.push(json!({"op": "ATOM", "raw": a, "surface_hint": "central"}));
        }
    }
    out
}
