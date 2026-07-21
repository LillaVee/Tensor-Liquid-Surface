//! Port of livewire_atomizer.atomize.atomize_python (+ opcode index helpers).
use std::collections::{HashMap, VecDeque};
use std::fs;

use rustpython_parser::ast::{self, Expr, ExprContext, Ranged, Stmt};
use rustpython_parser::text_size::TextSize;
use rustpython_parser::Parse;
use serde_json::{json, Map, Value};
use sha1::{Digest, Sha1};

use crate::coverage::CoverageCtx;

fn pathhash_py(path: &str) -> String {
    let mut h = Sha1::new();
    h.update(path.as_bytes());
    hex::encode(h.finalize())[..10].to_string()
}

pub fn identity_token(lang: &str, path: &str, lineno: i32, col: i32, kind: &str) -> String {
    format!("llm:{lang}:{}:{lineno}:{col}:{kind}", pathhash_py(path))
}

fn iter_symbol_rows(doc: &Value) -> Vec<Value> {
    let mut rows = doc
        .get("symbols")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if let Some(exts) = doc.get("extensions").and_then(|v| v.as_array()) {
        for ext in exts {
            if ext.get("opcode").is_some() {
                rows.push(ext.clone());
            }
        }
    }
    rows
}

pub fn load_opcode_index(ctx: &CoverageCtx, lang: &str) -> HashMap<String, Value> {
    let man = ctx.manifest();
    let meta = man
        .get("languages")
        .and_then(|v| v.as_object())
        .and_then(|o| o.get(lang))
        .cloned()
        .unwrap_or(Value::Object(Map::new()));
    let dir_name = meta.get("dir").and_then(|v| v.as_str()).unwrap_or(lang);
    let d = ctx.symbol_tables().join(dir_name);
    let mut idx = HashMap::new();
    if !d.is_dir() {
        return idx;
    }
    for ent in walkdir::WalkDir::new(&d).into_iter().filter_map(|e| e.ok()) {
        let p = ent.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(text) = fs::read_to_string(p) else {
            continue;
        };
        let Ok(doc) = serde_json::from_str::<Value>(&text) else {
            continue;
        };
        for sym in iter_symbol_rows(&doc) {
            if let Some(op) = sym.get("opcode").and_then(|v| v.as_str()) {
                idx.insert(op.to_string(), sym);
            }
        }
    }
    idx
}

fn offset_to_line_col(src: &str, offset: TextSize) -> (i32, i32) {
    let off = u32::from(offset) as usize;
    let mut line = 1i32;
    let mut col = 0i32;
    for (i, ch) in src.char_indices() {
        if i >= off {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 0;
        } else {
            col += 1;
        }
    }
    (line, col)
}

#[derive(Clone)]
enum WalkItem {
    Stmt(Stmt),
    Expr(Expr),
    Ctx(&'static str),
}

fn stmt_kind(s: &Stmt) -> &'static str {
    match s {
        Stmt::FunctionDef(_) => "FunctionDef",
        Stmt::AsyncFunctionDef(_) => "AsyncFunctionDef",
        Stmt::ClassDef(_) => "ClassDef",
        Stmt::Return(_) => "Return",
        Stmt::Delete(_) => "Delete",
        Stmt::Assign(_) => "Assign",
        Stmt::TypeAlias(_) => "TypeAlias",
        Stmt::AugAssign(_) => "AugAssign",
        Stmt::AnnAssign(_) => "AnnAssign",
        Stmt::For(_) => "For",
        Stmt::AsyncFor(_) => "AsyncFor",
        Stmt::While(_) => "While",
        Stmt::If(_) => "If",
        Stmt::With(_) => "With",
        Stmt::AsyncWith(_) => "AsyncWith",
        Stmt::Match(_) => "Match",
        Stmt::Raise(_) => "Raise",
        Stmt::Try(_) => "Try",
        Stmt::TryStar(_) => "TryStar",
        Stmt::Assert(_) => "Assert",
        Stmt::Import(_) => "Import",
        Stmt::ImportFrom(_) => "ImportFrom",
        Stmt::Global(_) => "Global",
        Stmt::Nonlocal(_) => "Nonlocal",
        Stmt::Expr(_) => "Expr",
        Stmt::Pass(_) => "Pass",
        Stmt::Break(_) => "Break",
        Stmt::Continue(_) => "Continue",
    }
}

fn expr_kind(e: &Expr) -> &'static str {
    match e {
        Expr::BoolOp(_) => "BoolOp",
        Expr::NamedExpr(_) => "NamedExpr",
        Expr::BinOp(_) => "BinOp",
        Expr::UnaryOp(_) => "UnaryOp",
        Expr::Lambda(_) => "Lambda",
        Expr::IfExp(_) => "IfExp",
        Expr::Dict(_) => "Dict",
        Expr::Set(_) => "Set",
        Expr::ListComp(_) => "ListComp",
        Expr::SetComp(_) => "SetComp",
        Expr::DictComp(_) => "DictComp",
        Expr::GeneratorExp(_) => "GeneratorExp",
        Expr::Await(_) => "Await",
        Expr::Yield(_) => "Yield",
        Expr::YieldFrom(_) => "YieldFrom",
        Expr::Compare(_) => "Compare",
        Expr::Call(_) => "Call",
        Expr::FormattedValue(_) => "FormattedValue",
        Expr::JoinedStr(_) => "JoinedStr",
        Expr::Constant(_) => "Constant",
        Expr::Attribute(_) => "Attribute",
        Expr::Subscript(_) => "Subscript",
        Expr::Starred(_) => "Starred",
        Expr::Name(_) => "Name",
        Expr::List(_) => "List",
        Expr::Tuple(_) => "Tuple",
        Expr::Slice(_) => "Slice",
    }
}

fn stmt_children(s: &Stmt) -> Vec<WalkItem> {
    let mut kids = Vec::new();
    match s {
        Stmt::FunctionDef(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::AsyncFunctionDef(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::ClassDef(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::Return(n) => {
            if let Some(v) = &n.value {
                kids.push(WalkItem::Expr((**v).clone()));
            }
        }
        Stmt::Assign(n) => {
            for t in &n.targets {
                kids.push(WalkItem::Expr(t.clone()));
            }
            kids.push(WalkItem::Expr((*n.value).clone()));
        }
        Stmt::AnnAssign(n) => {
            kids.push(WalkItem::Expr((*n.target).clone()));
            if let Some(v) = &n.value {
                kids.push(WalkItem::Expr((**v).clone()));
            }
        }
        Stmt::AugAssign(n) => {
            kids.push(WalkItem::Expr((*n.target).clone()));
            kids.push(WalkItem::Expr((*n.value).clone()));
        }
        Stmt::For(n) => {
            kids.push(WalkItem::Expr((*n.target).clone()));
            kids.push(WalkItem::Expr((*n.iter).clone()));
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
            for st in &n.orelse {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::AsyncFor(n) => {
            kids.push(WalkItem::Expr((*n.target).clone()));
            kids.push(WalkItem::Expr((*n.iter).clone()));
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
            for st in &n.orelse {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::While(n) => {
            kids.push(WalkItem::Expr((*n.test).clone()));
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
            for st in &n.orelse {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::If(n) => {
            kids.push(WalkItem::Expr((*n.test).clone()));
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
            for st in &n.orelse {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::With(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::AsyncWith(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::Raise(n) => {
            if let Some(v) = &n.exc {
                kids.push(WalkItem::Expr((**v).clone()));
            }
        }
        Stmt::Try(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::TryStar(n) => {
            for st in &n.body {
                kids.push(WalkItem::Stmt(st.clone()));
            }
        }
        Stmt::Assert(n) => kids.push(WalkItem::Expr((*n.test).clone())),
        Stmt::Expr(n) => kids.push(WalkItem::Expr((*n.value).clone())),
        _ => {}
    }
    kids
}

fn expr_children(e: &Expr) -> Vec<WalkItem> {
    let mut kids = Vec::new();
    match e {
        Expr::Name(n) => {
            let ctx = match n.ctx {
                ExprContext::Load => "Load",
                ExprContext::Store => "Store",
                ExprContext::Del => "Del",
            };
            kids.push(WalkItem::Ctx(ctx));
        }
        Expr::Attribute(n) => kids.push(WalkItem::Expr((*n.value).clone())),
        Expr::Await(n) => kids.push(WalkItem::Expr((*n.value).clone())),
        Expr::UnaryOp(n) => kids.push(WalkItem::Expr((*n.operand).clone())),
        Expr::Starred(n) => kids.push(WalkItem::Expr((*n.value).clone())),
        Expr::Call(n) => {
            kids.push(WalkItem::Expr((*n.func).clone()));
            for a in &n.args {
                kids.push(WalkItem::Expr(a.clone()));
            }
        }
        Expr::BinOp(n) => {
            kids.push(WalkItem::Expr((*n.left).clone()));
            kids.push(WalkItem::Expr((*n.right).clone()));
        }
        Expr::Compare(n) => {
            kids.push(WalkItem::Expr((*n.left).clone()));
            for c in &n.comparators {
                kids.push(WalkItem::Expr(c.clone()));
            }
        }
        Expr::BoolOp(n) => {
            for v in &n.values {
                kids.push(WalkItem::Expr(v.clone()));
            }
        }
        Expr::List(n) => {
            for v in &n.elts {
                kids.push(WalkItem::Expr(v.clone()));
            }
        }
        Expr::Tuple(n) => {
            for v in &n.elts {
                kids.push(WalkItem::Expr(v.clone()));
            }
        }
        Expr::Set(n) => {
            for v in &n.elts {
                kids.push(WalkItem::Expr(v.clone()));
            }
        }
        Expr::Dict(n) => {
            for k in n.keys.iter().flatten() {
                kids.push(WalkItem::Expr(k.clone()));
            }
            for v in &n.values {
                kids.push(WalkItem::Expr(v.clone()));
            }
        }
        Expr::Subscript(n) => {
            kids.push(WalkItem::Expr((*n.value).clone()));
            kids.push(WalkItem::Expr((*n.slice).clone()));
        }
        Expr::Lambda(n) => kids.push(WalkItem::Expr((*n.body).clone())),
        Expr::IfExp(n) => {
            kids.push(WalkItem::Expr((*n.test).clone()));
            kids.push(WalkItem::Expr((*n.body).clone()));
            kids.push(WalkItem::Expr((*n.orelse).clone()));
        }
        Expr::Yield(n) => {
            if let Some(v) = &n.value {
                kids.push(WalkItem::Expr((**v).clone()));
            }
        }
        _ => {}
    }
    kids
}

pub fn atomize_python(ctx: &CoverageCtx, source: &str, path: &str) -> Result<Vec<Value>, String> {
    let suite = ast::Suite::parse(source, path).map_err(|e| format!("ast.parse: {e}"))?;
    let idx = load_opcode_index(ctx, "python");
    let mut ops = Vec::new();

    #[derive(Clone)]
    struct Yielded {
        kind: String,
        ln: i32,
        col: i32,
        name: Option<String>,
        import_names: Vec<(String, bool, Option<String>)>, // name, is_from, module
        is_name_load: bool,
    }

    let mut yielded: Vec<Yielded> = Vec::new();
    yielded.push(Yielded {
        kind: "Module".into(),
        ln: 0,
        col: 0,
        name: None,
        import_names: vec![],
        is_name_load: false,
    });

    let mut q: VecDeque<WalkItem> = VecDeque::new();
    for st in suite {
        q.push_back(WalkItem::Stmt(st));
    }

    while let Some(item) = q.pop_front() {
        match item {
            WalkItem::Stmt(s) => {
                let kind = stmt_kind(&s).to_string();
                let (ln, col) = offset_to_line_col(source, s.range().start());
                let name = match &s {
                    Stmt::FunctionDef(n) => Some(n.name.to_string()),
                    Stmt::AsyncFunctionDef(n) => Some(n.name.to_string()),
                    Stmt::ClassDef(n) => Some(n.name.to_string()),
                    _ => None,
                };
                let import_names = match &s {
                    Stmt::Import(n) => n
                        .names
                        .iter()
                        .map(|a| (a.name.to_string(), false, None))
                        .collect(),
                    Stmt::ImportFrom(n) => n
                        .names
                        .iter()
                        .map(|a| {
                            (
                                a.name.to_string(),
                                true,
                                n.module.as_ref().map(|m| m.to_string()),
                            )
                        })
                        .collect(),
                    _ => vec![],
                };
                yielded.push(Yielded {
                    kind,
                    ln,
                    col,
                    name,
                    import_names,
                    is_name_load: false,
                });
                for c in stmt_children(&s) {
                    q.push_back(c);
                }
            }
            WalkItem::Expr(e) => {
                let kind = expr_kind(&e).to_string();
                let (ln, col) = offset_to_line_col(source, e.range().start());
                let (name, is_name_load) = match &e {
                    Expr::Name(n) => (
                        Some(n.id.to_string()),
                        matches!(n.ctx, ExprContext::Load),
                    ),
                    Expr::Attribute(n) => (Some(n.attr.to_string()), false),
                    _ => (None, false),
                };
                yielded.push(Yielded {
                    kind,
                    ln,
                    col,
                    name,
                    import_names: vec![],
                    is_name_load,
                });
                for c in expr_children(&e) {
                    q.push_back(c);
                }
            }
            WalkItem::Ctx(kind) => {
                yielded.push(Yielded {
                    kind: kind.into(),
                    ln: 0,
                    col: 0,
                    name: None,
                    import_names: vec![],
                    is_name_load: false,
                });
            }
        }
    }

    for y in yielded {
        let opcode = format!("py.ast:{}", y.kind);
        let tok = identity_token("python", path, y.ln, y.col, &y.kind);

        for (mod_name, is_from, module) in &y.import_names {
            let mut mod_s = mod_name.clone();
            if *is_from {
                if let Some(m) = module {
                    mod_s = if !mod_name.is_empty() && mod_name != "*" {
                        format!("{m}.{mod_name}")
                    } else {
                        m.clone()
                    };
                }
            }
            let iop = format!("py.import:{mod_s}");
            if idx.contains_key(&iop) {
                ops.push(json!({
                    "opcode": iop,
                    "id": identity_token("python", path, y.ln, y.col, "import"),
                    "args": {"name": mod_s},
                    "decompile": mod_s,
                }));
            }
        }
        if y.is_name_load {
            if let Some(ref id) = y.name {
                let bop = format!("py.builtin:{id}");
                if idx.contains_key(&bop) {
                    ops.push(json!({
                        "opcode": bop,
                        "id": identity_token("python", path, y.ln, y.col, "builtin"),
                        "args": {"name": id},
                        "decompile": id,
                    }));
                }
            }
        }

        let decompile = if let Some(ref n) = y.name {
            format!("<{}:{}>", y.kind, n)
        } else {
            format!("<{}>", y.kind)
        };
        ops.push(json!({
            "opcode": opcode,
            "id": tok,
            "args": {"name": y.name, "lineno": y.ln, "col": y.col},
            "decompile": decompile,
        }));
    }
    Ok(ops)
}
