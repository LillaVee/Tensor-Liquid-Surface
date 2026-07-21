# What Atomizer Rust lab provides (living doc)

Work root: `Experiments/atomizer_rust_lab`.  
Oracle: `Wet/Livewire Atomizer Liquid Surface/livewire_atomizer/`.  
Tonight interpreters: `INTERPRETERS_TONIGHT.json` (**21**).  
Other 68 of the 89: skeleton at `Wet/Atomizer Compiler Extensions/` (stubs only).

## Manifest split

| Set | Meaning |
|---|---|
| **Internal full** | Endocrine tables (~89) — lab/oracle data |
| **Tonight interpreters** | 21 languages we prove in this lab tonight |
| **Compiler Extensions slim tree** | The other 68 — skeleton only for now |

## Surface wiring checklist (per language)

| # | Wire | Meaning |
|---|---|---|
| W1 | Tables | Endocrine has the language |
| W2 | Bind | Sample binds to that language |
| W3 | Atomize | Opcodes/atoms match Python oracle |
| W4 | Surface route / lab pour | `--surface` + `--pour` writes `{surface}/atomizer_pours/{lang}/*.json` (**A2 Option A**). Not Immune `add_node`. Not D8 peel. |
| W5 | Golden | File under `goldens/` |
| W6 | Docs | This file + inventory |

## Currently provided (golden green)

`check_goldens.py` → `SUMMARY failed=0/26` (21 interpreters + 4 markup + rust exception).

### A1-M markup

| language | frontend | golden | W1–W3,W5 | W4 lab pour |
|---|---|---|---|---|
| html | special (`atomize_html`) | `html_div` | yes | **yes** (`check_pour.py`) |
| css | special (`atomize_css`) | `css_color` | yes | **yes** |
| json | special (`atomize_json`) | `json_a1` | yes | **yes** |
| markdown | special (`atomize_markdown`) | `markdown_h1` | yes | **yes** |

### A1-I interpreters

| language | frontend | golden | W1–W3,W5 | W4 lab pour |
|---|---|---|---|---|
| python | AST | `python_x1` | yes | **yes** |
| javascript | token-stream | `javascript_const_x` | yes | **yes** |
| typescript | token-stream | `typescript_const_x` | yes | **yes** |
| ruby | token-stream | `ruby_x1` | yes | **yes** |
| perl | token-stream | `perl_x1` | yes | **yes** |
| php | token-stream | `php_x1` | yes | **yes** |
| lua | token-stream | `lua_x1` | yes | **yes** |
| shell | token-stream | `shell_x1` | yes | **yes** |
| powershell | token-stream | `powershell_x1` | yes | **yes** |
| r | token-stream | `r_x1` | yes | **yes** |
| julia | token-stream | `julia_x1` | yes | **yes** |
| matlab | token-stream | `matlab_x1` | yes | **yes** |
| octave | token-stream | `octave_x1` | yes | **yes** |
| tcl | token-stream | `tcl_x1` | yes | **yes** |
| groovy | token-stream | `groovy_x1` | yes | **yes** |
| starlark | token-stream | `starlark_x1` | yes | **yes** |
| clojure | token-stream | `clojure_def_x` | yes | **yes** |
| scheme | token-stream | `scheme_define_x` | yes | **yes** |
| racket | token-stream | `racket_define_x` | yes | **yes** |
| elixir | token-stream | `elixir_x1` | yes | **yes** |
| erlang | token-stream | `erlang_x1` | yes | **yes** |
| rust *(exception)* | token-stream | `rust_fn_main` | yes | (atomize only; not in pour suite) |

## Lab pour (A2 Option A)

```bat
atomizer --symbol-tables <tables> --surface <dir> atomize --path sample.py --source "x=1" --language python --pour
```

Writes `{surface}/atomizer_pours/{lang}/{id}.json` plus `{id}.new_nodes.json`.  
Re-check: `python scripts\check_pour.py` → `SUMMARY pour_failed=0/25`.

## Re-check

```bat
cd Experiments\atomizer_rust_lab
cargo build
python scripts\gen_goldens.py
python scripts\check_goldens.py
```

Expect `SUMMARY failed=0/26`.

Build tip: if the agent sandbox redirects cargo output, set  
`CARGO_TARGET_DIR` to this lab’s `target` folder before `cargo build`.
