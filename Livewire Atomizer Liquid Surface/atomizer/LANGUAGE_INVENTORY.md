# Atomizer language inventory (A1-L)

Purpose: track languages the Atomizer can atomize so atoms-on-tables, neurons-on-atoms,
attractor neuron, and resultant tape have a proven language set — not Python-only.

Work root: `Experiments/atomizer_rust_lab`. Update proven / wiring columns as goldens go green.  
See also: `PROVIDED.md` (what is shipped/proven), `PLAN_A1.md` (A1-I / A1-C).

## Tracks (operator 2026-07-20)

| track | Lab action |
|---|---|
| **interpreter** | **A1-I — expand all**; each needs full **wiring** (W1–W6 in `PLAN_A1.md`) |
| **markup_data** | A1-M — special frontends + token-stream as needed for liquid surfaces |
| **compiler** | **Deferred** to side repo **A1-C** (no new expansion here) |
| **carrier** | Carrier egress; separate path |

Tracks are plan-owned classifications (manifest has no interpreter/compiler field).

**Wiring columns:** `w_bind` / `w_atomize` / `w_surface` / `w_golden` — yes only when that wire is proven for liquid-surface use.

| language | track | in_manifest | bind_detect | atomize_proven | w_bind | w_atomize | w_surface | w_golden | notes |
|---|---|---|---|---|---|---|---|---|---|
| asciidoc | markup_data | yes | |  | | | | | |
| bazel | markup_data | yes | |  | | | | | |
| bibtex | markup_data | yes | |  | | | | | |
| c | compiler | yes | |  | | | | | A1-C later |
| clojure | interpreter | yes | yes | **proven** (clojure_def_x) | yes | yes | partial | yes | token-stream; A1-I golden |
| cmake | markup_data | yes | |  | | | | | |
| cobol | compiler | yes | |  | | | | | A1-C later |
| cpp | compiler | yes | |  | | | | | A1-C later |
| crystal | compiler | yes | |  | | | | | A1-C later |
| csharp | compiler | yes | |  | | | | | A1-C later |
| css | markup_data | yes | |  | | | | | special frontend in Python oracle |
| csv | markup_data | yes | |  | | | | | |
| cuda | compiler | yes | |  | | | | | A1-C later |
| cypher | markup_data | yes | |  | | | | | |
| d | compiler | yes | |  | | | | | A1-C later |
| dart | compiler | yes | |  | | | | | A1-C later |
| diff | markup_data | yes | |  | | | | | |
| dockerfile | markup_data | yes | |  | | | | | |
| dot | markup_data | yes | |  | | | | | |
| dotenv | markup_data | yes | |  | | | | | |
| elixir | interpreter | yes | yes | **proven** (elixir_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| erlang | interpreter | yes | yes | **proven** (erlang_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| fortran | compiler | yes | |  | | | | | A1-C later |
| fsharp | compiler | yes | |  | | | | | A1-C later |
| go | compiler | yes | |  | | | | | A1-C later |
| gradle | markup_data | yes | |  | | | | | |
| graphql | markup_data | yes | |  | | | | | |
| groovy | interpreter | yes | yes | **proven** (groovy_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| haskell | compiler | yes | |  | | | | | A1-C later |
| hcl | markup_data | yes | |  | | | | | |
| html | markup_data | yes | |  | | | | | special frontend in Python oracle |
| ini | markup_data | yes | |  | | | | | |
| ipynb | markup_data | yes | |  | | | | | |
| java | compiler | yes | |  | | | | | A1-C later |
| javascript | interpreter | yes | yes | **proven** (javascript_const_x) | yes | yes | partial | yes | token-stream; A1-I golden |
| json | markup_data | yes | |  | | | | | special frontend in Python oracle |
| jsonld | markup_data | yes | |  | | | | | |
| julia | interpreter | yes | yes | **proven** (julia_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| kotlin | compiler | yes | |  | | | | | A1-C later |
| latex | markup_data | yes | |  | | | | | |
| lua | interpreter | yes | yes | **proven** (lua_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| makefile | markup_data | yes | |  | | | | | |
| markdown | markup_data | yes | |  | | | | | special frontend in Python oracle |
| matlab | interpreter | yes | yes | **proven** (matlab_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| mermaid | markup_data | yes | |  | | | | | |
| nim | compiler | yes | |  | | | | | A1-C later |
| objective_c | compiler | yes | |  | | | | | A1-C later |
| ocaml | compiler | yes | |  | | | | | A1-C later |
| octave | interpreter | yes | yes | **proven** (octave_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| opencl | compiler | yes | |  | | | | | A1-C later |
| option_c | markup_data | yes | |  | | | | | structure axes |
| pascal | compiler | yes | |  | | | | | A1-C later |
| perl | interpreter | yes | yes | **proven** (perl_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| php | interpreter | yes | yes | **proven** (php_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| plist | carrier | yes | |  | | | | | carrier egress |
| powershell | interpreter | yes | yes | **proven** (powershell_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| proto | markup_data | yes | |  | | | | | |
| python | interpreter | yes | yes | **proven** (python_x1) | yes | yes | partial | yes | reconstructive AST; A1-I golden (AST) |
| r | interpreter | yes | yes | **proven** (r_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| racket | interpreter | yes | yes | **proven** (racket_define_x) | yes | yes | partial | yes | token-stream; A1-I golden |
| razor | markup_data | yes | |  | | | | | special frontend + csharp island |
| rst | markup_data | yes | |  | | | | | |
| ruby | interpreter | yes | yes | **proven** (ruby_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| rust | compiler | yes | yes | **proven** (`rust_fn_main`) | yes | yes | partial | yes | exception: early token-stream proof; **no further compilers here** |
| scala | compiler | yes | |  | | | | | A1-C later |
| scheme | interpreter | yes | yes | **proven** (scheme_define_x) | yes | yes | partial | yes | token-stream; A1-I golden |
| shell | interpreter | yes | yes | **proven** (shell_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| solidity | compiler | yes | |  | | | | | A1-C later |
| sql | markup_data | yes | |  | | | | | |
| starlark | interpreter | yes | yes | **proven** (starlark_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| svelte | markup_data | yes | |  | | | | | |
| swift | compiler | yes | |  | | | | | A1-C later |
| systemverilog | compiler | yes | |  | | | | | A1-C later |
| tcl | interpreter | yes | yes | **proven** (tcl_x1) | yes | yes | partial | yes | token-stream; A1-I golden |
| terraform | markup_data | yes | |  | | | | | |
| toml | markup_data | yes | |  | | | | | |
| tsv | markup_data | yes | |  | | | | | |
| turtle | markup_data | yes | |  | | | | | |
| typescript | interpreter | yes | yes | **proven** (typescript_const_x) | yes | yes | partial | yes | token-stream; A1-I golden |
| v | compiler | yes | |  | | | | | A1-C later |
| verilog | compiler | yes | |  | | | | | A1-C later |
| vhdl | compiler | yes | |  | | | | | A1-C later |
| visual_basic | compiler | yes | |  | | | | | A1-C later |
| vue | markup_data | yes | |  | | | | | |
| wasm | carrier | yes | |  | | | | | carrier egress |
| wat | compiler | yes | |  | | | | | A1-C later (text asm) |
| xml | markup_data | yes | |  | | | | | |
| yaml | markup_data | yes | |  | | | | | |
| zig | compiler | yes | |  | | | | | A1-C later |

## Counts

| track | count | proven atomize (this lab) |
|---|---|---|
| interpreter | 21 | **21** (A1-I goldens) |
| markup_data | 37 | 0 |
| compiler | 30 (+ wat) | 1 (rust exception only) |
| carrier | 2 | 0 |
| **manifest total** | **89** | **22** goldens (21 interp + rust) |

Total manifest languages: **89** (live Endocrine/oracle manifest).
