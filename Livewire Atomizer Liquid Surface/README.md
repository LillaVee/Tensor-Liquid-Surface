# Livewire Atomizer Liquid Surface (Experimental stage — Option C)

**Landing:** Phase 4 Atomizer path **C** — sibling under the Livewire family, outside the Tensor tree.

## Product executables + shared command

There is **one** Atomizer program. The shared command is always `atomizer` (same flags/subcommands on every OS). Each OS also has a product executable name for the same binary:

| OS | Shared command | Product executable (also) |
|---|---|---|
| Windows | `atomizer` / `atomizer.exe` | **Charge Windows Raybeam** (`Charge Windows Raybeam.exe`) |
| Linux | `atomizer` | **Charge Linux Raybeam** |

Manual detail: Tensor `DOCS/TENSOR_DOCUMENTATION.html` → `#atomizer-names`.

Build with `cargo build --release --bin atomizer`, then stage:

```powershell
.\scripts\stage_raybeam_bins.ps1
```

```bash
bash scripts/stage_raybeam_bins.sh
```

Artifacts land under `dist/` (not committed `target/`).

## Layout

| Path | Role |
|---|---|
| `atomizer/` | Portable Rust Atomizer CLI (crate + `[[bin]] name = "atomizer"`) |
| `scripts/` | checkers + Raybeam stage scripts |
| `dist/` | staged `atomizer` + Charge … Raybeam (after stage script) |
| `DOCS/` | Reserved (Tensor manual stays under the Tensor-shaped report tree) |

## Public vs internal

**Public:** Atomizer CLI (dual executable names above) and Tensor manual Atomizer sections.  
**Not public yet** (plan-only — do not document in the public manual): Morrigan, monolith peeler. See `../experiments/ternary_alu_report/PLAN_UTILITIES.md` (internal).

## Law

- Explicit `--surface` / `--symbol-tables` (or env) — no silent absolute defaults.
- Production Livewire trees are read-only until a later write-expand GO.
