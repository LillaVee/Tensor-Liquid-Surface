# atomizer_rust_lab (A1)

Line-for-line Rust port lab for `Livewire Atomizer Liquid Surface/livewire_atomizer/`.

## Work root

```
Experiments/atomizer_rust_lab/   ← write here
        ↓ promote (later)
Livewire Tensor staging
        ↓ copy-for-push only
Tensor Liquid Surface → public GitHub
```

Do **not** day-to-day write into `Wet/Tensor Liquid Surface/`.

## Law

- Exact rewrite: no new atomize/bind semantics.
- Roots (`--surface`, `--symbol-tables` / `localroot`) must be **explicit** — no baked-in `C:/Users/.../Wet/...` defaults.
- Python Atomizer + Endocrine tables = read-only oracle.

## Slices

| Slice | Status |
|---|---|
| **A1a** | Scaffold + configurable paths + CLI stub — done |
| **A1b** | bind/coverage/score — done |
| **A1b2** | python `atomize` + `LANGUAGE_INVENTORY.md` (89 langs) — done for python |
| **A1-L** | Prove more languages (not Python-only) for tables/neurons/attractor/tape |
| **A1c** | Goldens vs live Python |
| **A1d** | CLI polish |

See `PLAN_A1.md`.

## Product names

- Cargo bin (always): `atomizer`
- Windows product executable: **Charge Windows Raybeam**
- Linux product executable: **Charge Linux Raybeam**

Stage both after build: `..\scripts\stage_raybeam_bins.ps1` (Windows) or `../scripts/stage_raybeam_bins.sh` (Linux).

## Run (A1a)

```bat
cd path\to\atomizer
cargo build --bin atomizer
cargo run --bin atomizer -- --help
cargo run --bin atomizer -- --symbol-tables "C:\path\to\symbol_tables" paths-show
```

## Goldens (A1c)

```bat
cargo build
python scripts\gen_goldens.py
python scripts\check_goldens.py
```

Expect `SUMMARY failed=0/26` (21 interpreters + html/css/json/markdown + rust exception).

### Lab pour (A2 Option A)

```bat
set CARGO_TARGET_DIR=%CD%\target
cargo build --bin atomizer
python scripts\check_pour.py
```

Expect `SUMMARY pour_failed=0/25`. Use `--surface <dir> --pour` on `atomize` to write under `{surface}\atomizer_pours\`.

If cargo output is redirected by the environment, set `CARGO_TARGET_DIR` to this lab’s `target` before build.
