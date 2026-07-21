# How to build — Livewire Tensor Liquid Surface

**Attribution:** © 2026 Jeremy Harford & Lilian Harford  
**Version:** 1.1.0 (API/docs; checked-in wheel filenames may still read 1.0.0)

## Prerequisites

| Tool | Windows | Linux |
|---|---|---|
| Python | ≥ 3.9 (3.12 recommended) | **3.12 recommended** (maturin / PyO3) |
| Rust stable | + MSVC Build Tools | + `build-essential` |
| maturin | `pip install "maturin>=1.4,<2"` | same |
| NVIDIA driver (optional) | GPU seats; not redistributed | same; runtime `libcuda.so` |

## Prebuilt wheel matrix (honest)

Checked-in / installer-preferred binaries today:

| Artifact | Platform | Python | Notes |
|---|---|---|---|
| `livewire/exclusive_tu/compiled_gemm/native/dist/tu_gemm-*-cp312-cp312-win_amd64.whl` | Windows amd64 | **cp312 only** | Own CUDA/host GEMM |
| `wheels/ternary_alu-*-py3-none-any.whl` | Windows amd64 | embeds **cp312/win** extension | Tag may say `py3-none-any`; ABI is win cp312 |

**Linux (checked-in):**  
- `livewire/exclusive_tu/compiled_gemm/native/dist/tu_gemm-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl`  
- `wheels/ternary_alu-1.0.0-cp312-cp312-manylinux_2_34_x86_64.whl`  

Lifted from `Experimental/h2h_linux/wheels` (2026-07-20). You may still **build from source** (below) or pass `--wheels-dir` to `install/install_tensor_surface.sh`. Do not install Windows `.pyd` / `win_amd64` wheels on Linux.

## Build `tu_gemm` (native)

```bat
cd livewire\exclusive_tu\compiled_gemm\native
pip install "maturin>=1.4,<2"
maturin develop --release
rem or: maturin build --release -o dist
```

```bash
cd livewire/exclusive_tu/compiled_gemm/native
pip install "maturin>=1.4,<2"
maturin develop --release
```

CUDA binds at **runtime**: Windows `nvcuda.dll`, Linux `libcuda.so` (WSL: put `/usr/lib/wsl/lib` on `PATH` so `nvidia-smi` / the driver library resolve). NVIDIA components are not redistributed.

## Build / pack `ternary_alu` (owned)

**Source** lives under `owned/ternary_alu/` (`Cargo.toml`, `src/lib.rs`).

```bat
cd owned\ternary_alu
pip install "maturin>=1.4,<2"
maturin develop --release
```

**Windows public-facing wheel** (kept): pack with `build_wheel.cmd` into `wheels/`, or install the checked-in `wheels/ternary_alu-*.whl` until you rebuild from source.

```bat
cd owned\ternary_alu
build_wheel.cmd
```

## Public API package

```bat
pip install -e API
```

Set `WET_TENSOR_ROOT` to this repo root (absolute path preferred), or rely on `.tensor_surface_root`. Optional: `WET_TENSOR_DATA`, `WET_VECTOR_ROOT`.

## Vendored nests

This repo vendors:

- `Livewire Vector Liquid Surface/` (required for nested VPU bind)
- `Livewire Arithmetic Surface/`
- `Livefire Floating Surface/`

Default resolve order for Vector: `WET_VECTOR_ROOT` → `<project_root>/Livewire Vector Liquid Surface` → legacy Wet sibling path.

## Evidence / H2H

**Windows:**

```bat
cd livewire\exclusive_tu
full_h2h.cmd --quick
```

**Linux:**

```bash
export WET_TENSOR_ROOT=/absolute/path/to/this/tree
export PYTHONPATH="$WET_TENSOR_ROOT"
# WSL + GPU:
export PATH="/usr/lib/wsl/lib:$PATH"
cd "$WET_TENSOR_ROOT/livewire/exclusive_tu"
python -u full_h2h.py --quick
# or: python -u full_h2h.py --rescan
```

Artifact: `livewire/exclusive_tu/data/h2h_full.md` (or under `WET_TENSOR_DATA` if set). Non-zero exit ⇒ CORRECTNESS FAIL, except lab Esc **130** after a completed suite when artifacts + CORRECTNESS rollup passed.

## Production install

**Windows:**

```bat
INSTALL.cmd
```

Copies the tree to `%LOCALAPPDATA%\Wet\TensorSurface\`, creates a venv, installs wheels/API, registers `full-h2h`. Relative `-SourceRoot` requires `-AllowRelativePaths`.

**Linux:**

```bash
install/install_tensor_surface.sh --root /absolute/path/to/this/tree
```

Absolute `--root` by default; relative roots require `--allow-relative-paths`. See `install/README.md`.

## Note on wheel filenames

Checked-in `tu_gemm` wheel: **`tu_gemm-1.0.0-cp312-cp312-win_amd64.whl`** (Windows amd64 / CPython 3.12).
