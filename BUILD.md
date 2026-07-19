# How to build — Livewire Tensor Liquid Surface

**Attribution:** © 2026 Jeremy Harford & Lilian Harford  
**Version:** 1.0.0

## Prerequisites

| Tool | Needed for |
|---|---|
| Python ≥ 3.9 (3.12 recommended on Windows) | API, installer, H2H |
| Rust stable + MSVC Build Tools | Building `tu_gemm` from source |
| maturin (`pip install "maturin>=1.4,<2"`) | `tu_gemm` develop/wheel |
| NVIDIA driver (optional) | GPU seats; not redistributed |

## Prebuilt wheel matrix (honest)

Checked-in / installer-preferred binaries today:

| Artifact | Platform | Python | Notes |
|---|---|---|---|
| `livewire/exclusive_tu/compiled_gemm/native/dist/tu_gemm-*-cp312-cp312-win_amd64.whl` | Windows amd64 | **cp312 only** | Own CUDA/host GEMM |
| `wheels/ternary_alu-*-py3-none-any.whl` | Windows amd64 | embeds **`ternary_alu.cp312-win_amd64.pyd`** | Tag says `py3-none-any` but the extension module is cp312/win |

Other OS / Python versions: build from source (below) or provide additional wheels. Do not claim a universal wheel matrix.

## Build `tu_gemm` (native)

```bat
cd livewire\exclusive_tu\compiled_gemm\native
pip install "maturin>=1.4,<2"
maturin develop --release
rem or: maturin build --release -o dist
```

Requires Rust + MSVC. GPU kernels need a usable NVIDIA driver at runtime (not at pure host-build time for all targets).

## Build / pack `ternary_alu` (owned)

Current tree ships a **prebuilt** `ternary_alu.cp312-win_amd64.pyd` under `owned/ternary_alu/ternary_alu/`.

A search of `Livewire Arithmetic Surface` at vendoring time found **no** `ternary_alu` Rust/C sources to copy. If/when sources are restored into `owned/ternary_alu/`, document the native build here.

Pack the existing extension into `wheels/`:

```bat
cd owned\ternary_alu
build_wheel.cmd
```

## Public API package

```bat
pip install -e API
```

Set `WET_TENSOR_ROOT` to this repo root (or rely on `.tensor_surface_root`).

## Vendored nests

This repo vendors:

- `Livewire Vector Liquid Surface/` (required for nested VPU bind)
- `Livewire Arithmetic Surface/`
- `Livefire Floating Surface/`

Default resolve order for Vector: `WET_VECTOR_ROOT` → `<project_root>/Livewire Vector Liquid Surface` → legacy Wet sibling path.

## Evidence / H2H

```bat
cd livewire\exclusive_tu
full_h2h.cmd --quick
```

Artifact: `livewire/exclusive_tu/data/h2h_full.md`. Non-zero exit ⇒ CORRECTNESS FAIL.

## Production install

```bat
INSTALL.cmd
```

Copies the tree to `%LOCALAPPDATA%\Wet\TensorSurface\`, creates a venv, installs wheels/API, registers `full-h2h`.

## Note on wheel filenames

Checked-in `tu_gemm` wheel: **`tu_gemm-1.0.0-cp312-cp312-win_amd64.whl`** (Windows amd64 / CPython 3.12).
