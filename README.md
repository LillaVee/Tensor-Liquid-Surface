# Livewire Tensor Liquid Surface

Tensor / matrix unit for the Livewire liquid-surface stack: routed GEMM and elementwise paths, optional GPU residency, and a public Python API (`tensor_surface`).

**Version:** 1.0.0  
**Attribution (required for all uses):** © 2026 Jeremy Harford & Lilian Harford

## Install

**One-click production install (Windows):** double-click [`INSTALL.cmd`](INSTALL.cmd) at the project root (or run [`install/install_tensor_surface.cmd`](install/install_tensor_surface.cmd)).

That copies into `%LOCALAPPDATA%\Wet\TensorSurface\`, sets up a venv, installs dependencies (`NumPy`, `tu_gemm`, owned `ternary_alu`, the `tensor_surface` API), registers `full-h2h` on your user PATH, and runs a tiny API smoke matmul. The development clone is left as-is.

**Dev API:** from this repo root:

```bat
pip install -e API
```

Put this root on `PYTHONPATH`, or set `WET_TENSOR_ROOT`. Marker file: `.tensor_surface_root`.

## Platform / wheel matrix (honest)

| Component | Prebuilt in-tree | Rebuild |
|---|---|---|
| `tu_gemm` | **Windows amd64 + CPython 3.12** wheel under `livewire/exclusive_tu/compiled_gemm/native/dist/` | Rust + MSVC + maturin — see [`BUILD.md`](BUILD.md) |
| `ternary_alu` | Wheel under `wheels/` embedding **`cp312` / `win_amd64` `.pyd`** | Pack with `owned/ternary_alu/build_wheel.cmd`; native sources not currently in-tree |
| `tensor_surface` API | Pure Python (`API/`) | `pip install -e API` |

Checked-in `tu_gemm` wheel: **`tu_gemm-1.0.0-cp312-cp312-win_amd64.whl`** (Windows amd64 / CPython 3.12).

Other platforms need a source build (or additional wheels). GPU seats need a host NVIDIA driver (not redistributed).

Linux x86_64 (CPU only): `tu_gemm` builds from source with a current stable Rust — see [`BUILD.md`](BUILD.md); CI proves the build + NumPy parity on `ubuntu-latest` (`.github/workflows/linux-build.yml`).

## Quick start

```python
import numpy as np
import tensor_surface as ts

print(ts.__version__)  # 1.0.0
tu = ts.boot()
a = np.random.randn(256, 256).astype(np.float32)
b = np.random.randn(256, 256).astype(np.float32)
c = tu.matmul(a, b)
print(tu.status())
tu.close()
```

## Documentation

- **Web manual (current):** https://lillavee.github.io/Tensor-Liquid-Surface/  
  Also: https://lillavee.github.io/Tensor-Liquid-Surface/TENSOR_DOCUMENTATION.html
- In-tree HTML (this checkout): [`DOCS/TENSOR_DOCUMENTATION.html`](DOCS/TENSOR_DOCUMENTATION.html)
- Build notes: [`BUILD.md`](BUILD.md)
- Agent/root notes: [`AGENTS.md`](AGENTS.md)

## Vendored nests

This tree includes mirrors of:

- [`Livewire Vector Liquid Surface/`](Livewire%20Vector%20Liquid%20Surface/) (nested VPU bind target)
- [`Livewire Arithmetic Surface/`](Livewire%20Arithmetic%20Surface/)
- [`Livefire Floating Surface/`](Livefire%20Floating%20Surface/)

## License

Harford Tensor Surface License — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE). Third-party notices live under [`licenses/third_party/`](licenses/third_party/). NVIDIA drivers/CUDA are not redistributed.

## CI / docs site

- GitHub Actions CI (Windows + CPython 3.12): `.github/workflows/ci.yml` — installs wheels + API and runs `API/tests/test_smoke_matmul.py`.
- GitHub Actions CI (Linux x86_64, CPU): `.github/workflows/linux-build.yml` — builds the `tu_gemm` wheel from source, runs `tests/test_linux_parity.py` against NumPy, uploads the wheel artifact.
- GitHub Pages: `.github/workflows/pages.yml` — publishes the current manual to https://lillavee.github.io/Tensor-Liquid-Surface/ (tracks `main`).
- Release tag: create `v1.0.0` **after** the initial commit (not done in-tree until you commit).
