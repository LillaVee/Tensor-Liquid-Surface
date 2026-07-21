# ternary_alu (owned)

Harford ternary verdict calculator used by Tensor Surface H2H / thermal grading.

**Owned by** Livewire Tensor Liquid Surface (not a Wet-wide ship).  
**Version:** 1.0.0  
License: LicenseRef-Harford-Tensor-Surface — see project-root `LICENSE` / `NOTICE`.  
Attribution: © 2026 Jeremy Harford & Lilian Harford

## Dual story (source + Windows wheel)

**Compile source (restored):** Rust / maturin under this folder (`Cargo.toml`, `src/lib.rs`, `pyproject.toml`).

```bat
cd owned\ternary_alu
pip install "maturin>=1.4,<2"
maturin develop --release
rem or: maturin build --release -o ..\..\wheels
```

On Linux, build the same way (Python 3.12 recommended). Do not install a Windows `.pyd` onto Linux.

**Public-facing Windows artifact (kept):** pack / install via `wheels/ternary_alu-*.whl` and `build_wheel.cmd` until you rebuild wheels from the Rust sources above. The installer may still prefer the checked-in wheel on Windows.

```bat
cd owned\ternary_alu
build_wheel.cmd
```

Writes `../../wheels/ternary_alu-*.whl`.
