# Patch notes — staging promote (public Tensor)

**Branch intent:** ship Livewire staging → GitHub-bound Tensor tree.  
**Status:** needs CI + manual verification before merge (see Test plan).

## Added

- Linux installer `install/install_tensor_surface.sh` (absolute `--root` by default; `--allow-relative-paths` opt-in; optional `--wheels-dir`).
- `ternary_alu` Rust compile sources beside the existing Windows wheel: `owned/ternary_alu/{Cargo.toml,Cargo.lock,pyproject.toml,src/lib.rs}` (maturin / `cargo` path).

## Changed

- `livewire/.../native/src/cuda.rs` — Windows `nvcuda` + Linux `libcuda` / `dlopen` bind (WSL-aware paths).
- `BUILD.md` — honest Win prebuilt vs Linux source-build, GPU/`libcuda`, ALU source+wheel dual story, Linux install entry.
- `install/README.md` + `install/install_tensor_surface.ps1` — path law (absolute default; relative opt-in on both OSes).
- `owned/ternary_alu/README.md` + `pyproject.toml` — source restored; Windows wheel remains public-facing until rebuilt from source.
- `DOCS/TENSOR_DOCUMENTATION.html` — Tensor Unit / install / Atomizer manual updates, including:
  - Atomizer product names **Charge Windows Raybeam** / **Charge Linux Raybeam** with shared command `atomizer` (`#atomizer-names`)
  - Public wording for symbol-tables (no Endocrine surface name)
  - Embargoed betas remain out of the manual

## Kept (intentionally)

- Windows `wheels/ternary_alu-*.whl` and `owned/ternary_alu/build_wheel.cmd` / package dir.
- `.tensor_surface_root` marker and existing Windows install entrypoints.

## Out of this patch

- Atomizer crate tree (sibling surface; not this Tensor repo).
- Manylinux CI matrix / bare-metal non-WSL GPU proof.
- Deleting the Windows wheel.
