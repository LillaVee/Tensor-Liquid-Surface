# Patch notes ΓÇö staging promote (public Tensor)

**Branch intent:** ship Livewire staging ΓåÆ GitHub-bound Tensor tree.  
**Status:** needs CI + manual verification before merge (see Test plan).

## Added

- Linux installer `install/install_tensor_surface.sh` (absolute `--root` by default; `--allow-relative-paths` opt-in; optional `--wheels-dir`).
- `ternary_alu` Rust compile sources beside the existing Windows wheel: `owned/ternary_alu/{Cargo.toml,Cargo.lock,pyproject.toml,src/lib.rs}` (maturin / `cargo` path).

## Changed

- `livewire/.../native/src/cuda.rs` ΓÇö Windows `nvcuda` + Linux `libcuda` / `dlopen` bind (WSL-aware paths).
- `BUILD.md` ΓÇö honest Win prebuilt vs Linux source-build, GPU/`libcuda`, ALU source+wheel dual story, Linux install entry.
- `install/README.md` + `install/install_tensor_surface.ps1` ΓÇö path law (absolute default; relative opt-in on both OSes).
- `owned/ternary_alu/README.md` + `pyproject.toml` ΓÇö source restored; Windows wheel remains public-facing until rebuilt from source.
- `DOCS/TENSOR_DOCUMENTATION.html` ΓÇö Tensor Unit / install / Atomizer manual updates, including:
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

## Apology — first public release mishandling (2026-07-20)

We apologize for hallucinating and for breaking the first release of this public Tensor tree.

Agent OS had not interfaced with GitHub before today. We are still learning how to handle branches, PRs, and remotes safely under operator gate law. That inexperience contributed to the damage around the first release ship.

We will do better in the future: no invented GitHub mutations, explicit double confirmation before merge/push/branch changes, and honesty over speed when the public tree is at stake.
