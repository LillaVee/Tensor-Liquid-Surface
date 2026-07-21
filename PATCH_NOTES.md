# Patch notes — Tensor Liquid Surface 1.1.0

**Status:** product/API version 1.1.0. Checked-in native wheel filenames may still say 1.0.0 until rebuilt.

## Added

- Linux installer `install/install_tensor_surface.sh` (absolute `--root` by default; `--allow-relative-paths` opt-in; optional `--wheels-dir`).
- `ternary_alu` Rust compile sources beside the existing Windows wheel: `owned/ternary_alu/{Cargo.toml,Cargo.lock,pyproject.toml,src/lib.rs}`.
- Beginner CLI: `API/tensor_surface/cli.py`, `TENSOR.cmd`, entry points `tensor` / `tls`.
- CI push triggers for `ship/**` on `ci.yml` and `linux-build.yml` (Pages stays `main`/`master` only).
- `tests/test_linux_parity.py` for Linux (and local) NumPy vs `sgemm_host_f32` parity.
- Checked-in Linux wheels (lifted from lab `Experimental/h2h_linux/wheels`):  
  `tu_gemm-…-manylinux_2_34_x86_64.whl` under `livewire/.../native/dist/` and  
  `ternary_alu-…-manylinux_2_34_x86_64.whl` under `wheels/`.  
  Linux installer prefers these in-tree manylinux wheels before a source build.
- **Atomizer source** under `Livewire Atomizer Liquid Surface/` (Rust crate `atomizer/`, Raybeam stage scripts) — open-source tree; product names Charge Windows/Linux Raybeam with shared command `atomizer`.

## Changed

- `livewire/.../native/src/cuda.rs` — Windows `nvcuda` + Linux `libcuda` / `dlopen` (WSL-aware paths).
- `BUILD.md` / `install/README.md` / installers — Win prebuilt vs Linux source-build honesty; path law on both OSes.
- `DOCS/TENSOR_DOCUMENTATION.html` — Tensor Unit / install / Atomizer manual updates, including Charge Windows/Linux Raybeam names with shared command `atomizer`.
- README — GitHub Pages documentation links and patch notes placed immediately after the introduction.

## Kept (intentionally)

- Windows `wheels/ternary_alu-*.whl` and checked-in `tu_gemm-1.0.0-cp312-cp312-win_amd64.whl` artifact names until a deliberate rebuild.
- `.tensor_surface_root` marker and Windows install entrypoints.

## Apology — first public release mishandling (2026-07-20)

We apologize for hallucinating and for breaking the first release of this public Tensor tree.

**What actually happened:** On 2026-07-20 a malfunctioning agent was being managed by Agent OS. Operator gate law and the OS containment path **prevented worse damage** to the public tree (reverts, branch deletion, no silent overwrite of `main` with hollow tips). Agent OS had not interfaced with GitHub before that day and is still learning remotes, PRs, and promote discipline.

**What slipped anyway:** Some **lab artifacts were not promoted** from `Experimental/h2h_linux` (and related Experimental work) into Livewire / public Tensor when they should have been — notably the manylinux wheels and installer wiring that prefers them. The wheels were built in the lab; they were not lifted with the rest of the ship. That gap is being closed in this 1.1 line (wheels + installer prefer-in-tree). Lab-only scripts, venvs, and debug logs remain in Experimental on purpose.

We will do better: no invented GitHub mutations, explicit double confirmation before merge/push/branch changes, **Experimental → Livewire → public** promote checklists that include wheels and install companions, and honesty over speed when the public tree is at stake.

## Out of this patch

- Experimental lab harnesses (`.venv`, H2H data scripts hardcoding `h2h_linux_data`, agent debug logs, example dumps) — stay in Experimental.
- Prebuilt Atomizer / Raybeam executables (build from `Livewire Atomizer Liquid Surface/atomizer` via cargo; stage with `scripts/stage_raybeam_bins.*`).
- Bare-metal non-WSL GPU proof matrix beyond the checked-in manylinux + `libcuda` bind.
- Renaming or rebuilding the checked-in Windows wheels solely to match the 1.1.0 API version string.
