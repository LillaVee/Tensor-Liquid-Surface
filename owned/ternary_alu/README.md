# ternary_alu (owned)

Harford ternary verdict calculator used by Tensor Surface H2H / thermal grading.

**Owned by** Livewire Tensor Liquid Surface (not a Wet-wide ship).  
**Version:** 1.0.0  
License: LicenseRef-Harford-Tensor-Surface — see project-root `LICENSE` / `NOTICE`.  
Attribution: © 2026 Jeremy Harford & Lilian Harford

## Binary status

This package currently ships a prebuilt extension:

`ternary_alu/ternary_alu.cp312-win_amd64.pyd`

At vendoring/release prep, **no** `ternary_alu` Rust/C sources were found under
`Livewire Arithmetic Surface` (or elsewhere in the Wet tree outside this owned package).
If native sources are restored later, place them under this folder and extend [`BUILD.md`](../../BUILD.md).

## Wheel

```bat
build_wheel.cmd
```

Writes `../../wheels/ternary_alu-*.whl`. The wheel tag may read `py3-none-any` while still embedding the **cp312/win_amd64** `.pyd` — treat the extension ABI as the real matrix.

## Source re-hunt (2026-07-19)

A second search of the Wet tree (excluding backups) found **no** `ternary_alu` Rust/C sources—only this owned binary package and the `wheels/ternary_alu-1.0.0-*.whl` artifact. Ship remains binary-wheel-first for Windows cp312 until sources are restored here.
