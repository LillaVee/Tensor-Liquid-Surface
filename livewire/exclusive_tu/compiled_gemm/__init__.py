"""Compiled GEMM — OUR OWN kernels only. Host = Rust `tu_gemm` SGEMM; resident = our CUDA
kernel via the Driver-API backend. No cupy, no torch, no cuBLAS."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

_PROBE: Optional[dict] = None

try:
    import tu_gemm as _native
except Exception as _native_error:  # soft fail when the native module is unavailable
    _native = None
    _NATIVE_NOTE = f"native_import_fail:{type(_native_error).__name__}"
else:
    _NATIVE_NOTE = "native_loaded"


def compiled_backend_probe(*, force: bool = False) -> dict:
    """Probe our host (Rust) and resident (our CUDA kernel) backends. No third-party GPU libs."""
    global _PROBE
    if _PROBE is not None and not force:
        return _PROBE
    native_built = _native is not None
    host_backend = "rust_host_sgemm" if native_built else "numpy_f32"
    note_parts = [_NATIVE_NOTE]
    vram_backend = None
    if native_built and hasattr(_native, "cuda_boot"):
        # capability only — actual boot happens at arena_arm_vram (boot-only allocation)
        vram_backend = "tu_cuda_own"
        note_parts.append("cuda_own_kernel_available")
    else:
        note_parts.append("no_native_cuda")
    backend = vram_backend or ("rust_host_sgemm" if native_built else "none")
    _PROBE = {"backend": backend, "vram_backend": vram_backend, "host_backend": host_backend,
              "native_built": native_built, "ok": bool(vram_backend or native_built),
              "host_f32_ok": True, "note": ";".join(note_parts)}
    return _PROBE


def compiled_matmul_f32(a: Any, b: Any, *, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Explicit contiguous f32 host GEMM; OUR Rust reg8 kernel when installed, numpy edge fallback."""
    aa = a if isinstance(a, np.ndarray) and a.dtype == np.float32 and a.flags.c_contiguous else np.ascontiguousarray(np.asarray(a, dtype=np.float32))
    bb = b if isinstance(b, np.ndarray) and b.dtype == np.float32 and b.flags.c_contiguous else np.ascontiguousarray(np.asarray(b, dtype=np.float32))
    if _native is not None:
        try:
            if out is not None and (out.dtype != np.float32 or not out.flags.c_contiguous):
                raise TypeError("out must be C-contiguous float32")
            return _native.sgemm_host_f32(aa, bb, out)
        except Exception:  # preserve soft-fail contract
            pass
    if out is None:
        return aa @ bb
    np.matmul(aa, bb, out=out)
    return out


def compiled_matmul_vram_resident(arena: Any, m: int, n: int, k: int, *, sync: bool = True):
    """Resident GEMM on OUR CUDA backend, via the arena's resident A/B/C handles."""
    if not compiled_backend_probe().get("vram_backend"):
        raise RuntimeError("no resident CUDA backend (rebuild tu_gemm with the cuda module)")
    return arena.matmul_resident(m, n, k, sync=sync)
