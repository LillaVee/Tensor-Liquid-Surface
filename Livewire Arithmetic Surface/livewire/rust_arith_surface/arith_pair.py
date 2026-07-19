"""Arith ALU + exclusive FPU (Rust core). OWNER_ONLY=bin_arith."""
from __future__ import annotations
import numpy as np
from exp_rust_math import _exp_rust_core as C
OWNER_ONLY = "bin_arith"
def arm_vertical_stack(**kwargs): return C.arm_noop()
def soft_and(a, b): return C.arith_soft_mul(float(a), float(b))
def soft_or(a, b): return C.arith_soft_add(float(a), float(b))
def soft_and_batch(a, b, *, tolist=True):
    na = np.ascontiguousarray(a, dtype=np.float64); nb = np.ascontiguousarray(b, dtype=np.float64)
    out = np.asarray(C.fp_mul_vec(na, nb)); return out.tolist() if tolist else out
def bit_and(a, b): return int(C.band(int(a), int(b)))
def fpu_needs_band(a, b): return int(C.arith_fpu_band(int(a), int(b)))

def soft_mul_shm(a, b):
    """In-RAM lead + native fmul_at (no multiprocessing.SharedMemory)."""
    import ctypes
    import numpy as np
    arr = np.zeros(4, dtype=np.float64)
    arr[0] = float(a)
    arr[1] = float(b)
    addr = ctypes.addressof(ctypes.c_double.from_buffer(arr, 0))
    prod = float(C.fmul_at(addr, 2))
    arr[2] = prod
    return float(prod)

