"""Winning Rust arith fa?ade ? Arithmetic Surface home for integer/soft arith native path."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_EXP_PY = Path(__file__).resolve().parents[3] / "Experimental" / "rust_pyo3_math_units" / "python"
_CORE_PATH = _EXP_PY / "exp_rust_math" / "_exp_rust_core.pyd"
# Fallbacks for local builds (extension name may vary)
if not _CORE_PATH.exists():
    for cand in (_EXP_PY / "exp_rust_math").glob("_exp_rust_core*"):
        _CORE_PATH = cand
        break

if str(_EXP_PY) not in sys.path:
    sys.path.insert(0, str(_EXP_PY))

# Prefer direct extension import to avoid package __init__ side-effects
try:
    from exp_rust_math import _exp_rust_core as C  # type: ignore
except Exception:
    # Load by file if package import still rocky
    spec = importlib.util.spec_from_file_location("_exp_rust_core", _CORE_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load rust core at {_CORE_PATH}")
    C = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(C)

OWNER_ONLY = "bin_arith"


def arm_vertical_stack(**kwargs):
    return C.arm_noop()


def soft_and(a, b):
    return C.arith_soft_mul(float(a), float(b))


def soft_or(a, b):
    return C.arith_soft_add(float(a), float(b))


def soft_and_batch(a, b, tolist=False):
    import numpy as np

    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    out = [float(C.arith_soft_mul(float(x), float(y))) for x, y in zip(aa, bb)]
    return out if tolist else out


def bit_and(a, b):
    return int(C.band(int(a), int(b)))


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


