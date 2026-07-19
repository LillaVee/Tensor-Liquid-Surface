"""VPU-owned nested FPU — on-surface float atoms (twin of Float exclusive soft).

All Vector geometry must call these atoms — no raw NumPy arithmetic in soft_vector.
"""
from __future__ import annotations

import operator
import struct
from typing import Any, Sequence, Union

import numpy as np

LEASE_PEER = "Livefire Floating Surface/livewire/exclusive_fpu"
OWNER_ONLY = "vector_surface"
TWIN_OF = "exclusive_fpu.soft_float"

ArrayLike = Union[Sequence[float], np.ndarray, Any]
_MUL = _ADD = _MUL_ND = _ADD_ND = None
_ARMED = False


def bind_fast_path() -> None:
    global _MUL, _ADD, _MUL_ND, _ADD_ND, _ARMED

    def _mul(a: float, b: float) -> float:
        return a * b

    def _add(a: float, b: float) -> float:
        return a + b

    _MUL, _ADD = _mul, _add
    _MUL_ND = operator.mul
    _ADD_ND = operator.add
    _ARMED = True


def _ensure() -> None:
    if not _ARMED:
        bind_fast_path()


def _f64(a: ArrayLike) -> np.ndarray:
    return a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)


def fp_mul(a: float, b: float) -> float:
    _ensure()
    return _MUL(a, b)  # type: ignore[misc]


def fp_add(a: float, b: float) -> float:
    _ensure()
    return _ADD(a, b)  # type: ignore[misc]


def fp_sub(a: float, b: float) -> float:
    _ensure()
    return float(a) - float(b)


def fp_div(a: float, b: float) -> float:
    _ensure()
    return float(a) / float(b)


def fp_mul_vec(a: ArrayLike, b: ArrayLike) -> Any:
    _ensure()
    # Prefer raw ndarray mul (keeps strided gather-mul fused; no extra asarray)
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a * b
    return _MUL_ND(_f64(a), _f64(b))  # type: ignore[misc]


def fp_add_vec(a: ArrayLike, b: ArrayLike) -> Any:
    _ensure()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a + b
    return _ADD_ND(_f64(a), _f64(b))  # type: ignore[misc]


def fp_sub_vec(a: ArrayLike, b: ArrayLike) -> Any:
    _ensure()
    return _f64(a) - _f64(b)


def fp_div_vec(a: ArrayLike, b: ArrayLike) -> Any:
    _ensure()
    return _f64(a) / _f64(b)


def fp_mul_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    out = fp_mul_vec(a, b)
    return out.tolist() if tolist and hasattr(out, "tolist") else out


def fp_add_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    out = fp_add_vec(a, b)
    return out.tolist() if tolist and hasattr(out, "tolist") else out


def fp_fma_vec(a: ArrayLike, b: ArrayLike, c: ArrayLike) -> Any:
    """True FMA port: mul product feeds adder without architected RF write-back.

    Do NOT do fp_add_vec(fp_mul_vec(a,b), c) — that forces mul WB then add.
    Single expression: multiplier output bypasses into adder input.
    """
    _ensure()
    aa = a if isinstance(a, np.ndarray) else _f64(a)
    bb = b if isinstance(b, np.ndarray) else _f64(b)
    cc = c if isinstance(c, np.ndarray) else _f64(c)
    # Bypass WB: no named mul temp bound for a second atom fire
    return aa * bb + cc


def fp_sqrt(a: float) -> float:
    _ensure()
    return float(np.sqrt(float(a)))


def fp_sqrt_vec(a: ArrayLike) -> Any:
    _ensure()
    return np.sqrt(_f64(a))


def fp_rsqrt_vec(a: ArrayLike) -> Any:
    """Reciprocal sqrt atom — branchless (prefer geometry_unit.rsqrt_fire on hot normalize)."""
    _ensure()
    x = _f64(a)
    y = np.reciprocal(np.sqrt(np.maximum(x, 1e-300)))
    return y * (x > 0.0)


def fp_sum(a: ArrayLike) -> float:
    _ensure()
    return float(np.sum(_f64(a)))


def fp_dot(a: ArrayLike, b: ArrayLike) -> float:
    """Contig dot — one BLAS/NumPy reduction (no mul-then-sum atom split)."""
    _ensure()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return float(np.dot(a, b))
    return float(np.dot(_f64(a), _f64(b)))


def fp_axpy(alpha: float, x: ArrayLike, y: ArrayLike) -> Any:
    """a*x+y without full_like broadcast alloc."""
    _ensure()
    xx = x if isinstance(x, np.ndarray) else _f64(x)
    yy = y if isinstance(y, np.ndarray) else _f64(y)
    return float(alpha) * xx + yy


def fp_scale_vec(alpha: float, a: ArrayLike) -> Any:
    _ensure()
    aa = a if isinstance(a, np.ndarray) else _f64(a)
    return float(alpha) * aa


def fp_select_vec(mask: ArrayLike, a: ArrayLike, b: ArrayLike) -> Any:
    """Lane select: where mask truthy take a else b."""
    _ensure()
    return np.where(_f64(mask).astype(bool), _f64(a), _f64(b))


def fp_gt_vec(a: ArrayLike, b: ArrayLike) -> Any:
    _ensure()
    return (_f64(a) > _f64(b)).astype(np.float64)


def fp_isfinite_vec(a: ArrayLike) -> Any:
    _ensure()
    return np.isfinite(_f64(a)).astype(np.float64)


def fp_encode(x: float) -> int:
    """Float METHOD_ATOMS parity — pack f32 bits."""
    return struct.unpack(">I", struct.pack(">f", float(x)))[0]


def fp_decode(bits: int) -> float:
    return float(struct.unpack(">f", struct.pack(">I", int(bits) & 0xFFFFFFFF))[0])


def soft_float_3step(a: float = 0.7, b: float = 0.4, c: float = 0.2, d: float = 0.9) -> float:
    return float(fp_mul(fp_add(fp_mul(a, b), c), d))
