"""FPU soft float ops ? thin numeric engine (S1+S2 sharpened).

1. Scalar = naked * / + after process arm (no fire_scalar on hot path).
2. Vector = NumPy (host) or CuPy (device) kernels; no per-call align pack.
   S2: ndarray same-dtype fast branch uses bound operator.mul/add (zero asarray).
3. S1: batch soft ? fp_mul_vec / fp_add_vec (no Python soft loop in product).
4. Mailbox only at answer boundary (caller deposits result).
"""
from __future__ import annotations

import operator
from typing import Any, List, Sequence, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray, Any]

_MUL = None
_ADD = None
_MUL_ND = None
_ADD_ND = None
_ARMED = False
_DEVICE = False
_XP = np


def bind_fast_path(*, device: bool = False) -> None:
    """Arm naked scalar + bound ndarray mul/add. device selects CuPy xp for vec."""
    global _MUL, _ADD, _MUL_ND, _ADD_ND, _ARMED, _DEVICE, _XP

    def _mul(a: float, b: float) -> float:
        return a * b

    def _add(a: float, b: float) -> float:
        return a + b

    _MUL, _ADD = _mul, _add
    _MUL_ND = operator.mul
    _ADD_ND = operator.add
    _DEVICE = bool(device)
    if _DEVICE:
        try:
            import cupy as cp

            _XP = cp
        except Exception:
            _XP = np
            _DEVICE = False
    else:
        _XP = np
    _ARMED = True


def _ensure() -> None:
    if not _ARMED:
        bind_fast_path()


def fp_mul(a: float, b: float) -> float:
    if _MUL is None:
        _ensure()
    return _MUL(a, b)  # type: ignore[misc]


def fp_add(a: float, b: float) -> float:
    if _ADD is None:
        _ensure()
    return _ADD(a, b)  # type: ignore[misc]


def fp_mul_vec(a: ArrayLike, b: ArrayLike) -> Any:
    """S2: ndarray fast path; Sequence falls back to asarray once."""
    if _MUL_ND is None:
        _ensure()
    xp = _XP
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and not _DEVICE:
        return _MUL_ND(a, b)  # type: ignore[misc]
    if _DEVICE:
        import cupy as cp

        if isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray):
            return _MUL_ND(a, b)  # type: ignore[misc]
        na = a if isinstance(a, cp.ndarray) else cp.asarray(a)
        nb = b if isinstance(b, cp.ndarray) else cp.asarray(b)
        return _MUL_ND(na, nb)  # type: ignore[misc]
    na = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    nb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    return _MUL_ND(na, nb)  # type: ignore[misc]


def fp_add_vec(a: ArrayLike, b: ArrayLike) -> Any:
    if _ADD_ND is None:
        _ensure()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and not _DEVICE:
        return _ADD_ND(a, b)  # type: ignore[misc]
    if _DEVICE:
        import cupy as cp

        if isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray):
            return _ADD_ND(a, b)  # type: ignore[misc]
        na = a if isinstance(a, cp.ndarray) else cp.asarray(a)
        nb = b if isinstance(b, cp.ndarray) else cp.asarray(b)
        return _ADD_ND(na, nb)  # type: ignore[misc]
    na = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    nb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    return _ADD_ND(na, nb)  # type: ignore[misc]


def fp_mul_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    """S1: product soft-batch API ? always vector kernel."""
    out = fp_mul_vec(a, b)
    if tolist:
        if hasattr(out, "tolist"):
            return out.tolist()
        return list(out)
    return out


def fp_add_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    out = fp_add_vec(a, b)
    if tolist:
        if hasattr(out, "tolist"):
            return out.tolist()
        return list(out)
    return out


def bit_and_via_alu(a: int, b: int) -> int:
    from livewire.float_bit_alu import band
    return band(int(a), int(b))


def set_device_mode(enabled: bool = False) -> None:
    """Compat for vertical_fire arm ? rebinds vector xp (host NumPy / device CuPy)."""
    bind_fast_path(device=bool(enabled))


def fp_mul_vec_list(a, b):
    """Compat alias ? S1 fp_mul_batch(..., tolist=True)."""
    return fp_mul_batch(a, b, tolist=True)


def fp_add_vec_list(a, b):
    return fp_add_batch(a, b, tolist=True)

