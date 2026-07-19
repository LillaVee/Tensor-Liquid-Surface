"""Exclusive FPU soft float ? PRIVATE to Arith ALU (synced S1+S2 from Float).

Do not import from Livefire Float, gateway, or peers.
Synced from Floating Surface soft_float when Float updates (except INTERFACE).
"""
from __future__ import annotations

import operator
from typing import Any, Sequence, Union

import numpy as np

ArrayLike = Union[Sequence[float], np.ndarray, Any]

_MUL = None
_ADD = None
_MUL_ND = None
_ADD_ND = None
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


def fp_mul(a: float, b: float) -> float:
    if _MUL is None:
        _ensure()
    return _MUL(a, b)  # type: ignore[misc]


def fp_add(a: float, b: float) -> float:
    if _ADD is None:
        _ensure()
    return _ADD(a, b)  # type: ignore[misc]


def fp_mul_vec(a: ArrayLike, b: ArrayLike) -> Any:
    if _MUL_ND is None:
        _ensure()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return _MUL_ND(a, b)  # type: ignore[misc]
    na = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    nb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    return _MUL_ND(na, nb)  # type: ignore[misc]


def fp_add_vec(a: ArrayLike, b: ArrayLike) -> Any:
    if _ADD_ND is None:
        _ensure()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return _ADD_ND(a, b)  # type: ignore[misc]
    na = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    nb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    return _ADD_ND(na, nb)  # type: ignore[misc]


def fp_mul_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    out = fp_mul_vec(a, b)
    if tolist:
        return out.tolist() if hasattr(out, "tolist") else list(out)
    return out


def fp_add_batch(a: ArrayLike, b: ArrayLike, *, tolist: bool = False) -> Any:
    out = fp_add_vec(a, b)
    if tolist:
        return out.tolist() if hasattr(out, "tolist") else list(out)
    return out
