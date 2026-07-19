"""VPU executioner kernels — no orchestrator safety in critical paths."""
from __future__ import annotations

import json
import time
from pathlib import Path
import tempfile
from typing import Any, Optional

import numpy as np

from livewire.exclusive_vpu import gather_scatter as gs
from livewire.exclusive_vpu import geometry_unit as geom
from livewire.exclusive_vpu import nested_alu as alu
from livewire.exclusive_vpu import nested_fpu as fpu

_ARMED = False
_LOG = Path(tempfile.gettempdir()) / "debug-surface.log"
_LOGGED_BIND = False


def _dlog_once(msg: str, data: dict, hid: str = "H0") -> None:
    # #region agent log
    global _LOGGED_BIND
    if _LOGGED_BIND:
        return
    _LOGGED_BIND = True
    with _LOG.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": "7c6e9a",
                    "runId": "vpu-executioner",
                    "hypothesisId": hid,
                    "location": "soft_vector.py",
                    "message": msg,
                    "data": data,
                    "timestamp": int(time.time() * 1000),
                }
            )
            + "\n"
        )
    # #endregion


def bind_fast_path() -> None:
    global _ARMED
    if _ARMED:
        return
    fpu.bind_fast_path()
    geom.bind_fast_path()
    _ARMED = True
    _dlog_once(
        "bind_fast_path",
        {"armed": True, "stride2_hardwire": True, "fma_bypass": True, "unsafe_hot": True},
        "H0",
    )


def _hot() -> None:
    # Hot paths assume already armed — no per-call safety re-bind
    if not _ARMED:
        bind_fast_path()


def v_mul(a: float, b: float) -> float:
    _hot()
    return float(fpu.fp_mul(a, b))


def v_add(a: float, b: float) -> float:
    _hot()
    return float(fpu.fp_add(a, b))


def v_mul_vec(
    a: Any,
    b: Any,
    *,
    length: Optional[int] = None,
    stride_a: int = 1,
    stride_b: int = 1,
    dtype: Any = None,
) -> np.ndarray:
    """Lane mul. Product default: contiguous SoA (stride=1). Stride-2 only when source interleaved.

    Optional dtype=np.float32 for f32 lane (plan step3); default keeps operand dtypes.
    """
    # Contiguous: direct FPU — no bounds checks, trust shape
    if stride_a == 1 and stride_b == 1 and length is None:
        if not _ARMED:
            _hot()
        if dtype is not None:
            dt = np.dtype(dtype)
            aa = a if isinstance(a, np.ndarray) and a.dtype == dt else np.asarray(a, dtype=dt)
            bb = b if isinstance(b, np.ndarray) and b.dtype == dt else np.asarray(b, dtype=dt)
            return fpu.fp_mul_vec(aa, bb)
        return fpu.fp_mul_vec(a, b)
    # Stride-2 ndarray: NumPy-class gather·mul (no asarray / gather_mul call tax)
    if (
        stride_a == 2
        and stride_b == 2
        and isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
    ):
        if not _ARMED:
            _hot()
        # f32 lane: pass already-typed arrays (cast-every-call is non-product)
        if dtype is not None:
            dt = np.dtype(dtype)
            aa = a if a.dtype == dt else np.asarray(a, dtype=dt)
            bb = b if b.dtype == dt else np.asarray(b, dtype=dt)
            aa, bb = aa.reshape(-1), bb.reshape(-1)
        else:
            aa, bb = a.reshape(-1), b.reshape(-1)
        n = aa.size // 2 if length is None else int(length)
        return fpu.fp_mul_vec(aa[::2][:n], bb[::2][:n])
    _hot()
    return gs.gather_mul(a, b, length=length, stride_a=stride_a, stride_b=stride_b)


def v_mul_held(la: Any, lb: Any) -> np.ndarray:
    """Contig mul on caller-held views (after gather_stride2_views)."""
    if not _ARMED:
        _hot()
    return fpu.fp_mul_vec(la, lb)


def v_add_vec(
    a: Any,
    b: Any,
    *,
    length: Optional[int] = None,
    stride_a: int = 1,
    stride_b: int = 1,
) -> np.ndarray:
    if stride_a == 1 and stride_b == 1 and length is None:
        if not _ARMED:
            _hot()
        return fpu.fp_add_vec(a, b)
    if (
        stride_a == 2
        and stride_b == 2
        and isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
    ):
        if not _ARMED:
            _hot()
        aa = a.reshape(-1)
        bb = b.reshape(-1)
        n = aa.size // 2 if length is None else int(length)
        return fpu.fp_add_vec(aa[::2][:n], bb[::2][:n])
    _hot()
    return gs.gather_add(a, b, length=length, stride_a=stride_a, stride_b=stride_b)


def v_fma(a: Any, b: Any, c: Any, *, length: Optional[int] = None, stride: int = 1) -> np.ndarray:
    """FMA with mul→add bypass (no RF write-back between)."""
    _hot()
    if stride == 1 and length is None:
        return fpu.fp_fma_vec(a, b, c)
    n = int(length) if length is not None else a.shape[0] // int(stride)
    if int(stride) == 2:
        return fpu.fp_fma_vec(
            gs.gather_stride2_wire(a, n),
            gs.gather_stride2_wire(b, n),
            gs.gather_stride2_wire(c, n),
        )
    return fpu.fp_fma_vec(a[::stride][:n], b[::stride][:n], c[::stride][:n])


def v_dot(a: Any, b: Any, *, length: Optional[int] = None, stride: int = 1) -> float:
    _hot()
    if stride == 1 and length is None:
        return fpu.fp_dot(a, b)
    return float(fpu.fp_sum(v_mul_vec(a, b, length=length, stride_a=stride, stride_b=stride)))


def v_axpy(alpha: float, x: Any, y: Any, *, length: Optional[int] = None, stride: int = 1) -> np.ndarray:
    _hot()
    # axpy without full_like alloc (FBF C7 / O5)
    if stride == 1 and length is None:
        return fpu.fp_axpy(alpha, x, y)
    n = int(length) if length is not None else x.shape[0] // int(stride)
    if int(stride) == 2:
        return fpu.fp_axpy(alpha, gs.gather_stride2_wire(x, n), gs.gather_stride2_wire(y, n))
    return fpu.fp_axpy(alpha, x[::stride][:n], y[::stride][:n])


def v_len2_soa(x: Any, y: Any, z: Any) -> np.ndarray:
    _hot()
    # Unrolled FMA chain: xx + yy + zz without safety
    xx = fpu.fp_mul_vec(x, x)
    return fpu.fp_fma_vec(z, z, fpu.fp_fma_vec(y, y, xx))


def v_normalize_fast(x: Any, y: Any, z: Any, *, dtype: Any = None, newton: bool = False) -> tuple:
    _hot()
    return geom.normalize_fire(x, y, z, dtype=dtype, newton=newton)


def v_cross_soa(ax, ay, az, bx, by, bz) -> tuple:
    _hot()
    # Cross via FMA-bypass subs of muls (single expression plane)
    aybz = fpu.fp_mul_vec(ay, bz)
    azby = fpu.fp_mul_vec(az, by)
    azbx = fpu.fp_mul_vec(az, bx)
    axbz = fpu.fp_mul_vec(ax, bz)
    axby = fpu.fp_mul_vec(ax, by)
    aybx = fpu.fp_mul_vec(ay, bx)
    return (aybz - azby, azbx - axbz, axby - aybx)


def v_burst_fire(vectors_a, vectors_b):
    """Burst mul. Prestacked (N, L) arrays → one fused fire; list → per-tile mul.

    Claim B: fuse wins only when tiles are already stacked. Per-call np.stack on
    list inputs was measured slower than the list path (rejected). Prefetch rejected.
    """
    _hot()
    if (
        isinstance(vectors_a, np.ndarray)
        and isinstance(vectors_b, np.ndarray)
        and vectors_a.ndim >= 2
        and vectors_b.ndim >= 2
    ):
        return fpu.fp_mul_vec(vectors_a, vectors_b)
    return [v_mul_vec(a, b) for a, b in zip(vectors_a, vectors_b)]


def v_gather(base: Any, indices: Any) -> np.ndarray:
    return base.reshape(-1)[indices]


def v_scatter(base: Any, indices: Any, values: Any) -> np.ndarray:
    out = base.reshape(-1).copy()
    out[indices] = values
    return out


def arm_idempotent() -> bool:
    return bool(alu.arm_noop())


def soft_then_band(a: float, b: float, x: int, y: int) -> int:
    _ = fpu.fp_mul(a, b)
    return alu.band(x, y)
