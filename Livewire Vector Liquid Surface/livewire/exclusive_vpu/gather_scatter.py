"""Hard-wired VPU gather/scatter — RF fetch at N, N+2 (stride-2) without CPU index loops."""
from __future__ import annotations

import json
import time
from pathlib import Path
import tempfile
from typing import Any, Optional

import numpy as np

from livewire.exclusive_vpu import nested_fpu as fpu

_LOG = Path(tempfile.gettempdir()) / "debug-surface.log"
_LOGGED = False

# Hard-wired register-file lanes (executioner, not orchestrator)
_RF_MAX = 4096
_RF_A = np.empty(_RF_MAX, dtype=np.float64)
_RF_B = np.empty(_RF_MAX, dtype=np.float64)
_RF_C = np.empty(_RF_MAX, dtype=np.float64)


def _dlog(msg: str, data: dict, hid: str = "H-gather") -> None:
    # #region agent log
    with _LOG.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": "7c6e9a",
                    "runId": "vpu-executioner",
                    "hypothesisId": hid,
                    "location": "gather_scatter.py",
                    "message": msg,
                    "data": data,
                    "timestamp": int(time.time() * 1000),
                }
            )
            + "\n"
        )
    # #endregion


def gather_stride2_wire(base: Any, n: int) -> np.ndarray:
    """Hard-wire address gen: lane[i] ← mem[2*i]. No Python index loop, no RF pack.

    On host NumPy the gather *instruction* is the strided view itself. Packing into
    a contiguous RF (copyto) reintroduces the stride tax — do not use on hot mul.
    """
    flat = base if isinstance(base, np.ndarray) else np.asarray(base, dtype=np.float64)
    return flat.reshape(-1)[::2][:n]


def gather_stride2_views(a: Any, b: Any, n: int) -> tuple:
    """Caller-held stride-2 views (plan step2): gather once, then contig v_mul_vec(la, lb)."""
    aa = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    bb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    aa, bb = aa.reshape(-1), bb.reshape(-1)
    nn = int(n)
    return aa[::2][:nn], bb[::2][:nn]


def gather_stride2_into_rf(base: Any, n: int, slot: str = "a") -> np.ndarray:
    """Optional contiguous RF materialize (scatter / when consumer needs dense lanes)."""
    flat = base if isinstance(base, np.ndarray) else np.asarray(base, dtype=np.float64)
    rf = _RF_A if slot == "a" else (_RF_B if slot == "b" else _RF_C)
    np.copyto(rf[:n], flat.reshape(-1)[0 : n * 2 : 2])
    return rf[:n]


def gather_lanes(base: Any, length: int, stride: int = 1) -> np.ndarray:
    n, s = int(length), int(stride)
    flat = base if isinstance(base, np.ndarray) else np.asarray(base, dtype=np.float64)
    flat = flat.reshape(-1)
    if s == 1:
        return flat[:n]
    if s == 2:
        return gather_stride2_wire(flat, n)
    return flat[::s][:n]


def scatter_lanes(lanes: Any, dest: Any, length: int, stride: int = 1) -> np.ndarray:
    out = dest if isinstance(dest, np.ndarray) else np.asarray(dest, dtype=np.float64)
    out = out.reshape(-1)
    src = lanes if isinstance(lanes, np.ndarray) else np.asarray(lanes, dtype=np.float64)
    n, s = int(length), int(stride)
    if s == 1:
        out[:n] = src[:n]
    elif s == 2:
        out[0 : n * 2 : 2] = src[:n]
    else:
        out[::s][:n] = src[:n]
    return out


def gather_mul(
    a: Any,
    b: Any,
    *,
    length: Optional[int] = None,
    stride_a: int = 1,
    stride_b: int = 1,
) -> np.ndarray:
    """Hard gather → FPU mul on RF lanes. Stride-2 is a dedicated wire, not a search loop."""
    global _LOGGED
    sa, sb = int(stride_a), int(stride_b)

    # Fast path: both ndarray, stride-2 — one reshape each, slice+mul (NumPy-class).
    # Avoid asarray / gather_stride2_wire call tax (~0.7µs measured vs inline).
    if (
        sa == 2
        and sb == 2
        and isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
    ):
        aa = a.reshape(-1)
        bb = b.reshape(-1)
        n = int(length) if length is not None else aa.size // 2
        if not _LOGGED:
            _LOGGED = True
            _dlog(
                "gather_mul_stride2_fast",
                {"n": n, "wire": "reshape_[::2]_mul", "pack": False, "asarray": False},
                "H-stride-opt",
            )
        return fpu.fp_mul_vec(aa[::2][:n], bb[::2][:n])

    aa = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    bb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    aa = aa.reshape(-1)
    bb = bb.reshape(-1)
    n = int(length) if length is not None else (
        aa.size if sa == 1 else aa.size // sa
    )
    if sa == 2 and sb == 2:
        la = gather_stride2_wire(aa, n)
        lb = gather_stride2_wire(bb, n)
        return fpu.fp_mul_vec(la, lb)
    if sa == 1 and sb == 1:
        return fpu.fp_mul_vec(aa[:n], bb[:n])
    la = aa[::sa][:n]
    lb = bb[::sb][:n]
    return fpu.fp_mul_vec(la, lb)


def gather_add(
    a: Any,
    b: Any,
    *,
    length: Optional[int] = None,
    stride_a: int = 1,
    stride_b: int = 1,
) -> np.ndarray:
    sa, sb = int(stride_a), int(stride_b)
    if (
        sa == 2
        and sb == 2
        and isinstance(a, np.ndarray)
        and isinstance(b, np.ndarray)
    ):
        aa, bb = a.reshape(-1), b.reshape(-1)
        n = int(length) if length is not None else aa.size // 2
        return fpu.fp_add_vec(aa[::2][:n], bb[::2][:n])
    aa = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    bb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    aa, bb = aa.reshape(-1), bb.reshape(-1)
    n = int(length) if length is not None else (aa.size if sa == 1 else aa.size // sa)
    if sa == 2 and sb == 2:
        return fpu.fp_add_vec(gather_stride2_wire(aa, n), gather_stride2_wire(bb, n))
    if sa == 1 and sb == 1:
        return fpu.fp_add_vec(aa[:n], bb[:n])
    return fpu.fp_add_vec(aa[::sa][:n], bb[::sb][:n])
