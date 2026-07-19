"""T-junction geometry unit — dedicated rsqrt/normalize off the general VPU loop."""
from __future__ import annotations

import json
import time
from pathlib import Path
import tempfile
from typing import Any, Optional

import numpy as np

from livewire.exclusive_vpu import nested_alu as alu
from livewire.exclusive_vpu import nested_fpu as fpu

_LOG = Path(tempfile.gettempdir()) / "debug-surface.log"
_ARMED = False
_LOGGED = False


def _dlog(msg: str, data: dict, hid: str = "H-geom") -> None:
    # #region agent log
    with _LOG.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": "7c6e9a",
                    "runId": "plan-impl",
                    "hypothesisId": hid,
                    "location": "geometry_unit.py",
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
    fpu.bind_fast_path()
    _ = alu.band_literal()
    _ARMED = True


def _ensure() -> None:
    if not _ARMED:
        bind_fast_path()


def _as_lane(v: Any, dtype: np.dtype) -> np.ndarray:
    if isinstance(v, np.ndarray) and v.dtype == dtype:
        return v
    return np.asarray(v, dtype=dtype)


def rsqrt_fire(len2: Any, *, newton: bool = True) -> np.ndarray:
    """Dedicated rsqrt: branchless 1/sqrt seed; optional one Newton."""
    global _LOGGED
    _ensure()
    x = len2 if isinstance(len2, np.ndarray) else np.asarray(len2, dtype=np.float64)
    y0 = np.reciprocal(np.sqrt(np.maximum(x, 1e-300)))
    inv = y0 * (1.5 - (0.5 * x) * (y0 * y0)) if newton else y0
    inv = inv * (x > 0.0)
    if not _LOGGED:
        _LOGGED = True
        _dlog(
            "rsqrt_fire",
            {"n": int(x.size), "branchless": True, "newton": int(newton), "tjunction": True},
            "H2",
        )
    return inv


def normalize_fire(
    x: Any,
    y: Any,
    z: Any,
    *,
    dtype: Optional[np.dtype] = None,
    newton: bool = False,
) -> tuple:
    """Single-kernel len2 + rsqrt + scale (FBF C6). Minimal asarray; rsqrt inlined."""
    global _LOGGED
    _ensure()
    dt = np.dtype(dtype) if dtype is not None else np.dtype(np.float64)
    xa = _as_lane(x, dt)
    ya = _as_lane(y, dt)
    za = _as_lane(z, dt)
    len2 = xa * xa + ya * ya + za * za
    # Inline rsqrt (no second call / second asarray) — product path matches NumPy shape
    y0 = np.reciprocal(np.sqrt(np.maximum(len2, 1e-300)))
    inv = (y0 * (1.5 - (0.5 * len2) * (y0 * y0)) if newton else y0) * (len2 > 0.0)
    if not _LOGGED:
        _LOGGED = True
        _dlog(
            "normalize_fire",
            {"n": int(xa.size), "dtype": str(dt), "newton": int(newton), "fused": True},
            "C6",
        )
    return xa * inv, ya * inv, za * inv
