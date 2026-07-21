"""tensor_surface — public Python API for Livewire Tensor Liquid Surface.

Copyright © 2026 Jeremy Harford & Lilian Harford
See LICENSE / NOTICE in the Tensor Surface project root.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

__version__ = "1.1.0"
ATTRIBUTION = "© 2026 Jeremy Harford & Lilian Harford"

_BOOTED = False
_PRINTED_ATTR = False


def attribution() -> str:
    """Required credit string (mandatory for all uses)."""
    root = _project_root()
    notice = root / "NOTICE"
    extra = f"\nSee also: {notice}" if notice.is_file() else ""
    return ATTRIBUTION + extra


def _project_root() -> Path:
    env = os.environ.get("WET_TENSOR_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    # API/tensor_surface/__init__.py -> parents[2] == project root when laid out as API/tensor_surface
    here = Path(__file__).resolve().parent
    for cand in [here, *here.parents]:
        if (cand / ".tensor_surface_root").is_file():
            return cand
    return here.parents[1]


def _ensure_sys_path() -> None:
    root = _project_root()
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)


class GpuUnavailable(RuntimeError):
    pass


class NotBooted(RuntimeError):
    pass


class TensorUnit:
    """High-level façade over the live Tensor Unit (exclusive_tu + tu_gemm)."""

    def __init__(self) -> None:
        self._tg = None
        self._tu = None

    def boot(self, threads: int = 16, **configure_kw: Any) -> "TensorUnit":
        global _BOOTED, _PRINTED_ATTR
        if not _PRINTED_ATTR:
            print(ATTRIBUTION, flush=True)
            _PRINTED_ATTR = True
        _ensure_sys_path()
        import livewire.exclusive_tu.tile_grid_memory as tg

        tg.grid_memory_start(threads=threads)
        if configure_kw:
            tg.configure_routing(**configure_kw)
        # Auto GPU if capable; leave defaults otherwise
        try:
            import tu_gemm
            if hasattr(tu_gemm, "cuda_available") and tu_gemm.cuda_available():
                tg.configure_routing(enable_gpu_default=True)
            else:
                tg.configure_routing(enable_gpu_default=False)
        except Exception:
            pass
        self._tg = tg
        _BOOTED = True
        return self

    def configure(self, **kwargs: Any) -> dict:
        if self._tg is None:
            raise NotBooted("call boot() first")
        return self._tg.configure_routing(**kwargs)

    def status(self) -> dict:
        if self._tg is None:
            raise NotBooted("call boot() first")
        st = {
            "attribution": ATTRIBUTION,
            "booted": True,
            "project_root": str(_project_root()),
        }
        try:
            st.update(self._tg.configure_routing())
        except Exception as e:
            st["configure_error"] = repr(e)
        try:
            import tu_gemm
            st["tu_gemm"] = True
            st["cuda_available"] = bool(getattr(tu_gemm, "cuda_available", lambda: False)())
        except Exception:
            st["tu_gemm"] = False
            st["cuda_available"] = False
        return st

    def matmul(self, a: np.ndarray, b: np.ndarray, out: Optional[np.ndarray] = None) -> np.ndarray:
        if self._tg is None:
            raise NotBooted("call boot() first")
        a = np.ascontiguousarray(a, dtype=np.float32)
        b = np.ascontiguousarray(b, dtype=np.float32)
        if out is None:
            out = np.empty((a.shape[0], b.shape[1]), dtype=np.float32)
        return self._tg.t_matmul_grid_epoch(a, b, out=out)

    def apply_resident_bucket(self, bucket_id: str, **kwargs: Any) -> Any:
        if self._tg is None:
            raise NotBooted("call boot() first")
        from livewire.exclusive_tu import apply_bucket
        return apply_bucket(bucket_id, **kwargs)

    def resident_pipeline(self, *args: Any, **kwargs: Any) -> Any:
        if self._tg is None:
            raise NotBooted("call boot() first")
        from livewire.exclusive_tu import build_relief_pipeline
        return build_relief_pipeline(*args, **kwargs)

    def require_gpu(self) -> None:
        """Raise if GPU/driver path is not usable."""
        try:
            import tu_gemm
            if not getattr(tu_gemm, "cuda_available", lambda: False)():
                raise GpuUnavailable(
                    "No usable NVIDIA CUDA device/driver. Install a supported NVIDIA driver "
                    "or continue on CPU. NVIDIA components are not redistributed with this Surface."
                )
        except GpuUnavailable:
            raise
        except Exception as e:
            raise GpuUnavailable(
                "GPU check failed. Install NVIDIA driver for GPU seats, or use CPU-only. "
                f"Detail: {e}"
            ) from e

    def launch_h2h(self, *args: str) -> int:
        """Thin helper: run full_h2h.py with the given CLI args (dev/prod tree)."""
        root = _project_root()
        script = root / "livewire" / "exclusive_tu" / "full_h2h.py"
        if not script.is_file():
            raise FileNotFoundError(script)
        cmd = [sys.executable, "-u", str(script), *args]
        return subprocess.call(cmd, cwd=str(script.parent))

    def close(self) -> None:
        global _BOOTED
        self._tg = None
        _BOOTED = False


def boot(threads: int = 16, **configure_kw: Any) -> TensorUnit:
    return TensorUnit().boot(threads=threads, **configure_kw)


__all__ = [
    "ATTRIBUTION",
    "GpuUnavailable",
    "NotBooted",
    "TensorUnit",
    "attribution",
    "boot",
    "__version__",
]
