"""TU-owned nested VPU — bind Vector exclusive_vpu winners (not bare sys.path peer)."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

import os as _os
from livewire.exclusive_tu.project_root import project_root as _tensor_project_root


def _resolve_vec_root() -> Path:
    env = _os.environ.get("WET_VECTOR_ROOT", "").strip()
    if env:
        return Path(env).expanduser().resolve()
    local = _tensor_project_root() / "Livewire Vector Liquid Surface"
    if (local / "livewire").is_dir():
        return local
    # Legacy: Wet-monorepo sibling next to this Tensor tree
    return Path(__file__).resolve().parents[4] / "Livewire Vector Liquid Surface"


VEC_ROOT = _resolve_vec_root()
_BOUND = False
_soft = None
_alu = None
_fpu = None
_bind_meta: dict = {}


def bind_nested_vpu() -> dict:
    """Bind Vector exclusive_vpu soft path into this nest. Safe vs Tensor livewire collision."""
    global _BOUND, _soft, _alu, _fpu, _bind_meta
    if _BOUND and _soft is not None:
        return _bind_meta
    saved = {
        k: sys.modules.pop(k)
        for k in list(sys.modules)
        if k == "livewire" or k.startswith("livewire.")
    }
    root = str(VEC_ROOT)
    inserted = False
    if root not in sys.path:
        sys.path.insert(0, root)
        inserted = True
    try:
        soft = importlib.import_module("livewire.exclusive_vpu.soft_vector")
        soft.bind_fast_path()
        _soft = soft
        _alu = importlib.import_module("livewire.exclusive_vpu.nested_alu")
        _fpu = importlib.import_module("livewire.exclusive_vpu.nested_fpu")
        iface = importlib.import_module("livewire.exclusive_vpu.interface")
        _bind_meta = {
            "bound": True,
            "vec_root": root,
            "symmetry": getattr(iface, "SYMMETRY_MODEL", None),
            "iface_version": getattr(iface, "INTERFACE_VERSION", None),
            "product_shm": getattr(iface, "PRODUCT_SHM", None),
        }
    finally:
        for k in list(sys.modules):
            if k == "livewire" or k.startswith("livewire."):
                if k not in saved:
                    sys.modules.pop(k, None)
        sys.modules.update(saved)
        if inserted and root in sys.path:
            try:
                sys.path.remove(root)
            except ValueError:
                pass
    _BOUND = True
    return _bind_meta


def _s():
    if _soft is None:
        bind_nested_vpu()
    return _soft


def _a():
    if _alu is None:
        bind_nested_vpu()
    return _alu


def _f():
    if _fpu is None:
        bind_nested_vpu()
    return _fpu


def v_mul_vec(a, b, **kw):
    return _s().v_mul_vec(a, b, **kw)


def v_add_vec(a, b, **kw):
    return _s().v_add_vec(a, b, **kw)


def v_fma(a, b, c, **kw):
    return _s().v_fma(a, b, c, **kw)


def v_dot(a, b, **kw):
    return _s().v_dot(a, b, **kw)


def v_burst_fire(a, b):
    return _s().v_burst_fire(a, b)


def v_mul(a, b):
    return _s().v_mul(a, b)


def band_literal(x, y):
    return _a().band(int(x), int(y))


def soft_float_3step(a, b, c):
    f = _f()
    return float(f.fp_add(f.fp_mul(a, b), c))


def fp_sub_vec(a, b, **kw):
    return _f().fp_sub_vec(a, b, **kw)


def fp_sum(a, **kw):
    return _f().fp_sum(a, **kw)
