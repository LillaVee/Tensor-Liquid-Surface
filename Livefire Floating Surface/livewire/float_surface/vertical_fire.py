"""Lean vertical fire ? pour atoms / lock. Device arm is SEPARATE (sharpen #3)."""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

import livewire.float_surface.config as cfg
from livewire.float_surface.atom_fire import METHOD_ATOMS

# Closed-loop operator RAM (outside world never sees this layout)
_OPERATOR_RAM: Dict[str, Dict[str, Any]] = {}
_ARMED = False
_DEVICE_ARMED = False
_ALIGN_OK = False


def ensure_operators_warm() -> None:
    if not _ARMED:
        arm_vertical_stack()


def arm_device(*, force: bool = False) -> Dict[str, Any]:
    """GPU/device keepalive only when mailbox/device path is requested (sharpen #3)."""
    global _DEVICE_ARMED
    if _DEVICE_ARMED and not force:
        return {"ok": True, "already_warm": True, "device": True}
    try:
        from livewire.float_surface.device_unit import ensure_device_armed

        st = ensure_device_armed()
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "device": True, "error": str(exc)}
    try:
        from livewire.float_surface.soft_float import set_device_mode

        set_device_mode(True)
    except Exception:
        pass
    _DEVICE_ARMED = True
    return {"ok": True, "already_warm": False, "device": True, "status": {k: v for k, v in st.items() if k != "stream"}}


def arm_vertical_stack(
    methods: Optional[Sequence[str]] = None,
    *,
    force: bool = False,
    device: bool = False,
) -> Dict[str, Any]:
    """Pour Float atoms, lock immutable, bind scalar fast-path. No CuPy unless device=True."""
    global _ARMED, _ALIGN_OK

    if device:
        arm_device(force=force)

    if _ARMED and not force:
        if not cfg.SURFACE_MUTABLE:
            return {
                "ok": True,
                "already_warm": True,
                "surface": cfg.SURFACE_NAME,
                "mutable": False,
                "align_ok": _ALIGN_OK,
                "device_armed": _DEVICE_ARMED,
                "method_atoms": list(METHOD_ATOMS.keys()),
                "fast_path": True,
            }
        raise RuntimeError("ternary_float armed but still mutable ? inconsistent")

    wanted = list(methods) if methods is not None else list(METHOD_ATOMS.keys())
    for name in wanted:
        if name not in METHOD_ATOMS:
            raise KeyError(f"unknown Float atom: {name}")
        _OPERATOR_RAM[name] = {
            "role": "operator",
            "op": name,
            "slots": METHOD_ATOMS[name],
            "immutable": True,
            "surface": cfg.SURFACE_NAME,
        }

    # Bind naked scalar ops ? hot path never uses fire_scalar (sharpen #2)
    from livewire.float_surface.soft_float import bind_fast_path

    bind_fast_path()
    _ALIGN_OK = True  # host NumPy path; no faux pack ritual

    cfg.SURFACE_MUTABLE = False
    _ARMED = True
    return {
        "ok": True,
        "already_warm": False,
        "surface": cfg.SURFACE_NAME,
        "mutable": False,
        "align_ok": _ALIGN_OK,
        "device_armed": _DEVICE_ARMED,
        "poured": wanted,
        "method_atoms": list(METHOD_ATOMS.keys()),
        "operators_immutable": True,
        "fast_path": True,
    }


def fire_scalar(method: str, a: float, b: float) -> float:
    """Lease/presence path only ? soft hot path uses soft_float.fp_* directly."""
    ensure_operators_warm()
    cell = _OPERATOR_RAM.get(method)
    if not cell or not cell.get("immutable"):
        raise RuntimeError(f"operator not locked: {method}")
    from livewire.float_surface import soft_float as sf

    if method == "fp_mul":
        return sf.fp_mul(a, b)
    if method == "fp_add":
        return sf.fp_add(a, b)
    raise KeyError(method)
