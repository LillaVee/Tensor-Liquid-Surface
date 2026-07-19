"""One-surface stack: vec-float → local bit (FPU sequencer mirror)."""
from __future__ import annotations

from livewire.exclusive_vpu import nested_alu, nested_fpu, soft_vector as sv
from livewire.exclusive_vpu.pipes import host_write_signal_fire


def arm() -> bool:
    nested_fpu.bind_fast_path()
    sv.bind_fast_path()
    return True


def soft_mul(a: float, b: float) -> float:
    return float(nested_fpu.fp_mul(a, b))


def excl_mul(a: float, b: float) -> float:
    return float(sv.v_mul(a, b))


def band(a: int, b: int) -> int:
    return nested_alu.band(a, b)


def soft_then_band(a: float, b: float, x: int, y: int) -> int:
    return sv.soft_then_band(a, b, x, y)


def soft_mul_inram(a: float, b: float) -> float:
    return float(host_write_signal_fire("v_mul", a, b))
