"""ALU-exclusive FPU ? serves livewire.arith_surface ONLY."""
from __future__ import annotations

from livewire.exclusive_fpu.interface import INTERFACE_VERSION, OPS, OWNER_ONLY
from livewire.exclusive_fpu.pipes import BoundDualPipes, OneWayPipe
from livewire.exclusive_fpu.soft_float import (
    bind_fast_path,
    fp_add,
    fp_add_batch,
    fp_add_vec,
    fp_mul,
    fp_mul_batch,
    fp_mul_vec,
)


def make_pipes() -> BoundDualPipes:
    """Dual one-way pipes with FPU ops bound (ALU?FPU request, FPU?ALU reply)."""
    bind_fast_path()
    p = BoundDualPipes(OWNER_ONLY)
    p.bind("fp_mul", fp_mul)
    p.bind("fp_add", fp_add)
    p.bind("fp_mul_vec", fp_mul_vec)
    p.bind("fp_add_vec", fp_add_vec)
    return p


__all__ = [
    "OWNER_ONLY",
    "OPS",
    "INTERFACE_VERSION",
    "bind_fast_path",
    "fp_mul",
    "fp_add",
    "fp_mul_vec",
    "fp_add_vec",
    "fp_mul_batch",
    "fp_add_batch",
    "BoundDualPipes",
    "OneWayPipe",
    "make_pipes",
]
