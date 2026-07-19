"""Exclusive VPU — serves vector_surface ONLY. Nested FPU+ALU inside."""
from __future__ import annotations

from livewire.exclusive_vpu import nested_alu, nested_fpu
from livewire.exclusive_vpu import soft_vector
from livewire.exclusive_vpu.gather_scatter import gather_stride2_views
from livewire.exclusive_vpu.interface import (
    HOMED_ON_VECTOR_SURFACE,
    INTERFACE_VERSION,
    OPS,
    OWNER_ONLY,
    PRODUCT_LAYOUT,
    PRODUCT_SHM,
    SYMMETRY_MODEL,
)
from livewire.exclusive_vpu.pipes import BoundDualPipes, OneWayPipe, fire_at_addr, host_write_signal_fire, soft_then_shm_historical
from livewire.exclusive_vpu.soft_vector import (
    arm_idempotent,
    bind_fast_path,
    soft_then_band,
    v_add,
    v_add_vec,
    v_axpy,
    v_burst_fire,
    v_cross_soa,
    v_dot,
    v_fma,
    v_gather,
    v_len2_soa,
    v_mul,
    v_mul_held,
    v_mul_vec,
    v_normalize_fast,
    v_scatter,
)
from livewire.exclusive_vpu.vertical_fire import (
    arm_vertical_stack,
    chain_attract,
    chain_pathfind,
    compile_attract,
    fire_tape,
    lean_fire,
    product_chain,
)

# alias for H2H column naming
bit_alu = nested_alu


def make_pipes() -> BoundDualPipes:
    bind_fast_path()
    p = BoundDualPipes(OWNER_ONLY)
    for name, fn in (
        ("v_mul", v_mul),
        ("v_add", v_add),
        ("v_mul_vec", v_mul_vec),
        ("v_add_vec", v_add_vec),
        ("v_burst_fire", v_burst_fire),
        ("fire_at_addr", fire_at_addr),
        ("v_fma", v_fma),
        ("v_dot", v_dot),
    ):
        p.bind(name, fn)
    return p


def run_winner_case(name: str, *args):
    # Do not re-bind/log every call — use already-armed nested units.
    if not getattr(soft_vector, "_ARMED", False):
        bind_fast_path()
    if name == "soft_float_3step":
        return nested_fpu.soft_float_3step()
    if name == "batch16_vec_mul":
        a = args[0] if args else None
        b = args[1] if len(args) > 1 else None
        return nested_fpu.fp_mul_vec(a, b)
    if name == "batch16_soft_mul":
        return nested_fpu.fp_mul_batch(args[0], args[1]) if len(args) >= 2 else nested_fpu.fp_mul_batch([], [])
    if name == "band_literal":
        return nested_alu.band_literal()
    if name == "arm_idempotent":
        return arm_idempotent()
    if name == "soft_then_shm":
        return soft_then_shm_historical(0.7, 0.4)
    if name == "soft_then_band":
        return soft_then_band(0.7, 0.4, 0xF0, 0x0F)
    raise KeyError(name)


__all__ = [
    "OWNER_ONLY",
    "OPS",
    "INTERFACE_VERSION",
    "HOMED_ON_VECTOR_SURFACE",
    "SYMMETRY_MODEL",
    "PRODUCT_SHM",
    "PRODUCT_LAYOUT",
    "nested_fpu",
    "nested_alu",
    "bit_alu",
    "bind_fast_path",
    "make_pipes",
    "v_mul",
    "v_add",
    "v_mul_vec",
    "v_mul_held",
    "v_add_vec",
    "v_fma",
    "v_dot",
    "v_axpy",
    "v_len2_soa",
    "v_normalize_fast",
    "v_cross_soa",
    "v_gather",
    "v_scatter",
    "gather_stride2_views",
    "v_burst_fire",
    "arm_idempotent",
    "soft_then_band",
    "host_write_signal_fire",
    "soft_then_shm_historical",
    "fire_at_addr",
    "arm_vertical_stack",
    "compile_attract",
    "fire_tape",
    "product_chain",
    "lean_fire",
    "chain_attract",
    "chain_pathfind",
    "run_winner_case",
]
