"""Public Vector Surface — float-first Attractor home; nested FPU+ALU clones."""
from __future__ import annotations

from livewire.exclusive_vpu import (
    arm_idempotent,
    arm_vertical_stack,
    bind_fast_path,
    chain_attract,
    chain_pathfind,
    host_write_signal_fire,
    lean_fire,
    product_chain,
    run_winner_case,
    soft_then_band,
    soft_then_shm_historical,
    v_add,
    v_add_vec,
    v_axpy,
    v_burst_fire,
    v_cross_soa,
    v_dot,
    v_fma,
    v_len2_soa,
    v_mul,
    v_mul_vec,
    v_normalize_fast,
)
from livewire.exclusive_vpu.pipes import BoundDualPipes
from livewire import vpu_stack_sequencer as stack

SURFACE_NAME = "vector_surface"
ATTRACTOR_BIAS = "float_vec_first"


def arm_pair():
    from livewire.exclusive_vpu import make_pipes

    return make_pipes()


def fire(op: str, *args):
    return arm_pair().fire(op, *args)


__all__ = [
    "SURFACE_NAME",
    "ATTRACTOR_BIAS",
    "arm_vertical_stack",
    "arm_pair",
    "fire",
    "bind_fast_path",
    "v_mul",
    "v_add",
    "v_mul_vec",
    "v_add_vec",
    "v_fma",
    "v_dot",
    "v_axpy",
    "v_len2_soa",
    "v_normalize_fast",
    "v_cross_soa",
    "v_burst_fire",
    "arm_idempotent",
    "soft_then_band",
    "host_write_signal_fire",
    "soft_then_shm_historical",
    "product_chain",
    "lean_fire",
    "chain_attract",
    "chain_pathfind",
    "run_winner_case",
    "stack",
]
