"""P63-FPU ternary Float Liquid Surface (sharpened thin numeric engine)."""
from livewire.float_surface.atom_fire import METHOD_ATOMS
from livewire.float_surface import config as _cfg
from livewire.float_surface.config import (
    CACHE_LINE,
    GRID_SIZE,
    LEASE_PEER,
    SURFACE_NAME,
    SURFACE_PORT,
)
from livewire.float_surface.device_unit import (
    ResultMailbox,
    default_mailbox,
    deposit_to_mailbox,
    device_arm_status,
    ensure_device_armed,
)
from livewire.float_surface.fp_words import align_ok, aligned_f32_vector, pack_f32, unpack_f32
from livewire.float_surface.soft_float import (
    bind_fast_path,
    fp_add,
    fp_add_vec,
    fp_mul,
    fp_mul_vec,
    fp_mul_batch,
    fp_add_batch,
    fp_mul_vec_list,
    set_device_mode,
)
from livewire.float_surface.vertical_fire import (
    arm_device,
    arm_vertical_stack,
    ensure_operators_warm,
    fire_scalar,
)


def __getattr__(name: str):
    if name == "SURFACE_MUTABLE":
        return bool(_cfg.SURFACE_MUTABLE)
    raise AttributeError(name)



from livewire.float_surface.pair_pipes import (
    alu_band,
    alu_bor,
    alu_bxor,
    arm_pair as arm_exclusive_alu,
)

__all__ = [
    "alu_band",
    "alu_bor",
    "alu_bxor",
    "arm_exclusive_alu",
    "METHOD_ATOMS",
    "CACHE_LINE",
    "GRID_SIZE",
    "LEASE_PEER",
    "SURFACE_MUTABLE",
    "SURFACE_NAME",
    "SURFACE_PORT",
    "ResultMailbox",
    "default_mailbox",
    "deposit_to_mailbox",
    "device_arm_status",
    "ensure_device_armed",
    "align_ok",
    "aligned_f32_vector",
    "pack_f32",
    "unpack_f32",
    "bind_fast_path",
    "fp_add",
    "fp_add_vec",
    "fp_mul",
    "fp_mul_vec", "fp_mul_batch", "fp_add_batch",
    "fp_mul_vec_list",
    "set_device_mode",
    "arm_device",
    "arm_vertical_stack",
    "ensure_operators_warm",
    "fire_scalar",
]
