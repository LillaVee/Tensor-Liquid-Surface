"""Float pair pipes — FPU → float-owned bit-ALU (bin_arith winner clone). Zero cross-surface hop."""
from __future__ import annotations

_pipes = None
_band = None
_bor = None
_bxor = None


def arm_pair() -> dict:
    global _pipes, _band, _bor, _bxor
    from livewire.float_bit_alu import make_pipes, band, bor, bxor
    from livewire.float_surface.soft_float import fp_mul, fp_add

    _pipes = make_pipes()
    _pipes.bind("fp_mul", fp_mul)
    _pipes.bind("fp_add", fp_add)
    _band, _bor, _bxor = band, bor, bxor
    return {"ok": True, "owner": "float_surface", "float_bit_alu": True}


def alu_band(a: int, b: int) -> int:
    if _pipes is None:
        arm_pair()
    return _pipes.fire("band", a, b)  # type: ignore[union-attr]


def alu_bor(a: int, b: int) -> int:
    if _pipes is None:
        arm_pair()
    return _pipes.fire("bor", a, b)  # type: ignore[union-attr]


def alu_bxor(a: int, b: int) -> int:
    if _pipes is None:
        arm_pair()
    return _pipes.fire("bxor", a, b)  # type: ignore[union-attr]


def pipes():
    if _pipes is None:
        arm_pair()
    return _pipes


def soft_mul_inram(a, b):
    """Soft mul via in-RAM lead (no OS SharedMemory)."""
    from livewire.exclusive_fpu.pipes import host_write_signal_fire
    return host_write_signal_fire("fp_mul", a, b)


# back-compat alias — redirects to in-RAM (eliminates SHM tax)
soft_mul_shm = soft_mul_inram
