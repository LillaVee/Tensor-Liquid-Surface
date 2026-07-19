"""ALU surface sequencer: bit (bin_arith) -> arm (rust) -> FPU (exclusive_fpu clone). Local only."""
from __future__ import annotations

def band(a, b):
    from livewire.bin_arith_surface import band as _band
    return _band(a, b)

def soft_mul(a, b):
    from livewire.exclusive_fpu import fp_mul
    return fp_mul(float(a), float(b))

def soft_then_band(a, b, mask_a, mask_b):
    s = soft_mul(a, b)
    # interpret product bits via band on int casts of operands (winner mixed path shape)
    from livewire.bin_arith_surface import band as _band
    return float(s), _band(int(mask_a), int(mask_b))

def arm():
    from livewire.rust_arith_surface import arm_vertical_stack
    return arm_vertical_stack()

def soft_mul_inram(a, b):
    from livewire.exclusive_fpu.pipes import host_write_signal_fire
    return host_write_signal_fire("fp_mul", a, b)
