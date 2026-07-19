"""FPU surface sequencer: FPU (float/excl) -> bit (float_bit_alu). Local only."""
from __future__ import annotations

def soft_mul(a, b):
    from livewire.float_surface.soft_float import fp_mul
    return fp_mul(float(a), float(b))

def excl_mul(a, b):
    from livewire.exclusive_fpu import fp_mul
    return fp_mul(float(a), float(b))

def band(a, b):
    from livewire.float_bit_alu import band as _band
    return _band(a, b)

def soft_then_band(a, b, mask_a, mask_b):
    s = soft_mul(a, b)
    return float(s), band(int(mask_a), int(mask_b))

def soft_mul_inram(a, b):
    from livewire.exclusive_fpu.pipes import host_write_signal_fire
    return host_write_signal_fire("fp_mul", a, b)
