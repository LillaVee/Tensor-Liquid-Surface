"""VPU-owned nested ALU — twins BinArith/FloatBit band class (FBF C1/C3)."""
from __future__ import annotations

LEASE_PEER = "Livewire Arithmetic Surface/livewire/bin_arith_surface"
OWNER_ONLY = "vector_surface"
TWIN_OF = "bin_arith_surface.bitwise"


def band(a: int, b: int) -> int:
    return int(a) & int(b)


def bor(a: int, b: int) -> int:
    return int(a) | int(b)


def bxor(a: int, b: int) -> int:
    return int(a) ^ int(b)


def shl(a: int, n: int) -> int:
    return int(a) << int(n)


def shr(a: int, n: int) -> int:
    return int(a) >> int(n)


def select_bits(mask: int, a: int, b: int) -> int:
    m = int(mask)
    return (int(a) & m) | (int(b) & ~m)


def band_literal(a: int = 0xA5, b: int = 0x3C) -> int:
    return band(a, b)


def arm_noop() -> bool:
    return True


def abs_bits_f32(bits: int) -> int:
    return band(bits, 0x7FFFFFFF)


def neg_bits_f32(bits: int) -> int:
    return bxor(bits, 0x80000000)
