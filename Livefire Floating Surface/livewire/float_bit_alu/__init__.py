"""Float-owned bit-ALU atoms — cloned from winner bin_arith_surface (not exclusive_alu)."""
from __future__ import annotations
OWNER_ONLY = "float_surface"
OPS = ("band", "bor", "bxor", "bnot8")

def band(a: int, b: int) -> int:
    return int(a) & int(b)

def bor(a: int, b: int) -> int:
    return int(a) | int(b)

def bxor(a: int, b: int) -> int:
    return int(a) ^ int(b)

def bnot8(a: int) -> int:
    return (~int(a)) & 0xFF

def make_pipes():
    from livewire.exclusive_fpu.pipes import BoundDualPipes
    p = BoundDualPipes(OWNER_ONLY)
    p.bind("band", band)
    p.bind("bor", bor)
    p.bind("bxor", bxor)
    p.bind("bnot8", bnot8)
    return p

__all__ = ["OWNER_ONLY", "OPS", "band", "bor", "bxor", "bnot8", "make_pipes"]
