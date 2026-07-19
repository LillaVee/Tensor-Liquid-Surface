"""True bitwise ALU for Bin-Arith (int & | ^ ~ << >>). Not bool."""
from __future__ import annotations

from typing import List, Sequence, Tuple

MASK8 = (1 << 8) - 1
MASK16 = (1 << 16) - 1


def band(a: int, b: int) -> int:
    return int(a) & int(b)


def bor(a: int, b: int) -> int:
    return int(a) | int(b)


def bxor(a: int, b: int) -> int:
    return int(a) ^ int(b)


def bnot8(a: int) -> int:
    return (~int(a)) & MASK8


def shl(a: int, n: int = 1) -> int:
    return (int(a) << int(n)) & MASK16


def shr(a: int, n: int = 1) -> int:
    return (int(a) >> int(n)) & MASK16


def half_adder(a: int, b: int) -> Tuple[int, int]:
    """Bit sum/carry from bitwise XOR/AND (0/1 int lanes)."""
    aa, bb = int(a) & 1, int(b) & 1
    return (aa ^ bb), (aa & bb)


def full_adder(a: int, b: int, cin: int) -> Tuple[int, int]:
    s1, c1 = half_adder(a, b)
    s2, c2 = half_adder(s1, cin)
    return s2, (c1 | c2)


def ripple_add(x: Sequence[int], y: Sequence[int]) -> Tuple[List[int], int]:
    if len(x) != len(y):
        raise ValueError("bit vectors must match length")
    out: List[int] = []
    cin = 0
    for a, b in zip(x, y):
        s, cin = full_adder(a, b, cin)
        out.append(s)
    return out, cin


def bits_from_int(n: int, width: int) -> List[int]:
    return [(int(n) >> i) & 1 for i in range(width)]


def int_from_bits(bits: Sequence[int]) -> int:
    v = 0
    for i, b in enumerate(bits):
        v |= (int(b) & 1) << i
    return v


def mul_shift_add(x: int, y: int, *, width: int = 8) -> int:
    xb = bits_from_int(x, width)
    acc = 0
    mask = (1 << (width * 2)) - 1
    for i, bit in enumerate(xb):
        if bit & 1:
            acc = (acc + ((int(y) << i) & mask)) & mask
    return acc


__all__ = [
    "band",
    "bor",
    "bxor",
    "bnot8",
    "shl",
    "shr",
    "half_adder",
    "full_adder",
    "ripple_add",
    "bits_from_int",
    "int_from_bits",
    "mul_shift_add",
    "MASK8",
    "MASK16",
]
