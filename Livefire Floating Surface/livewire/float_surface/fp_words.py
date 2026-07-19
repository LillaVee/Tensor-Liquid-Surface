"""FP32 encode/decode. Align helpers are optional (not used on hot vec path)."""
from __future__ import annotations

import struct
from typing import List, Sequence, Tuple

from livewire.float_surface.config import CACHE_LINE


def pack_f32(x: float) -> int:
    return struct.unpack("!I", struct.pack("!f", float(x)))[0]


def unpack_f32(bits: int) -> float:
    return struct.unpack("!f", struct.pack("!I", int(bits) & 0xFFFFFFFF))[0]


def aligned_f32_vector(values: Sequence[float], align: int = CACHE_LINE) -> Tuple[memoryview, List[float]]:
    """Optional pad helper ? NOT used by fp_mul_vec (sharpen #1)."""
    n = len(values)
    pad = (align - ((n * 4) % align)) % align
    buf = bytearray(pad + n * 4)
    off = pad
    for i, v in enumerate(values):
        buf[off + i * 4 : off + (i + 1) * 4] = struct.pack("<f", float(v))
    return memoryview(buf)[off : off + n * 4], [float(v) for v in values]


def align_ok(buf: memoryview | bytes, align: int = CACHE_LINE) -> bool:
    return (len(buf) % 4 == 0) and (align > 0)
