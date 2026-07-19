"""Cache-line register-file passthrough into nested FPU."""
from __future__ import annotations

import numpy as np

CACHE_LINE = 64


class RegisterFile:
    __slots__ = ("slot_elems", "slot_a", "slot_b", "prefetched")

    def __init__(self, slot_elems: int = 64):
        self.slot_elems = int(slot_elems)
        self.slot_a = np.zeros(self.slot_elems, dtype=np.float64)
        self.slot_b = np.zeros(self.slot_elems, dtype=np.float64)
        self.prefetched = 0

    def prefetch(self, a, b) -> int:
        aa = np.asarray(a, dtype=np.float64).reshape(-1)
        bb = np.asarray(b, dtype=np.float64).reshape(-1)
        n = min(int(aa.size), int(bb.size), self.slot_elems)
        self.slot_a[:n] = aa[:n]
        self.slot_b[:n] = bb[:n]
        self.prefetched = n
        return n
