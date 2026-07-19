"""Process-local tensor slabs — product hot memory (FBF C4)."""
from __future__ import annotations

import numpy as np


class TensorSlabs:
    __slots__ = ("_a", "_b", "_c", "_out", "_meta")

    def __init__(self, n: int = 1024, dtype=np.float64):
        dt = np.dtype(dtype)
        self._a = np.zeros(n, dtype=dt)
        self._b = np.zeros(n, dtype=dt)
        self._c = np.zeros(n, dtype=dt)
        self._out = np.zeros(n, dtype=dt)
        self._meta = 0

    def write_pair(self, a, b) -> None:
        aa = np.asarray(a, dtype=self._a.dtype).reshape(-1)
        bb = np.asarray(b, dtype=self._b.dtype).reshape(-1)
        n = min(aa.size, bb.size, self._a.size)
        self._a[:n] = aa[:n]
        self._b[:n] = bb[:n]
        self._meta = n

    def lanes(self):
        n = int(self._meta) or self._a.size
        return self._a[:n], self._b[:n]


_LEAD = TensorSlabs()


def host_slabs() -> TensorSlabs:
    return _LEAD
