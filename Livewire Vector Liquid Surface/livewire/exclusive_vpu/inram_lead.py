"""Process-local InRamLead — product hot path (FBF C2). No OS SharedMemory."""
from __future__ import annotations

import ctypes
from typing import Optional

import numpy as np

_LEAD: Optional["_InRamLead"] = None


class _InRamLead:
    __slots__ = ("_arr", "_flag", "_last_off", "_soa_x", "_soa_y", "_soa_z")

    def __init__(self):
        self._arr = np.zeros(8, dtype=np.float64)
        self._flag = ctypes.c_uint64(0)
        self._last_off = 0
        self._soa_x = np.zeros(64, dtype=np.float64)
        self._soa_y = np.zeros(64, dtype=np.float64)
        self._soa_z = np.zeros(64, dtype=np.float64)

    def write_pair(self, a: float, b: float) -> int:
        self._arr[0] = float(a)
        self._arr[1] = float(b)
        self._last_off = 0
        return 0

    def write_soa(self, x, y, z, *, dtype=np.float64) -> int:
        """Write dense SoA slabs (product default layout — not interleaved)."""
        dt = np.dtype(dtype)
        if self._soa_x.dtype != dt:
            nmax = self._soa_x.size
            self._soa_x = np.zeros(nmax, dtype=dt)
            self._soa_y = np.zeros(nmax, dtype=dt)
            self._soa_z = np.zeros(nmax, dtype=dt)
        xa = np.asarray(x, dtype=dt).reshape(-1)
        ya = np.asarray(y, dtype=dt).reshape(-1)
        za = np.asarray(z, dtype=dt).reshape(-1)
        n = min(xa.size, ya.size, za.size, self._soa_x.size)
        self._soa_x[:n] = xa[:n]
        self._soa_y[:n] = ya[:n]
        self._soa_z[:n] = za[:n]
        self._arr[3] = float(n)
        return n

    def soa_lanes(self, n: Optional[int] = None):
        """Return contiguous SoA views for product mul (stride=1)."""
        nn = int(self._arr[3]) if n is None else int(n)
        return self._soa_x[:nn], self._soa_y[:nn], self._soa_z[:nn]

    def absolute_addr(self, offset: int = 0) -> int:
        return ctypes.addressof(ctypes.c_double.from_buffer(self._arr, int(offset) * 8))

    def signal_work_ready(self) -> None:
        self._flag.value = 1

    def write_result_scalar(self, value: float) -> None:
        self._arr[2] = float(value)
        self._flag.value = 2


def lead() -> _InRamLead:
    global _LEAD
    if _LEAD is None:
        _LEAD = _InRamLead()
    return _LEAD
