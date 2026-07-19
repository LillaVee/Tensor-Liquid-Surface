"""Host Matrix Arena — third space (reserved 2D A/B/C), separate from InRam lead."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

_ARENA: Optional["MatrixArena"] = None
_CACHED: Optional[dict] = None


class MatrixArena:
    """Process-local reserved GEMM panels sized at arm(max_m, max_n, max_k)."""

    __slots__ = ("max_m", "max_n", "max_k", "dtype", "A", "B", "C")

    def __init__(
        self,
        max_m: int,
        max_n: int,
        max_k: int,
        *,
        dtype=np.float64,
    ) -> None:
        self.max_m = int(max_m)
        self.max_n = int(max_n)
        self.max_k = int(max_k)
        self.dtype = np.dtype(dtype)
        self.A = np.zeros((self.max_m, self.max_k), dtype=self.dtype)
        self.B = np.zeros((self.max_k, self.max_n), dtype=self.dtype)
        self.C = np.zeros((self.max_m, self.max_n), dtype=self.dtype)

    def view(self, slot: str) -> np.ndarray:
        s = slot.upper()
        if s == "A":
            return self.A
        if s == "B":
            return self.B
        if s == "C":
            return self.C
        raise KeyError(slot)

    def load(self, slot: str, src: Any, *, copy: bool = True) -> np.ndarray:
        arr = src if isinstance(src, np.ndarray) else np.asarray(src, dtype=self.dtype)
        dst = self.view(slot)
        m, n = arr.shape
        if m > dst.shape[0] or n > dst.shape[1]:
            raise ValueError(f"arena {slot} too small for {arr.shape}")
        slab = dst[:m, :n]
        if copy:
            np.copyto(slab, arr)
        else:
            slab[:] = arr
        return slab

    def fits(self, m: int, n: int, k: int) -> bool:
        return m <= self.max_m and n <= self.max_n and k <= self.max_k


def _invalidate_cache() -> None:
    global _CACHED
    _CACHED = None


def arena_arm(max_m: int, max_n: int, max_k: int, *, dtype=np.float64) -> MatrixArena:
    global _ARENA
    if _ARENA is not None and _ARENA.fits(max_m, max_n, max_k) and _ARENA.dtype == np.dtype(dtype):
        return _ARENA
    _invalidate_cache()
    _ARENA = MatrixArena(max_m, max_n, max_k, dtype=dtype)
    return _ARENA


def arena_load(slot: str, src: Any, *, copy: bool = True) -> np.ndarray:
    if _ARENA is None:
        raise RuntimeError("arena_arm required before arena_load")
    _invalidate_cache()
    return _ARENA.load(slot, src, copy=copy)


def arena_view(slot: str) -> np.ndarray:
    """Return host arena slot view (no copy). Raises if unarmed."""
    if _ARENA is None:
        raise RuntimeError("arena_arm required before arena_view")
    return _ARENA.view(slot)


def arena_load_block(mapping: dict, *, copy: bool = True) -> dict:
    """Load multiple host slots once. mapping: {'A': src, 'B': src, ...}."""
    if _ARENA is None:
        raise RuntimeError("arena_arm required before arena_load_block")
    _invalidate_cache()
    out = {}
    for slot, src in mapping.items():
        out[slot.upper()] = _ARENA.load(slot, src, copy=copy)
    return out


def cached_arena_gemm_slices(
    m: int,
    n: int,
    k: int,
    *,
    a_slot: str = "A",
    b_slot: str = "B",
    out_slot: str = "C",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached A/B/C slices; rebind on arm/load/reset or shape change."""
    global _CACHED
    if _ARENA is None:
        raise RuntimeError("arena_arm required")
    key = (m, n, k, a_slot.upper(), b_slot.upper(), out_slot.upper())
    if _CACHED is not None and _CACHED.get("key") == key:
        return _CACHED["A"], _CACHED["B"], _CACHED["C"]
    A = _ARENA.view(a_slot)[:m, :k]
    B = _ARENA.view(b_slot)[:k, :n]
    C = _ARENA.view(out_slot)[:m, :n]
    _CACHED = {"key": key, "A": A, "B": B, "C": C}
    return A, B, C


def host_matrix_arena() -> Optional[MatrixArena]:
    return _ARENA


def arena_reset() -> None:
    global _ARENA
    _ARENA = None
    _invalidate_cache()
