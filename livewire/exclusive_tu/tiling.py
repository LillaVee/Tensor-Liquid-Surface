"""Spatial tiling dispatcher — mechanism, not TU identity (FBF orch C2)."""
from __future__ import annotations

from typing import Any, Optional

_SCHEDULE_CACHE: dict[tuple, tuple] = {}


def t_tile_schedule(
    m: int,
    n: int,
    k: int,
    *,
    tm: Optional[int] = None,
    tn: Optional[int] = None,
    tk: Optional[int] = None,
) -> list[dict[str, int]]:
    """Decompose GEMM extents into tile descriptors. Cached by key."""
    mm, nn, kk = int(m), int(n), int(k)
    ttm = mm if tm is None else int(tm)
    ttn = nn if tn is None else int(tn)
    ttk = kk if tk is None else int(tk)
    key = (mm, nn, kk, ttm, ttn, ttk)
    hit = _SCHEDULE_CACHE.get(key)
    if hit is not None:
        return list(hit)
    tiles: list[dict[str, int]] = []
    for i0 in range(0, mm, ttm):
        for j0 in range(0, nn, ttn):
            for p0 in range(0, kk, ttk):
                tiles.append(
                    {
                        "i0": i0,
                        "j0": j0,
                        "p0": p0,
                        "im": min(ttm, mm - i0),
                        "jn": min(ttn, nn - j0),
                        "pk": min(ttk, kk - p0),
                    }
                )
    _SCHEDULE_CACHE[key] = tuple(tiles)
    return list(tiles)


def tile_count(m: int, n: int, k: int, **kw: Any) -> int:
    return len(t_tile_schedule(m, n, k, **kw))


def clear_schedule_cache() -> None:
    _SCHEDULE_CACHE.clear()
