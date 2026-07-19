"""Promote Fossil/Training descriptors → InRam tensor slabs (not hot buses)."""
from __future__ import annotations

from typing import Any

import numpy as np

from livewire.exclusive_tu.tensor_slabs import host_slabs


def t_promote_inram(src: Any, *, slot: str = "a") -> np.ndarray:
    """Copy/view chart payload into process-local slab; returns working view."""
    arr = src if isinstance(src, np.ndarray) else np.asarray(src, dtype=np.float64)
    flat = arr.reshape(-1)
    lead = host_slabs()
    n = min(flat.size, lead._a.size)
    if slot == "b":
        lead._b[:n] = flat[:n]
        return lead._b[:n]
    lead._a[:n] = flat[:n]
    lead._meta = n
    return lead._a[:n]
