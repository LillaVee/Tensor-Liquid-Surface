"""InRam product lead + Historical SHM-class bounce (contender only)."""
from __future__ import annotations

import numpy as np

from livewire.exclusive_tu import nested_vpu as vpu
from livewire.exclusive_tu import soft_tensor as st
from livewire.exclusive_tu.tensor_slabs import host_slabs


def host_write_signal_fire(op: str, a: float, b: float) -> float:
    lead = host_slabs()
    lead.write_pair([a], [b])
    st.bind_fast_path()
    if op == "t_mul" or op == "v_mul":
        return float(vpu.v_mul(a, b))
    return float(vpu.v_mul(a, b))


def soft_then_shm_historical(a: float, b: float) -> float:
    """Deliberate copy tax — Historical contender, not product."""
    st.bind_fast_path()
    x = np.array([a, b], dtype=np.float64).copy()
    y = x.copy()
    return float(vpu.v_mul(float(y[0]), float(y[1])))
