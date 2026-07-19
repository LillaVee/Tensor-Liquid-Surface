"""tensor → nested vec_float → local_bit → optional arm."""
from __future__ import annotations

from livewire.exclusive_tu import nested_vpu as vpu
from livewire.exclusive_tu import soft_tensor as st


def run_tensor_then_bit(a, b, x: int = 0xF0, y: int = 0x0F) -> dict:
    st.bind_fast_path()
    out = st.t_mul(a, b)
    band = vpu.band_literal(x, y)
    return {"tensor": out, "band": band}
