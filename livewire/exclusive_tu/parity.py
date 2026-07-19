"""Optional sampled parity — off critical path (FBF C5)."""
from __future__ import annotations

import numpy as np

from livewire.exclusive_tu import nested_vpu as vpu


def sampled_checksum(a, b, out, *, stride: int = 17) -> float:
    """Cheap checksum on a stride of lanes; not full dual-rail."""
    vpu.bind_nested_vpu()
    aa = np.asarray(a, dtype=np.float64).reshape(-1)
    bb = np.asarray(b, dtype=np.float64).reshape(-1)
    oo = np.asarray(out, dtype=np.float64).reshape(-1)
    n = min(aa.size, bb.size, oo.size)
    idx = slice(0, n, max(1, int(stride)))
    prod = vpu.v_mul_vec(aa[idx], bb[idx])
    resid = vpu.fp_sub_vec(oo[idx], prod)
    return float(vpu.fp_sum(resid))
