"""Float-only METHOD_ATOMS (pour + lock). No Arith node imports."""
from __future__ import annotations

from typing import Dict, Tuple

# Owned FPU atoms only ? Float-native float arithmetic.
METHOD_ATOMS: Dict[str, Tuple[Tuple[int, int], ...]] = {
    "fp_mul": ((0, 0), (0, 1), (0, 2)),
    "fp_add": ((1, 0), (1, 1), (1, 2)),
    "fp_encode": ((2, 0), (2, 1)),
    "fp_decode": ((2, 2), (2, 3)),
}
