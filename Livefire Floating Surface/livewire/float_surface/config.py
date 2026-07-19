"""Ternary Float (FPU) surface config ? Livefire Floating Surface."""
from __future__ import annotations

SURFACE_NAME = "ternary_float"
SURFACE_KIND = "companion"
SURFACE_PORT = 7722
LEASE_PEER = "ternary_float"
GRID_ROWS = 16
GRID_COLS = 16
GRID_SIZE = GRID_ROWS * GRID_COLS
CACHE_LINE = 64  # host L1/L2 typical
SURFACE_MUTABLE = True  # flipped False after arm lock
