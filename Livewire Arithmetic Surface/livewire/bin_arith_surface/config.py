"""Bin-Arith: bitwise arithmetic surface (clone of Arith; not ternary, not bool)."""
from __future__ import annotations

SURFACE_NAME = "bin_arith"
SURFACE_KIND = "companion"
SURFACE_PORT = 7720
MEMORY_RADIX = "binary"
LEASE_PEER = "bin_arith"

GRID_ROWS = 16
GRID_COLS = 16
GRID_SIZE = GRID_ROWS * GRID_COLS

# Bitwise product ops (integers; never bool True/False)
BIT_AND = "&"
BIT_OR = "|"
BIT_XOR = "^"
BIT_NOT = "~"

HIPPO_REPLACE = "bin_arith_replace"
HIPPO_SEARCH = "bin_arith_search"
PAIR_STORE = "bin_arith_pairs"
POUR_INTERPRETER = "in_process"
POUR_LANGUAGE = "python"

# Profiled on ternary sibling: attractor > pathfind for multi-step.
# Product uses attractor; pathfind is explicit ? no runtime mode check.
PRODUCT_CHAIN_MODE = "attractor"
