"""INTERFACE LOCK — exclusive VPU → nested FPU → nested ALU.

FBF C6/C9: pipe signatures locked; geometry OPS + fused burst contract at
INTERFACE_VERSION=3 (gather/scatter, T-junction normalize, prestacked burst).

Change DualPipes.bind/fire and OneWayPipe.put/get only with operator unlock.
"""
OWNER_ONLY = "vector_surface"
# v3: gather/scatter + geometry T-junction + prestacked v_burst_fire fuse
INTERFACE_VERSION = 3
HOMED_ON_VECTOR_SURFACE = True
SYMMETRY_MODEL = "asymmetric_vpu_owns_clones"
PRODUCT_SHM = False
# Product layout: contiguous SoA default; stride API only when source is interleaved
PRODUCT_LAYOUT = "soa_dense_default_stride_only_when_source_interleaved"
OPS = (
    "v_mul",
    "v_add",
    "v_mul_vec",
    "v_add_vec",
    "v_burst_fire",
    "fire_at_addr",
    "v_fma",
    "v_dot",
    "v_axpy",
    "v_len2_soa",
    "v_normalize_fast",
    "v_cross_soa",
    "v_gather",
    "v_scatter",
)
