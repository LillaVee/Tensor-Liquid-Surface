"""INTERFACE LOCK â€” exclusive TU â†’ nested VPU â†’ nested FPU â†’ nested ALU.

SYMMETRY_MODEL=asymmetric_tu_owns_vpu (FBF C1).
v6: PRODUCT_VRAM_TIER=optional + compiled_gemm probe + stream pipeline APIs.
v7: deterministic MNK size-law binds host or resident matmul once at attract compile.
Product t_matmul oneshot UNCHANGED (Dry f64). VRAM = ADMITTED_OPTIONAL_TIER.
Measured fair/block 2Ã— gates remain separate (honest; optional â‰  2Ã— eligible).
Hot memory: InRam lead + Matrix Arena (host/VRAM); not Fossil/SHM.
"""
OWNER_ONLY = "tensor_surface"
INTERFACE_VERSION = 8
HOMED_ON_TENSOR_SURFACE = True
SYMMETRY_MODEL = "asymmetric_tu_owns_vpu"
PRODUCT_SHM = False
PRODUCT_LAYOUT = "slab_dense_default_tile_from_vpu_h2h_contracts"
ATTRACTOR_BIAS = "tensor_first"
PRODUCT_MATMUL = "t_matmul_oneshot_single_fire"
PRODUCT_MATMUL_SIZE_LAW = "deterministic_mnk_cut"
SMALL_MAX_MNK = 1048576  # 128*128*64
LARGE_MIN_MNK = 4194304  # 256*64*256
SIZE_CLASS_SMALL_HOST = "SMALL_HOST"
SIZE_CLASS_LARGE_RESIDENT = "LARGE_RESIDENT"
PRODUCT_ARENA = "matrix_arena_host_optional_vram_contender"
PRODUCT_VRAM_TIER = "optional"
PRODUCT_VRAM_STATUS = "ADMITTED_OPTIONAL_TIER"
PRODUCT_COMPILED_GEMM = "rust_host_plus_own_cuda_kernel"
OPS = (
    "t_mul",
    "t_add",
    "t_fma",
    "t_matmul",
    "t_matmul_large",
    "classify_matmul_size",
    "t_matmul_f32",
    "t_matmul_tiled",
    "t_matmul_arena",
    "t_matmul_block",
    "arena_arm",
    "arena_load",
    "arena_load_block",
    "arena_view",
    "t_matmul_vram_resident",
    "arena_arm_vram",
    "arena_load_vram",
    "vram_backend_probe",
    "compiled_backend_probe",
    "t_matmul_compiled_f32",
    "vram_stream_arm",
    "t_matmul_pipeline_promote_fire",
    "t_batch_mul",
    "t_contract",
    "t_promote_inram",
    "t_tile_schedule",
    "grid_memory_start",
    "grid_ingest",
    "t_matmul_grid_epoch",
)

