# CLUSTER_PERFORMANCE — Vector Surface (FBF H2H)

Source: (local H2H artifact; path omitted for portability)

| test | winner | us |
|---|---|---:|
| `v_add_contig_1k` | NumPy | 0.7 |
| `v_mul_contig_1k` | NumPy | 0.7 |
| `v_mul_stride2_1k` | InRamVPU | 1.1 |
| `v_dot_1k` | Float | 0.7 |
| `v_axpy_1k` | Float | 1.4 |
| `v_fma_1k` | Float | 1.3 |
| `v_len2_soa_16` | Float | 1.5 |
| `v_normalize_fast_16` | NumPy | 2.4 |
| `v_cross_soa_16` | Float | 2.5 |
| `batch16_vec_mul` | NumPy | 0.4 |
| `soft_float_3step` | RustArith | 0.1 |
| `band_literal` | BinArith | 0.1 |
| `arm_idempotent` | VpuFPU | 0.1 |
| `soft_then_band` | BinArith | 0.1 |
| `inram_lead_mul` | RustArith | 0.1 |
| `soft_then_shm` | ExclFPU | 0.1 |
| `v_burst16_inram` | NumPy | 0.6 |
| `attractor_normalize_tape` | Float | 2.4 |
