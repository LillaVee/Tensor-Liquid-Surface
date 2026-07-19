# VECTOR_CLUSTER_H2H

FBF-corrected Vector Surface. Rows = tests · Columns = contenders. Median µs.
No test rows omitted. Dense: every cell timed. `p:` = proxy (non-native op); excluded from winners.

Contenders: Vec, ExclVPU, VpuFPU (nested_fpu), VpuBit (nested_alu), Float, ExclFPU,
BinArith, RustArith, NumPy, InRamVPU (product lead), SHMHist (Historical contender).

| test | Vec | ExclVPU | VpuFPU | VpuBit | Float | ExclFPU | BinArith | RustArith | NumPy | InRamVPU | SHMHist |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `v_add_contig_1k` | 0.9 | 0.9 | 0.8 | p:0.2 | 0.8 | 0.8 | p:0.1 | p:0.1 | 0.7 | 0.9 | p:1.75 |
| `v_mul_contig_1k` | 0.9 | 0.9 | 0.8 | p:0.2 | 0.9 | 0.8 | p:0.1 | p:0.1 | 0.7 | 0.9 | p:1.8 |
| `v_mul_stride2_1k` | 1.8 | 1.8 | 1.3 | p:0.2 | 1.2 | 1.3 | p:0.15 | p:0.1 | 1.2 | 1.1 | p:1.8 |
| `v_dot_1k` | 0.9 | 0.9 | 0.8 | p:0.2 | 0.7 | 0.7 | p:0.2 | p:0.15 | 0.7 | 0.9 | p:1.8 |
| `v_axpy_1k` | 1.7 | 1.7 | 1.6 | p:0.2 | 1.4 | 1.4 | p:0.1 | p:0.1 | 1.4 | 1.7 | p:1.85 |
| `v_fma_1k` | 1.6 | 1.6 | 1.5 | p:0.2 | 1.3 | 1.3 | p:0.2 | p:0.1 | 1.3 | 1.6 | p:1.8 |
| `v_len2_soa_16` | 2.0 | 2.0 | 2.1 | p:0.2 | 1.5 | 1.5 | p:0.1 | p:0.2 | 1.5 | 2.0 | p:1.8 |
| `v_normalize_fast_16` | 4.9 | 4.8 | 5.3 | p:0.2 | 2.5 | 2.5 | p:0.1 | p:0.1 | 2.4 | 4.8 | p:1.8 |
| `v_cross_soa_16` | 3.4 | 3.4 | 3.7 | p:0.2 | 2.5 | 2.5 | p:0.1 | p:0.1 | 2.5 | 3.4 | p:1.8 |
| `batch16_vec_mul` | 0.7 | 0.7 | 0.5 | p:0.2 | 0.5 | 0.5 | p:0.1 | p:0.1 | 0.4 | 0.6 | p:1.8 |
| `soft_float_3step` | 0.4 | 0.4 | 0.3 | p:0.2 | 0.3 | 0.2 | p:0.1 | 0.1 | 0.1 | 0.8 | 1.8 |
| `band_literal` | 0.2 | 0.2 | p:0.1 | 0.2 | p:0.1 | p:0.1 | 0.1 | 0.2 | 0.1 | 0.15 | p:1.8 |
| `arm_idempotent` | 0.2 | 0.2 | 0.1 | 0.1 | 0.1 | 0.1 | 8248.6 | 4888.2 | 0.1 | 0.1 | p:1.8 |
| `soft_then_band` | 0.2 | 0.2 | p:0.1 | 0.2 | p:0.1 | p:0.1 | 0.1 | 0.2 | 0.1 | 0.2 | p:1.8 |
| `inram_lead_mul` | 0.8 | 0.8 | 0.2 | p:0.15 | 0.2 | 0.2 | p:0.2 | 0.1 | 0.1 | 0.8 | 1.8 |
| `soft_then_shm` | 1.9 | 1.9 | 0.2 | p:0.2 | 0.2 | 0.1 | p:0.1 | 0.2 | 0.1 | 0.8 | 1.8 |
| `v_burst16_inram` | 1.0 | 0.9 | 0.8 | p:0.2 | 0.7 | 0.8 | p:0.1 | p:0.1 | 0.6 | 0.9 | p:1.8 |
| `attractor_normalize_tape` | 5.1 | 5.0 | 5.3 | p:0.2 | 2.4 | 2.4 | p:0.1 | p:0.1 | 2.4 | 5.0 | p:1.8 |

## Per-test fastest (native cells only; proxies excluded)

| test | winner | winner_us | NumPy_us |
|---|---|---:|---:|
| `v_add_contig_1k` | NumPy | 0.7 | 0.7 |
| `v_mul_contig_1k` | NumPy | 0.7 | 0.7 |
| `v_mul_stride2_1k` | InRamVPU | 1.1 | 1.2 |
| `v_dot_1k` | Float | 0.7 | 0.7 |
| `v_axpy_1k` | Float | 1.4 | 1.4 |
| `v_fma_1k` | Float | 1.3 | 1.3 |
| `v_len2_soa_16` | Float | 1.5 | 1.5 |
| `v_normalize_fast_16` | NumPy | 2.4 | 2.4 |
| `v_cross_soa_16` | Float | 2.5 | 2.5 |
| `batch16_vec_mul` | NumPy | 0.4 | 0.4 |
| `soft_float_3step` | RustArith | 0.1 | 0.1 |
| `band_literal` | BinArith | 0.1 | 0.1 |
| `arm_idempotent` | VpuFPU | 0.1 | 0.1 |
| `soft_then_band` | BinArith | 0.1 | 0.1 |
| `inram_lead_mul` | RustArith | 0.1 | 0.1 |
| `soft_then_shm` | ExclFPU | 0.1 | 0.1 |
| `v_burst16_inram` | NumPy | 0.6 | 0.6 |
| `attractor_normalize_tape` | Float | 2.4 | 2.4 |

tests: 18
contenders: 11
proxy_cells: 63

