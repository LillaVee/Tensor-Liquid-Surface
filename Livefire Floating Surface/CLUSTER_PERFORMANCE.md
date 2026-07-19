# CLUSTER_PERFORMANCE ? Floating Surface

Most performant paths for **this cluster** (FULL_CLUSTER_H2H_WINNERS, CuPy excluded).
Source: `Wet/output/_agent_os_minimal/arith_logos_profile/FULL_CLUSTER_H2H_WINNERS.{md,json}`
Layout: `GitHub/Historical/Math/CLUSTER_LAYOUT.md`

## Prefer on this Surface

| Need | Path | Why |
|---|---|---|
| Soft float 3-step / batch vec mul | `livewire.exclusive_fpu` | H2H winner (`soft_float_3step`, `batch16_vec_mul`) |
| Batch soft mul/loop, mailbox, SHM | `livewire.float_surface` | H2H winner (batch soft + mailbox + shm) |

## Do not hunt bitwise / Rust arm here

Band / mixed soft-then-band / Rust arm ? **Livewire Arithmetic Surface**
(`livewire.bin_arith_surface`, `livewire.rust_arith_surface`).

## Float-domain wins

| test | winner path | median_us | NumPy_us | vs NumPy |
|---|---|---:|---:|---|
| `soft_float_3step` | **ExclFPU** ? `livewire.exclusive_fpu (Float Surface)` | 0.2 | 0.8 | cluster wins / ties |
| `batch16_soft_mul` | **Float** ? `livewire.float_surface` | 0.7 | 0.6 | NumPy faster |
| `batch16_vec_mul` | **ExclFPU** ? `livewire.exclusive_fpu (Float Surface)` | 0.5 | 0.4 | NumPy faster |
| `batch16_soft_loop` | **Float** ? `livewire.float_surface` | 0.75 | 0.5 | NumPy faster |
| `soft_then_mailbox` | **Float** ? `livewire.float_surface` | 11.0 | 11.5 | cluster wins / ties |
| `soft_then_shm` | **Float** ? `livewire.float_surface` | 15.65 | 16.3 | cluster wins / ties |

## Full cluster winners (all tests)

| test | winner path | median_us | NumPy_us | vs NumPy |
|---|---|---:|---:|---|
| `soft_float_3step` | **ExclFPU** ? `livewire.exclusive_fpu (Float Surface)` | 0.2 | 0.8 | cluster wins / ties |
| `band_literal` | **BinArith** ? `livewire.bin_arith_surface` | 0.1 | 0.4 | cluster wins / ties |
| `mixed_soft_then_band` | **BinArith** ? `livewire.bin_arith_surface` | 0.1 | 0.5 | cluster wins / ties |
| `batch16_soft_mul` | **Float** ? `livewire.float_surface` | 0.7 | 0.6 | NumPy faster |
| `batch16_vec_mul` | **ExclFPU** ? `livewire.exclusive_fpu (Float Surface)` | 0.5 | 0.4 | NumPy faster |
| `batch16_soft_loop` | **Float** ? `livewire.float_surface` | 0.75 | 0.5 | NumPy faster |
| `arm_idempotent` | **RustArith** ? `livewire.rust_arith_surface` | 0.1 | 0.3 | cluster wins / ties |
| `soft_then_mailbox` | **Float** ? `livewire.float_surface` | 11.0 | 11.5 | cluster wins / ties |
| `soft_then_shm` | **Float** ? `livewire.float_surface` | 15.65 | 16.3 | cluster wins / ties |

## Import note

Both Surfaces export a top-level package named `livewire`. Put **this** Surface root on `PYTHONPATH` first:

`Wet/Livefire Floating Surface`

Signed forensic snapshot of the cluster: `GitHub/Historical/Math/FORENSIC_CLUSTER_20260715_SFX.py`
Signature: Jeremy Harford Lilian Harford 4733 7/15/2026

## Consolidate note

Post consolidate: prefer float_surface/exclusive_fpu soft; float_bit_alu for band; in-RAM lead (no OS SHM). See FPU_CONSOLIDATE_H2H.md
