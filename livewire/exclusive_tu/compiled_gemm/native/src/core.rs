//! Pyo3-FREE compute core — shared by the PyO3 shim (Python caller) AND a native Rust caller
//! (Track C). `tu_matmul_core` = route + seat dispatch, plain Rust. This is the "one core, two
//! callers" design: the win lands once here and is reused by every caller.

use crate::pool;

pub(crate) const CORE_LARGE_MNK: u128 = 100_000_000; // mnk >= => BLAS bridge (deep-K square / Track B)
pub(crate) const CORE_POOL_MIN_MNK: u128 = 8_000_000; // mnk <= => reg8 oneshot seat

/// Scalar fallback (portable, no SIMD) — correct for any shape.
pub(crate) unsafe fn gemm_scalar(a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize) {
    for i in 0..m {
        let crow = c.add(i * n);
        for j in 0..n {
            *crow.add(j) = 0.0;
        }
        for p in 0..k {
            let aip = *a.add(i * k + p);
            let brow = b.add(p * n);
            for j in 0..n {
                *crow.add(j) += aip * *brow.add(j);
            }
        }
    }
}

/// 8x8 register-blocked AVX2+FMA interior; scalar tails for remainder rows/cols.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub(crate) unsafe fn gemm_reg8(a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize) {
    use std::arch::x86_64::*;
    let n8 = n - (n % 8);
    let m8 = m - (m % 8);
    let mut i0 = 0usize;
    while i0 < m8 {
        let mut j0 = 0usize;
        while j0 < n8 {
            let mut acc = [_mm256_setzero_ps(); 8];
            for p in 0..k {
                let bvec = _mm256_loadu_ps(b.add(p * n + j0));
                acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 0) * k + p)), bvec, acc[0]);
                acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 1) * k + p)), bvec, acc[1]);
                acc[2] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 2) * k + p)), bvec, acc[2]);
                acc[3] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 3) * k + p)), bvec, acc[3]);
                acc[4] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 4) * k + p)), bvec, acc[4]);
                acc[5] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 5) * k + p)), bvec, acc[5]);
                acc[6] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 6) * k + p)), bvec, acc[6]);
                acc[7] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((i0 + 7) * k + p)), bvec, acc[7]);
            }
            _mm256_storeu_ps(c.add((i0 + 0) * n + j0), acc[0]);
            _mm256_storeu_ps(c.add((i0 + 1) * n + j0), acc[1]);
            _mm256_storeu_ps(c.add((i0 + 2) * n + j0), acc[2]);
            _mm256_storeu_ps(c.add((i0 + 3) * n + j0), acc[3]);
            _mm256_storeu_ps(c.add((i0 + 4) * n + j0), acc[4]);
            _mm256_storeu_ps(c.add((i0 + 5) * n + j0), acc[5]);
            _mm256_storeu_ps(c.add((i0 + 6) * n + j0), acc[6]);
            _mm256_storeu_ps(c.add((i0 + 7) * n + j0), acc[7]);
            j0 += 8;
        }
        for r in 0..8 {
            let irow = i0 + r;
            for j in n8..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += *a.add(irow * k + p) * *b.add(p * n + j);
                }
                *c.add(irow * n + j) = s;
            }
        }
        i0 += 8;
    }
    for i in m8..m {
        for j in 0..n {
            let mut s = 0.0f32;
            for p in 0..k {
                s += *a.add(i * k + p) * *b.add(p * n + j);
            }
            *c.add(i * n + j) = s;
        }
    }
}

/// Dispatch: AVX2+FMA kernel when supported, else scalar. Single boot-time feature probe.
pub(crate) unsafe fn sgemm_ours(a: *const f32, b: *const f32, c: *mut f32, m: usize, n: usize, k: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            gemm_reg8(a, b, c, m, n, k);
            return;
        }
    }
    gemm_scalar(a, b, c, m, n, k);
}

/// Plain-Rust dispatch core: route (m,n,k)->seat, dispatch. `c` caller-owned, (m,n) C-contiguous.
/// Returns true if handled natively; false = large bridge sentinel.
pub fn tu_matmul_core(
    a: *const f32,
    b: *const f32,
    c: *mut f32,
    m: usize,
    n: usize,
    k: usize,
    active_256: usize,
    active_big: usize,
) -> bool {
    let mnk = (m as u128) * (n as u128) * (k as u128);
    let d = if m >= n { m } else { n };
    if mnk >= CORE_LARGE_MNK {
        return false;
    }
    if mnk <= CORE_POOL_MIN_MNK || pool::pool_size() == 0 {
        unsafe {
            sgemm_ours(a, b, c, m, n, k);
        }
        return true;
    }
    let active = if d <= 256 { active_256 } else { active_big };
    pool::gemm(a as usize, b as usize, c as usize, m, n, k, 0, 128, 128, active, false, true);
    true
}
