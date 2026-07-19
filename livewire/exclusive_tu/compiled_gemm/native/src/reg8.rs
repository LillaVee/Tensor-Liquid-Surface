//! Shared reg8 kernel — the ONE source of our GEMM (ported from Wet/Experimental/tu_lab).
//! Row-major f32, C-contiguous; accumulates into C. 8x8 AVX2+FMA reg block + scalar tails.
//! Handles arbitrary m,n,k (remainders scalar) so the walk is shape-general (R0).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// C[i0:i0+im, j0:j0+jn] += A[..] @ B[..]; lda=k, ldb=n, ldc=n. 8x8 reg block + scalar tails.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn reg8_accum(
    a: *const f32, b: *const f32, c: *mut f32,
    n: usize, k: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    let jn8 = jn - (jn % 8);
    let im8 = im - (im % 8);
    let mut ii = 0usize;
    while ii < im8 {
        let mut jj = 0usize;
        while jj < jn8 {
            let r = i0 + ii;
            let cc = j0 + jj;
            let mut acc = [
                _mm256_loadu_ps(c.add((r + 0) * n + cc)),
                _mm256_loadu_ps(c.add((r + 1) * n + cc)),
                _mm256_loadu_ps(c.add((r + 2) * n + cc)),
                _mm256_loadu_ps(c.add((r + 3) * n + cc)),
                _mm256_loadu_ps(c.add((r + 4) * n + cc)),
                _mm256_loadu_ps(c.add((r + 5) * n + cc)),
                _mm256_loadu_ps(c.add((r + 6) * n + cc)),
                _mm256_loadu_ps(c.add((r + 7) * n + cc)),
            ];
            for pp in 0..pk {
                let p = p0 + pp;
                let bv = _mm256_loadu_ps(b.add(p * n + cc));
                acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 0) * k + p)), bv, acc[0]);
                acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 1) * k + p)), bv, acc[1]);
                acc[2] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 2) * k + p)), bv, acc[2]);
                acc[3] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 3) * k + p)), bv, acc[3]);
                acc[4] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 4) * k + p)), bv, acc[4]);
                acc[5] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 5) * k + p)), bv, acc[5]);
                acc[6] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 6) * k + p)), bv, acc[6]);
                acc[7] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 7) * k + p)), bv, acc[7]);
            }
            _mm256_storeu_ps(c.add((r + 0) * n + cc), acc[0]);
            _mm256_storeu_ps(c.add((r + 1) * n + cc), acc[1]);
            _mm256_storeu_ps(c.add((r + 2) * n + cc), acc[2]);
            _mm256_storeu_ps(c.add((r + 3) * n + cc), acc[3]);
            _mm256_storeu_ps(c.add((r + 4) * n + cc), acc[4]);
            _mm256_storeu_ps(c.add((r + 5) * n + cc), acc[5]);
            _mm256_storeu_ps(c.add((r + 6) * n + cc), acc[6]);
            _mm256_storeu_ps(c.add((r + 7) * n + cc), acc[7]);
            jj += 8;
        }
        for t in 0..8 {
            let r = i0 + ii + t;
            for j in (j0 + jn8)..(j0 + jn) {
                let mut s = *c.add(r * n + j);
                for pp in 0..pk {
                    let p = p0 + pp;
                    s += *a.add(r * k + p) * *b.add(p * n + j);
                }
                *c.add(r * n + j) = s;
            }
        }
        ii += 8;
    }
    for r in (i0 + im8)..(i0 + im) {
        for j in j0..(j0 + jn) {
            let mut s = *c.add(r * n + j);
            for pp in 0..pk {
                let p = p0 + pp;
                s += *a.add(r * k + p) * *b.add(p * n + j);
            }
            *c.add(r * n + j) = s;
        }
    }
}

/// Portable scalar accumulate fallback (no AVX2).
pub unsafe fn scalar_accum(
    a: *const f32, b: *const f32, c: *mut f32, n: usize, k: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    for r in i0..(i0 + im) {
        for j in j0..(j0 + jn) {
            let mut s = *c.add(r * n + j);
            for pp in 0..pk {
                s += *a.add(r * k + p0 + pp) * *b.add((p0 + pp) * n + j);
            }
            *c.add(r * n + j) = s;
        }
    }
}

#[inline]
pub unsafe fn accum_dispatch(
    a: *const f32, b: *const f32, c: *mut f32, n: usize, k: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            reg8_accum(a, b, c, n, k, i0, j0, p0, im, jn, pk);
            return;
        }
    }
    scalar_accum(a, b, c, n, k, i0, j0, p0, im, jn, pk);
}

/// Packed-B 8x8 microkernel: B read from a CONTIGUOUS packed panel `bp` (ld `ldbp`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn reg8_accum_packed(
    a: *const f32, bp: *const f32, c: *mut f32,
    lda: usize, ldbp: usize, ldc: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    let jn8 = jn - (jn % 8);
    let im8 = im - (im % 8);
    let mut ii = 0usize;
    while ii < im8 {
        let mut jj = 0usize;
        while jj < jn8 {
            let r = i0 + ii;
            let cc = j0 + jj;
            let mut acc = [
                _mm256_loadu_ps(c.add((r + 0) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 1) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 2) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 3) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 4) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 5) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 6) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 7) * ldc + cc)),
            ];
            for pp in 0..pk {
                let bv = _mm256_loadu_ps(bp.add(pp * ldbp + jj));
                acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 0) * lda + p0 + pp)), bv, acc[0]);
                acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 1) * lda + p0 + pp)), bv, acc[1]);
                acc[2] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 2) * lda + p0 + pp)), bv, acc[2]);
                acc[3] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 3) * lda + p0 + pp)), bv, acc[3]);
                acc[4] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 4) * lda + p0 + pp)), bv, acc[4]);
                acc[5] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 5) * lda + p0 + pp)), bv, acc[5]);
                acc[6] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 6) * lda + p0 + pp)), bv, acc[6]);
                acc[7] = _mm256_fmadd_ps(_mm256_set1_ps(*a.add((r + 7) * lda + p0 + pp)), bv, acc[7]);
            }
            _mm256_storeu_ps(c.add((r + 0) * ldc + cc), acc[0]);
            _mm256_storeu_ps(c.add((r + 1) * ldc + cc), acc[1]);
            _mm256_storeu_ps(c.add((r + 2) * ldc + cc), acc[2]);
            _mm256_storeu_ps(c.add((r + 3) * ldc + cc), acc[3]);
            _mm256_storeu_ps(c.add((r + 4) * ldc + cc), acc[4]);
            _mm256_storeu_ps(c.add((r + 5) * ldc + cc), acc[5]);
            _mm256_storeu_ps(c.add((r + 6) * ldc + cc), acc[6]);
            _mm256_storeu_ps(c.add((r + 7) * ldc + cc), acc[7]);
            jj += 8;
        }
        for t in 0..8 {
            let r = i0 + ii + t;
            for j in jn8..jn {
                let mut s = *c.add(r * ldc + j0 + j);
                for pp in 0..pk {
                    s += *a.add(r * lda + p0 + pp) * *bp.add(pp * ldbp + j);
                }
                *c.add(r * ldc + j0 + j) = s;
            }
        }
        ii += 8;
    }
    for r in (i0 + im8)..(i0 + im) {
        for j in 0..jn {
            let mut s = *c.add(r * ldc + j0 + j);
            for pp in 0..pk {
                s += *a.add(r * lda + p0 + pp) * *bp.add(pp * ldbp + j);
            }
            *c.add(r * ldc + j0 + j) = s;
        }
    }
}

/// Scalar packed-B fallback (no AVX2).
pub unsafe fn scalar_accum_packed(
    a: *const f32, bp: *const f32, c: *mut f32,
    lda: usize, ldbp: usize, ldc: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    for r in i0..(i0 + im) {
        for j in 0..jn {
            let mut s = *c.add(r * ldc + j0 + j);
            for pp in 0..pk {
                s += *a.add(r * lda + p0 + pp) * *bp.add(pp * ldbp + j);
            }
            *c.add(r * ldc + j0 + j) = s;
        }
    }
}

#[inline]
pub unsafe fn accum_dispatch_packed(
    a: *const f32, bp: *const f32, c: *mut f32,
    lda: usize, ldbp: usize, ldc: usize,
    i0: usize, j0: usize, p0: usize, im: usize, jn: usize, pk: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            reg8_accum_packed(a, bp, c, lda, ldbp, ldc, i0, j0, p0, im, jn, pk);
            return;
        }
    }
    scalar_accum_packed(a, bp, c, lda, ldbp, ldc, i0, j0, p0, im, jn, pk);
}

/// Dual-packed 8xNR microkernel: A from packed panel (MR=8 stride: ap[g*pk*8 + p*8 + r]),
/// B from packed panel (bp[p*ldbp + jj]). Accumulates into C[ic:ic+mc, jc:jc+jn] (load-add, so
/// KC blocks chain correctly). Both operands stream contiguously => compute-bound inner loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
pub unsafe fn reg8_ab_packed(
    ap: *const f32, bp: *const f32, c: *mut f32, ldc: usize, ldbp: usize,
    ic: usize, jc: usize, mc: usize, jn: usize, pk: usize,
) {
    let jn8 = jn - (jn % 8);
    let mc8 = mc - (mc % 8);
    let mut ii = 0usize;
    while ii < mc8 {
        let ap_g = ap.add((ii / 8) * pk * 8);
        let mut jj = 0usize;
        while jj < jn8 {
            let r = ic + ii;
            let cc = jc + jj;
            let mut acc = [
                _mm256_loadu_ps(c.add((r + 0) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 1) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 2) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 3) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 4) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 5) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 6) * ldc + cc)),
                _mm256_loadu_ps(c.add((r + 7) * ldc + cc)),
            ];
            for p in 0..pk {
                let bv = _mm256_loadu_ps(bp.add(p * ldbp + jj));
                let ab = ap_g.add(p * 8);
                acc[0] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(0)), bv, acc[0]);
                acc[1] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(1)), bv, acc[1]);
                acc[2] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(2)), bv, acc[2]);
                acc[3] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(3)), bv, acc[3]);
                acc[4] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(4)), bv, acc[4]);
                acc[5] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(5)), bv, acc[5]);
                acc[6] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(6)), bv, acc[6]);
                acc[7] = _mm256_fmadd_ps(_mm256_set1_ps(*ab.add(7)), bv, acc[7]);
            }
            _mm256_storeu_ps(c.add((r + 0) * ldc + cc), acc[0]);
            _mm256_storeu_ps(c.add((r + 1) * ldc + cc), acc[1]);
            _mm256_storeu_ps(c.add((r + 2) * ldc + cc), acc[2]);
            _mm256_storeu_ps(c.add((r + 3) * ldc + cc), acc[3]);
            _mm256_storeu_ps(c.add((r + 4) * ldc + cc), acc[4]);
            _mm256_storeu_ps(c.add((r + 5) * ldc + cc), acc[5]);
            _mm256_storeu_ps(c.add((r + 6) * ldc + cc), acc[6]);
            _mm256_storeu_ps(c.add((r + 7) * ldc + cc), acc[7]);
            jj += 8;
        }
        for t in 0..8 {
            let row = ic + ii + t;
            for j in jn8..jn {
                let mut s = *c.add(row * ldc + jc + j);
                for p in 0..pk {
                    s += *ap_g.add(p * 8 + t) * *bp.add(p * ldbp + j);
                }
                *c.add(row * ldc + jc + j) = s;
            }
        }
        ii += 8;
    }
    let ap_g = ap.add((mc8 / 8) * pk * 8);
    for t in 0..(mc - mc8) {
        let row = ic + mc8 + t;
        for j in 0..jn {
            let mut s = *c.add(row * ldc + jc + j);
            for p in 0..pk {
                s += *ap_g.add(p * 8 + t) * *bp.add(p * ldbp + j);
            }
            *c.add(row * ldc + jc + j) = s;
        }
    }
}

/// Scalar dual-packed fallback (no AVX2).
pub unsafe fn scalar_ab_packed(
    ap: *const f32, bp: *const f32, c: *mut f32, ldc: usize, ldbp: usize,
    ic: usize, jc: usize, mc: usize, jn: usize, pk: usize,
) {
    for ii in 0..mc {
        let g = ii / 8;
        let r = ii % 8;
        let ap_g = ap.add(g * pk * 8);
        for j in 0..jn {
            let mut s = *c.add((ic + ii) * ldc + jc + j);
            for p in 0..pk {
                s += *ap_g.add(p * 8 + r) * *bp.add(p * ldbp + j);
            }
            *c.add((ic + ii) * ldc + jc + j) = s;
        }
    }
}

#[inline]
pub unsafe fn accum_dispatch_ab_packed(
    ap: *const f32, bp: *const f32, c: *mut f32, ldc: usize, ldbp: usize,
    ic: usize, jc: usize, mc: usize, jn: usize, pk: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            reg8_ab_packed(ap, bp, c, ldc, ldbp, ic, jc, mc, jn, pk);
            return;
        }
    }
    scalar_ab_packed(ap, bp, c, ldc, ldbp, ic, jc, mc, jn, pk);
}

/// Single-threaded native tiled panel-walk (zeroes C then accumulates each tile).
/// Shape-general: any m,n,k; tm/tn/tk==0 means full-extent in that axis.
pub unsafe fn walk_tiled(
    a: *const f32, b: *const f32, c: *mut f32,
    m: usize, n: usize, k: usize, tm: usize, tn: usize, tk: usize,
) {
    for idx in 0..(m * n) { *c.add(idx) = 0.0; }
    let tm = if tm == 0 { m } else { tm };
    let tn = if tn == 0 { n } else { tn };
    let tk = if tk == 0 { k } else { tk };
    let mut i0 = 0usize;
    while i0 < m {
        let im = tm.min(m - i0);
        let mut j0 = 0usize;
        while j0 < n {
            let jn = tn.min(n - j0);
            let mut p0 = 0usize;
            while p0 < k {
                let pk = tk.min(k - p0);
                accum_dispatch(a, b, c, n, k, i0, j0, p0, im, jn, pk);
                p0 += tk;
            }
            j0 += tn;
        }
        i0 += tm;
    }
}
