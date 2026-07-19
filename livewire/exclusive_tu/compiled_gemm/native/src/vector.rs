//! E3 — TU-local native elementwise (1D f32, C-contiguous). AVX2+FMA interior with scalar
//! remainder + scalar fallback (L6 portable, runtime feature-detected). Zero control tax.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mul_avx2(a: *const f32, b: *const f32, o: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let n8 = n - (n % 8);
    let mut i = 0;
    while i < n8 {
        _mm256_storeu_ps(o.add(i), _mm256_mul_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))));
        i += 8;
    }
    for j in n8..n {
        *o.add(j) = *a.add(j) * *b.add(j);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_avx2(a: *const f32, b: *const f32, o: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let n8 = n - (n % 8);
    let mut i = 0;
    while i < n8 {
        _mm256_storeu_ps(o.add(i), _mm256_add_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i))));
        i += 8;
    }
    for j in n8..n {
        *o.add(j) = *a.add(j) + *b.add(j);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fma_avx2(a: *const f32, b: *const f32, c: *const f32, o: *mut f32, n: usize) {
    use std::arch::x86_64::*;
    let n8 = n - (n % 8);
    let mut i = 0;
    while i < n8 {
        let r = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), _mm256_loadu_ps(c.add(i)));
        _mm256_storeu_ps(o.add(i), r);
        i += 8;
    }
    for j in n8..n {
        *o.add(j) = *a.add(j) * *b.add(j) + *c.add(j);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_avx2(a: *const f32, b: *const f32, n: usize) -> f32 {
    // LEAD-E3a fix: 8 independent FMA accumulators break the single-accumulator dependency chain
    // (~4-cycle FMA latency on Zen4 x 2 FMA units => ~8 in-flight to hit memory bandwidth instead
    // of being latency-bound). 64 floats/iter, then 8-wide tail, then scalar tail. Purity kept:
    // still one native kernel, no NumPy, no Python, runtime feature-detected (scalar fallback below).
    use std::arch::x86_64::*;
    let mut acc = [_mm256_setzero_ps(); 8];
    let n64 = n - (n % 64);
    let mut i = 0;
    while i < n64 {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)),      _mm256_loadu_ps(b.add(i)),      acc[0]);
        acc[1] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 8)),  _mm256_loadu_ps(b.add(i + 8)),  acc[1]);
        acc[2] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)), acc[2]);
        acc[3] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)), acc[3]);
        acc[4] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 32)), _mm256_loadu_ps(b.add(i + 32)), acc[4]);
        acc[5] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 40)), _mm256_loadu_ps(b.add(i + 40)), acc[5]);
        acc[6] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 48)), _mm256_loadu_ps(b.add(i + 48)), acc[6]);
        acc[7] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i + 56)), _mm256_loadu_ps(b.add(i + 56)), acc[7]);
        i += 64;
    }
    let n8 = n - (n % 8);
    while i < n8 {
        acc[0] = _mm256_fmadd_ps(_mm256_loadu_ps(a.add(i)), _mm256_loadu_ps(b.add(i)), acc[0]);
        i += 8;
    }
    let s01 = _mm256_add_ps(acc[0], acc[1]);
    let s23 = _mm256_add_ps(acc[2], acc[3]);
    let s45 = _mm256_add_ps(acc[4], acc[5]);
    let s67 = _mm256_add_ps(acc[6], acc[7]);
    let sum = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_add_ps(s45, s67));
    let mut buf = [0f32; 8];
    _mm256_storeu_ps(buf.as_mut_ptr(), sum);
    let mut s = buf.iter().sum::<f32>();
    for j in n8..n {
        s += *a.add(j) * *b.add(j);
    }
    s
}

#[inline]
fn has_simd() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        return std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    }
    #[allow(unreachable_code)]
    false
}

pub(crate) unsafe fn v_mul(a: *const f32, b: *const f32, o: *mut f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_simd() { return mul_avx2(a, b, o, n); }
    for i in 0..n { *o.add(i) = *a.add(i) * *b.add(i); }
}

pub(crate) unsafe fn v_add(a: *const f32, b: *const f32, o: *mut f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_simd() { return add_avx2(a, b, o, n); }
    for i in 0..n { *o.add(i) = *a.add(i) + *b.add(i); }
}

pub(crate) unsafe fn v_fma(a: *const f32, b: *const f32, c: *const f32, o: *mut f32, n: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_simd() { return fma_avx2(a, b, c, o, n); }
    for i in 0..n { *o.add(i) = *a.add(i) * *b.add(i) + *c.add(i); }
}

pub(crate) unsafe fn v_dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if has_simd() { return dot_avx2(a, b, n); }
    let mut s = 0f32;
    for i in 0..n { s += *a.add(i) * *b.add(i); }
    s
}
