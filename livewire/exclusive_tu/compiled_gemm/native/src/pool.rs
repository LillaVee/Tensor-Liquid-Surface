//! Persistent boot thread pool (P3+P4) — ported from Wet/Experimental/tu_lab.
//! Workers spawned ONCE at `init` and reused across GEMM epochs, so the ~1.5 ms per-call
//! spawn floor (F4) is paid only at boot. Workers park on a Condvar between epochs (no core
//! burn). Row-band partition: each worker owns a disjoint set of output rows => no write
//! races, no locks. Bands are 8-aligned (F10) so no worker hits reg8's scalar tail.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::reg8::{accum_dispatch, accum_dispatch_ab_packed, accum_dispatch_packed};

// AVX-512 laned seat (B7-reclaim): 14x16 wide microkernel for the tall short-K sub-band.
// One 16-wide zmm B-load reused across 14 rows/k-step (14 FMA / 1 load) => higher arithmetic
// intensity than reg8's 8x8 AVX2. Row-band per worker == the 16x1 lane config that won the
// Harford tall-short-K grade. Requires avx512f (host-gated in Python; never routed here otherwise).
const MR2: usize = 14;
const NR16: usize = 16;

#[derive(Clone, Copy)]
struct Job {
    a: usize,
    b: usize,
    c: usize,
    m: usize,
    n: usize,
    k: usize,
    tm: usize,
    tn: usize,
    tk: usize,
    active: usize,
    packb: bool,
    // P7 shared-pack-B: bp = shared packed-B base ptr; nc/kc = block sizes;
    // mode 0 = legacy compute_band, 1 = pack B (phase 1), 2 = compute reading shared bp (phase 2).
    bp: usize,
    ap: usize,
    nc: usize,
    kc: usize,
    mode: u8,
    epoch: u64,
    shutdown: bool,
}

impl Job {
    const EMPTY: Job = Job {
        a: 0, b: 0, c: 0, m: 0, n: 0, k: 0, tm: 0, tn: 0, tk: 0,
        active: 0, packb: false, bp: 0, ap: 0, nc: 0, kc: 0, mode: 0, epoch: 0, shutdown: false,
    };
}

struct Shared {
    state: Mutex<Job>,
    go: Condvar,
    done: AtomicUsize,
}

struct Pool {
    shared: Arc<Shared>,
    handles: Vec<JoinHandle<()>>,
    nthreads: usize,
}

static POOL: OnceLock<Mutex<Option<Pool>>> = OnceLock::new();

fn slot() -> &'static Mutex<Option<Pool>> {
    POOL.get_or_init(|| Mutex::new(None))
}

// P7 — persistent shared packed-B buffer (grown once, reused; no per-call malloc, Law-4).
// Serialized by the pool lock in gemm_shared_packb, so the raw ptr stays valid across the epoch.
static BP_BUF: OnceLock<Mutex<Vec<f32>>> = OnceLock::new();

fn ensure_bp(need: usize) -> usize {
    let cell = BP_BUF.get_or_init(|| Mutex::new(Vec::new()));
    let mut v = cell.lock().unwrap();
    if v.len() < need {
        v.resize(need, 0.0);
    }
    v.as_mut_ptr() as usize
}

// P7 step-2 — persistent packed-A arena (active * MC * KC), one MC*KC slot per worker, boot-grown.
static AP_BUF: OnceLock<Mutex<Vec<f32>>> = OnceLock::new();

fn ensure_ap(need: usize) -> usize {
    let cell = AP_BUF.get_or_init(|| Mutex::new(Vec::new()));
    let mut v = cell.lock().unwrap();
    if v.len() < need {
        v.resize(need, 0.0);
    }
    v.as_mut_ptr() as usize
}

// Pack A[ic:ic+mc, pc:pc+pk] into ap, MR=8 panel-major: ap[g*pk*8 + p*8 + r].
unsafe fn pack_a(a: *const f32, lda: usize, ic: usize, pc: usize, mc: usize, pk: usize, ap: *mut f32) {
    let n_panels = (mc + 7) / 8;
    for g in 0..n_panels {
        let pr = 8.min(mc - g * 8);
        for p in 0..pk {
            let dst = ap.add(g * pk * 8 + p * 8);
            for r in 0..pr {
                *dst.add(r) = *a.add((ic + g * 8 + r) * lda + pc + p);
            }
        }
    }
}

// Mode 3: pack A per (MC,KC) block into this worker's arena slot, reuse across the full N sweep
// against the shared packed B. Both operands contiguous => compute-bound.
unsafe fn compute_shared_packa(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let a = job.a as *const f32;
    let bp0 = job.bp as *const f32;
    let c = job.c as *mut f32;
    let (m, n, k) = (job.m, job.n, job.k);
    let raw = (m + job.active - 1) / job.active;
    let rows_per = (raw + 7) & !7usize;
    let rb0 = wid * rows_per;
    if rb0 >= m {
        return;
    }
    let rb_end = (rb0 + rows_per).min(m);
    let mc_blk = if job.tm == 0 { 128 } else { job.tm };
    let kc = if job.kc == 0 { k } else { job.kc };
    let nc = if job.nc == 0 { n } else { job.nc };
    let ap = (job.ap as *mut f32).add(wid * mc_blk * kc);

    let mut ic = rb0;
    while ic < rb_end {
        let mc = mc_blk.min(rb_end - ic);
        let mut pc = 0usize;
        while pc < k {
            let pk = kc.min(k - pc);
            pack_a(a, k, ic, pc, mc, pk, ap);
            let mut jc = 0usize;
            while jc < n {
                let jn = nc.min(n - jc);
                let bpp = bp0.add(k * jc + pc * jn);
                accum_dispatch_ab_packed(ap, bpp, c, n, jn, ic, jc, mc, jn, pk);
                jc += nc;
            }
            pc += kc;
        }
        ic += mc_blk;
    }
}

// Pack the entire B into shared bp in per-jc-panel row-major layout: panel jc occupies
// [k*jc .. k*jc + k*jn), element (p, jj) at bp[k*jc + p*jn + jj]. Panels partitioned across
// workers (disjoint => no races). ONE pack total (vs the legacy per-thread re-pack).
unsafe fn pack_band(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let b = job.b as *const f32;
    let bp = job.bp as *mut f32;
    let (n, k) = (job.n, job.k);
    let nc = if job.nc == 0 { n } else { job.nc };
    let n_panels = (n + nc - 1) / nc;
    let per = (n_panels + job.active - 1) / job.active;
    let p_start = wid * per;
    let p_end = ((wid + 1) * per).min(n_panels);
    let mut pi = p_start;
    while pi < p_end {
        let jc = pi * nc;
        let jn = nc.min(n - jc);
        let base = k * jc;
        for p in 0..k {
            std::ptr::copy_nonoverlapping(b.add(p * n + jc), bp.add(base + p * jn), jn);
        }
        pi += 1;
    }
}

// Compute this worker's 8-aligned row-band against the SHARED packed bp (read-only).
unsafe fn compute_shared(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let a = job.a as *const f32;
    let bp = job.bp as *const f32;
    let c = job.c as *mut f32;
    let (m, n, k) = (job.m, job.n, job.k);
    let raw = (m + job.active - 1) / job.active;
    let rows_per = (raw + 7) & !7usize;
    let r0 = wid * rows_per;
    if r0 >= m {
        return;
    }
    let r_end = (r0 + rows_per).min(m);
    let nc = if job.nc == 0 { n } else { job.nc };
    let kc = if job.kc == 0 { k } else { job.kc };
    let n_panels = (n + nc - 1) / nc;
    let mut pi = 0usize;
    while pi < n_panels {
        let jc = pi * nc;
        let jn = nc.min(n - jc);
        let base = k * jc;
        let mut p0 = 0usize;
        while p0 < k {
            let pk = kc.min(k - p0);
            accum_dispatch_packed(
                a, bp.add(base + p0 * jn), c, k, jn, n, r0, jc, p0, r_end - r0, jn, pk,
            );
            p0 += kc;
        }
        pi += 1;
    }
}

// Mode 5 — pack all B as NR=8 panels: bp[jpanel*k*8 + p*8 + jj] (jpanel = jc/8). Makes the
// microkernel's k-loop B reads contiguous (stride 8), unlike the NC-wide row pack (stride NC).
unsafe fn pack_band_nr(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let b = job.b as *const f32;
    let bp = job.bp as *mut f32;
    let (n, k) = (job.n, job.k);
    let n_panels = (n + 7) / 8;
    let per = (n_panels + job.active - 1) / job.active;
    let mut jpanel = wid * per;
    let end = ((wid + 1) * per).min(n_panels);
    while jpanel < end {
        let jc = jpanel * 8;
        let jn = 8.min(n - jc);
        let base = jpanel * k * 8;
        for p in 0..k {
            let src = b.add(p * n + jc);
            let dst = bp.add(base + p * 8);
            for jj in 0..jn {
                *dst.add(jj) = *src.add(jj);
            }
        }
        jpanel += 1;
    }
}

// Mode 6 — pack-A + NR=8-panel shared B. NC (job.nc) bounds the C/B working set; NR=8 inner panel
// keeps B contiguous in k. Reuses reg8_ab_packed with ldbp=8.
unsafe fn compute_shared_packa_nr(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let a = job.a as *const f32;
    let bp0 = job.bp as *const f32;
    let c = job.c as *mut f32;
    let (m, n, k) = (job.m, job.n, job.k);
    let raw = (m + job.active - 1) / job.active;
    let rows_per = (raw + 7) & !7usize;
    let rb0 = wid * rows_per;
    if rb0 >= m {
        return;
    }
    let rb_end = (rb0 + rows_per).min(m);
    let mc_blk = if job.tm == 0 { 128 } else { job.tm };
    let kc = if job.kc == 0 { k } else { job.kc };
    let nc = if job.nc == 0 { n } else { job.nc };
    let ap = (job.ap as *mut f32).add(wid * mc_blk * kc);

    let mut ic = rb0;
    while ic < rb_end {
        let mc = mc_blk.min(rb_end - ic);
        let mut pc = 0usize;
        while pc < k {
            let pk = kc.min(k - pc);
            pack_a(a, k, ic, pc, mc, pk, ap);
            let mut jcb = 0usize;
            while jcb < n {
                let jend = (jcb + nc).min(n);
                let mut jp = jcb;
                while jp < jend {
                    let jn = 8.min(n - jp);
                    let bp_panel = bp0.add((jp / 8) * k * 8 + pc * 8);
                    accum_dispatch_ab_packed(ap, bp_panel, c, n, 8, ic, jp, mc, jn, pk);
                    jp += 8;
                }
                jcb += nc;
            }
            pc += kc;
        }
        ic += mc_blk;
    }
}

fn run_epoch(pool: &Pool, mut job: Job, nthreads: usize, wait_spin: bool) {
    pool.shared.done.store(0, Ordering::Release);
    {
        let mut st = pool.shared.state.lock().unwrap();
        job.epoch = st.epoch + 1;
        *st = job;
        pool.shared.go.notify_all();
    }
    while pool.shared.done.load(Ordering::Acquire) < nthreads {
        if wait_spin {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

pub fn pool_size() -> usize {
    let guard = slot().lock().unwrap();
    guard.as_ref().map(|p| p.nthreads).unwrap_or(0)
}

unsafe fn compute_band(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let a = job.a as *const f32;
    let b = job.b as *const f32;
    let c = job.c as *mut f32;
    // 8-align row-bands (F10): an unaligned band forces every worker through reg8's slow
    // scalar remainder path. Only the final partial band may carry an 8-remainder.
    let raw = (job.m + job.active - 1) / job.active;
    let rows_per = (raw + 7) & !7usize;
    let r0 = wid * rows_per;
    if r0 >= job.m {
        return;
    }
    let r_end = (r0 + rows_per).min(job.m);
    let tm = if job.tm == 0 { rows_per } else { job.tm };
    let tn = if job.tn == 0 { job.n } else { job.tn };
    let tk = if job.tk == 0 { job.k } else { job.tk };
    if job.packb {
        let nc = if job.tn == 0 { job.n } else { job.tn };
        let kc = if job.tk == 0 { job.k } else { job.tk };
        let mut bp: Vec<f32> = vec![0.0; kc * nc];
        let mut jc = 0usize;
        while jc < job.n {
            let jn = nc.min(job.n - jc);
            let mut pc = 0usize;
            while pc < job.k {
                let pk = kc.min(job.k - pc);
                for pp in 0..pk {
                    let src = b.add((pc + pp) * job.n + jc);
                    let dst = bp.as_mut_ptr().add(pp * jn);
                    std::ptr::copy_nonoverlapping(src, dst, jn);
                }
                accum_dispatch_packed(
                    a, bp.as_ptr(), c, job.k, jn, job.n, r0, jc, pc, r_end - r0, jn, pk,
                );
                pc += kc;
            }
            jc += nc;
        }
        return;
    }
    let mut i0 = r0;
    while i0 < r_end {
        let im = tm.min(r_end - i0);
        let mut j0 = 0usize;
        while j0 < job.n {
            let jn = tn.min(job.n - j0);
            let mut p0 = 0usize;
            while p0 < job.k {
                let pk = tk.min(job.k - p0);
                accum_dispatch(a, b, c, job.n, job.k, i0, j0, p0, im, jn, pk);
                p0 += tk;
            }
            j0 += tn;
        }
        i0 += tm;
    }
}

pub fn init(threads: usize) {
    let nthreads = threads.max(1);
    let mut guard = slot().lock().unwrap();
    if guard.is_some() {
        return; // already armed at boot
    }
    let shared = Arc::new(Shared {
        state: Mutex::new(Job::EMPTY),
        go: Condvar::new(),
        done: AtomicUsize::new(0),
    });
    let mut handles = Vec::with_capacity(nthreads);
    for wid in 0..nthreads {
        let sh = Arc::clone(&shared);
        handles.push(std::thread::spawn(move || {
            let mut last_epoch = 0u64;
            loop {
                let job = {
                    let mut st = sh.state.lock().unwrap();
                    while st.epoch == last_epoch {
                        st = sh.go.wait(st).unwrap();
                    }
                    *st
                };
                last_epoch = job.epoch;
                if job.shutdown {
                    break;
                }
                match job.mode {
                    1 => unsafe { pack_band(&job, wid) },
                    2 => unsafe { compute_shared(&job, wid) },
                    3 => unsafe { compute_shared_packa(&job, wid) },
                    5 => unsafe { pack_band_nr(&job, wid) },
                    6 => unsafe { compute_shared_packa_nr(&job, wid) },
                    7 => unsafe { pack_band_nr16(&job, wid) },
                    8 => unsafe { compute_laned512(&job, wid) },
                    _ => unsafe { compute_band(&job, wid) },
                }
                sh.done.fetch_add(1, Ordering::AcqRel);
            }
        }));
    }
    *guard = Some(Pool { shared, handles, nthreads });
}

pub fn gemm(
    a: usize, b: usize, c: usize,
    m: usize, n: usize, k: usize,
    tm: usize, tn: usize, tk: usize,
    active: usize, packb: bool, wait_spin: bool,
) {
    let guard = slot().lock().unwrap();
    let pool = match guard.as_ref() {
        Some(p) => p,
        None => return,
    };
    let nthreads = pool.nthreads;
    let active = active.clamp(1, nthreads);

    unsafe {
        let cp = c as *mut f32;
        for idx in 0..(m * n) {
            *cp.add(idx) = 0.0;
        }
    }

    pool.shared.done.store(0, Ordering::Release);
    {
        let mut st = pool.shared.state.lock().unwrap();
        let epoch = st.epoch + 1;
        *st = Job {
            a, b, c, m, n, k, tm, tn, tk, active, packb,
            bp: 0, ap: 0, nc: 0, kc: 0, mode: 0, epoch, shutdown: false,
        };
        pool.shared.go.notify_all();
    }
    while pool.shared.done.load(Ordering::Acquire) < nthreads {
        if wait_spin {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// P7 — shared-pack-B GEMM: pack B ONCE into a boot-grown shared buffer (phase 1), then all
/// workers compute their row-bands reading that single packed copy (phase 2). Kills the legacy
/// per-thread re-pack + per-call malloc that capped multi-thread scaling at 0.42 efficiency.
pub fn gemm_shared_packb(
    a: usize, b: usize, c: usize,
    m: usize, n: usize, k: usize,
    tn: usize, tk: usize, active: usize, wait_spin: bool,
) {
    let guard = slot().lock().unwrap();
    let pool = match guard.as_ref() {
        Some(p) => p,
        None => return,
    };
    let nthreads = pool.nthreads;
    let active = active.clamp(1, nthreads);
    let nc = if tn == 0 { n } else { tn };
    let kc = if tk == 0 { k } else { tk };
    let bp = ensure_bp(k * n);

    unsafe {
        let cp = c as *mut f32;
        for idx in 0..(m * n) {
            *cp.add(idx) = 0.0;
        }
    }

    let base = Job {
        a, b, c, m, n, k, tm: 0, tn, tk, active, packb: false,
        bp, ap: 0, nc, kc, mode: 0, epoch: 0, shutdown: false,
    };
    run_epoch(pool, Job { mode: 1, ..base }, nthreads, wait_spin);
    run_epoch(pool, Job { mode: 2, ..base }, nthreads, wait_spin);
}

/// P7 step-2 — shared-pack-B + pack-A + MC blocking. Phase 1 packs B once (shared); phase 2 each
/// worker packs its MC×KC A block into its arena slot and computes the full N sweep against shared
/// B. tm=MC (0→128), tk=KC (0→k), tn=NC (0→n). Both operands contiguous => compute-bound kernel.
pub fn gemm_shared_packab(
    a: usize, b: usize, c: usize,
    m: usize, n: usize, k: usize,
    tm: usize, tn: usize, tk: usize, active: usize, wait_spin: bool,
) {
    let guard = slot().lock().unwrap();
    let pool = match guard.as_ref() {
        Some(p) => p,
        None => return,
    };
    let nthreads = pool.nthreads;
    let active = active.clamp(1, nthreads);
    let nc = if tn == 0 { n } else { tn };
    let kc = if tk == 0 { k } else { tk };
    let mc_blk = if tm == 0 { 128 } else { tm };
    let bp = ensure_bp(k * n);
    let ap = ensure_ap(nthreads * mc_blk * kc);

    unsafe {
        let cp = c as *mut f32;
        for idx in 0..(m * n) {
            *cp.add(idx) = 0.0;
        }
    }

    let base = Job {
        a, b, c, m, n, k, tm, tn, tk, active, packb: false,
        bp, ap, nc, kc, mode: 0, epoch: 0, shutdown: false,
    };
    run_epoch(pool, Job { mode: 1, ..base }, nthreads, wait_spin);
    run_epoch(pool, Job { mode: 3, ..base }, nthreads, wait_spin);
}

/// P7 step-4 — NR=8-panel shared B + pack-A. Phase 1 packs B as NR=8 panels (contiguous-in-k),
/// phase 2 packs A per MC×KC block and computes. Recovers the ~11% pool overhead vs the NC-wide
/// pack. tm=MC (0→128), tn=NC working-set block (0→n), tk=KC (0→k).
pub fn gemm_shared_packab_nr(
    a: usize, b: usize, c: usize,
    m: usize, n: usize, k: usize,
    tm: usize, tn: usize, tk: usize, active: usize, wait_spin: bool,
) {
    let guard = slot().lock().unwrap();
    let pool = match guard.as_ref() {
        Some(p) => p,
        None => return,
    };
    let nthreads = pool.nthreads;
    let active = active.clamp(1, nthreads);
    let nc = if tn == 0 { n } else { tn };
    let kc = if tk == 0 { k } else { tk };
    let mc_blk = if tm == 0 { 128 } else { tm };
    let bp = ensure_bp(((n + 7) / 8) * 8 * k);
    let ap = ensure_ap(nthreads * mc_blk * kc);

    unsafe {
        let cp = c as *mut f32;
        for idx in 0..(m * n) {
            *cp.add(idx) = 0.0;
        }
    }

    let base = Job {
        a, b, c, m, n, k, tm, tn, tk, active, packb: false,
        bp, ap, nc, kc, mode: 0, epoch: 0, shutdown: false,
    };
    run_epoch(pool, Job { mode: 5, ..base }, nthreads, wait_spin);
    run_epoch(pool, Job { mode: 6, ..base }, nthreads, wait_spin);
}

// ---- AVX-512 laned seat (B7-reclaim) ----------------------------------------------------

/// Pack a KC-slice of full 14-row groups of A: ap[g*pk*14 + p*14 + i].
unsafe fn pack_a14(a: *const f32, k: usize, rb0: usize, pc: usize, ngroups: usize, pk: usize, ap: *mut f32) {
    for g in 0..ngroups {
        let ir = rb0 + g * MR2;
        let base = g * pk * MR2;
        for p in 0..pk {
            let dst = ap.add(base + p * MR2);
            for i in 0..MR2 {
                *dst.add(i) = *a.add((ir + i) * k + pc + p);
            }
        }
    }
}

/// Mode 7 — pack all B as NR=16 panels: bp[jpanel*k*16 + p*16 + jj] (jpanel = jc/16), tail cols zeroed.
unsafe fn pack_band_nr16(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let b = job.b as *const f32;
    let bp = job.bp as *mut f32;
    let (n, k) = (job.n, job.k);
    let n_panels = (n + NR16 - 1) / NR16;
    let per = (n_panels + job.active - 1) / job.active;
    let mut jpanel = wid * per;
    let end = ((wid + 1) * per).min(n_panels);
    while jpanel < end {
        let jc = jpanel * NR16;
        let jn = NR16.min(n - jc);
        let base = jpanel * k * NR16;
        for p in 0..k {
            let src = b.add(p * n + jc);
            let dst = bp.add(base + p * NR16);
            for jj in 0..jn {
                *dst.add(jj) = *src.add(jj);
            }
            for jj in jn..NR16 {
                *dst.add(jj) = 0.0;
            }
        }
        jpanel += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn micro_14x16_512(ap: *const f32, bp: *const f32, c: *mut f32, n: usize, r0: usize, c0: usize, pk: usize, first: bool) {
    let mut acc = [_mm512_setzero_ps(); MR2];
    if !first {
        for i in 0..MR2 {
            acc[i] = _mm512_loadu_ps(c.add((r0 + i) * n + c0));
        }
    }
    for p in 0..pk {
        let b = _mm512_loadu_ps(bp.add(p * NR16));
        let ab = ap.add(p * MR2);
        for i in 0..MR2 {
            let ai = _mm512_set1_ps(*ab.add(i));
            acc[i] = _mm512_fmadd_ps(ai, b, acc[i]);
        }
    }
    for i in 0..MR2 {
        _mm512_storeu_ps(c.add((r0 + i) * n + c0), acc[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn micro_1x16_512(a_row: *const f32, bp_panel: *const f32, c: *mut f32, n: usize, r: usize, c0: usize, pc: usize, pk: usize, first: bool) {
    let mut acc = if first { _mm512_setzero_ps() } else { _mm512_loadu_ps(c.add(r * n + c0)) };
    for p in 0..pk {
        let b = _mm512_loadu_ps(bp_panel.add(p * NR16));
        let ai = _mm512_set1_ps(*a_row.add(pc + p));
        acc = _mm512_fmadd_ps(ai, b, acc);
    }
    _mm512_storeu_ps(c.add(r * n + c0), acc);
}

/// Mode 8 — each worker computes its 14-aligned row-band with the AVX-512 14x16 kernel against
/// shared NR=16-packed B, pack-A per KC block into its arena slot. Tail rows via 1x16 kernel;
/// tail cols (n%16) via scalar. C must be pre-zeroed by the caller.
#[cfg(target_arch = "x86_64")]
unsafe fn compute_laned512(job: &Job, wid: usize) {
    if wid >= job.active {
        return;
    }
    let a = job.a as *const f32;
    let bp0 = job.bp as *const f32;
    let c = job.c as *mut f32;
    let (m, n, k) = (job.m, job.n, job.k);
    let raw = (m + job.active - 1) / job.active;
    let rows_per = ((raw + MR2 - 1) / MR2) * MR2; // 14-aligned bands
    let rb0 = wid * rows_per;
    if rb0 >= m {
        return;
    }
    let rb_end = (rb0 + rows_per).min(m);
    let kc = if job.kc == 0 { k } else { job.kc };
    let ap = (job.ap as *mut f32).add(wid * rows_per * kc);
    let band_rows = rb_end - rb0;
    let ngroups = band_rows / MR2;
    let rem0 = rb0 + ngroups * MR2;
    let n_panels = (n + NR16 - 1) / NR16;
    let mut pc = 0usize;
    while pc < k {
        let pk = kc.min(k - pc);
        let first = pc == 0;
        pack_a14(a, k, rb0, pc, ngroups, pk, ap);
        for jpanel in 0..n_panels {
            let jp = jpanel * NR16;
            let jn = NR16.min(n - jp);
            let bp_panel = bp0.add(jpanel * k * NR16 + pc * NR16);
            if jn == NR16 {
                for g in 0..ngroups {
                    micro_14x16_512(ap.add(g * pk * MR2), bp_panel, c, n, rb0 + g * MR2, jp, pk, first);
                }
                for r in rem0..rb_end {
                    micro_1x16_512(a.add(r * k), bp_panel, c, n, r, jp, pc, pk, first);
                }
            } else {
                for r in rb0..rb_end {
                    for jj in 0..jn {
                        let mut s = if first { 0.0 } else { *c.add(r * n + jp + jj) };
                        for p in 0..pk {
                            s += *a.add(r * k + pc + p) * *bp0.add(jpanel * k * NR16 + (pc + p) * NR16 + jj);
                        }
                        *c.add(r * n + jp + jj) = s;
                    }
                }
            }
        }
        pc += kc;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn compute_laned512(_job: &Job, _wid: usize) {}

/// B7-reclaim entry — AVX-512 laned GEMM for the tall short-K sub-band. Phase 1 packs B as NR=16
/// panels (shared), phase 2 each worker computes its row-band with the 14x16 kernel. tk=KC (0→k).
pub fn gemm_laned512(
    a: usize, b: usize, c: usize,
    m: usize, n: usize, k: usize,
    tk: usize, active: usize, wait_spin: bool,
) {
    let guard = slot().lock().unwrap();
    let pool = match guard.as_ref() {
        Some(p) => p,
        None => return,
    };
    let nthreads = pool.nthreads;
    let active = active.clamp(1, nthreads);
    let kc = if tk == 0 { k } else { tk };
    let bp = ensure_bp(((n + NR16 - 1) / NR16) * NR16 * k);
    let raw = (m + active - 1) / active;
    let rows_per = ((raw + MR2 - 1) / MR2) * MR2;
    let ap = ensure_ap(active * rows_per * kc);
    // No serial pre-zero: the kernel initializes accumulators to zero on the first KC block
    // (store-on-first) so every C element is written, not read-modified. Removes the ~8MB
    // single-thread memset tax that sank the seat below BLAS.

    let base = Job {
        a, b, c, m, n, k, tm: 0, tn: 0, tk, active, packb: false,
        bp, ap, nc: 0, kc, mode: 0, epoch: 0, shutdown: false,
    };
    run_epoch(pool, Job { mode: 7, ..base }, nthreads, wait_spin);
    run_epoch(pool, Job { mode: 8, ..base }, nthreads, wait_spin);
}

pub fn shutdown() {
    let mut guard = slot().lock().unwrap();
    if let Some(pool) = guard.take() {
        {
            let mut st = pool.shared.state.lock().unwrap();
            let epoch = st.epoch + 1;
            *st = Job { epoch, shutdown: true, ..Job::EMPTY };
            pool.shared.go.notify_all();
        }
        for h in pool.handles {
            let _ = h.join();
        }
    }
}
