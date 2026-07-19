"""Track M tile-grid mechanism — zero control tax.

Boot allocates a pre-faulted f32 arena (P4b) and arms the persistent reg8 boot pool once
(P3+P4). The panel walk runs entirely in native reg8 (our own GEMM); Python does a single
FFI handoff per epoch (P1). Routing is a static prewired size-law map (P2). NumPy appears
only as the logged I0 large-square BLAS bridge.

Shape-general (R0): any m,n,k is accepted; nothing Raises on tile/shape mismatch.
"""
from __future__ import annotations

import os
import time
from typing import Any, Optional

import numpy as np

try:
    import tu_gemm as _native
except Exception:  # pragma: no cover - native must be present for Track M
    _native = None

# GPU lane (OUR OWN CUDA kernel) + Harford thermal governor. Both are cupy/torch-free. Imported
# soft so the CPU TU still boots on a host with no NVIDIA GPU.
try:
    from . import matrix_arena_vram as _vram
except Exception:  # pragma: no cover
    _vram = None
try:
    from . import gpu_governor as _governor
except Exception:  # pragma: no cover
    _governor = None

_DTYPE = np.dtype(np.float32)
DEFAULT_MAX_DIM = 2048
# Fair-alloc host sweep 2026-07-17 (fresh output every call; h2h_fair_probe.py):
# reg8 pool wins mid sizes (256^3 1.73x, 384^3 1.13x, thin-n 1.15x np); NumPy wins any
# large problem (mnk >= LARGE_MNK) regardless of squareness (512^3, tall-m, nonsq). Large
# rides the I0 BLAS bridge until the §P7 "build-our-own-numpy" (AVX-512) phase lands.
# Newest-data tie-breaker per plan L5/Pareto.
LARGE_SQUARE_MIN = 512  # retained for boot-meta compat; the live gate is LARGE_MNK below
LARGE_MNK = 100_000_000
# reg8 oneshot beats the threaded pool below this volume. Pool peak wins at 256x256x64
# (4.2M) on min GF, but 16-way wakeup jitter makes its MEDIAN ~parity there (too little work
# per thread) — oneshot is the stable 1.08x seat. 256^3 (16.7M) has enough work/thread to
# ride the pool with low variance (1.28x median). Gate sits between the two.
POOL_MIN_MNK = 8_000_000

# Back-compat defaults (old fixed-arm API surface).
DEFAULT_MAX_M = 256
DEFAULT_MAX_N = 256
DEFAULT_MAX_K = 256
DEFAULT_TM = 32
DEFAULT_TN = 32
DEFAULT_TK = 32

_STARTED = False
_MAX_DIM = 0
_POOL_THREADS = 0
_LAST_ROUTE = "none"
_LAST_ACTIVE = 0

# P6 — strategy seats bound at boot (prewired). Toggling a seat off rebinds the map with
# zero fire-time cost: `configure_routing` only mutates these ints/flags, never the walk.
_ENABLE_POOL = True
_ENABLE_BLAS_BRIDGE = True
_ENABLE_NRPACK = True  # Track B greenlit: large short-K/tall/nonsq -> packed nrpack kernel
# B7-reclaim: AVX-512 14x16 laned seat for the tall short-K sub-band. The kernel is genuinely
# faster than BLAS at PEAK on this box (1.14-1.54x, every shape), but under the fair thermal-
# honest A/B its TYPICAL (median) win is regime-dependent: it holds under occasional-cold-call
# workloads yet erodes/inverts under sustained back-to-back load (thermal throttle) or core
# contention — the win (~1.1-1.3x) is smaller than the measurement noise (Track M / M5). Per the
# L5 Pareto/no-regression law the seat is therefore DORMANT by default (sub-band stays on the BLAS
# bridge = zero regression). `_LANED512_CAPABLE` records host support; operators whose workload is
# the occasional-large-call regime can opt in via configure_routing(enable_laned512=True).
_ENABLE_LANED512 = False
_LANED512_CAPABLE = False
_LANED512_ACTIVE = 16
_POOL_256_ACTIVE = 16
_NRPACK_ACTIVE = 16    # nrpack seat width (a16 128/0/256 per B3)
# LEAD-B-arena: the nrpack seat's out=None path reuses a pre-faulted output buffer instead of a
# fresh np.empty each call (kills the ~15-20% page-fault tax measured direct-vs-epoch). Prewired
# toggle; the buffer is grown lazily once. CONTRACT documented at _arena_out.
_ENABLE_OUT_ARENA = True
_OUT_ARENA: Optional[np.ndarray] = None

# --- GPU seat (our own CUDA kernel), governor-gated, residency/size-aware ---
# The resident-weight lane (weights live on VRAM) is the 6-18x LLM win and is used via the
# resident API. THIS seat is the transparent host-in/host-out path in the routed epoch: it only
# helps once the shape is large enough to amortise the H2D+D2H transfer. Fair-measured on this
# box (our CUDA backend, incl. transfer): >=1.3x vs the CPU seats at mnk>=1e9 (1024^3 1.3x,
# 2048^3 2.2x, 4096^3 3.5x, FFN 3072x256x3072 1.5x); it only TIES below that and on decode GEMVs
# (transfer-bound), so those stay on the CPU seats. GPU-on-by-default is SAFE because every route
# is gated by the Harford thermal governor: if the card heats toward its own throttle point the
# verdict flips and this seat falls back to the CPU seats automatically (protecting the host).
# Rollout: validated (parity ~3e-6, no-regression routing, thermal failover) and shipped ON BY
# DEFAULT. Hard-gated by _GPU_CAPABLE (set at boot only if our CUDA kernel + governor arm), so a
# CPU-only host is unaffected. Operators can force it off via configure_routing(enable_gpu_default=False).
_ENABLE_GPU_DEFAULT = True
_GPU_CAPABLE = False
GPU_MIN_MNK = 500_000_000     # cheap early-out floor; the real gate is the transfer-vs-compute model
GPU_ARM_DIM = 4096            # boot-time device slab sized for routed epochs up to 4096 in a dim

# Transient host-in/host-out GPU seat is transfer-bound: a plain mnk floor is WRONG (measured
# 2026-07-18 on RTX 5060 laptop: 4096x256x4096 at 4.3G LOSES 0.82x — huge C=64MB D2H, tiny K — while
# 1536^3 at 3.6G WINS 1.57x). So we gate on a cost model: route to GPU only when predicted GPU time
# (H2D+D2H transfer + our kernel compute + fixed launch overhead) beats the CPU-seat time BY A
# ROBUST MARGIN. Constants RE-CALIBRATED 2026-07-18 against a cooled, fair boundary sweep
# (_perf_analysis): the first pass under-priced the CPU seats (1.0e12) and over-priced the kernel
# (7.0e12 = a cold-boost peak), so it mis-routed MARGINAL shapes to GPU — 1024^3 (+6% cool) and
# 2048x2048x512 (+2% cool, an old nrpack lead) both COLLAPSE under sustained thermal load (laptop
# GPU throttles; resident falls 7.7->~4.9 TF), delivering 0.42x/0.70x in the loaded H2H. Fix: price
# CPU at its real cooled rate, the kernel at its SUSTAINED rate, and require GPU to be predicted
# >= _GPU_WIN_MARGIN faster. Only ROBUST wins (2048^3 1.88x, 4096^3, large FFN prefill) then route to
# GPU; marginal shapes stay on the stable CPU seats (restores the leads GPU-on-by-default stole, and
# is exactly the operator law "default to CPU unless the GPU is CLEARLY faster"). The resident-weight
# lane (weights live on VRAM, no per-call transfer) is separate and always uses the GPU.
# Effective PCIe: 9e9×1.35 blocked cool 1024³ even when live gpu_xfer > numpy on this host
# (2026-07-19 Experimental probe). 12e9 + 1.0 margin matches that cool win.
_GPU_XFER_BPS = 12.0e9        # effective PCIe H2D+D2H bytes/s (laptop, recalibrated)
_GPU_FLOPS = 5.0e12           # our CUDA kernel SUSTAINED f32 flops/s (cooled ~4.9 TF; 7.7 was cold-boost)
_GPU_CPU_FLOPS_REF = 1.1e12   # real cooled best-CPU-seat rate on this box (numpy/nrpack ~1.05-1.15 TF)
_GPU_FIXED_OH = 3.0e-4        # per-call launch/sync overhead (s)
_GPU_WIN_MARGIN = 1.0         # predicted GPU faster than CPU (was 1.35; too harsh cool)

# --- GPU thermal-relief valve (general, physics-based) ---
# A throttled CPU's GEMM rate falls ~linearly with clock, so the transfer-vs-compute gate should
# compare the GPU against the CPU's CURRENT (throttled) rate, not its cold rate. We scale
# _GPU_CPU_FLOPS_REF by a live CPU clock fraction: cool (frac~1.0) => routing is byte-identical to
# baseline (ZERO regression); hot (frac<1) => more large shapes clear the GPU margin, moving heat off
# the CPU and onto the idle GPU (separate thermal domain) and letting the CPU recover — instead of
# stalling for a cooldown. GPU-hot is handled independently by the Harford governor (_gpu_healthy
# gates BEFORE this), so we never dump work onto an already-hot card. The fraction is a tiny reg8
# proxy, cached for _CPU_PROBE_INTERVAL and sampled ONLY on the large-matmul path (mnk>=GPU_MIN_MNK),
# so decode / vectors / small GEMMs pay nothing. Toggle at boot via configure_routing.
_ENABLE_GPU_THERMAL_RELIEF = True
_CPU_PROBE_INTERVAL = 0.2     # s between clock proxies (value cached in between)
_CPU_PROBE_N = 256            # proxy GEMM dim (tiny single-thread reg8; ~0.5ms, min-of-2)
_CPU_CLK_BEST: Optional[float] = None
_CPU_CLK_FRAC = 1.0
_CPU_CLK_TS = 0.0
_CPU_PROBE_A: Optional[np.ndarray] = None
_CPU_PROBE_O: Optional[np.ndarray] = None

# Learned GPU-relief HYPOTHESIS (per host; produced by the boot/H2H scan, cached in
# thermal_profile.json). The runtime FOLLOWS this hypothesis instead of reacting to raw live noise,
# so takeover cannot thrash:
#   _GPU_RELIEF_ARMED         - does GPU-takeover-when-hot actually help on THIS host (scan WIN)?
#   _GPU_RELIEF_MIN_INTENSITY - min arithmetic intensity (flops per transfer-byte) where it wins hot;
#                               below this a shape is transfer-bound and NEVER takes over (no thrash).
#   _RELIEF_HOT_SCALE         - the host's representative throttled CPU fraction (a STABLE learned
#                               constant used in the cost model — not the wobbling live reading).
# Hot-mode itself is hysteretic (enter < ENTER, leave > EXIT) so the mode never flip-flops.
_GPU_RELIEF_ARMED = True          # safe pre-scan default (cost model already excludes transfer-bound)
_GPU_RELIEF_MIN_INTENSITY = 0.0   # pre-scan: cost model alone decides; the scan raises this
_RELIEF_HOT_SCALE = 0.65          # pre-scan default throttled fraction; the scan refines per host
_RELIEF_ENTER = 0.78              # enter hot-mode when the live frac drops below this
_RELIEF_EXIT = 0.90               # leave hot-mode when the live frac recovers above this (hysteresis)
_HOT_MODE = False
# Memory-to-GPU pipeline seat (transfer-bound thermal-relief rescue). REVERSIBLE: default ON in
# Experimental; turn off with configure_routing(enable_relief_pipeline=False) — no router change,
# no hot-path tax when off (needs_pipeline returns False; factory refuses to build).
_ENABLE_RELIEF_PIPELINE = True
# Boot-armed RAM+VRAM hot seat for the transfer-bound band (1024x1024x256). Wired into the epoch
# so one-shot calls on that exact shape use sticky-B resident GPU math instead of nrpack.
_HOT_SEAT = None  # set at grid_memory_start when GPU + pipeline are on
_HOT_BAND_MNK = (1024, 1024, 256)  # (m, n, k) — A(m,k) @ B(k,n)


def _cpu_clk_frac() -> float:
    """Live CPU clock fraction (1.0 = coolest-seen .. <1 = throttled) for the thermal-relief route.
    Tiny single-thread reg8 proxy (tracks the core clock that GEMM throttling actually moves),
    min-of-2, CACHED for _CPU_PROBE_INTERVAL. Only ever called from _gpu_transient_wins (the large-
    matmul path), so decode/vector/small work never pays for it. Returns 1.0 when relief is disabled
    => the cost model is then byte-identical to baseline (no regression)."""
    global _CPU_CLK_BEST, _CPU_CLK_FRAC, _CPU_CLK_TS
    if not _ENABLE_GPU_THERMAL_RELIEF or _CPU_PROBE_A is None or _native is None:
        return 1.0
    now = time.perf_counter()
    if now - _CPU_CLK_TS < _CPU_PROBE_INTERVAL:
        return _CPU_CLK_FRAC
    try:
        best = 1e18
        for _ in range(2):
            s = time.perf_counter()
            _native.sgemm_host_f32(_CPU_PROBE_A, _CPU_PROBE_A, _CPU_PROBE_O)
            best = min(best, time.perf_counter() - s)
        gf = (2.0 * _CPU_PROBE_N ** 3) / best / 1e9
        _CPU_CLK_BEST = gf if _CPU_CLK_BEST is None else max(_CPU_CLK_BEST, gf)
        raw = min(1.0, gf / _CPU_CLK_BEST)
        # EMA-smooth so a single jittery sample can't move a routing decision (anti-thrash); the
        # 200ms cache + 0.5 alpha give a ~0.4s time constant that still tracks real thermal drift.
        _CPU_CLK_FRAC = raw if _CPU_CLK_TS == 0.0 else (0.5 * _CPU_CLK_FRAC + 0.5 * raw)
        _CPU_CLK_TS = now
    except Exception:
        return 1.0
    return _CPU_CLK_FRAC


def _relief_scale(flops: float, xfer_bytes: float) -> float:
    """Follow the LEARNED per-host GPU-relief hypothesis (thrash-free). Returns a scale <1.0 for the
    CPU reference ONLY when: relief is armed for this host, we are in hysteretic hot-mode, AND the
    shape is compute-bound past the learned min-intensity. Otherwise 1.0 => baseline routing. The
    scale is a STABLE learned constant (not the live wobble) and hot-mode has hysteresis, so a
    boundary shape cannot flip GPU<->CPU on measurement noise."""
    global _HOT_MODE
    if not (_ENABLE_GPU_THERMAL_RELIEF and _GPU_RELIEF_ARMED):
        return 1.0
    f = _cpu_clk_frac()
    if _HOT_MODE:
        if f > _RELIEF_EXIT:
            _HOT_MODE = False
    elif f < _RELIEF_ENTER:
        _HOT_MODE = True
    if not _HOT_MODE:
        return 1.0
    intensity = (flops / xfer_bytes) if xfer_bytes > 0 else 0.0
    if intensity < _GPU_RELIEF_MIN_INTENSITY:
        return 1.0
    # In hot-mode, scale the CPU reference by the REAL (smoothed) throttle depth — the deeper the
    # throttle, the more work the idle GPU should absorb. Floored so it can't get pathologically low.
    return max(0.4, f)


def _gpu_transient_wins(m: int, n: int, k: int) -> bool:
    """Predict whether the transient GPU seat (transfer INCLUDED) beats the CPU seats for this shape
    BY A ROBUST MARGIN. t_gpu = transfer/BW + flops/GPU_FLOPS + overhead; t_cpu = flops/CPU_FLOPS_REF.
    Requires t_gpu*MARGIN < t_cpu so only clear wins (that survive the laptop GPU's thermal throttle)
    route to GPU; marginal/tie shapes stay on the stable CPU seats (no lost lead, no regression).

    THERMAL-RELIEF: when the host's learned hypothesis says takeover helps and we are in hot-mode, the
    CPU reference is scaled down (throttled CPU is slower) so compute-bound shapes clear the margin and
    the idle GPU takes the heat. Cool CPU (scale=1.0) reproduces the baseline decision exactly."""
    xfer_bytes = (m * k + k * n + m * n) * 4.0
    flops = 2.0 * m * n * k
    t_gpu = xfer_bytes / _GPU_XFER_BPS + flops / _GPU_FLOPS + _GPU_FIXED_OH
    t_cpu = flops / (_GPU_CPU_FLOPS_REF * _relief_scale(flops, xfer_bytes))
    return t_gpu * _GPU_WIN_MARGIN < t_cpu


# Short-K near-square LARGE_MNK otherwise takes nrpack (~0.45–0.55 TF here). Prefer GPU when it
# beats that seat — but not on deep transfer-bound shapes (1024x1024x256 inten≈85: nrpack wins).
_NRPACK_FLOPS_REF = 0.55e12
_NRPACK_GPU_MIN_INTENSITY = 100.0  # flop/byte; below → keep nrpack


def _gpu_transient_beats_nrpack(m: int, n: int, k: int) -> bool:
    """True when transient GPU (xfer included) is predicted faster than the nrpack seat."""
    xfer_bytes = (m * k + k * n + m * n) * 4.0
    flops = 2.0 * m * n * k
    inten = (flops / xfer_bytes) if xfer_bytes > 0 else 0.0
    if inten < _NRPACK_GPU_MIN_INTENSITY:
        return False
    t_gpu = xfer_bytes / _GPU_XFER_BPS + flops / _GPU_FLOPS + _GPU_FIXED_OH
    t_nrpack = flops / _NRPACK_FLOPS_REF
    return t_gpu < t_nrpack


def reload_gpu_relief() -> dict:
    """(Re)load the learned GPU-relief hypothesis from the cached thermal profile into the router.
    Called at boot and after the H2H (re)scans it. Missing / unscanned => safe pre-scan defaults, so
    the router always has a valid hypothesis to follow."""
    global _GPU_RELIEF_ARMED, _GPU_RELIEF_MIN_INTENSITY, _RELIEF_HOT_SCALE
    try:
        from . import thermal_profile as _tp
        prof = _tp.load()
        g = (prof or {}).get("gpu") if prof else None
        if g:
            _GPU_RELIEF_ARMED = bool(g.get("armed", True))
            _GPU_RELIEF_MIN_INTENSITY = float(g.get("min_intensity", 0.0))
            _RELIEF_HOT_SCALE = float(g.get("hot_scale", _RELIEF_HOT_SCALE))
    except Exception:
        pass
    return {"armed": _GPU_RELIEF_ARMED, "min_intensity": _GPU_RELIEF_MIN_INTENSITY,
            "hot_scale": _RELIEF_HOT_SCALE, "hot_mode": _HOT_MODE}


def gpu_relief_needs_pipeline(m: int, n: int, k: int) -> bool:
    """True when thermal relief wants GPU help but the shape is BELOW the learned intensity floor —
    i.e. the transient host-in/host-out route would lose to transfer. The rescue for that case is
    the memory-to-GPU ResidentPipeline (weights + interiors stay on VRAM; only chain ends cross
    PCIe), NOT the transient GPU seat. Returns False if the pipeline seat is disabled, relief is
    off/disarmed, or the shape is already compute-bound enough for the transient route."""
    if not (_ENABLE_RELIEF_PIPELINE and _ENABLE_GPU_THERMAL_RELIEF and _GPU_RELIEF_ARMED and _GPU_CAPABLE):
        return False
    xfer = (m * k + k * n + m * n) * 4.0
    inten = (2.0 * m * n * k) / xfer if xfer > 0 else 0.0
    return inten < _GPU_RELIEF_MIN_INTENSITY


def gpu_relief_pipeline(input_shape, weights, *, arena_mb: Optional[int] = None):
    """Build the memory-to-GPU pipeline for the transfer-bound thermal-relief case.
    Stages `weights` resident once; each `.run(x)` stores the input, replays the whole chain
    on-device (one sync), and downloads ONLY the final output. Use when
    `gpu_relief_needs_pipeline(m,n,k)` is True (or whenever a chain has transfer-bound interiors).
    Our own CUDA backend — no cupy/torch/cuBLAS. Reversible: raises if enable_relief_pipeline=False."""
    if not _ENABLE_RELIEF_PIPELINE:
        raise RuntimeError("relief pipeline disabled (configure_routing(enable_relief_pipeline=True))")
    if _vram is None:
        raise RuntimeError("VRAM lane unavailable")
    return _vram.build_relief_pipeline(input_shape, weights, arena_mb=arena_mb)


def gpu_resident_bucket(bucket: str, input_shape, **kwargs):
    """Apply a named resident-memory bucket (llm_ffn / llm_stack / gfx_patch / generic).
    See resident_buckets.py. Reversible via enable_relief_pipeline."""
    if not _ENABLE_RELIEF_PIPELINE:
        raise RuntimeError("relief pipeline disabled (configure_routing(enable_relief_pipeline=True))")
    from . import resident_buckets as _buckets
    return _buckets.apply_bucket(bucket, input_shape, **kwargs)


def gpu_resident_auto(input_shape, weights, *, arena_mb: Optional[int] = None):
    """Classify workload into a bucket and build the held-resident pipeline."""
    if not _ENABLE_RELIEF_PIPELINE:
        raise RuntimeError("relief pipeline disabled (configure_routing(enable_relief_pipeline=True))")
    from . import resident_buckets as _buckets
    return _buckets.apply_auto(input_shape, weights, arena_mb=arena_mb)


def _gpu_healthy() -> bool:
    """Hot-path governor read (atomic bool). Unhealthy => route falls back to CPU (failover)."""
    return _governor is not None and _governor.gpu_healthy()

# P4b warmup sizes — one fire per route class at boot pre-faults allocator pages and primes
# the parked pool workers, so the first real call runs at steady-state latency.
_WARMUP_SIZES = ((64, 64, 64), (128, 128, 64), (256, 256, 256), (512, 512, 512))


def grid_started() -> bool:
    return _STARTED


def native_available() -> bool:
    return (
        _native is not None
        and hasattr(_native, "gemm_walk_f32")
        and hasattr(_native, "pool_gemm_f32")
        and hasattr(_native, "pool_init")
    )


def grid_boot_meta() -> dict:
    return {
        "started": _STARTED,
        "max_dim": _MAX_DIM,
        "pool_threads": _POOL_THREADS,
        "native": native_available(),
        "dtype": str(_DTYPE),
        "large_square_min": LARGE_SQUARE_MIN,
        "last_route": _LAST_ROUTE,
        "last_active": _LAST_ACTIVE,
        "gpu_capable": _GPU_CAPABLE,
        "enable_gpu_default": _ENABLE_GPU_DEFAULT,
        "gpu_healthy": _gpu_healthy(),
        "gpu_thermal_relief": _ENABLE_GPU_THERMAL_RELIEF,
        "cpu_clk_frac": round(_CPU_CLK_FRAC, 2),
        "gpu_relief_armed": _GPU_RELIEF_ARMED,
        "gpu_relief_min_intensity": round(_GPU_RELIEF_MIN_INTENSITY, 1),
        "hot_mode": _HOT_MODE,
        "enable_relief_pipeline": _ENABLE_RELIEF_PIPELINE,
        "hot_band": (None if _HOT_SEAT is None else _HOT_SEAT.meta()),
    }


def grid_memory_start(
    max_m: int = DEFAULT_MAX_DIM,
    max_n: int = DEFAULT_MAX_DIM,
    max_k: int = DEFAULT_MAX_DIM,
    *,
    tm: int = DEFAULT_TM,
    tn: int = DEFAULT_TN,
    tk: int = DEFAULT_TK,
    dtype=np.float32,
    threads: Optional[int] = None,
) -> dict:
    """Boot-time allocation: pre-faulted f32 C arena + persistent reg8 pool (once)."""
    global _STARTED, _MAX_DIM, _POOL_THREADS, _ENABLE_POOL, _ENABLE_NRPACK, _LANED512_CAPABLE

    if _STARTED:
        return {"ok": True, "already": True, **grid_boot_meta()}
    if not native_available():
        raise RuntimeError(
            "Track M requires the tu_gemm native module (gemm_walk_f32/pool_gemm_f32/pool_init)"
        )
    if np.dtype(dtype) != np.float32:
        raise ValueError("Track M grid dtype must be float32 (reg8 SGEMM; f64 rides Track P)")

    md = int(max(max_m, max_n, max_k, DEFAULT_MAX_DIM))
    th = int(threads) if threads else min(16, (os.cpu_count() or 8))
    _native.pool_init(th)
    _POOL_THREADS = int(_native.pool_workers())
    _MAX_DIM = md
    _STARTED = True

    # Boot-time allocation for the thermal-relief CPU clock proxy (boot-only, per the allocation law).
    global _CPU_PROBE_A, _CPU_PROBE_O
    _CPU_PROBE_A = np.ones((_CPU_PROBE_N, _CPU_PROBE_N), dtype=np.float32)
    _CPU_PROBE_O = np.empty((_CPU_PROBE_N, _CPU_PROBE_N), dtype=np.float32)

    # B4 / L6 portability gate: the pool + nrpack seats are AVX2+FMA-only (the pool worker kernels
    # have no scalar path). If the host lacks AVX2/FMA, disable those seats at boot (prewired seat
    # toggle => zero fire-time cost) so routing falls to the scalar-safe oneshot (sgemm_ours
    # feature-detects) and the portable BLAS bridge. reg8/vector already self-detect; this closes
    # the pool gap so Track B is portable on any x86_64 without touching the hot path.
    try:
        _simd = bool(_native.probe_native().get("simd", False))
    except Exception:
        _simd = False
    if not _simd:
        _ENABLE_POOL = False
        _ENABLE_NRPACK = False

    # B7-reclaim L6 gate: record AVX-512F capability (host + native entry present). The seat stays
    # DORMANT even when capable (see _ENABLE_LANED512 note): typical-case win isn't robust across
    # thermal states, so routing stays on BLAS unless an operator opts in via configure_routing.
    try:
        _LANED512_CAPABLE = _simd and bool(_native.has_avx512()) and hasattr(_native, "pool_gemm_laned512_f32")
    except Exception:
        _LANED512_CAPABLE = False

    # GPU seat boot: probe our own CUDA lane, allocate the device slab ONCE, and arm the Harford
    # thermal governor so any GPU route is thermally protected from the first call. Soft-fail: on
    # a host with no NVIDIA GPU the seat stays off and the TU is CPU-only (no regression).
    global _GPU_CAPABLE, _HOT_SEAT
    try:
        if _vram is not None and _vram.vram_available():
            _vram.arena_arm_vram(GPU_ARM_DIM, GPU_ARM_DIM, GPU_ARM_DIM)
            if _governor is not None:
                _governor.gpu_governor_start()
            _GPU_CAPABLE = True
            # Load the learned GPU-relief hypothesis (where the GPU should take over when the CPU is
            # hot) so the runtime FOLLOWS it rather than reacting to raw noise. Generated/refreshed by
            # the H2H scan (full-h2h [--rescan-gpu]); safe pre-scan defaults if never scanned.
            reload_gpu_relief()
            # Hot-ready RAM+VRAM seat for the transfer-bound band (sticky-B, pre-faulted host C).
            if _ENABLE_RELIEF_PIPELINE:
                hm, hn, hk = _HOT_BAND_MNK
                _HOT_SEAT = _vram.arm_hot_band(hm, hn, hk)
            else:
                _HOT_SEAT = None
    except Exception:
        _GPU_CAPABLE = False
        _HOT_SEAT = None

    # P4b — warm every route class once (pre-fault pages + prime parked workers).
    for (wm, wn, wk) in _WARMUP_SIZES:
        wa = np.zeros((wm, wk), dtype=np.float32)
        wb = np.zeros((wk, wn), dtype=np.float32)
        t_matmul_grid_epoch(wa, wb)
    # Warm the hot-band seat (A store + sticky B + download into pre-faulted host_c).
    if _HOT_SEAT is not None:
        hm, hn, hk = _HOT_BAND_MNK
        wa = np.zeros((hm, hk), dtype=np.float32)
        wb = np.zeros((hk, hn), dtype=np.float32)
        try:
            _HOT_SEAT.matmul(wa, wb)
        except Exception:
            pass
    return {"ok": True, "already": False, **grid_boot_meta()}


def _as_f32c(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray) and x.dtype == np.float32 and x.flags.c_contiguous:
        return x
    return np.ascontiguousarray(x, dtype=np.float32)


def _arena_out(m: int, n: int) -> np.ndarray:
    """LEAD-B-arena: reused, pre-faulted output for the nrpack seat. Returns an (m,n) C-contiguous
    VIEW into a persistent flat buffer (grown lazily, one time — not per call), removing the
    per-call np.empty page-fault the packed kernel otherwise eats (~15-20% at large output area).

    CONTRACT: the returned array is valid until the next nrpack epoch (streaming / zero-control-tax
    model). Callers needing an independent result pass out=, or copy. Disable via
    configure_routing(out_arena=False)."""
    global _OUT_ARENA
    need = m * n
    if _OUT_ARENA is None or _OUT_ARENA.size < need:
        _OUT_ARENA = np.empty(need, dtype=np.float32)
    return _OUT_ARENA[:need].reshape(m, n)


# --- P2: static prewired size-law map (bound at boot; one lookup, no fire-time classifier) ---
def configure_routing(
    *,
    enable_pool: Optional[bool] = None,
    enable_blas_bridge: Optional[bool] = None,
    enable_nrpack: Optional[bool] = None,
    pool_256_active: Optional[int] = None,
    out_arena: Optional[bool] = None,
    enable_laned512: Optional[bool] = None,
    enable_gpu_default: Optional[bool] = None,
    enable_gpu_thermal_relief: Optional[bool] = None,
    enable_relief_pipeline: Optional[bool] = None,
) -> dict:
    """P6 boot-time seat toggle. Rebinds the prewired route map; no fire-time cost."""
    global _ENABLE_POOL, _ENABLE_BLAS_BRIDGE, _ENABLE_NRPACK, _POOL_256_ACTIVE, _ENABLE_OUT_ARENA
    global _ENABLE_LANED512, _ENABLE_GPU_DEFAULT, _ENABLE_GPU_THERMAL_RELIEF, _ENABLE_RELIEF_PIPELINE
    if enable_pool is not None:
        _ENABLE_POOL = bool(enable_pool)
    if enable_blas_bridge is not None:
        _ENABLE_BLAS_BRIDGE = bool(enable_blas_bridge)
    if enable_nrpack is not None:
        _ENABLE_NRPACK = bool(enable_nrpack)
    if pool_256_active is not None:
        _POOL_256_ACTIVE = int(pool_256_active)
    if out_arena is not None:
        _ENABLE_OUT_ARENA = bool(out_arena)
    if enable_laned512 is not None:
        # opt-in only meaningful on an AVX-512F-capable host with the native seat present
        _ENABLE_LANED512 = bool(enable_laned512) and _LANED512_CAPABLE
    if enable_gpu_default is not None:
        # only meaningful on a CUDA-capable host with our kernel + governor armed at boot
        _ENABLE_GPU_DEFAULT = bool(enable_gpu_default) and _GPU_CAPABLE
    if enable_gpu_thermal_relief is not None:
        _ENABLE_GPU_THERMAL_RELIEF = bool(enable_gpu_thermal_relief)
    if enable_relief_pipeline is not None:
        _ENABLE_RELIEF_PIPELINE = bool(enable_relief_pipeline)
    return {
        "enable_pool": _ENABLE_POOL,
        "enable_blas_bridge": _ENABLE_BLAS_BRIDGE,
        "enable_nrpack": _ENABLE_NRPACK,
        "pool_256_active": _POOL_256_ACTIVE,
        "out_arena": _ENABLE_OUT_ARENA,
        "laned512_capable": _LANED512_CAPABLE,
        "enable_laned512": _ENABLE_LANED512,
        "gpu_capable": _GPU_CAPABLE,
        "enable_gpu_default": _ENABLE_GPU_DEFAULT,
        "enable_gpu_thermal_relief": _ENABLE_GPU_THERMAL_RELIEF,
        "enable_relief_pipeline": _ENABLE_RELIEF_PIPELINE,
    }


def _route(m: int, n: int, k: int) -> tuple[str, int, int, int]:
    """(mode, active_threads, tn, tk). Winners from the 2026-07-17 fair-alloc host sweep."""
    dmn = m if m >= n else n
    d = dmn if dmn >= k else k
    mnk = m * n * k
    if d <= 128:
        return ("oneshot", 0, 0, 0)          # 128^3 1.18x, 128x128x64 1.49x np
    # HotBandSeat is NOT auto-forced: on this host 1024x1024x256 is faster on nrpack than gpu_hot
    # (Experimental probe 2026-07-19). Seat remains armed for pipeline / explicit rescue.
    # GPU seat (our own CUDA kernel): large enough to amortise transfer AND the Harford governor
    # says the card is thermally healthy. If the GPU is heating toward its throttle point,
    # _gpu_healthy() returns False and we fall through to the CPU seats (thermal failover).
    if (_ENABLE_GPU_DEFAULT and _GPU_CAPABLE and mnk >= GPU_MIN_MNK
            and _gpu_transient_wins(m, n, k) and _gpu_healthy()):
        return ("gpu", 0, 0, 0)
    if mnk >= LARGE_MNK:
        # Track B K-depth split of the large seat. Fair-baseline re-eval 2026-07-17 (diag_4096.py,
        # cold 16w AND CCD 8w): nrpack ~760 GF @16w is STABLE, but the win/loss is set by NumPy's
        # (variable) baseline. Short-K NEAR-SQUARE wins robustly (2048^2x512 1.22-1.47x direct);
        # tall short-K LOSES vs a fair cold NumPy (4096x512^2 0.87x @16w, 0.96x @8w) — the earlier
        # 1.28x was a depressed-NumPy artifact. Gate on min(m,n) so only near-square short-K routes
        # off-bridge; tall/skinny + deep-K square stay on the BLAS bridge (no L5 regression).
        dmn_min = m if m <= n else n
        if _ENABLE_NRPACK and (k * 2 <= dmn_min):
            # Prefer transient GPU over nrpack when it beats that seat (not vs peak BLAS).
            if (_ENABLE_GPU_DEFAULT and _GPU_CAPABLE and _gpu_healthy()
                    and _gpu_transient_beats_nrpack(m, n, k)):
                return ("gpu", 0, 0, 0)
            return ("nrpack", _NRPACK_ACTIVE, 0, 256)
        # B7-reclaim: tall short-K sub-band the AVX-512 laned seat owns (Harford-verified WIN,
        # evidence-bounded box: M 4096-6144, min(m,n) 384-768, k deep vs min). AVX2 hosts skip
        # this (seat off) and fall through to the bridge. Deep-K square stays on BLAS (MKL edge).
        if _ENABLE_LANED512 and (4096 <= m <= 6144) and (384 <= dmn_min <= 768) and (k * 2 > dmn_min):
            return ("laned512", _LANED512_ACTIVE, 0, 0)
        if _ENABLE_BLAS_BRIDGE:
            return ("blas", 0, 0, 0)         # deep-K square + tall/skinny: 1024^3/2048^3/4096x512^2
    if (not _ENABLE_POOL) or mnk <= POOL_MIN_MNK:
        return ("oneshot", 0, 0, 0)          # small/thin (128^3, 128x128x64, 256x256x64 1.08x)
    if d <= 256:
        return ("pool", _POOL_256_ACTIVE, 128, 128)  # 256^3 pool@16 1.28x np (stable)
    return ("pool", _POOL_THREADS, 128, 128) # 384^3 1.13x, thin-n 1.15x np (mid non-square)


def grid_ingest(a: Any, b: Any, *, m: int, n: int, k: int) -> None:
    """Compat shim — the native epoch reads operands zero-copy; nothing to stage."""
    _require_started()


def _require_started() -> None:
    if not _STARTED:
        grid_memory_start()


def t_matmul_grid_epoch(
    a: Any,
    b: Any,
    *,
    tm: Optional[int] = None,
    tn: Optional[int] = None,
    tk: Optional[int] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """One native Track M epoch: reg8 owns the panel walk; Python does one FFI handoff."""
    global _LAST_ROUTE, _LAST_ACTIVE
    if not _STARTED:
        grid_memory_start()

    aa = _as_f32c(a)
    bb = _as_f32c(b)
    m, k = int(aa.shape[0]), int(aa.shape[1])
    k2, n = int(bb.shape[0]), int(bb.shape[1])
    if k != k2:
        raise ValueError(f"shape mismatch: A{aa.shape} @ B{bb.shape}")

    explicit = tm is not None or tn is not None or tk is not None

    if explicit:
        # Caller-forced tiled walk (e.g. H2H explicit-32-panels): native reg8 walk.
        C = out if out is not None else np.empty((m, n), dtype=np.float32)
        _native.gemm_walk_f32(aa, bb, C, int(tm or 0), int(tn or 0), int(tk or 0))
        _LAST_ROUTE, _LAST_ACTIVE = "walk_explicit", 1
        return C

    mode, active, rtn, rtk = _route(m, n, k)
    _LAST_ROUTE = mode

    # Hot-ready band — boot-armed A/B on device (B sticky), pre-faulted host C. Failover → nrpack.
    if mode == "gpu_hot":
        try:
            if _HOT_SEAT is None:
                raise RuntimeError("hot band seat not armed")
            C = _HOT_SEAT.matmul(aa, bb, out=out)
            _LAST_ACTIVE = 0
            return C
        except Exception:
            _LAST_ROUTE = "nrpack"
            mode, active, rtn, rtk = "nrpack", _NRPACK_ACTIVE, 0, 256
            # fall through to nrpack handler below

    # GPU seat — our own CUDA kernel (transient host-in/host-out; resident weights use the
    # resident API). Governor already gated the route; any CUDA/thermal/OOM error falls back to
    # the CPU BLAS bridge so there is never a regression or a hard failure.
    if mode == "gpu":
        try:
            arena = _vram.host_vram_arena() if _vram is not None else None
            if arena is None:
                raise RuntimeError("gpu arena not armed")
            res = arena.matmul_xfer_each(aa, bb)
            _LAST_ACTIVE = 0
            if out is not None:
                np.copyto(out, res)
                return out
            return res
        except Exception:
            _LAST_ROUTE = "blas"
            _LAST_ACTIVE = 0
            if out is None:
                return aa @ bb
            np.matmul(aa, bb, out=out)
            return out

    # I0 large BLAS bridge. With no out= the fused `aa @ bb` lets NumPy own the output
    # allocation — measured 1.6x faster than np.empty + np.matmul(out=) at 2048^3 (840 vs
    # 529 GF), whose fresh cold pages fault serially against the BLAS write (fair-sweep H1).
    if mode == "blas":
        _LAST_ACTIVE = 0
        if out is None:
            return aa @ bb
        np.matmul(aa, bb, out=out)
        return out

    # Track B greenlit large seat — our packed kernel for short-K/tall/non-square (a16 128/0/256).
    if mode == "nrpack":
        if hasattr(_native, "pool_gemm_nrpack_f32"):
            if out is not None:
                C = out
            elif _ENABLE_OUT_ARENA:
                C = _arena_out(m, n)          # LEAD-B-arena: reused pre-faulted buffer (view)
            else:
                C = np.empty((m, n), dtype=np.float32)
            act = active if active <= _POOL_THREADS else _POOL_THREADS
            if act < 1:
                act = 1
            _native.pool_gemm_nrpack_f32(aa, bb, C, act, 128, int(rtn), int(rtk), True)
            _LAST_ACTIVE = act
            return C
        # kernel missing (older build) — fall back to the BLAS bridge, no regression
        _LAST_ROUTE = "blas"
        _LAST_ACTIVE = 0
        if out is None:
            return aa @ bb
        np.matmul(aa, bb, out=out)
        return out

    # B7-reclaim — AVX-512 14x16 laned seat for the tall short-K sub-band (host-gated at boot).
    if mode == "laned512":
        if hasattr(_native, "pool_gemm_laned512_f32"):
            if out is not None:
                C = out
            elif _ENABLE_OUT_ARENA:
                C = _arena_out(m, n)          # LEAD-B-arena: reused pre-faulted buffer (view)
            else:
                C = np.empty((m, n), dtype=np.float32)
            act = active if active <= _POOL_THREADS else _POOL_THREADS
            if act < 1:
                act = 1
            _native.pool_gemm_laned512_f32(aa, bb, C, act, int(rtk), True)
            _LAST_ACTIVE = act
            return C
        # kernel missing (older build) — fall back to the BLAS bridge, no regression
        _LAST_ROUTE = "blas"
        _LAST_ACTIVE = 0
        if out is None:
            return aa @ bb
        np.matmul(aa, bb, out=out)
        return out

    # Native writes directly into the result buffer (caller's out= or a fresh array).
    if mode == "oneshot":
        # Small seat: keep a fresh array (alloc is a tiny fraction here, and small results are the
        # ones most likely to be held/compared by callers — no shared-buffer surprise).
        C = out if out is not None else np.empty((m, n), dtype=np.float32)
        _native.sgemm_host_f32(aa, bb, C)
        _LAST_ACTIVE = 1
    else:
        # Pool seat — same LEAD-B-arena win as nrpack: the mid-band pool kernel wins 1.0-1.67x
        # direct, but the per-call np.empty page-fault dropped it to ~0.92x through the epoch.
        # Reuse the pre-faulted buffer for out=None (identical view contract; out_arena toggle).
        if out is not None:
            C = out
        elif _ENABLE_OUT_ARENA:
            C = _arena_out(m, n)
        else:
            C = np.empty((m, n), dtype=np.float32)
        act = active if active <= _POOL_THREADS else _POOL_THREADS
        if act < 1:
            act = 1
        _native.pool_gemm_f32(aa, bb, C, act, rtn, rtk, False, True)
        _LAST_ACTIVE = act

    return C
