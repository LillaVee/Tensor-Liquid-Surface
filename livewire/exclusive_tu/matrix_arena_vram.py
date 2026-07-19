"""VRAM Matrix Arena — OUR OWN CUDA backend (no cupy, no torch, no cuBLAS).

The resident GPU lane now runs entirely on our own kernel + Rust Driver-API backend
(`tu_gemm.cuda_*`, kernel = `compiled_gemm/native/cuda/sgemm.ptx`). Device memory is a single
slab allocated ONCE at boot (`cuda_boot`); a bump allocator hands out regions within it, so
there is no per-call `cuMemAlloc`. The public API (vram_backend_probe / arena_arm_vram /
VramMatrixArena.load_host / matmul_resident / matmul_xfer_each) is preserved so callers and the
H2H keep working; the engine underneath is 100% ours.
"""
from __future__ import annotations

import os
import subprocess
from typing import Any, Optional

import numpy as np

try:
    import tu_gemm as _native
except Exception:  # pragma: no cover
    _native = None

# Hardware safety (unchanged intent)
VRAM_CAP_FRACTION = 0.5
ABORT_FREE_VRAM_MB = 512
PAD = 64  # kernel tile pad (matches sgemm.cu BM/BN=64)

_PROBE: Optional[dict] = None
_VRAM_ARENA: Optional["VramMatrixArena"] = None
_BOOTED = False


def _ptx_path() -> str:
    return os.path.join(os.path.dirname(__file__), "compiled_gemm", "native", "cuda", "sgemm.ptx")


def _smi_mem() -> tuple[float, float]:
    """(free_mb, total_mb) via nvidia-smi; (0,0) if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        )
        f, t = (p.strip() for p in out.stdout.strip().splitlines()[0].split(","))
        return float(f), float(t)
    except Exception:
        return 0.0, 0.0


def _up(x: int) -> int:
    return ((int(x) + PAD - 1) // PAD) * PAD


def vram_backend_probe(*, force: bool = False) -> dict:
    """Capability probe for OUR CUDA lane. Does not commit the boot slab (arm does that)."""
    global _PROBE
    if _PROBE is not None and not force:
        return _PROBE
    note = "tu_cuda_own"
    ptx_ok = os.path.exists(_ptx_path())
    free_mb, _total = _smi_mem()
    ok = bool(_native is not None and hasattr(_native, "cuda_boot") and ptx_ok and free_mb > 0)
    if not ptx_ok:
        note = "no_ptx (run compiled_gemm/native/cuda/build_ptx.ps1)"
    elif _native is None or not hasattr(_native, "cuda_boot"):
        note = "native_cuda_missing (rebuild tu_gemm)"
    elif free_mb <= 0:
        note = "no_nvidia_smi_or_gpu"
    _PROBE = {"backend": "tu_cuda_own" if ok else None, "ok": ok,
              "free_mb": round(free_mb, 1), "note": note}
    return _PROBE


def _backend() -> Optional[str]:
    return "tu_cuda_own" if vram_backend_probe().get("ok") else None


def vram_available() -> bool:
    return bool(vram_backend_probe().get("ok"))


def _device_slab_alive() -> bool:
    """True if OUR CUDA boot slab is still present (native status)."""
    if _native is None or not hasattr(_native, "cuda_status"):
        return False
    try:
        ok, size, _bump, _mark = _native.cuda_status()
        return bool(ok and size > 0)
    except Exception:
        return False


def _boot(arena_mb: int) -> None:
    """Boot-only device slab. Idempotent while the slab is alive; RE-ESTABLISHES if the native
    status says the slab was lost (driver reset / process edge) even when the Python flag is stale."""
    global _BOOTED
    if _native is None or not hasattr(_native, "cuda_boot"):
        raise RuntimeError("native CUDA backend unavailable (rebuild tu_gemm)")
    if _device_slab_alive():
        _BOOTED = True
        return
    # slab missing — clear the Python latch and allocate again (same boot-only law)
    _BOOTED = False
    _native.cuda_boot(_ptx_path(), int(arena_mb))
    _BOOTED = True


class VramMatrixArena:
    """Resident A/B/C arena over OUR CUDA backend. `load_host` stages host operands; the first
    `matmul_resident` uploads them into the boot slab (resident) and marks them; subsequent calls
    reuse the resident operands and only rewind scratch — no re-upload, no host<->device xfer."""

    __slots__ = ("max_m", "max_n", "max_k", "backend", "_pending", "_staged", "_hA", "_hB", "_hC")

    def __init__(self, max_m: int, max_n: int, max_k: int, *, dtype=np.float32) -> None:
        if np.dtype(dtype) != np.float32:
            raise ValueError("CUDA arena is f32 (our sgemm kernel)")
        if not vram_available():
            raise RuntimeError("VRAM arena unavailable (probe failed)")
        free_mb, _total = _smi_mem()
        if free_mb < ABORT_FREE_VRAM_MB:
            raise RuntimeError(f"free VRAM {free_mb:.0f}MB < {ABORT_FREE_VRAM_MB}MB")
        # slab must hold a frame (A + B + C, padded) with headroom for xfer scratch
        need_mb = 4 * (_up(max_m) * _up(max_k) + _up(max_k) * _up(max_n)
                       + _up(max_m) * _up(max_n)) / 1e6
        arena_mb = int(min(free_mb * VRAM_CAP_FRACTION, max(need_mb * 2.0, 256.0)))
        if need_mb > free_mb * VRAM_CAP_FRACTION:
            raise RuntimeError("VRAM arena exceeds cap fraction")
        _boot(arena_mb)
        self.max_m, self.max_n, self.max_k = int(max_m), int(max_n), int(max_k)
        self.backend = "tu_cuda_own"
        self._pending: dict[str, np.ndarray] = {}
        self._staged = False
        self._hA = self._hB = self._hC = None

    def invalidate_cache(self) -> None:
        self._staged = False

    def load_host(self, slot: str, host: Any, *, sync: bool = True, stream_idx: Optional[int] = None) -> None:
        s = slot.upper()
        if s not in ("A", "B"):
            raise KeyError(slot)
        self._pending[s] = np.ascontiguousarray(host, dtype=np.float32)
        self._staged = False  # new operand data -> re-stage on next matmul

    def matmul_resident(self, m: int, n: int, k: int, *, sync: bool = True,
                        stream_idx: Optional[int] = None, wait_event_idx: Optional[int] = None):
        """C = A @ B on resident operands (OUR kernel). Returns the resident C handle (int)."""
        if not self._staged:
            _native.cuda_reset_all()
            self._hA = _native.cuda_upload(self._pending["A"])
            self._hB = _native.cuda_upload(self._pending["B"])
            _native.cuda_mark_weights()
            self._staged = True
        else:
            _native.cuda_reset_scratch()
        self._hC, _r, _c = _native.cuda_matmul(self._hA, self._hB)
        return self._hC

    def download(self, handle: Optional[int] = None) -> np.ndarray:
        h = self._hC if handle is None else handle
        return _native.cuda_download(h)

    def matmul_xfer_each(self, host_a: Any, host_b: Any) -> np.ndarray:
        """Anti-pattern for the H2H transfer-tax row only: upload+matmul+download each call."""
        _native.cuda_reset_all()
        ha = _native.cuda_upload(np.ascontiguousarray(host_a, dtype=np.float32))
        hb = _native.cuda_upload(np.ascontiguousarray(host_b, dtype=np.float32))
        hc, _r, _c = _native.cuda_matmul(ha, hb)
        out = _native.cuda_download(hc)
        self._staged = False
        return out


def arena_arm_vram(max_m: int, max_n: int, max_k: int, *, dtype=np.float32) -> VramMatrixArena:
    global _VRAM_ARENA
    if not vram_available():
        raise RuntimeError("VRAM unavailable (probe failed)")
    if _VRAM_ARENA is not None and (_VRAM_ARENA.max_m >= max_m
                                    and _VRAM_ARENA.max_n >= max_n
                                    and _VRAM_ARENA.max_k >= max_k):
        return _VRAM_ARENA
    _VRAM_ARENA = VramMatrixArena(max_m, max_n, max_k, dtype=dtype)
    return _VRAM_ARENA


def host_vram_arena() -> Optional[VramMatrixArena]:
    return _VRAM_ARENA


def vram_synchronize() -> None:
    """No-op: our cuda_matmul synchronises the device internally at each call."""
    return None


def arena_load_block_vram(mapping: dict, *, stream_idx: Optional[int] = None) -> None:
    va = host_vram_arena()
    if va is None:
        raise RuntimeError("arena_arm_vram required before arena_load_block_vram")
    for slot, src in mapping.items():
        va.load_host(slot, src)


def vram_stream_arm(n_streams: int = 2) -> list:
    """Compat stub: the CUDA lane is synchronous per call; no host-managed streams."""
    return []


# --- resident-weight convenience (pure handles; the LLM path) ------------------------------
def resident_put(host: Any) -> int:
    """Upload a weight to the resident slab once; returns a device handle. Boot the arena first."""
    if not _BOOTED:
        raise RuntimeError("arm the VRAM arena before resident_put")
    return _native.cuda_upload(np.ascontiguousarray(host, dtype=np.float32))


def resident_matmul(a_handle: int, b_handle: int) -> int:
    """C = A @ B on resident handles (our kernel); returns the resident C handle."""
    hc, _r, _c = _native.cuda_matmul(int(a_handle), int(b_handle))
    return hc


def resident_download(handle: int) -> np.ndarray:
    return _native.cuda_download(int(handle))


# --- memory-to-GPU pipeline (the transfer-bound thermal-relief rescue) ---------------------
class ResidentPipeline:
    """Hold the working set ON the GPU (boot slab): weights + input slot stay resident; interiors
    never cross PCIe. Host copies of weights are kept so the map can be RE-ESTABLISHED if the
    device bump/mark is lost (`cuda_reset_all`, driver hiccup) — slab re-armed at boot sizes, no
    per-call cuMemAlloc.

    Motivation: 1024x1024x256 is transfer-bound as a one-off; inside an FFN-like chain with memory
    held on-device it wins. Our own CUDA backend (no cupy / torch / cuBLAS).
    """

    __slots__ = (
        "_in_shape", "_out_shape", "_input", "_weights", "_output", "_built", "_n_ops",
        "_host_weights", "_arena_mb", "_reestablishes",
    )

    def __init__(self, *, arena_mb: int = 512) -> None:
        if not vram_available():
            raise RuntimeError("VRAM pipeline unavailable (probe failed)")
        self._arena_mb = int(arena_mb)
        _boot(self._arena_mb)
        self._in_shape: Optional[tuple[int, int]] = None
        self._out_shape: Optional[tuple[int, int]] = None
        self._input: Optional[int] = None
        self._weights: list[int] = []
        self._output: Optional[int] = None
        self._host_weights: list[np.ndarray] = []
        self._built = False
        self._n_ops = 0
        self._reestablishes = 0

    def _resident_alive(self) -> bool:
        """True when the boot slab is up AND our weight mark / handles are still staged."""
        if not self._built or self._input is None or not self._host_weights:
            return False
        if not _device_slab_alive():
            return False
        try:
            ok, _size, _bump, mark = _native.cuda_status()
            return bool(ok and mark > 0)
        except Exception:
            return False

    def _stage_from_host(self) -> None:
        """(Re)upload host weight copies + input slot into the boot slab and re-record the tape."""
        assert self._in_shape is not None and self._host_weights
        m, k0 = self._in_shape
        _boot(self._arena_mb)
        _native.cuda_reset_all()
        self._input = _native.cuda_upload(np.zeros((m, k0), dtype=np.float32))
        self._weights = [_native.cuda_upload(w) for w in self._host_weights]
        _native.cuda_mark_weights()
        _native.cuda_tape_begin()
        cur = self._input
        for wh in self._weights:
            cur = _native.cuda_tape_matmul(cur, wh)
        self._output = cur
        self._out_shape = (m, int(self._host_weights[-1].shape[1]))
        self._n_ops = len(self._host_weights)
        self._built = True

    def ensure_resident(self) -> bool:
        """If the device map was lost, re-arm the boot slab and re-stage from host copies.
        Returns True if a reestablish ran; False if already alive."""
        if self._resident_alive():
            return False
        if not self._host_weights or self._in_shape is None:
            raise RuntimeError("ResidentPipeline: nothing to reestablish (build first)")
        self._stage_from_host()
        self._reestablishes += 1
        return True

    def build_matmul_chain(self, input_shape, weights) -> "ResidentPipeline":
        """Record  X @ W[0] @ W[1] @ ...  resident. Host copies of weights are retained so the
        working set can be reestablished if the device map is lost."""
        m, k0 = int(input_shape[0]), int(input_shape[1])
        ws = [np.ascontiguousarray(w, dtype=np.float32).copy() for w in weights]
        if not ws:
            raise ValueError("ResidentPipeline: need at least one weight")
        cur_cols = k0
        for i, w in enumerate(ws):
            if w.ndim != 2:
                raise ValueError(f"weight[{i}] must be 2-D, got {w.shape}")
            if int(w.shape[0]) != cur_cols:
                raise ValueError(
                    f"weight[{i}] rows {w.shape[0]} != running cols {cur_cols} (chain break)"
                )
            cur_cols = int(w.shape[1])
        self._in_shape = (m, k0)
        self._host_weights = ws
        self._stage_from_host()
        return self

    def run(self, x_host, *, download: bool = True):
        """Ensure resident map (reestablish if lost), store input, replay chain, download final."""
        if not self._built and not self._host_weights:
            raise RuntimeError("ResidentPipeline: call build_matmul_chain first")
        self.ensure_resident()
        x = np.ascontiguousarray(x_host, dtype=np.float32)
        if x.shape != self._in_shape:
            raise ValueError(f"input shape {x.shape} != pipeline input {self._in_shape}")
        _native.cuda_store(self._input, x)
        _native.cuda_tape_replay()
        if download:
            return _native.cuda_download(self._output)
        return self._output

    def output_handle(self) -> Optional[int]:
        return self._output

    def meta(self) -> dict:
        alive = self._resident_alive()
        slab = _device_slab_alive()
        return {
            "built": self._built,
            "input_shape": self._in_shape,
            "output_shape": self._out_shape,
            "n_ops": self._n_ops,
            "backend": "tu_cuda_own",
            "slab_alive": slab,
            "resident_alive": alive,
            "reestablishes": self._reestablishes,
            "arena_mb": self._arena_mb,
        }

    def close(self) -> None:
        """Drop the resident map (host weight copies kept until GC — call build again to restage)."""
        if _native is not None:
            _native.cuda_reset_all()
        self._built = False
        self._n_ops = 0
        self._input = self._output = None
        self._weights = []


def _pipeline_arena_mb(input_shape, weights) -> int:
    """Size the boot slab for the chain (input + weights + padded intermediates), with headroom."""
    m, k0 = int(input_shape[0]), int(input_shape[1])
    bytes_ = m * k0 * 4
    cols = k0
    for w in weights:
        ww = np.asarray(w)
        bytes_ += int(ww.size) * 4
        cols = int(ww.shape[1])
        bytes_ += m * cols * 4  # intermediate / final C
    need_mb = bytes_ / 1e6
    free_mb, _ = _smi_mem()
    return int(min(max(free_mb * VRAM_CAP_FRACTION, 256.0), max(need_mb * 2.5, 256.0)))


def build_relief_pipeline(input_shape, weights, *, arena_mb: Optional[int] = None) -> ResidentPipeline:
    """Factory for the transfer-bound thermal-relief seat: a memory-to-GPU pipeline sized for the
    chain. Use this when the GPU-relief hypothesis is armed but a shape sits below min_intensity
    (transient GPU loses to transfer) — keep the working set resident and only ferry the chain
    ends across PCIe."""
    mb = int(arena_mb) if arena_mb is not None else _pipeline_arena_mb(input_shape, weights)
    return ResidentPipeline(arena_mb=mb).build_matmul_chain(input_shape, weights)


# --- hot-ready band seat (RAM + VRAM armed at boot for one transfer-bound shape) --------------
_HOT_BAND: Optional["HotBandSeat"] = None


class HotBandSeat:
    """Boot-armed host+device working set for one band (default 1024x1024x256).

    - Host `host_c` is pre-allocated and pre-faulted (no per-call np.empty).
    - Device A/B live under the weight mark; B is sticky (re-store only when the B array identity
      changes); A is store'd every call; C is scratch (reset each call).
    - Reestablishes from scratch if the boot slab / weight mark is lost.
    """

    __slots__ = (
        "m", "n", "k", "host_c", "_hA", "_hB", "_b_key", "_arena_mb", "_reestablishes", "_armed",
    )

    def __init__(self, m: int = 1024, n: int = 1024, k: int = 256, *, arena_mb: Optional[int] = None) -> None:
        if not vram_available():
            raise RuntimeError("HotBandSeat: VRAM unavailable")
        self.m, self.n, self.k = int(m), int(n), int(k)
        # slab must fit A+B+C padded
        need_mb = 4 * (_up(self.m) * _up(self.k) + _up(self.k) * _up(self.n)
                       + _up(self.m) * _up(self.n)) / 1e6
        free_mb, _ = _smi_mem()
        self._arena_mb = int(arena_mb) if arena_mb is not None else int(
            min(max(free_mb * VRAM_CAP_FRACTION, 256.0), max(need_mb * 3.0, 256.0))
        )
        self.host_c = np.zeros((self.m, self.n), dtype=np.float32)  # allocate + prefault
        self._hA = self._hB = None
        self._b_key = None
        self._reestablishes = 0
        self._armed = False
        self._stage()

    def matches(self, m: int, n: int, k: int) -> bool:
        return m == self.m and n == self.n and k == self.k

    def _alive(self) -> bool:
        if not self._armed or self._hA is None or self._hB is None or _native is None:
            return False
        if not _device_slab_alive():
            return False
        try:
            ok, _sz, _bump, mark = _native.cuda_status()
            return bool(ok and mark > 0)
        except Exception:
            return False

    def _stage(self) -> None:
        _boot(self._arena_mb)
        _native.cuda_reset_all()
        self._hA = _native.cuda_upload(np.zeros((self.m, self.k), dtype=np.float32))
        self._hB = _native.cuda_upload(np.zeros((self.k, self.n), dtype=np.float32))
        _native.cuda_mark_weights()
        self._b_key = None
        self._armed = True

    def ensure(self) -> bool:
        if self._alive():
            return False
        self._stage()
        self._reestablishes += 1
        return True

    def matmul(self, a: Any, b: Any, out: Optional[np.ndarray] = None) -> np.ndarray:
        """C = A @ B on the hot seat. Returns `out` or the pre-faulted host_c view (valid until next call)."""
        self.ensure()
        aa = np.ascontiguousarray(a, dtype=np.float32)
        bb = np.ascontiguousarray(b, dtype=np.float32)
        if aa.shape != (self.m, self.k) or bb.shape != (self.k, self.n):
            raise ValueError(
                f"HotBandSeat expects A{(self.m, self.k)} B{(self.k, self.n)}; got {aa.shape} @ {bb.shape}"
            )
        b_key = (int(bb.__array_interface__["data"][0]), bb.shape)
        if b_key != self._b_key:
            _native.cuda_store(self._hB, bb)
            self._b_key = b_key
        _native.cuda_store(self._hA, aa)
        _native.cuda_reset_scratch()
        hc, _r, _c = _native.cuda_matmul(self._hA, self._hB)
        got = _native.cuda_download(hc)
        if out is not None:
            np.copyto(out, got)
            return out
        np.copyto(self.host_c, got)
        return self.host_c

    def meta(self) -> dict:
        return {
            "shape": f"{self.m}x{self.n}x{self.k}",
            "armed": self._armed,
            "alive": self._alive(),
            "reestablishes": self._reestablishes,
            "arena_mb": self._arena_mb,
        }


def arm_hot_band(m: int = 1024, n: int = 1024, k: int = 256, *, arena_mb: Optional[int] = None) -> HotBandSeat:
    """Arm (or re-arm) the process-global hot seat for the transfer-bound band at boot."""
    global _HOT_BAND
    _HOT_BAND = HotBandSeat(m, n, k, arena_mb=arena_mb)
    return _HOT_BAND


def host_hot_band() -> Optional[HotBandSeat]:
    return _HOT_BAND
