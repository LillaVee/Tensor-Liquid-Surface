"""TU executioner — Tensor atoms; product matmul is oneshot (orch plan C1)."""
from __future__ import annotations

from typing import Any, Optional

import numpy as np

from livewire.exclusive_tu import nested_vpu as vpu
from livewire.exclusive_tu import tiling as til
from livewire.exclusive_tu.promote import t_promote_inram

_ARMED = False


def bind_fast_path() -> None:
    global _ARMED
    if _ARMED:
        return
    vpu.bind_nested_vpu()
    # Boot-time allocation (P4b) + persistent reg8 pool (P3+P4): armed once here so no
    # per-call allocation or thread spawn ever touches the Track M hot path.
    from livewire.exclusive_tu import tile_grid_memory as _gm

    _gm.grid_memory_start()
    _ARMED = True


def _hot() -> None:
    if not _ARMED:
        bind_fast_path()


def t_mul(a: Any, b: Any) -> np.ndarray:
    _hot()
    return vpu.v_mul_vec(a, b)


def t_add(a: Any, b: Any) -> np.ndarray:
    _hot()
    return vpu.v_add_vec(a, b)


def t_fma(a: Any, b: Any, c: Any) -> np.ndarray:
    _hot()
    return vpu.v_fma(a, b, c)


def t_batch_mul(a: Any, b: Any) -> Any:
    """Prestacked (N,L) → nested v_burst_fire fuse."""
    _hot()
    return vpu.v_burst_fire(a, b)


def t_contract(a: Any, b: Any, *, axis: int = -1) -> float:
    _hot()
    aa = a if isinstance(a, np.ndarray) else np.asarray(a, dtype=np.float64)
    bb = b if isinstance(b, np.ndarray) else np.asarray(b, dtype=np.float64)
    if axis != -1 and axis != aa.ndim - 1:
        aa = np.moveaxis(aa, axis, -1)
        bb = np.moveaxis(bb, axis, -1)
    return float(vpu.v_dot(aa.reshape(-1), bb.reshape(-1)))


def t_tile_schedule(m: int, n: int, k: int, **kw):
    return til.t_tile_schedule(m, n, k, **kw)


def classify_matmul_size(m: int, n: int, k: int, *, residency: bool = False) -> str:
    """Deterministic mnk cut. No probe/H2H/I/O."""
    from livewire.exclusive_tu.interface import (
        LARGE_MIN_MNK,
        SIZE_CLASS_LARGE_RESIDENT,
        SIZE_CLASS_SMALL_HOST,
        SMALL_MAX_MNK,
    )

    m, n, k = int(m), int(n), int(k)
    if m < 0 or n < 0 or k < 0:
        raise ValueError("m,n,k must be non-negative")
    mnk = m * n * k
    if mnk >= LARGE_MIN_MNK and residency:
        return SIZE_CLASS_LARGE_RESIDENT
    return SIZE_CLASS_SMALL_HOST


def t_matmul(a: Any, b: Any, *, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Product matmul — single fire (orch C1). No panel loop. out= writes in-place."""
    _hot()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        aa, bb = a, b
    else:
        aa = np.asarray(a, dtype=np.float64)
        bb = np.asarray(b, dtype=np.float64)
    if out is None:
        return aa @ bb
    np.matmul(aa, bb, out=out)
    return out


def t_matmul_f32(a: Any, b: Any, *, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Explicit f32 oneshot — opt-in only; product default remains f64 t_matmul."""
    _hot()
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == np.float32 and b.dtype == np.float32:
        aa, bb = a, b
    else:
        aa = np.asarray(a, dtype=np.float32)
        bb = np.asarray(b, dtype=np.float32)
    if out is None:
        return aa @ bb
    np.matmul(aa, bb, out=out)
    return out


def arena_arm(max_m: int, max_n: int, max_k: int, *, dtype=np.float64):
    from livewire.exclusive_tu.matrix_arena import arena_arm as _arm

    return _arm(max_m, max_n, max_k, dtype=dtype)


def arena_load(slot: str, src: Any, *, copy: bool = True) -> np.ndarray:
    from livewire.exclusive_tu.matrix_arena import arena_load as _load

    return _load(slot, src, copy=copy)


def arena_view(slot: str) -> np.ndarray:
    """Host arena slot view (no copy). Pattern: t_matmul(A, B, out=arena_view('C')[:m,:n])."""
    from livewire.exclusive_tu.matrix_arena import arena_view as _view

    return _view(slot)


def arena_load_block(mapping: dict, *, device: str = "host", copy: bool = True) -> Any:
    """Load multiple slots once. device='host'|'vram'. Never call inside t_matmul_block."""
    if device == "host":
        from livewire.exclusive_tu.matrix_arena import arena_load_block as _lb

        return _lb(mapping, copy=copy)
    if device == "vram":
        from livewire.exclusive_tu.matrix_arena_vram import arena_load_block_vram

        arena_load_block_vram(mapping)
        return None
    raise ValueError(f"device must be host|vram, got {device!r}")


def t_matmul_arena(
    *,
    m: int,
    n: int,
    k: int,
    a_slot: str = "A",
    b_slot: str = "B",
    out_slot: str = "C",
) -> np.ndarray:
    """Fire matmul on preloaded host arena slots (third space)."""
    _hot()
    from livewire.exclusive_tu.matrix_arena import cached_arena_gemm_slices

    A, B, C = cached_arena_gemm_slices(m, n, k, a_slot=a_slot, b_slot=b_slot, out_slot=out_slot)
    np.matmul(A, B, out=C)
    return C


def t_matmul_block(
    *,
    m: int,
    n: int,
    k: int,
    fires: int = 8,
    a_slot: str = "A",
    b_slot: str = "B",
    out_slot: str = "C",
    device: str = "host",
):
    """Load-once fire-N residency API. Never reloads A/B inside the loop."""
    _hot()
    nf = int(fires)
    if nf < 1:
        raise ValueError("fires must be >= 1")
    out = None
    if device == "host":
        for _ in range(nf):
            out = t_matmul_arena(m=m, n=n, k=k, a_slot=a_slot, b_slot=b_slot, out_slot=out_slot)
        return out
    if device == "vram":
        from livewire.exclusive_tu.matrix_arena_vram import vram_synchronize

        for _ in range(nf):
            out = t_matmul_vram_resident(m=m, n=n, k=k, sync=False)
        vram_synchronize()
        return out
    raise ValueError(f"device must be host|vram, got {device!r}")


def arena_arm_vram(max_m: int, max_n: int, max_k: int, *, dtype=np.float32):
    from livewire.exclusive_tu.matrix_arena_vram import arena_arm_vram as _arm

    return _arm(max_m, max_n, max_k, dtype=dtype)


def arena_load_vram(slot: str, host_src: Any, *, sync: bool = True) -> None:
    from livewire.exclusive_tu.matrix_arena_vram import host_vram_arena

    va = host_vram_arena()
    if va is None:
        raise RuntimeError("arena_arm_vram required before arena_load_vram")
    va.load_host(slot, host_src, sync=sync)


def vram_backend_probe(*, force: bool = False) -> dict:
    from livewire.exclusive_tu.matrix_arena_vram import vram_backend_probe as _probe

    return _probe(force=force)


def compiled_backend_probe(*, force: bool = False) -> dict:
    from livewire.exclusive_tu.compiled_gemm import compiled_backend_probe as _probe

    return _probe(force=force)


def t_matmul_compiled_f32(a: Any, b: Any, *, out: Optional[np.ndarray] = None) -> np.ndarray:
    """Opt-in host compiled/f32 path — not PRODUCT_MATMUL."""
    _hot()
    from livewire.exclusive_tu.compiled_gemm import compiled_matmul_f32

    return compiled_matmul_f32(a, b, out=out)


def t_matmul_vram_resident(*, m: int, n: int, k: int, sync: bool = True):
    from livewire.exclusive_tu.compiled_gemm import compiled_backend_probe, compiled_matmul_vram_resident
    from livewire.exclusive_tu.matrix_arena_vram import host_vram_arena

    va = host_vram_arena()
    if va is None:
        raise RuntimeError("arena_arm_vram required")
    probe = compiled_backend_probe()
    if probe.get("ok"):
        out = compiled_matmul_vram_resident(va, m, n, k, sync=sync)
    else:
        out = va.matmul_resident(m, n, k, sync=sync)
    return out


def t_matmul_large(*, m: int, n: int, k: int, sync: bool = True, device: str = "vram"):
    """Large resident atom. Requires arena already armed/loaded. Never xfer_each."""
    _hot()
    if device == "vram":
        return t_matmul_vram_resident(m=m, n=n, k=k, sync=sync)
    if device == "host":
        return t_matmul_arena(m=m, n=n, k=k)
    raise ValueError(f"device must be host|vram, got {device!r}")


def vram_stream_arm(n_streams: int = 2) -> list:
    from livewire.exclusive_tu.matrix_arena_vram import vram_stream_arm as _arm

    return _arm(n_streams)


def t_matmul_pipeline_promote_fire(
    pairs: list,
    *,
    m: int,
    n: int,
    k: int,
) -> Any:
    """Overlap H2D of next pair with GEMM of current (tier-2 streams). Final sync before return.

    pairs: list of (A_host, B_host). Does not change fair/block admit semantics.
    """
    from livewire.exclusive_tu.matrix_arena_vram import host_vram_arena, vram_synchronize

    va = host_vram_arena()
    if va is None:
        raise RuntimeError("arena_arm_vram required")
    if not va.streams:
        va.arm_streams(2)
    out = None
    n_pairs = len(pairs)
    for i, (ha, hb) in enumerate(pairs):
        load_s = i % 2
        compute_s = (i + 1) % 2
        va.load_host("A", ha, sync=False, stream_idx=load_s)
        va.load_host("B", hb, sync=False, stream_idx=load_s)
        # compute waits for this load's event
        out = va.matmul_resident(
            m, n, k, sync=False, stream_idx=compute_s, wait_event_idx=load_s
        )
        if i + 1 < n_pairs:
            # allow next iteration to overlap; no full device sync yet
            pass
    vram_synchronize()
    return out


def t_matmul_vram_xfer_each(a: Any, b: Any) -> np.ndarray:
    """Anti-pattern row only — H2D each call."""
    from livewire.exclusive_tu.matrix_arena_vram import host_vram_arena

    va = host_vram_arena()
    if va is None:
        raise RuntimeError("arena_arm_vram required")
    return va.matmul_xfer_each(a, b)


def grid_memory_start(
    max_m: int = 2048,
    max_n: int = 2048,
    max_k: int = 2048,
    *,
    tm: int = 32,
    tn: int = 32,
    tk: int = 32,
    dtype=np.float32,
):
    """Allocate dedicated tile-grid RAM once (separate from Matrix Arena)."""
    from livewire.exclusive_tu.tile_grid_memory import grid_memory_start as _start

    return _start(max_m, max_n, max_k, tm=tm, tn=tn, tk=tk, dtype=dtype)


def grid_ingest(a: Any, b: Any, *, m: int, n: int, k: int) -> None:
    from livewire.exclusive_tu.tile_grid_memory import grid_ingest as _ingest

    return _ingest(a, b, m=m, n=n, k=k)


def t_matmul_grid_epoch(
    a: Any,
    b: Any,
    *,
    tm: Optional[int] = None,
    tn: Optional[int] = None,
    tk: Optional[int] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Neuron-grid tiled matmul on dedicated RAM (mechanism)."""
    _hot()
    from livewire.exclusive_tu.tile_grid_memory import t_matmul_grid_epoch as _epoch

    return _epoch(a, b, tm=tm, tn=tn, tk=tk, out=out)


def t_matmul_tiled(
    a: Any,
    b: Any,
    *,
    tm: Optional[int] = None,
    tn: Optional[int] = None,
    tk: Optional[int] = None,
    out: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Tiled matmul — taken over by neuron grid (old panel loop removed)."""
    return t_matmul_grid_epoch(a, b, tm=tm, tn=tn, tk=tk, out=out)


# Back-compat alias (non-product name; prefer t_matmul_tiled)
def t_matmul_tile(a: Any, b: Any, *, tm: Optional[int] = None, tn: Optional[int] = None, tk: Optional[int] = None, out: Optional[np.ndarray] = None) -> np.ndarray:
    return t_matmul_tiled(a, b, tm=tm, tn=tn, tk=tk, out=out)


def t_promote_then_mul(src_a: Any, src_b: Any) -> np.ndarray:
    la = t_promote_inram(src_a, slot="a")
    lb = t_promote_inram(src_b, slot="b")
    return t_mul(la, lb)