"""Resident GPU memory BUCKETS — common cases where holding the working set on the boot slab wins.

Each bucket builds a `ResidentPipeline` (weights resident, interiors never cross PCIe, reestablish
if the device map is lost). Apply when the workload is a *chain* (or decode loop with fixed weights),
not a one-shot host-in/host-out matmul.

Buckets
-------
llm_ffn      — transformer FFN: X @ W_up @ W_down (repeated). Transfer-bound ups (e.g. 1024x1024x256).
llm_stack    — stacked linear projections (Q/K/V/O-style or multi-layer MLP as a weight list).
gfx_patch    — 2D / vision: patch or feature-map tokens through linear remix chains (same GEMM form).
generic      — any matmul chain; used when classify() does not match a named bucket.

Toggle: honor tile_grid_memory.enable_relief_pipeline (via build path). Our CUDA only — no cupy/torch.
"""
from __future__ import annotations

from typing import Any, Iterable, Optional, Sequence

import numpy as np

from . import matrix_arena_vram as _vram

# Arithmetic intensity below this ⇒ interiors are transfer-taxed as one-shots (learned ~110 on this host;
# buckets still apply for any multi-op chain — intensity is advisory for classify()).
_TRANSFER_BOUND_INTEN = 120.0

BUCKET_IDS = ("llm_ffn", "llm_stack", "gfx_patch", "generic")


def intensity(m: int, n: int, k: int) -> float:
    xfer = (m * k + k * n + m * n) * 4.0
    return (2.0 * m * n * k) / xfer if xfer > 0 else 0.0


def _as_weights(weights: Sequence[Any]) -> list[np.ndarray]:
    out = [np.ascontiguousarray(w, dtype=np.float32) for w in weights]
    if not out:
        raise ValueError("bucket needs at least one weight")
    return out


def classify(input_shape, weights: Sequence[Any]) -> str:
    """Pick a bucket id from shapes (heuristic; callers may force a bucket)."""
    ws = _as_weights(weights)
    m, k0 = int(input_shape[0]), int(input_shape[1])
    # FFN up/down pairs: (H,F) then (F,H), possibly repeated
    if len(ws) >= 2 and len(ws) % 2 == 0:
        ok = True
        h = k0
        for i in range(0, len(ws), 2):
            up, dn = ws[i], ws[i + 1]
            if up.shape[0] != h or dn.shape[1] != h or up.shape[1] != dn.shape[0]:
                ok = False
                break
            if up.shape[1] < up.shape[0]:  # FFN usually expands
                ok = False
                break
        if ok:
            return "llm_ffn"
    # gfx_patch: many spatial tokens × small channel dim (2D feature/color remix chains)
    if m >= 256 and k0 <= 128 and len(ws) >= 2:
        return "gfx_patch"
    # llm_stack: projection / MLP stacks with larger hidden width
    if len(ws) >= 2:
        return "llm_stack"
    return "generic"


def build_ffn(input_shape, ups, downs, *, arena_mb: Optional[int] = None) -> _vram.ResidentPipeline:
    """llm_ffn: zip ups/downs into W_up, W_down, …"""
    ups = _as_weights(ups)
    downs = _as_weights(downs)
    if len(ups) != len(downs):
        raise ValueError("llm_ffn: ups/downs length mismatch")
    weights: list[np.ndarray] = []
    for u, d in zip(ups, downs):
        weights.append(u)
        weights.append(d)
    return _vram.build_relief_pipeline(input_shape, weights, arena_mb=arena_mb)


def build_stack(input_shape, weights, *, arena_mb: Optional[int] = None) -> _vram.ResidentPipeline:
    """llm_stack / generic: X @ W0 @ W1 @ …"""
    return _vram.build_relief_pipeline(input_shape, _as_weights(weights), arena_mb=arena_mb)


def build_gfx_patch(input_shape, weights, *, arena_mb: Optional[int] = None) -> _vram.ResidentPipeline:
    """gfx_patch: patch/feature tokens through linear remix chain (held resident)."""
    return _vram.build_relief_pipeline(input_shape, _as_weights(weights), arena_mb=arena_mb)


def apply_bucket(
    bucket: str,
    input_shape,
    *,
    weights: Optional[Sequence[Any]] = None,
    ups: Optional[Sequence[Any]] = None,
    downs: Optional[Sequence[Any]] = None,
    arena_mb: Optional[int] = None,
) -> _vram.ResidentPipeline:
    """Build the held-resident pipeline for a named bucket."""
    b = (bucket or "generic").lower()
    if b == "llm_ffn":
        if ups is None or downs is None:
            raise ValueError("llm_ffn requires ups= and downs=")
        return build_ffn(input_shape, ups, downs, arena_mb=arena_mb)
    if b in ("llm_stack", "generic", "gfx_patch"):
        if weights is None:
            raise ValueError(f"{b} requires weights=")
        if b == "gfx_patch":
            return build_gfx_patch(input_shape, weights, arena_mb=arena_mb)
        return build_stack(input_shape, weights, arena_mb=arena_mb)
    raise ValueError(f"unknown bucket {bucket!r}; known={BUCKET_IDS}")


def apply_auto(input_shape, weights, *, arena_mb: Optional[int] = None) -> tuple[str, _vram.ResidentPipeline]:
    """Classify then build. Returns (bucket_id, pipeline)."""
    bid = classify(input_shape, weights)
    if bid == "llm_ffn":
        ws = _as_weights(weights)
        ups = ws[0::2]
        downs = ws[1::2]
        return bid, apply_bucket("llm_ffn", input_shape, ups=ups, downs=downs, arena_mb=arena_mb)
    return bid, apply_bucket(bid, input_shape, weights=weights, arena_mb=arena_mb)


def bucket_helps(input_shape, weights: Sequence[Any]) -> dict:
    """Advisory: whether held-resident memory is likely to help (multi-op + any transfer-bound hop)."""
    ws = _as_weights(weights)
    m, k = int(input_shape[0]), int(input_shape[1])
    cols = k
    hops = []
    bound = False
    for w in ws:
        n = int(w.shape[1])
        kk = int(w.shape[0])
        inten = intensity(m, n, kk)
        hops.append({"shape": f"{m}x{n}x{kk}", "intensity": round(inten, 1)})
        if inten < _TRANSFER_BOUND_INTEN:
            bound = True
        cols = n
    return {
        "bucket": classify(input_shape, ws),
        "n_ops": len(ws),
        "helps": len(ws) >= 2,  # chain is the win condition; intensity flags *why*
        "has_transfer_bound_hop": bound,
        "hops": hops,
    }


def numpy_chain(x, weights: Iterable[Any]):
    cur = np.ascontiguousarray(x, dtype=np.float32)
    for w in weights:
        cur = cur @ np.ascontiguousarray(w, dtype=np.float32)
    return cur
