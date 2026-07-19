"""Tensor attractor: bind deterministic matmul size-law atoms once at compile."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

from livewire.exclusive_tu import soft_tensor as st
from livewire.exclusive_tu.interface import SIZE_CLASS_LARGE_RESIDENT

PRODUCT_CHAIN_MODE = "attractor"
ATTRACTOR_BIAS = "tensor_first"
NEURON_LAYER: list = []
_TAPE_BY_STEPS_ID: dict[int, Callable] = {}
_TAPE_CACHE_ANCHOR: dict[int, list] = {}
_MATMUL_METHODS = ("t_matmul", "t_matmul_large", "t_matmul_auto")
_RESIDENCY_WITNESSES = ("arena_arm_vram", "arena_load_vram")


def arm_vertical_stack() -> None:
    st.bind_fast_path()


def _dispatch(step: dict) -> Any:
    m = step.get("method")
    if m == "t_mul":
        return st.t_mul(step["a"], step["b"])
    if m == "t_add":
        return st.t_add(step["a"], step["b"])
    if m == "t_fma":
        return st.t_fma(step["a"], step["b"], step["c"])
    if m == "t_matmul":
        return st.t_matmul(step["a"], step["b"], out=step.get("out"))
    if m == "t_matmul_large":
        return st.t_matmul_large(
            m=step["m"], n=step["n"], k=step["k"],
            sync=step.get("sync", True), device=step.get("device", "vram"),
        )
    if m == "arena_arm_vram":
        return st.arena_arm_vram(step["m"], step["n"], step["k"], dtype=step.get("dtype", None) or np.float32)
    if m == "arena_load_vram":
        return st.arena_load_vram(step["slot"], step["host_src"], sync=step.get("sync", True))
    if m == "arena_load_block":
        return st.arena_load_block(
            step["mapping"], device=step.get("device", "host"), copy=step.get("copy", True)
        )
    if m == "t_matmul_arena":
        return st.t_matmul_arena(
            m=step["m"], n=step["n"], k=step["k"],
            a_slot=step.get("a_slot", "A"), b_slot=step.get("b_slot", "B"),
            out_slot=step.get("out_slot", "C"),
        )
    if m == "t_matmul_block":
        return st.t_matmul_block(
            m=step["m"], n=step["n"], k=step["k"], fires=step.get("fires", 8),
            a_slot=step.get("a_slot", "A"), b_slot=step.get("b_slot", "B"),
            out_slot=step.get("out_slot", "C"), device=step.get("device", "host"),
        )
    if m in ("t_matmul_tiled", "t_matmul_tile", "t_matmul_grid_epoch", "grid_epoch_fire"):
        return st.t_matmul_grid_epoch(
            step["a"], step["b"], tm=step.get("tm"), tn=step.get("tn"),
            tk=step.get("tk"), out=step.get("out"),
        )
    if m == "grid_memory_start":
        return st.grid_memory_start(
            step.get("max_m", 256), step.get("max_n", 256), step.get("max_k", 256),
            tm=step.get("tm", 32), tn=step.get("tn", 32), tk=step.get("tk", 32),
            dtype=step.get("dtype", None) or np.float64,
        )
    if m == "grid_ingest":
        return st.grid_ingest(step["a"], step["b"], m=step["m"], n=step["n"], k=step["k"])
    if m == "t_batch_mul":
        return st.t_batch_mul(step["a"], step["b"])
    if m == "t_matmul_pipeline_promote_fire":
        return st.t_matmul_pipeline_promote_fire(step["pairs"], m=step["m"], n=step["n"], k=step["k"])
    raise KeyError(m)


def _has_residency_witness(steps: list) -> bool:
    return any(
        step.get("method") in _RESIDENCY_WITNESSES
        or (step.get("method") == "arena_load_block" and step.get("device") == "vram")
        for step in steps
    )


def _matmul_dims(step: dict) -> tuple[int, int, int]:
    if all(name in step for name in ("m", "n", "k")):
        return int(step["m"]), int(step["n"]), int(step["k"])
    a, b = step["a"], step["b"]
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError("shape mismatch")
    return int(m), int(n), int(k)


def compile_attract(steps: list) -> Callable:
    sid = id(steps)
    if sid in _TAPE_BY_STEPS_ID:
        return _TAPE_BY_STEPS_ID[sid]
    # Anchor steps so id(steps) cannot be recycled while cache lives.
    _TAPE_CACHE_ANCHOR[sid] = steps

    tape_residency = _has_residency_witness(steps)
    atoms: list[Callable[[], Any]] = []
    for step in steps:
        method = step.get("method")
        if method not in _MATMUL_METHODS:
            atoms.append(lambda step=step: _dispatch(step))
            continue
        m, n, k = _matmul_dims(step)
        residency = bool(step.get("residency") or step.get("resident") or method == "t_matmul_large" or tape_residency)
        cls = st.classify_matmul_size(m, n, k, residency=residency)
        if method == "t_matmul_large" and cls != SIZE_CLASS_LARGE_RESIDENT:
            raise RuntimeError("t_matmul_large requires LARGE_MIN_MNK+ and residency witness")
        if cls == SIZE_CLASS_LARGE_RESIDENT:
            atoms.append(lambda m=m, n=n, k=k, step=step: st.t_matmul_large(
                m=m, n=n, k=k, sync=step.get("sync", True), device=step.get("device", "vram")
            ))
        else:
            atoms.append(lambda step=step: st.t_matmul(step["a"], step["b"], out=step.get("out")))

    def tape():
        out = None
        for atom in atoms:
            out = atom()
        return out

    _TAPE_BY_STEPS_ID[sid] = tape
    return tape


def fire_tape(tape: Callable) -> Any:
    return tape()


def lean_fire(steps: list) -> Any:
    return fire_tape(compile_attract(steps))


def product_chain(steps: list) -> dict:
    try:
        return {"ok": True, "result": lean_fire(steps)}
    except Exception as e:  # noqa: BLE001 - H2H surface
        return {"ok": False, "error": str(e)}


def chain_pathfind(steps: list, *, collect_trail: bool = True) -> dict:
    NEURON_LAYER.clear()
    trail = []
    out = None
    for i, step in enumerate(steps):
        out = _dispatch(step)
        if collect_trail:
            hop = {"i": i, "method": step.get("method")}
            trail.append(hop)
            NEURON_LAYER.append(hop)
    return {"pathfind": True, "result": out, "trail": trail}
