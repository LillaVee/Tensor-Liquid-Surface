"""Bin-Arith warm vertical + attractor pull (bitwise). Pathfind is explicit-only."""
from __future__ import annotations

try:
    from .device_unit import ensure_device_armed  # type: ignore
except Exception:  # noqa: BLE001
    def ensure_device_armed(*, force: bool = False):
        return {"armed": False, "backend": None}


import json
import os
import sys
import time
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from livewire.bin_arith_surface.bitwise import band, bor, bxor
from livewire.bin_arith_surface.config import (
    GRID_COLS,
    GRID_ROWS,
    LEASE_PEER,
    PRODUCT_CHAIN_MODE,
    SURFACE_NAME,
)

# region agent log
_DEBUG_LOG = Path(tempfile.gettempdir()) / "debug-surface.log"
_SESSION = "a53383"


def _dbg(message: str, *, hypothesisId: str = "BA1", **data: Any) -> None:
    # RAM default silent. Set LIVEWIRE_DISK_DEBUG=1 to simulate/debug on disk.
    if os.environ.get("LIVEWIRE_DISK_DEBUG", "").strip().lower() not in ("1", "true", "yes"):
        return
    try:
        row = {
            "sessionId": _SESSION,
            "runId": "bin-arith-vertical",
            "hypothesisId": hypothesisId,
            "timestamp": int(time.time() * 1000),
            "location": "bin_arith_surface/vertical_fire.py",
            "message": message,
            "data": data,
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass


# endregion

DEFAULT_FIRE_MODE = "vertical"
ATTRACTOR_ROOT_ID = f"compile_attractor::{SURFACE_NAME}"
NEURON_LAYER: Dict[Tuple[int, int], Any] = {}
OPERATOR_CACHE: Dict[str, Dict[str, Any]] = {}
_LEASE_STATE: Dict[str, Any] = {
    "warmed": False,
    "lease_id": None,
    "dump_ms": None,
    "read_ms": None,
    "payload_bytes": None,
    "error": None,
}

# Lifetime warm: after first successful RAM hydrate, ensure_operators_warm is a no-op forever
# (until force=True). Hot path must not disk-log or pause on every hit.
_LIFETIME_OPERATORS_WARM: bool = False
_LIFETIME_WARM_HITS: int = 0

WRITE_CHUNK = 256 * 1024  # match ternary Arith
# Soft / binary gate maps used by warm_vertical_apply
_BIT_OPS = {
    "band": band,
    "bor": bor,
    "bxor": bxor,
}

# Default atom slots (same shape as Arith soft ops: 3 immutable slots)
_BIT_SLOTS = {
    "band": ((0, 0), (0, 1), (0, 2)),
    "bor": ((1, 0), (1, 1), (1, 2)),
    "bxor": ((2, 0), (2, 1), (2, 2)),
}
VERTICAL_STACK: List[Dict[str, Any]] = []
_STACK_INDEX: Dict[str, int] = {}
_STACK_NEURONS: Dict[str, Any] = {"in_a": None, "in_b": None, "out": None, "acc": None}
_ATTRACT_FOCUS = 0
_ATTRACT_COUNT = 0
_COALESCED = False
_CHAIN_LOG_COUNT = 0
_PATHFIND_LOG_COUNT = 0


def _central_on_path() -> None:
    root = Path(__file__).resolve().parents[3] / "Livewire Central Liquid Surface"
    s = str(root)
    if s not in sys.path:
        sys.path.insert(0, s)


def _import_region_lease():
    """Same Memory ingress as ternary Arith."""
    _central_on_path()
    mem = Path(__file__).resolve().parents[4] / "Livewire Memory Liquid Surface"  # optional peer; may be absent
    if str(mem) not in sys.path:
        sys.path.insert(0, str(mem))
    from livewire_memory import region_lease  # type: ignore

    return region_lease


def build_operator_doc() -> Dict[str, Any]:
    """Operator lease doc ? bitwise methods only (Bin-Arith logic difference)."""
    operators: Dict[str, Any] = {}
    for method, slots in _BIT_SLOTS.items():
        operators[method] = {
            "op": method,
            "slots": [{"r": int(r), "c": int(c)} for r, c in slots],
            "immutable": True,
            "surface": SURFACE_NAME,
            "radix": "binary",
        }
    return {
        "schema": "bin-arith-operator-lease/v1",
        "surface": "memory",
        "consumer": LEASE_PEER,
        "radix": "binary",
        "operators": operators,
    }


def _cache_from_doc(doc: Mapping[str, Any]) -> None:
    operators = doc.get("operators") or {}
    OPERATOR_CACHE.clear()
    for method, spec in operators.items():
        OPERATOR_CACHE[str(method)] = dict(spec)


def _cache_from_bit_slots() -> None:
    _cache_from_doc(build_operator_doc())


def dump_operators_to_lease() -> Dict[str, Any]:
    """Cold dump into pinned operator RAM surface; seeds _DUMP_DOC_RAM (no warm hex READ)."""
    from .operator_ram import dump_operator_doc_to_lease, ensure_operator_ram_surface

    ensure_operator_ram_surface()
    return dump_operator_doc_to_lease(build_operator_doc())


def read_operators_from_lease(
    lease_id: str, *, payload_bytes: Optional[int] = None
) -> Dict[str, Any]:
    """Warm: prefer process-RAM dump doc; hex READ is cold recovery only."""
    from .operator_ram import read_operator_doc_from_lease

    return read_operator_doc_from_lease(lease_id, payload_bytes=payload_bytes)


def ensure_operators_warm(*, force: bool = False, radix: str = "binary") -> Dict[str, Any]:
    """Warm operators once into lifetime RAM; later calls are free reuse (no disk, no pause)."""
    global _LIFETIME_OPERATORS_WARM, _LIFETIME_WARM_HITS

    if str(radix).lower() not in {"binary", "bin", "bitwise"}:
        return {
            "ok": False,
            "error": "bin_arith_requires_binary_radix",
            "radix": radix,
            "surface": SURFACE_NAME,
        }

    # --- LIFETIME HIT: reuse forever (no disk log, no pause) ---
    if _LIFETIME_OPERATORS_WARM and OPERATOR_CACHE and not force:
        _LIFETIME_WARM_HITS += 1
        return {
            "ok": True,
            "already_warm": True,
            "source": "lifetime_ram",
            "from_ram": True,
            "pour_ms": 0.0,
            "lease_collapse_ms": 0.0,
            "wrapper_ms": 0.0,
            "disk_pour_skipped": True,
            "dump_digest": None,
            "lifetime_hits": _LIFETIME_WARM_HITS,
            "peer": LEASE_PEER,
            **{k: _LEASE_STATE.get(k) for k in ("lease_id", "dump_ms", "read_ms", "payload_bytes")},
        }

    from .operator_ram import (
        cached_dump_digest,
        dump_operator_doc_to_lease,
        ensure_operator_ram_surface,
        get_last_lease_witness,
        pause_optimize,
        read_operator_doc_from_lease,
    )

    t_wrap = time.perf_counter()
    pour_ms = 0.0
    lease_collapse_ms = 0.0

    use_lease = os.environ.get(
        "BIN_ARITH_OPERATOR_LEASE",
        os.environ.get("ARITH_OPERATOR_LEASE", "1"),
    ).strip() not in ("0", "false", "False")

    pause_optimize(reason="ensure_operators_warm_cold", persist_disk=False)
    if use_lease:
        try:
            ensure_operator_ram_surface()
            lw = get_last_lease_witness()
            if lw and lw.get("lease_id") and not force and _LEASE_STATE.get("warmed"):
                loaded = read_operator_doc_from_lease(str(lw["lease_id"]))
                if loaded.get("ok"):
                    _cache_from_doc(loaded["doc"])
                    _LEASE_STATE.update(
                        {
                            "warmed": True,
                            "lease_id": lw.get("lease_id"),
                            "read_ms": loaded.get("read_ms"),
                            "payload_bytes": lw.get("payload_bytes"),
                            "error": None,
                        }
                    )
                    _LIFETIME_OPERATORS_WARM = True
                    # #region agent log
                    try:
                        _dbg(
                            "lifetime_warm_armed",
                            hypothesisId="LW1",
                            lease_id=lw.get("lease_id"),
                            from_ram=bool(loaded.get("from_ram")),
                            pour_ms=0.0,
                        )
                    except Exception:
                        pass
                    # #endregion
                    return {
                        "ok": True,
                        "source": "lease",
                        "from_ram": bool(loaded.get("from_ram")),
                        "pour_ms": 0.0,
                        "disk_pour_skipped": True,
                        "dump_digest": loaded.get("dump_digest") or cached_dump_digest(),
                        "peer": LEASE_PEER,
                        **_LEASE_STATE,
                    }

            t_pour = time.perf_counter()
            doc = build_operator_doc()
            pour_ms = round((time.perf_counter() - t_pour) * 1000.0, 3)
            t_lease = time.perf_counter()
            dump = dump_operator_doc_to_lease(doc)
            if dump.get("ok"):
                loaded = read_operator_doc_from_lease(
                    str(dump["lease_id"]), payload_bytes=int(dump["payload_bytes"])
                )
                lease_collapse_ms = round((time.perf_counter() - t_lease) * 1000.0, 3)
                if loaded.get("ok"):
                    _cache_from_doc(loaded["doc"])
                    _LEASE_STATE.update(
                        {
                            "warmed": True,
                            "lease_id": dump.get("lease_id"),
                            "dump_ms": dump.get("dump_ms"),
                            "read_ms": loaded.get("read_ms"),
                            "payload_bytes": dump.get("payload_bytes"),
                            "error": None,
                        }
                    )
                    _LIFETIME_OPERATORS_WARM = True
                    wrapper_ms = round((time.perf_counter() - t_wrap) * 1000.0, 3)
                    # #region agent log
                    try:
                        _dbg(
                            "lifetime_warm_cold_dump",
                            hypothesisId="LW1",
                            lease_id=dump.get("lease_id"),
                            pour_ms=pour_ms,
                            lease_collapse_ms=lease_collapse_ms,
                            wrapper_ms=wrapper_ms,
                            from_ram=bool(loaded.get("from_ram")),
                            force=force,
                        )
                    except Exception:
                        pass
                    # #endregion
                    return {
                        "ok": True,
                        "source": "lease",
                        "from_ram": bool(loaded.get("from_ram")),
                        "pour_ms": pour_ms,
                        "lease_collapse_ms": lease_collapse_ms,
                        "wrapper_ms": wrapper_ms,
                        "disk_pour_skipped": True,
                        "dump_digest": dump.get("dump_digest"),
                        "peer": LEASE_PEER,
                        **_LEASE_STATE,
                    }
            _LEASE_STATE["error"] = {"dump": dump}
        except Exception as exc:  # noqa: BLE001
            _LEASE_STATE["error"] = str(exc)

    _cache_from_bit_slots()
    _LEASE_STATE.update({"warmed": True, "error": _LEASE_STATE.get("error")})
    _LIFETIME_OPERATORS_WARM = True
    wrapper_ms = round((time.perf_counter() - t_wrap) * 1000.0, 3)
    return {
        "ok": True,
        "source": "method_atoms",
        "from_ram": False,
        "pour_ms": pour_ms,
        "wrapper_ms": wrapper_ms,
        "peer": LEASE_PEER,
        **_LEASE_STATE,
    }


def arm_vertical_stack(methods: Optional[Sequence[str]] = None, *, force: bool = False) -> Dict[str, Any]:
    # Always-on device unit (no-op when CuPy absent)
    try:
        ensure_device_armed()
    except Exception:
        pass
    global VERTICAL_STACK, _STACK_INDEX, _ATTRACT_FOCUS, _ATTRACT_COUNT, _COALESCED
    ensure_operators_warm(radix="binary")
    if VERTICAL_STACK and not force and methods is None:
        return {"ok": True, "already_armed": True, "depth": len(VERTICAL_STACK), "root_id": ATTRACTOR_ROOT_ID}
    want = list(methods) if methods else ["band", "bor", "bxor"]
    nodes: List[Dict[str, Any]] = []
    index: Dict[str, int] = {}
    for i, method in enumerate(want):
        if method not in _BIT_OPS:
            raise KeyError(f"bin_arith unknown method: {method}")
        fn = _BIT_OPS[method]
        spec = OPERATOR_CACHE.get(method) or {}
        slots = spec.get("slots") or [{"r": r, "c": c} for r, c in _BIT_SLOTS.get(method, ())]
        node = {
            "id": method,
            "method": method,
            "fn": fn,
            "slots": slots,
            "immutable": True,
            "affinity": float(i),
            "root_id": ATTRACTOR_ROOT_ID,
            "index": i,
            "attracted": True,
        }
        nodes.append(node)
        index[method] = i
    VERTICAL_STACK = nodes
    _STACK_INDEX = index
    _ATTRACT_FOCUS = 0
    _ATTRACT_COUNT = 0
    _COALESCED = True
    _dbg("attractor_armed", hypothesisId="BA1", methods=want, root_id=ATTRACTOR_ROOT_ID, product_chain=PRODUCT_CHAIN_MODE)
    return {"ok": True, "depth": len(nodes), "methods": want, "root_id": ATTRACTOR_ROOT_ID, "coalesced_by": "attraction"}


def _program_instructions(steps, *, label: str) -> List[Dict[str, Any]]:
    if not VERTICAL_STACK:
        arm_vertical_stack()
    atoms: List[Dict[str, Any]] = []
    for i, step in enumerate(steps):
        if isinstance(step, Mapping):
            method = str(step.get("method") or step.get("op"))
            a = step.get("a")
            b = step.get("b")
        else:
            method = str(step[0])
            a = step[1] if len(step) > 1 else None
            b = step[2] if len(step) > 2 else None
        if method not in _STACK_INDEX:
            raise KeyError(f"{label} unknown method: {method}")
        node = VERTICAL_STACK[_STACK_INDEX[method]]
        atoms.append(
            {
                "id": f"{method}#{i}",
                "method": method,
                "fn": node["fn"],
                "a": a,
                "b": b,
                "affinity": float(node.get("affinity") or 0.0),
                "slots": node.get("slots") or [],
                "slot_index": int(node["index"]),
            }
        )
    return atoms


def compile_attract(steps) -> tuple:
    """Compile dict/tuple steps once into a flat tape: (fn, a_is_acc, a, b_is_acc, b)."""
    if not VERTICAL_STACK:
        arm_vertical_stack()
    tape = []
    fns = _BIT_OPS
    for step in steps:
        if isinstance(step, Mapping):
            method = str(step.get("method") or step.get("op"))
            a = step.get("a")
            b = step.get("b")
        else:
            method = str(step[0])
            a = step[1] if len(step) > 1 else None
            b = step[2] if len(step) > 2 else None
        fn = fns.get(method)
        if fn is None:
            raise KeyError(f"compile_attract unknown method: {method}")
        tape.append((fn, a == "out", a, b == "out", b))
    return tuple(tape)


def fire_tape(tape, *, collect_trail: bool = False, host: bool = True):
    _ = host  # API parity for device backends ? True => host scalar at boundary
    """Execute a compiled tape. No string lookup, no status dict."""
    acc = None
    results: List[Any] = []
    coerce = int
    for fn, a_is_acc, a_lit, b_is_acc, b_lit in tape:
        in_a = acc if a_is_acc else a_lit
        in_b = acc if b_is_acc else b_lit
        acc = coerce(fn(in_a, in_b))
        if collect_trail:
            results.append(acc)
    if collect_trail:
        return acc, results
    return acc


def chain_attract(
    steps,
    *,
    collect_trail: bool = False,
    rich: bool = False,
    tape=None,
) -> Dict[str, Any]:
    """Product path ? compile (or reuse tape) then fire; skinny return by default."""
    global _CHAIN_LOG_COUNT, _ATTRACT_FOCUS, _ATTRACT_COUNT, _COALESCED
    if not VERTICAL_STACK:
        arm_vertical_stack()
    _ATTRACT_COUNT += 1
    _ATTRACT_FOCUS = 0
    _COALESCED = True
    compiled = tape if tape is not None else compile_attract(steps)
    if collect_trail:
        acc, results = fire_tape(compiled, collect_trail=True)
    else:
        acc = fire_tape(compiled, collect_trail=False)
        results = []
    ms = None  # product path: no wall-clock timing
    _CHAIN_LOG_COUNT += 1
    if _CHAIN_LOG_COUNT <= 3 or (_CHAIN_LOG_COUNT % 1000) == 0:
        _dbg(
            "chain_attract_pull",
            hypothesisId="LEAN2",
            pathfind=False,
            ms=ms,
            result=acc,
            n=_CHAIN_LOG_COUNT,
            lean=True,
            rich=rich,
        )
    if rich or collect_trail:
        return {
            "path": "vertical_attractor_pull",
            "model": "attractor_pull_expression",
            "ok": True,
            "result": acc,
            "results": results,
            "ms": ms,
            "pathfind": False,
            "ownership": False,
            "radix": "binary",
            "root_id": ATTRACTOR_ROOT_ID,
            "coalesced_by": "attraction",
            "jump": False,
            "lean": True,
        }
    return {"ok": True, "result": acc, "ms": ms, "lean": True}


def _is_compiled_tape(obj) -> bool:
    return (
        isinstance(obj, tuple)
        and bool(obj)
        and isinstance(obj[0], tuple)
        and len(obj[0]) == 5
        and callable(obj[0][0])
    )


def batch_attract(programs, *, collect_trail: bool = False) -> List[Any]:
    """Fire many programs in one call; returns list of result scalars (or trails)."""
    if not VERTICAL_STACK:
        arm_vertical_stack()
    out: List[Any] = []
    for steps in programs:
        tape = steps if _is_compiled_tape(steps) else compile_attract(steps)
        out.append(fire_tape(tape, collect_trail=collect_trail))
    return out






def chain_pathfind(steps, *, collect_trail: bool = False) -> Dict[str, Any]:
    """Explicit pathfind API only ? not selected by a runtime check."""
    global _PATHFIND_LOG_COUNT, _ATTRACT_FOCUS, _ATTRACT_COUNT
    t0 = time.perf_counter()
    atoms = _program_instructions(steps, label="chain_pathfind")
    results: List[int] = []
    prev: int | None = None
    for atom in atoms:
        in_a = prev if atom["a"] == "out" else atom["a"]
        in_b = prev if atom["b"] == "out" else atom["b"]
        val = int(atom["fn"](int(in_a), int(in_b)))
        prev = val
        results.append(val)
        slots = atom.get("slots") or []
        if slots:
            first = slots[0]
            r, c = int(first["r"]), int(first["c"])
            NEURON_LAYER[(r, c)] = {"role": "activation", "op": atom["method"], "out": val, "pathfind": True}
    ms = round((time.perf_counter() - t0) * 1000.0, 6)
    _PATHFIND_LOG_COUNT += 1
    if _PATHFIND_LOG_COUNT <= 3 or (_PATHFIND_LOG_COUNT % 1000) == 0:
        _dbg("chain_pathfind_neuron", hypothesisId="M2", pathfind=True, ms=ms, result=results[-1] if results else None)
    return {
        "path": "vertical_pathfind_neuron",
        "model": "pathfind_neuron_hop",
        "ok": True,
        "results": results,
        "result": results[-1] if results else None,
        "ms": ms,
        "pathfind": True,
        "ownership": False,
        "coalesced_by": None,
        "radix": "binary",
    }


# Static product bind ? no per-call branch.
assert PRODUCT_CHAIN_MODE == "attractor"
product_chain = chain_attract


def warm_vertical_apply(method: str, a: int, b: int, *, rounds: int = 1) -> Dict[str, Any]:
    if not VERTICAL_STACK or method not in _STACK_INDEX:
        arm_vertical_stack()
    t0 = time.perf_counter()
    fn = VERTICAL_STACK[_STACK_INDEX[method]]["fn"]
    out_val = None
    for _ in range(max(1, int(rounds))):
        out_val = int(fn(int(a), int(b)))
    ms = round((time.perf_counter() - t0) * 1000.0, 6)
    return {"path": "vertical_attractor", "method": method, "result": out_val, "ms": ms, "radix": "binary"}


__all__ = [
    "batch_attract",
    "fire_tape",
    "compile_attract",
    "bxor",
    "bor",
    "band",
    "ATTRACTOR_ROOT_ID",
    "DEFAULT_FIRE_MODE",
    "NEURON_LAYER",
    "VERTICAL_STACK",
    "arm_vertical_stack",
    "chain_attract",
    "chain_pathfind",
    "ensure_operators_warm",
    "product_chain",
    "warm_vertical_apply",
]


def release_operators_lease(lease_id: str) -> Dict[str, Any]:
    from .operator_ram import release_operator_lease
    return release_operator_lease(lease_id)
