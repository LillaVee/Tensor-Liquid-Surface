"""Local Attractor path (FBF C4) — compile_attract → fire_tape; Pathfinder explicit."""
from __future__ import annotations

from typing import Any, Callable, Dict, List

from livewire.exclusive_vpu import nested_alu as alu
from livewire.exclusive_vpu import nested_fpu as fpu
from livewire.exclusive_vpu import soft_vector as sv

VERTICAL_STACK: Dict[str, Callable] = {}
NEURON_LAYER: Dict[tuple, Any] = {}
PRODUCT_CHAIN_MODE = "attractor"

# Caller-held tape cache (claim A): avoid recompile when steps identity repeats
_TAPE_BY_STEPS_ID: Dict[int, list] = {}


def arm_vertical_stack(**kwargs) -> bool:
    force = bool(kwargs.get("force", False))
    if VERTICAL_STACK and not force:
        return True
    fpu.bind_fast_path()
    sv.bind_fast_path()
    VERTICAL_STACK.clear()
    _TAPE_BY_STEPS_ID.clear()
    VERTICAL_STACK.update(
        {
            "v_mul": sv.v_mul,
            "v_add": sv.v_add,
            "v_mul_vec": sv.v_mul_vec,
            "v_add_vec": sv.v_add_vec,
            "v_fma": sv.v_fma,
            "v_dot": sv.v_dot,
            "v_axpy": sv.v_axpy,
            "v_len2_soa": sv.v_len2_soa,
            "v_normalize_fast": sv.v_normalize_fast,
            "v_cross_soa": sv.v_cross_soa,
            "band": alu.band,
            "soft_then_band": sv.soft_then_band,
            "soft_float_3step": fpu.soft_float_3step,
            "arm_noop": alu.arm_noop,
        }
    )
    return True


def _is_out(val: Any) -> bool:
    """Hoisted — not redefined per tape step (claim A flatten)."""
    return isinstance(val, str) and val == "out"


def compile_attract(steps: List[dict]) -> list:
    """Resolve names once → callable tape (zero per-step string lookup)."""
    if not VERTICAL_STACK:
        arm_vertical_stack()
    tape = []
    for st in steps:
        name = st.get("method") or st.get("op")
        fn = VERTICAL_STACK[name]
        tape.append((fn, st))
    return tape


def fire_tape(tape: list, acc: Any = None) -> Any:
    out = acc
    for fn, st in tape:
        name = st.get("method") or st.get("op")
        if name in ("v_normalize_fast", "v_len2_soa"):
            out = fn(st["x"], st["y"], st["z"])
        elif name == "v_cross_soa":
            out = fn(st["ax"], st["ay"], st["az"], st["bx"], st["by"], st["bz"])
        elif name == "soft_then_band":
            out = fn(st["a"], st["b"], st["x"], st["y"])
        elif name == "v_fma":
            out = fn(st["a"], st["b"], st["c"])
        elif name == "v_axpy":
            out = fn(st["a"], st["x"], st["y"])
        elif name in ("band", "v_mul", "v_add", "v_dot", "v_mul_vec", "v_add_vec"):
            a = out if _is_out(st.get("a")) else st.get("a")
            b = out if _is_out(st.get("b")) else st.get("b")
            out = fn(a, b)
        elif name in ("soft_float_3step", "arm_noop"):
            out = fn()
        else:
            args = []
            for key in ("a", "b", "c", "x", "y", "z"):
                if key not in st:
                    continue
                val = st[key]
                args.append(out if _is_out(val) else val)
            out = fn(*args) if args else fn()
    return out


def chain_attract(steps: List[dict]) -> dict:
    # Flatten: reuse compiled tape when the same steps list object is re-fired
    sid = id(steps)
    tape = _TAPE_BY_STEPS_ID.get(sid)
    if tape is None:
        tape = compile_attract(steps)
        if len(_TAPE_BY_STEPS_ID) > 64:
            _TAPE_BY_STEPS_ID.clear()
        _TAPE_BY_STEPS_ID[sid] = tape
    result = fire_tape(tape)
    return {"ok": True, "result": result, "pathfind": False, "coalesced_by": "attraction"}


def product_chain(steps: List[dict]) -> dict:
    return chain_attract(steps)


def lean_fire(steps: List[dict]) -> Any:
    """Hot path: bare result, no dict wrap (caller-held / InRam benches)."""
    sid = id(steps)
    tape = _TAPE_BY_STEPS_ID.get(sid)
    if tape is None:
        tape = compile_attract(steps)
        if len(_TAPE_BY_STEPS_ID) > 64:
            _TAPE_BY_STEPS_ID.clear()
        _TAPE_BY_STEPS_ID[sid] = tape
    return fire_tape(tape)


def chain_pathfind(steps: List[dict], collect_trail: bool = True) -> dict:
    """Explicit Pathfinder — inspectable trail (not product default)."""
    arm_vertical_stack()
    trail = []
    out = None
    for i, st in enumerate(steps):
        name = st.get("method") or st.get("op")
        slot = (0, i)
        one = chain_attract([st])
        out = one["result"]
        if collect_trail:
            NEURON_LAYER[slot] = {"op": name, "out": out}
            trail.append(slot)
    return {"ok": True, "result": out, "pathfind": True, "path": "vertical_pathfind_neuron", "trail": trail}
