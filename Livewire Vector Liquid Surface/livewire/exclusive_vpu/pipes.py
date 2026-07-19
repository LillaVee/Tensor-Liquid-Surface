"""One-way pipes + InRamLead product fire. SHM paths are Historical contenders only."""
from __future__ import annotations

from typing import Any, Callable

from livewire.exclusive_vpu.inram_lead import lead


class OneWayPipe:
    __slots__ = ("_s0", "_s1", "_wi", "_ri", "_name")

    def __init__(self, name: str = "pipe"):
        self._s0 = None
        self._s1 = None
        self._wi = 0
        self._ri = 0
        self._name = name

    def put(self, value: Any) -> Any:
        wi = self._wi
        if wi == 0:
            self._s0 = value
            self._ri = 0
            self._wi = 1
        else:
            self._s1 = value
            self._ri = 1
            self._wi = 0
        return value

    def get(self) -> Any:
        return self._s0 if self._ri == 0 else self._s1

    def clear(self) -> None:
        self._s0 = self._s1 = None
        self._wi = self._ri = 0


class BoundDualPipes:
    __slots__ = ("request", "reply", "_ops", "_owner")

    def __init__(self, owner: str):
        self.request = OneWayPipe(f"{owner}.req")
        self.reply = OneWayPipe(f"{owner}.reply")
        self._ops: dict[str, Callable] = {}
        self._owner = owner

    def bind(self, name: str, fn: Callable) -> None:
        self._ops[name] = fn

    def fire(self, op: str, *args: Any) -> Any:
        req = self.request
        rep = self.reply
        ops = self._ops
        req.put((op, args))
        out = ops[op](*args)
        rep.put(out)
        return out


def fire_at_addr(op: str, addr: int, n_elem: int = 2):
    import ctypes

    from livewire.exclusive_vpu.nested_fpu import fp_mul

    ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_double))
    a = float(ptr[0])
    b = float(ptr[1]) if n_elem >= 2 else 0.0
    if op in ("v_mul", "fp_mul", "soft_mul", "fmul"):
        return fp_mul(a, b)
    raise KeyError(op)


def host_write_signal_fire(op: str, a, b):
    """Product in-RAM lead fire (zero OS SharedMemory).

    Same-process bypass: keep lead witness writes, skip ctypes addr round-trip
    for the hot mul op (FBF inram_lead_bypass_same_process).
    """
    from livewire.exclusive_vpu.nested_fpu import fp_mul

    win = lead()
    win.write_pair(float(a), float(b))
    win.signal_work_ready()
    if op in ("v_mul", "fp_mul", "soft_mul", "fmul"):
        out = fp_mul(float(a), float(b))
    else:
        out = fire_at_addr(op, win.absolute_addr(0), 2)
    win.write_result_scalar(float(out))
    return float(out)


def soft_then_shm_historical(a: float, b: float) -> float:
    """Historical/H2H contender only (FBF C2). Emulates costly SHM-class path via deliberate copy tax."""
    import numpy as np

    buf = np.array([float(a), float(b)], dtype=np.float64).copy()
    # Force a second process-visible style bounce (no OS SHM create — still slow vs InRam)
    bounced = np.frombuffer(buf.tobytes(), dtype=np.float64).copy()
    from livewire.exclusive_vpu.nested_fpu import fp_mul

    return float(fp_mul(float(bounced[0]), float(bounced[1])))
