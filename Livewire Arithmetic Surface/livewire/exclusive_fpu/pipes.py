"""One-way ping-pong pipes ? no shared slot bubbles (S3 sharpened).

Each direction owns two slots. Producer always writes the idle slot, then flips.
Consumer always reads the last-committed slot. Producer never waits on consumer
for the *next* write (opposite of a single mailbox).

INTERFACE LOCK: put/get/clear/bind/fire signatures unchanged.
"""
from __future__ import annotations
from pathlib import Path
import sys
_HELPER = Path(__file__).resolve().parents[3] / "output" / "_agent_os_minimal" / "arith_logos_profile"
if str(_HELPER) not in sys.path:
    sys.path.insert(0, str(_HELPER))
from typing import Any, Callable, Optional


class OneWayPipe:
    __slots__ = ("_s0", "_s1", "_wi", "_ri", "_name")

    def __init__(self, name: str = "pipe"):
        self._s0 = None
        self._s1 = None
        self._wi = 0
        self._ri = 0
        self._name = name

    def put(self, value: Any) -> Any:
        # Inline flip ? no extra temps beyond index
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
    """Two one-way pipes + bound callables for the paired unit."""

    __slots__ = ("request", "reply", "_ops", "_owner")

    def __init__(self, owner: str):
        self.request = OneWayPipe(f"{owner}.req")
        self.reply = OneWayPipe(f"{owner}.reply")
        self._ops: dict[str, Callable] = {}
        self._owner = owner

    def bind(self, name: str, fn: Callable) -> None:
        self._ops[name] = fn

    def fire(self, op: str, *args: Any) -> Any:
        # Local binds beat attribute chase on hot path
        req = self.request
        rep = self.reply
        ops = self._ops
        req.put((op, args))
        out = ops[op](*args)
        rep.put(out)
        return out


# --- In-RAM lead fire path (0-copy within process; NO multiprocessing.SharedMemory) ---
_LEAD = None


class _InRamLead:
    """Process-local operand/result buffer + atomic flag. Not a gateway lease."""
    __slots__ = ("_arr", "_flag", "_last_off")

    def __init__(self):
        import numpy as np
        import ctypes
        self._arr = np.zeros(8, dtype=np.float64)
        self._flag = ctypes.c_uint64(0)
        self._last_off = 0

    def write_pair(self, a: float, b: float) -> int:
        self._arr[0] = float(a)
        self._arr[1] = float(b)
        self._last_off = 0
        return 0

    def absolute_addr(self, offset: int = 0) -> int:
        import ctypes
        return ctypes.addressof(ctypes.c_double.from_buffer(self._arr, int(offset) * 8))

    def signal_work_ready(self) -> None:
        self._flag.value = 1

    def write_result_scalar(self, value: float) -> None:
        self._arr[2] = float(value)
        self._flag.value = 2

    def last_offset(self) -> int:
        return 2

    def view_at(self, offset, dtype="float64", shape=(1,)):
        import numpy as np
        return self._arr[int(offset) : int(offset) + int(np.prod(shape))]


def _lead():
    global _LEAD
    if _LEAD is None:
        _LEAD = _InRamLead()
    return _LEAD


def fire_at_addr(op: str, addr: int, n_elem: int = 2):
    """Engine entry: address into in-RAM lead (no mailbox / no OS SHM)."""
    # Prefer local soft ops when addr points at our lead; fall back to soft_float
    from livewire.exclusive_fpu.soft_float import fp_mul
    import ctypes
    import numpy as np
    # reinterpret addr as two float64s when possible
    try:
        ptr = ctypes.cast(addr, ctypes.POINTER(ctypes.c_double))
        a = float(ptr[0])
        b = float(ptr[1]) if n_elem >= 2 else 0.0
    except Exception:
        raise KeyError(op)
    if op in ("fp_mul", "soft_mul", "fmul"):
        return fp_mul(a, b)
    if op in ("band", "and"):
        return int(a) & int(b)
    raise KeyError(op)


def host_write_signal_fire(op: str, a, b):
    """Host translation: write pair into in-RAM lead -> fire -> result (zero OS SHM)."""
    win = _lead()
    off = win.write_pair(float(a), float(b))
    addr = win.absolute_addr(off)
    win.signal_work_ready()
    out = fire_at_addr(op, addr, 2)
    win.write_result_scalar(float(out))
    return float(out)
