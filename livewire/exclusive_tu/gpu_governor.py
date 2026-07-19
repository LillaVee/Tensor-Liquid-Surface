"""GPU thermal governor — Harford-gated, zero hot-path cost.

The GPU lane is the biggest matmul win (our own resident CUDA kernel = 6-18x the CPU seat), so
it runs ON BY DEFAULT. The one risk of default-on GPU is heat: sustained GPU load can spin the card
into thermal territory that stresses the *host* (fans, VRM, ambient) and injects clock noise
that erodes the very win we route for. This governor watches for that and fails the route
over to the CPU seat *temporarily* until the card recovers.

Design (matches the plan the operator signed off):
  * SENSOR — a background daemon samples GPU temperature, the thermal-limit margin
    (temperature.gpu.tlimit = °C of headroom before the card throttles) and the driver's
    explicit thermal-slowdown flags off the hot path (nvidia-smi, ~60ms, on a ~0.75s
    cadence). Never touched during a matmul. NOTE: we deliberately do NOT infer throttle
    from the SM clock fraction — an idle GPU downclocks to ~180MHz and that is healthy, not
    throttling; clock fraction is only meaningful under load, so temperature + the driver's
    own thermal flags are the honest signals.
  * DECISION — our own compiled Harford ternary ALU (`ternary_alu.verdict`) collapses a
    sliding window of samples into WIN/LOSS/undecided:
        T (True)  = cool with ample thermal headroom          -> healthy sample
        F (False) = hot / low headroom / thermal-throttling    -> unhealthy sample
        M (Maybe) = borderline warm band                       -> abstain
    verdict==WIN  -> GPU healthy (stay on GPU)
    verdict==LOSS -> GPU unhealthy (fail over to CPU)
    verdict==0    -> undecided  -> HOLD the current state (this is the hysteresis: a single
                     spike can't flip us; it takes a decisive window to change lanes).
  * HARD FLOOR — an absolute temp ceiling, an exhausted thermal-limit margin, or an active
    hardware thermal-slowdown trips unhealthy immediately regardless of the verdict, to
    protect the host machine (never waits on the window).
  * HOT PATH — callers read `gpu_healthy()`, an atomic bool set by the sampler thread. No
    subprocess, no NVML, no lock on the matmul path.

If no GPU / no readable sensor is present the governor reports `armed=False`; callers should
treat "not armed" as "governor can't protect -> route conservatively" (see router).
"""
from __future__ import annotations

import subprocess
import threading
import time
from collections import deque
from typing import Optional

try:
    import ternary_alu as _ta
except Exception:  # pragma: no cover - ALU must be present for the verdict
    _ta = None

# --- thresholds (°C, and tlimit = °C of headroom before the card throttles) ----------------
WARM_C = 72.0          # at/above -> no longer a clean "healthy" sample
HOT_C = 82.0           # at/above -> unhealthy sample (F)
HARD_C = 87.0          # absolute host-protection ceiling: trip unhealthy NOW, skip the window
TLIMIT_OK = 8.0        # headroom >= this = healthy component (plenty of thermal room)
TLIMIT_HOT = 4.0       # headroom < this = unhealthy sample (F) (throttle getting close)
TLIMIT_HARD = 1.0      # headroom <= this = hard floor (throttle imminent) -> trip NOW

# --- Harford window ------------------------------------------------------------------------
WINDOW = 12            # sliding sample count fed to verdict
MIN_DEC = 4            # verdict needs >= this many decisive (T+F) samples
PM_MAX = 0.5           # verdict aborts (undecided) if projected Maybe fraction exceeds this
PERIOD_S = 0.75        # background sample cadence

_state = {
    "armed": False,
    "healthy": False,     # hot-path flag (read by router)
    "last_temp": None,
    "last_tlimit": None,
    "last_throttle": None,
    "verdict": 0,
    "reason": "not_armed",
    "samples": 0,
    "failovers": 0,
    # thermal SHAPE of this machine (captured at arm): tlimit = °C of headroom before THIS
    # card throttles, so the governor adapts to whatever GPU/cooling/ambient we're running on
    # rather than assuming a fixed absolute temperature.
    "baseline_temp": None,
    "baseline_tlimit": None,
}
_lock = threading.Lock()
_thread: Optional[threading.Thread] = None
_stop = threading.Event()
_window: "deque[int]" = deque(maxlen=WINDOW)  # per-sample class: +1 T / 0 M / -1 F


def _read_sensor() -> Optional[tuple[float, float, bool]]:
    """Return (temp_c, tlimit_margin_c, thermal_throttle_active) or None. Off the hot path only.

    tlimit = temperature.gpu.tlimit = °C of headroom before the card throttles (bigger = cooler).
    """
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=temperature.gpu,temperature.gpu.tlimit,"
             "clocks_throttle_reasons.hw_thermal_slowdown,"
             "clocks_throttle_reasons.sw_thermal_slowdown",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=4,
        )
        line = out.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        temp = float(parts[0])
        try:
            tlimit = float(parts[1])
        except ValueError:      # some cards report [N/A] for tlimit
            tlimit = 999.0
        # nvidia-smi reports exactly "Active" / "Not Active" — match the whole token, not a
        # substring ("Not Active" contains "active").
        throttle = any(p.strip().lower() == "active" for p in (parts[2], parts[3]))
        return temp, tlimit, throttle
    except Exception:
        return None


def _classify(temp: float, tlimit: float, throttle: bool) -> int:
    """+1 healthy (T) / -1 unhealthy (F) / 0 borderline (M)."""
    if throttle or temp >= HOT_C or tlimit < TLIMIT_HOT:
        return -1
    if temp < WARM_C and tlimit >= TLIMIT_OK:
        return 1
    return 0


def _decide() -> None:
    """Collapse the window via Harford verdict; undecided => hold (hysteresis)."""
    t = sum(1 for x in _window if x > 0)
    f = sum(1 for x in _window if x < 0)
    m = sum(1 for x in _window if x == 0)
    if _ta is not None:
        v = _ta.verdict(t, m, f, MIN_DEC, PM_MAX)
    else:  # degraded fallback: simple majority of decisive samples
        v = 1 if t > f else (-1 if f > t else 0)
    with _lock:
        _state["verdict"] = int(v)
        if v == 1:
            if not _state["healthy"]:
                _state["healthy"] = True
            _state["reason"] = f"healthy T/M/F={t}/{m}/{f}"
        elif v == -1:
            if _state["healthy"]:
                _state["failovers"] += 1
            _state["healthy"] = False
            _state["reason"] = f"failover T/M/F={t}/{m}/{f}"
        # v == 0: HOLD current healthy state (hysteresis) — do not touch it.


def _loop() -> None:
    while not _stop.is_set():
        s = _read_sensor()
        if s is not None:
            temp, tlimit, throttle = s
            with _lock:
                _state["last_temp"] = temp
                _state["last_tlimit"] = tlimit
                _state["last_throttle"] = throttle
                _state["samples"] += 1
            # hard host-protection floor — trip NOW, don't wait on the window
            if temp >= HARD_C or tlimit <= TLIMIT_HARD or throttle:
                with _lock:
                    if _state["healthy"]:
                        _state["failovers"] += 1
                    _state["healthy"] = False
                    _state["reason"] = (
                        f"HARD_FLOOR temp={temp:.0f}C tlimit={tlimit:.0f} throttle={throttle}"
                    )
                _window.clear()
            else:
                _window.append(_classify(temp, tlimit, throttle))
                _decide()
        _stop.wait(PERIOD_S)


def gpu_governor_start(*, period_s: Optional[float] = None) -> dict:
    """Arm the background sampler. Idempotent. Requires a readable nvidia-smi sensor."""
    global _thread
    if _state["armed"]:
        return governor_status()
    if _read_sensor() is None:
        with _lock:
            _state["armed"] = False
            _state["reason"] = "no_sensor"
        return governor_status()
    if period_s is not None:
        globals()["PERIOD_S"] = float(period_s)
    _stop.clear()
    _window.clear()
    _thread = threading.Thread(target=_loop, name="gpu-governor", daemon=True)
    _thread.start()
    with _lock:
        _state["armed"] = True
        _state["reason"] = "armed"
    # prime a decisive window synchronously so the first route sees a real verdict, not a
    # cold `undecided` that would hold healthy=False for the first few seconds.
    for _ in range(MIN_DEC + 1):
        s = _read_sensor()
        if s is not None:
            _window.append(_classify(*s))
            with _lock:
                # capture the machine's idle thermal shape once
                if _state["baseline_temp"] is None:
                    _state["baseline_temp"] = s[0]
                    _state["baseline_tlimit"] = s[1]
    _decide()
    return governor_status()


def gpu_governor_stop() -> None:
    _stop.set()
    with _lock:
        _state["armed"] = False
        _state["healthy"] = False
        _state["reason"] = "stopped"


def gpu_healthy() -> bool:
    """HOT-PATH flag. Zero cost: reads the bool the sampler thread maintains."""
    return _state["armed"] and _state["healthy"]


def governor_status() -> dict:
    with _lock:
        return dict(_state)
