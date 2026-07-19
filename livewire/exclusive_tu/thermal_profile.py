"""Per-host THERMAL SHAPE — learned empirically, cached, reused.

The TU should take the thermal shape of whatever machine it runs on WITHOUT slowing down in steady
state. We do that by measuring, once per host, *which bands actually change their result when we
insert a cooldown* — and cooling only those. This is an experimentalist test, not a theorist's:

    for a band, cool it and measure the speedup; then heat it and measure again. If a Harford ternary
    verdict says the cold result is materially better than the hot one, that band is throttle-
    penalized -> it NEEDS a cooldown before it is measured/graded. If cooling does not move the
    result, it does NOT (no matter what any prior clk-drop theory claimed).

The verdict is the same native Harford ternary calculator we grade seats with, so "Harford on any
band" falls straight out: every band carries a T/M/F verdict and a needs_cooldown flag. The result
is cached to data/thermal_profile.json keyed by host signature; first run (or a missing//new band)
triggers a scan, every later run loads instantly.

This module is a pure helper (storage + cool primitive + verdict math). It never wires into or
mutates a surface, so the Surface Purity Invariant holds.
"""
import json
import os
import platform
import time

try:
    from livewire.exclusive_tu.project_root import data_dir as _data_dir
    _DIR = str(_data_dir())
except Exception:
    _DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
PATH = os.path.join(_DIR, "thermal_profile.json")


def host_signature():
    """Stable-ish identity for the host's thermal behavior: CPU string + logical core count."""
    cpu = platform.processor() or platform.machine() or "unknown"
    return f"{cpu} | cores={os.cpu_count()}"


def load(path=PATH):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def save(profile, path=PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2)


def plateau_cool(proxy_fn, cap=12.0, polls=4, floor=1.5, log=None, tag=""):
    """Bounded PLATEAU-cool: idle only while extra rest keeps buying clock, then stop (bounded polls
    + time cap). Does NOT chase an absolute gate — under end-of-run saturation that is unreachable and
    just burns minutes. `proxy_fn()` returns the current clock fraction (<=1.0). Returns the best clk
    seen. `log(str)` (optional) receives a live cooling line so the run never looks frozen."""
    time.sleep(floor)
    clk = proxy_fn()
    best = clk
    t0 = time.perf_counter()
    stall = 0
    n = 0
    while n < polls and time.perf_counter() - t0 < cap:
        if log:
            log(f"          [cooling{(' ' + tag) if tag else ''}] clk={clk:.2f} (plateau-cool)")
        time.sleep(2.0)
        clk = proxy_fn()
        n += 1
        if clk > best + 0.01:
            best, stall = clk, 0
        else:
            stall += 1
            if stall >= 2:  # two polls with no gain -> plateaued
                break
    return max(clk, best)


def verdict_counts(ratios, dead=0.06):
    """Bucket ratios (cold/hot) into Harford ternary counts against a dead-band."""
    T = M = F = 0
    for r in ratios:
        if r > 1 + dead:
            T += 1
        elif r < 1 - dead:
            F += 1
        else:
            M += 1
    return T, M, F


def verdict_name(T, M, F, ta=None):
    """WIN/MAYBE/LOSS via the native ternary calculator when available, else a robust fallback."""
    if ta is not None:
        try:
            v = int(ta.verdict(T, M, F))
            return {1: "WIN", 0: "MAYBE", -1: "LOSS"}.get(v, str(v))
        except Exception:
            pass
    return "WIN" if (T > F and T >= M) else ("LOSS" if F > T else "MAYBE")


def fresh(host=None):
    return {"host": host or host_signature(), "bands": {}, "gpu": None,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
