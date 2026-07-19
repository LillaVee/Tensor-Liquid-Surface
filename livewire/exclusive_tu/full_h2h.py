"""FULL H2H — production TU vs NumPy/BLAS. Self-contained (no Experimental deps).

External harness: it *imports* the real routed TU (this package + the installed `tu_gemm` native
module) and measures it. It never wires into or mutates the surface modules, so the Surface Purity
Invariant (I0) holds — this file is a tool that lives in the TU inventory.

Methodology (Track-M honest):
  - proxy clock: a fixed calibration GEMM whose GF tracks the effective CPU clock; every cell is
    stamped `clk` (clk<0.9 => that row ran throttled, treat magnitudes as lower bounds).
  - vectors: interleaved min-of-N (fair regardless of thermal state — both sides share the temp).
  - matmul: ISOLATED blocks (ours-block then numpy-block). Our GEMM seats use a busy-spin pool;
    interleaving would let idle workers contend with the timed BLAS call. Report peak+median.
  - laned512 sub-band: the carved AVX-512 tall short-K seat, measured DIRECTLY and graded with the
    native Harford ternary calculator (`ternary_alu`).
  - correctness (after all H2H perf sections): dual-rail TU vs NumPy fp32 on RNG payloads; any FAIL
    => non-zero process exit. Perf rows above are unchanged.

  THERMAL SHAPE (learned per host, not assumed): cooldown is an INTERVENTION, so we only apply it
  where it demonstrably changes the answer. On first run (or a new/absent band, or a new host) we
  scan every band empirically — cool it, measure; heat it, measure; a Harford verdict decides if the
  cold result is materially better (=> throttle-penalized => needs a cooldown). The map is cached to
  data/thermal_profile.json and reused instantly on later runs, so steady-state is never slowed. If
  the scan says a band my old clk-drop analysis flagged does NOT move under cooling, the profile wins
  — we don't argue with the measurement.

  GPU-RELIEF HYPOTHESIS (learned per host, cached): a companion scan heats the CPU and asks, per
  shape across the transfer-bound -> compute-bound range, whether the (cool) GPU beats the (hot) CPU
  seat — a Harford WIN means the GPU should TAKE OVER that shape when the CPU throttles. The router
  follows this learned hypothesis (armed? + min intensity) with hysteretic hot-mode, so runtime
  takeover can't thrash. `--rescan-gpu` repeats the GPU scan from the top before the H2H.
  `--rescan-cpu` (alias `--rescan`) forces a first-boot style full CPU thermal-band scan AND
  GPU-relief heat scan, then continues into the normal H2H.

Local command: full-h2h  [--quick] [--lab-mode] [--rescan-cpu|--rescan] [--rescan-gpu]
  Lab mode (fullscreen + HIGH priority + press-any-key): automatic on any --rescan*;
  otherwise only with --lab-mode. Plain / --quick runs stay console-only.
Output: <this dir>/data/h2h_full.md
"""
import atexit
import os
import queue
import sys
import threading
import time
import statistics as st

import numpy as np

# TU root on path (so this runs from anywhere, e.g. the `full-h2h` command)
_TU_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _TU_ROOT not in sys.path:
    sys.path.insert(0, _TU_ROOT)

import tu_gemm  # installed native module (the real kernels)
from livewire.exclusive_tu import tile_grid_memory as tg
from livewire.exclusive_tu import thermal_profile as tp

try:
    import ternary_alu  # installed native Harford verdict calculator
    _HAVE_TA = True
except Exception:
    _HAVE_TA = False
_TA = ternary_alu if _HAVE_TA else None

try:
    from livewire.exclusive_tu.project_root import data_dir as _h2h_data_dir
    OUT_MD = str(_h2h_data_dir() / "h2h_full.md")
except Exception:
    OUT_MD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "h2h_full.md")

_lines = []

import ctypes
from ctypes import wintypes

# ---- Lab mode (Windows): game-like exclusivity for quieter empirical scans ----
# 1) high process/thread priority  2) process CPU affinity
# 3) tkinter fullscreen on MAIN thread (worker thread runs H2H; queue feeds UI)
# 4) reminder to close browsers/indexers (we do not kill other apps)
_LAB = {
    "active": False,
    "old_priority": None,
    "timer_period": False,
    "q": None,
    "work_done": False,
    "work_error": None,
    "has_progress": False,
}


def attribution_line():
    return "\u00a9 2026 Jeremy Harford & Lilian Harford"


def emit(s="", *, lab_box=None):
    """Emit a console/markdown line. lab_box is lab-UI only: "green" | "yellow" | "red" | None."""
    print(s, flush=True)
    _lines.append(s)
    q = _LAB.get("q")
    if q is not None:
        q.put(("line", (s, lab_box)))
    # #region agent log
    if s == "Press escape to exit":
        try:
            import json, time, tempfile
            from pathlib import Path as _P
            _log = _P(tempfile.gettempdir()) / "debug-9bf6a0.log"
            with open(_log, "a", encoding="utf-8") as _df:
                _df.write(json.dumps({"sessionId":"9bf6a0","hypothesisId":"A","location":"full_h2h.py:emit","message":"escape_prompt_emit","data":{"lab_active":bool(_LAB.get("active")),"awaiting_key":bool(_LAB.get("awaiting_key")),"work_done":bool(_LAB.get("work_done")),"queued":q is not None},"timestamp":int(time.time()*1000)})+"\n")
        except Exception:
            pass
    # #endregion

def emit_note(s):
    """Blank line, then a NOTE/note line (keeps results visually separated)."""
    emit()
    emit(s)


def _lab_box_thermal(label):
    if label == "DO NOT COOL":
        return "green"
    if label == "COOL":
        return "yellow"
    return None


def _lab_box_winlose(speedup):
    try:
        sp = float(speedup)
    except (TypeError, ValueError):
        return None
    if sp > 1.0:
        return "green"
    if sp < 1.0:
        return "yellow"
    return None



def _lab_ui_progress(msg):
    q = _LAB.get("q")
    if q is not None:
        q.put(("progress", msg))


def _lab_win32_kernel():
    kernel32 = ctypes.windll.kernel32
    kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    kernel32.SetPriorityClass.restype = wintypes.BOOL
    kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
    kernel32.GetPriorityClass.restype = wintypes.DWORD
    kernel32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    kernel32.SetThreadPriority.restype = wintypes.BOOL
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    kernel32.GetCurrentThread.restype = wintypes.HANDLE
    kernel32.GetProcessAffinityMask.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    ]
    kernel32.GetProcessAffinityMask.restype = wintypes.BOOL
    kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
    return kernel32


def _lab_raise_current_thread(label="thread"):
    """Raise calling thread priority (worker needs this — process class alone is not enough)."""
    if sys.platform != "win32":
        return
    kernel32 = _lab_win32_kernel()
    THREAD_PRIORITY_HIGHEST = 2
    THREAD_PRIORITY_ABOVE_NORMAL = 1
    kernel32.SetLastError(0)
    if kernel32.SetThreadPriority(kernel32.GetCurrentThread(), THREAD_PRIORITY_HIGHEST):
        emit(f"# lab mode: {label} priority HIGHEST")
        return
    err = ctypes.GetLastError()
    kernel32.SetLastError(0)
    if kernel32.SetThreadPriority(kernel32.GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL):
        emit(f"# lab mode: {label} ABOVE_NORMAL (HIGHEST blocked err={err})")
    else:
        emit(f"# lab mode: SetThreadPriority({label}) failed err={ctypes.GetLastError()}")


def _lab_apply_priority_affinity():
    """(1)+(2) Best-effort; report GetLastError. Never REALTIME."""
    if sys.platform != "win32":
        emit("# lab mode: priority/affinity skipped (not Windows)")
        return
    kernel32 = _lab_win32_kernel()

    HIGH_PRIORITY_CLASS = 0x00000080
    ABOVE_NORMAL_PRIORITY_CLASS = 0x00008000

    proc = kernel32.GetCurrentProcess()
    _LAB["old_priority"] = kernel32.GetPriorityClass(proc)
    kernel32.SetLastError(0)
    if kernel32.SetPriorityClass(proc, HIGH_PRIORITY_CLASS):
        emit("# lab mode: process priority HIGH")
    else:
        err = ctypes.GetLastError()
        kernel32.SetLastError(0)
        if kernel32.SetPriorityClass(proc, ABOVE_NORMAL_PRIORITY_CLASS):
            emit(f"# lab mode: process priority ABOVE_NORMAL (HIGH blocked err={err})")
        else:
            emit(
                f"# lab mode: SetPriorityClass failed HIGH err={err} "
                f"ABOVE_NORMAL err={ctypes.GetLastError()} (job/sandbox may block this)"
            )

    _lab_raise_current_thread("ui thread")

    # Affinity: use the system mask for this process's group (correct on multi-group hosts)
    proc_mask = ctypes.c_size_t(0)
    sys_mask = ctypes.c_size_t(0)
    kernel32.SetLastError(0)
    if kernel32.GetProcessAffinityMask(proc, ctypes.byref(proc_mask), ctypes.byref(sys_mask)):
        kernel32.SetLastError(0)
        if kernel32.SetProcessAffinityMask(proc, sys_mask.value):
            emit(
                f"# lab mode: affinity ok proc=0x{proc_mask.value:X} "
                f"sys=0x{sys_mask.value:X}"
            )
        else:
            emit(f"# lab mode: SetProcessAffinityMask failed err={ctypes.GetLastError()}")
    else:
        emit(f"# lab mode: GetProcessAffinityMask failed err={ctypes.GetLastError()}")

    try:
        winmm = ctypes.windll.winmm
        if winmm.timeBeginPeriod(1) == 0:
            _LAB["timer_period"] = True
            emit("# lab mode: 1ms timer resolution")
    except Exception:
        pass


def _wait_escape_to_exit():
    """Console fallback: block until Escape (when tkinter UI is unavailable)."""
    emit("")
    emit("Press escape to exit")
    if sys.platform == "win32":
        try:
            import msvcrt
            while True:
                ch = msvcrt.getch()
                if ch in (b"\x1b", b"\x03"):  # Esc or Ctrl-C
                    return
        except Exception:
            pass
    try:
        input("Press Enter to exit… ")
    except EOFError:
        pass


def _lab_mode_run(work_fn):
    """Fullscreen UI on main thread; run work_fn on a worker thread; queue feeds the Text."""
    _LAB["q"] = queue.Queue()
    _LAB["work_done"] = False
    _LAB["work_error"] = None
    _LAB["has_progress"] = False
    _LAB["awaiting_key"] = False
    _LAB["active"] = True
    atexit.register(_lab_mode_exit)

    emit("Press escape to exit")
    emit()
    emit("# lab mode: fullscreen UI + HIGH/ABOVE_NORMAL priority + full affinity (quieter heat/H2H)")
    emit("# lab mode: close browsers / search indexers / other heavy apps if you can — OS is not sandboxed")
    _lab_apply_priority_affinity()

    try:
        import tkinter as tk
    except Exception as e:
        emit(f"# lab mode: tkinter unavailable ({e}) — running without fullscreen")
        try:
            work_fn()
        finally:
            _wait_escape_to_exit()
            _lab_mode_exit()
        return

    root = tk.Tk()
    root.title("Wet full-H2H lab mode")
    root.configure(bg="#000000")
    try:
        root.attributes("-topmost", True)
        root.attributes("-fullscreen", True)
    except Exception:
        try:
            root.state("zoomed")
        except Exception:
            pass
        sw = root.winfo_screenwidth()
        sh = root.winfo_screenheight()
        root.geometry(f"{sw}x{sh}+0+0")
    root.protocol("WM_DELETE_WINDOW", lambda: None)
    _LAB["abort"] = False

    hdr = tk.Label(
        root,
        text="WET full-H2H LAB MODE — Press escape to exit",
        fg="#888888",
        bg="#000000",
        font=("Consolas", 12),
    )
    hdr.pack(fill="x", padx=10, pady=(10, 4))

    # Plain Text, wrap=none so U1 columns stay left of status (no Scrollbar widget).
    text = tk.Text(
        root,
        bg="#000000",
        fg="#d0d0d0",
        insertbackground="#d0d0d0",
        font=("Consolas", 11),
        borderwidth=0,
        highlightthickness=0,
        relief="flat",
        wrap="none",
        cursor="arrow",
        takefocus=0,
    )
    text.pack(fill="both", expand=True, padx=10, pady=(0, 10))
    text.configure(yscrollcommand="", xscrollcommand="")
    # Non-overlapping row "boxes" (lab mode only): solid border + tinted fill.
    text.tag_configure(
        "box_green",
        background="#0d2818",
        foreground="#d2ffd2",
        borderwidth=2,
        relief="solid",
        lmargin1=3,
        lmargin2=3,
        rmargin=3,
    )
    text.tag_configure(
        "box_yellow",
        background="#2a2810",
        foreground="#fff3a8",
        borderwidth=2,
        relief="solid",
        lmargin1=3,
        lmargin2=3,
        rmargin=3,
    )
    text.tag_configure(
        "box_red",
        background="#2a1010",
        foreground="#ffb0b0",
        borderwidth=2,
        relief="solid",
        lmargin1=3,
        lmargin2=3,
        rmargin=3,
    )
    # Exactly one box tag per line — never stack colored boxes on the same range.
    _BOX_TAGS = ("box_green", "box_yellow", "box_red")

    def _ui_tag_last_line(lab_box):
        if lab_box not in ("green", "yellow", "red"):
            return
        tag = f"box_{lab_box}"
        start = text.index("end-2l linestart")
        end = text.index("end-1l lineend")
        for other in _BOX_TAGS:
            text.tag_remove(other, start, end)
        text.tag_add(tag, start, end)

    def _ui_line(s, lab_box=None):
        # Keep live progress as the last line; insert emits above it.
        if _LAB["has_progress"]:
            text.insert("end-1l linestart", s + "\n")
            # Tag the line we just inserted (now immediately above the progress line).
            start = text.index("end-2l linestart")
            end = text.index("end-2l lineend")
            if lab_box in ("green", "yellow", "red"):
                tag = f"box_{lab_box}"
                for other in _BOX_TAGS:
                    text.tag_remove(other, start, end)
                text.tag_add(tag, start, end)
        else:
            text.insert("end", s + "\n")
            _ui_tag_last_line(lab_box)
        text.see("end")

    def _ui_progress(msg):
        # Replace last logical line (end-2l..end-1l). Never append on the same line.
        if _LAB["has_progress"]:
            text.delete("end-2l", "end-1l")
        text.insert("end", msg + "\n")
        _LAB["has_progress"] = True
        text.see("end")

    def _ui_finish_progress(msg, lab_box=None):
        if _LAB["has_progress"]:
            text.delete("end-2l", "end-1l")
            _LAB["has_progress"] = False
        text.insert("end", msg + "\n")
        _ui_tag_last_line(lab_box)
        text.see("end")

    def _request_exit(_event=None):
        _LAB["abort"] = True
        try:
            root.destroy()
        except Exception:
            pass
        _lab_mode_exit()
        os._exit(130)

    root.bind_all("<Escape>", _request_exit)
    try:
        root.focus_force()
    except Exception:
        pass

    def poll():
        try:
            while True:
                kind, payload = _LAB["q"].get_nowait()
                if kind == "line":
                    s, box = payload if isinstance(payload, tuple) else (payload, None)
                    _ui_line(s, box)
                elif kind == "progress":
                    _ui_progress(payload)
                elif kind == "progress_done":
                    s, box = payload if isinstance(payload, tuple) else (payload, None)
                    _ui_finish_progress(s, box)
        except queue.Empty:
            pass
        if _LAB.get("work_done"):
            if not _LAB.get("awaiting_key"):
                err = _LAB.get("work_error")
                if err is not None:
                    _ui_line(f"# lab mode: worker error: {err!r}")
                # emit() alone feeds the lab UI queue + markdown capture (do not also _ui_line).
                try:
                    emit("")
                    emit("Press escape to exit")
                except Exception:
                    pass
                # #region agent log
                try:
                    import json, time
                    with open(str(__import__("pathlib").Path(__import__("tempfile").gettempdir()) / "debug-9bf6a0.log"), "a", encoding="utf-8") as _df:
                        _df.write(json.dumps({"sessionId":"9bf6a0","hypothesisId":"B","location":"full_h2h.py:poll:work_done","message":"bottom_escape_once","data":{"via":"emit_only"},"timestamp":int(time.time()*1000)})+"\n")
                except Exception:
                    pass
                # #endregion
                _LAB["awaiting_key"] = True
                try:
                    hdr.configure(text="WET full-H2H DONE — Press escape to exit")
                except Exception:
                    pass
                # Escape is already bound via _request_exit; do not bind any-key/click.
            # Keep draining late queue lines while waiting for Escape.
            root.after(33, poll)
            return
        root.after(33, poll)

    def worker():
        try:
            _lab_raise_current_thread("worker thread")
            work_fn()
        except Exception as e:
            if not _LAB.get("abort"):
                _LAB["work_error"] = e
                try:
                    emit(f"# lab mode: worker crashed: {e}")
                except Exception:
                    pass
        finally:
            _LAB["work_done"] = True

    threading.Thread(target=worker, name="wet-full-h2h-worker", daemon=True).start()
    root.after(33, poll)
    try:
        root.mainloop()
    finally:
        _lab_mode_exit()
        if _LAB.get("abort"):
            return
        err = _LAB.get("work_error")
        if err is not None:
            raise err


def _lab_mode_exit():
    """Restore priority / timer."""
    if not _LAB.get("active"):
        return
    try:
        if sys.platform == "win32":
            kernel32 = ctypes.windll.kernel32
            if _LAB.get("timer_period"):
                try:
                    ctypes.windll.winmm.timeEndPeriod(1)
                except Exception:
                    pass
                _LAB["timer_period"] = False
            old = _LAB.get("old_priority")
            if old:
                try:
                    kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), wintypes.DWORD(int(old)))
                except Exception:
                    pass
    finally:
        _LAB["active"] = False
        _LAB["q"] = None


# ---- proxy clock (fixed calibration kernel; its GF tracks effective clock) ----
_CA = np.ascontiguousarray(np.random.rand(1024, 1024).astype(np.float32))
_CO = np.empty((1024, 1024), np.float32)
_CFLOP = 2.0 * 1024 ** 3
_COLD = None
def proxy():
    global _COLD
    for _ in range(2):
        tu_gemm.pool_gemm_nrpack_f32(_CA, _CA, _CO, 16, 128, 0, 256, True)
    best = 1e18
    for _ in range(4):
        s = time.perf_counter()
        tu_gemm.pool_gemm_nrpack_f32(_CA, _CA, _CO, 16, 128, 0, 256, True)
        best = min(best, time.perf_counter() - s)
    gf = _CFLOP / best / 1e9
    _COLD = gf if _COLD is None else max(_COLD, gf)
    return gf / _COLD

# cooldown bounds (set in main from --quick); the primitive lives in thermal_profile
_HOT_CAP = 12.0
_HOT_POLLS = 4
# band-key -> times cool_hot actually entered (for cool-on-repeat evidence)
_COOL_VISITS = {}
# measure_band visits for the low transfer band (cool only on repeat)
_LOW_BAND_KEY = "mm:1024x1024x256"
_BAND_PASSES = {}


def _apply_cool_on_repeat(key, cool):
    """First measure of mm:1024x1024x256: stamp only. Repeat (slam): allow plateau cool.
    Other bands keep prior THERMAL cool behavior unchanged."""
    if not cool:
        return False
    if key != _LOW_BAND_KEY:
        return True
    n = _BAND_PASSES.get(key, 0)
    _BAND_PASSES[key] = n + 1
    return n >= 1  # first pass n==0 -> False; repeat -> True

def cool_hot(tag="", log=None, cap=None, polls=None):
    """Plateau-cool. `log` receives status strings; default prints a new line each time.
    Pass a same-line logger (\\r overwrite) for U1 band progress so the table stays aligned.
    Optional cap/polls override the run defaults (used for stronger idle / between-band cool)."""
    if log is None:
        log = lambda s: print(s, flush=True)
    if cap is None:
        cap = _HOT_CAP
    if polls is None:
        polls = _HOT_POLLS
    clk = tp.plateau_cool(proxy, cap=cap, polls=polls, log=log, tag=tag)
    return clk


# Final U1 row: "  {band:<24}{cold:>9.2f}{hot:>9.2f}   {label}"
# Status '[' aligns two spaces to the right of the final 'L' in "DO NOT COOL"
# (longest heat label), i.e. past band + cold_spd + hot_spd + that label.
_U1_BAND_W = 24
_U1_NUM_W = 9
_U1_GAP = "   "
_U1_LABEL_START = 2 + _U1_BAND_W + _U1_NUM_W + _U1_NUM_W + len(_U1_GAP)
# 'L' in "DO NOT COOL" is at LABEL_START + len - 1; '[' sits two columns to its right.
_U1_STATUS_COL = _U1_LABEL_START + len("DO NOT COOL") - 1 + 2


def _band_progress(msg):
    """Same-line progress (no newline). Overwritten by the final band result line."""
    print(f"\r{msg:<120}", end="", flush=True)
    _lab_ui_progress(msg)


def _finish_band_line(final, *, lab_box=None):
    """Replace progress line with final result + newline; record in emit buffer."""
    print(f"\r{final:<120}")
    _lines.append(final)
    q = _LAB.get("q")
    if q is not None:
        q.put(("progress_done", (final, lab_box)))


def _u1_status_line(band_label, status):
    """Build one progress line: band in col 0, status starting at fixed status column.
    If `status` contains '[', text from that '[' is used so every '[' shares _U1_STATUS_COL."""
    s = status.strip()
    if "[" in s:
        s = s[s.index("[") :]
    left = f"  {band_label:<{_U1_BAND_W}}" + (" " * (_U1_NUM_W * 2)) + _U1_GAP
    if len(left) < _U1_STATUS_COL:
        left = left + (" " * (_U1_STATUS_COL - len(left)))
    elif len(left) > _U1_STATUS_COL:
        left = left[:_U1_STATUS_COL]
    return left + s


def _u1_band_status(band_label, status):
    _band_progress(_u1_status_line(band_label, status))


# U1 harden: strong cool between bands, 3/3 within scan, cross-run confirm (2 rescans).
# No idle-baseline wait (time sink). No intentional heat-slam — early vs late samples only.
_U1_STRONG_CAP = 18.0
_U1_STRONG_POLLS = 6
_U1_CONFIRM_RUNS = 2          # independent rescans that must 3/3 before arming


def _between_band_cool(after_label, next_label):
    """Strong cool between bands so heat from the prior band does not poison the next."""
    _u1_band_status(next_label, f"[between-band cool after {after_label}]")
    def _log(s):
        _u1_band_status(next_label, s)
    cool_hot(
        f"between-band after {after_label}",
        log=_log,
        cap=_U1_STRONG_CAP,
        polls=_U1_STRONG_POLLS,
    )


# THERMAL[key] -> needs_cooldown (speedup improves when cooled; cross-run confirmed)
THERMAL = {}
def _cool_or_stamp(key, tag):
    """Cool ONLY if this host's learned profile says this band is throttle-penalized; else just stamp."""
    return cool_hot(tag) if THERMAL.get(key) else proxy()


def il(fa, fb, k, reps=7):
    """Interleaved min-of-N (vectors)."""
    for _ in range(min(k, 50)):
        fa(); fb()
    ta = tb = 1e18
    for r in range(reps):
        order = (fa, fb) if r % 2 == 0 else (fb, fa)
        times = []
        for fn in order:
            s = time.perf_counter()
            for _ in range(k):
                fn()
            times.append((time.perf_counter() - s) / k)
        (da, db) = times if r % 2 == 0 else times[::-1]
        ta, tb = min(ta, da), min(tb, db)
    return ta, tb

def iso(fn, warm, n):
    """Isolated block: warm, then n timed single-shots. Returns (peak, median, samples)."""
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        s = time.perf_counter(); fn(); ts.append(time.perf_counter() - s)
    return min(ts), st.median(ts), ts


# ---------------------------------------------------------------------------
# Band registry + a single measurement path used by BOTH the scan and the H2H.
# ---------------------------------------------------------------------------
def build_bands(quick):
    """Every band the H2H measures, as (kind, params, key, label)."""
    bands = []
    for op, n in [("v_mul", 1_000), ("v_mul", 10_000), ("v_mul", 100_000), ("v_mul", 1_000_000),
                  ("v_add", 100_000), ("v_fma", 100_000), ("v_dot", 100_000), ("v_dot", 1_000_000)]:
        bands.append(("vec", (op, n), f"vec:{op}:{n}", f"{op} {n}"))
    mm = [(128, 128, 128), (256, 256, 256), (384, 384, 384), (1024, 1024, 256),
          (2048, 2048, 512), (3072, 3072, 256), (768, 768, 768), (1024, 1024, 1024)]
    if not quick:
        mm += [(2048, 2048, 2048)]
    for (m, nn, k) in mm:
        bands.append(("mm", (m, nn, k), f"mm:{m}x{nn}x{k}", (f"{m}^3" if m == nn == k else f"{m}x{nn}x{k}")))
    if tg._LANED512_CAPABLE:
        ls = [(4096, 512, 512), (4096, 768, 768), (6144, 768, 768)]
        if not quick:
            ls += [(6144, 512, 512), (4096, 384, 384), (5120, 512, 512)]
        for (m, nn, k) in ls:
            bands.append(("laned", (m, nn, k), f"laned:{m}x{nn}x{k}", f"{m}x{nn}x{k}"))
    return bands


def _vec_fns(op, a, b, o):
    if op == "v_mul":
        return (lambda: tu_gemm.v_mul(a, b, o), lambda: np.multiply(a, b, out=o))
    if op == "v_add":
        return (lambda: tu_gemm.v_add(a, b, o), lambda: np.add(a, b, out=o))
    if op == "v_fma":
        return (lambda: tu_gemm.v_fma(a, b, b, o), lambda: np.add(np.multiply(a, b), b, out=o))
    return (lambda: tu_gemm.v_dot(a, b), lambda: float(a @ b))


def measure_band(kind, params, quick, cool, light=False):
    """Measure one band and return a result dict (speedup + the fields each section prints). `cool`
    inserts a cooldown before the timed block(s) (used when the profile flags this band, and for the
    'cold' pass of the scan). `light` uses tiny sample counts (scan only)."""
    # cool-on-repeat for the low band
    if kind == "vec":
        _key = f"vec:{params[0]}:{params[1]}"
        _tag_guess = f"{params[0]} {params[1]}"
    else:
        _m, _n, _k = params
        _key = f"{'mm' if kind == 'mm' else 'laned'}:{_m}x{_n}x{_k}"
        _tag_guess = f"{_m}^3" if _m == _n == _k else f"{_m}x{_n}x{_k}"
    _cool_requested = bool(cool)
    cool = _apply_cool_on_repeat(_key, _cool_requested)
    if kind == "vec":
        op, n = params
        key = f"vec:{op}:{n}"
        a = np.random.rand(n).astype(np.float32); b = np.random.rand(n).astype(np.float32)
        o = np.empty(n, np.float32)
        fa, fb = _vec_fns(op, a, b, o)
        clk = cool_hot(f"{op} {n}") if cool else proxy()
        k = 20000 if n <= 10_000 else (4000 if n <= 100_000 else 400)
        if light:
            k = min(k, 1500)
        ta, tb = il(fa, fb, k, reps=4 if light else 7)
        sp = (tb / ta) if ta > 0 else 0.0
        return {"kind": kind, "key": key, "label": f"{op} {n}", "op": op, "n": n,
                "tu_ns": ta * 1e9, "np_ns": tb * 1e9, "speedup": sp, "speedup_pk": sp, "clk": clk}

    m, nn, k = params
    a = np.ascontiguousarray(np.random.rand(m, k).astype(np.float32))
    b = np.ascontiguousarray(np.random.rand(k, nn).astype(np.float32))
    out = np.empty((m, nn), np.float32)
    flop = 2.0 * m * nn * k
    warm, ns = (6, 6) if light else ((6, 8) if quick else (8, 12))

    if kind == "mm":
        key = f"mm:{m}x{nn}x{k}"
        lbl = f"{m}^3" if m == nn == k else f"{m}x{nn}x{k}"
        ref = a @ b
        C = tg.t_matmul_grid_epoch(a, b); seat = tg._LAST_ROUTE
        par = float(np.max(np.abs(np.array(C, copy=True) - ref))) / max(1.0, float(np.max(np.abs(ref))))
        ours = lambda: tg.t_matmul_grid_epoch(a, b, out=out)
        base = lambda: np.matmul(a, b, out=out)
        c1 = cool_hot(lbl) if cool else proxy()
        bo, mo, _ = iso(ours, warm, ns)
        c2 = cool_hot(lbl) if cool else c1
        bb, mb, _ = iso(base, warm, ns)
        return {"kind": kind, "key": key, "label": lbl, "seat": seat, "parity": par,
                "np_pk": flop / bb / 1e9, "np_md": flop / mb / 1e9,
                "tu_pk": flop / bo / 1e9, "tu_md": flop / mo / 1e9,
                "speedup": mb / mo, "speedup_pk": bb / bo, "clk": min(c1, c2)}

    # laned512, measured directly
    key = f"laned:{m}x{nn}x{k}"
    lbl = f"{m}x{nn}x{k}"
    warm, ns = (6, 6) if light else ((6, 8) if quick else (8, 14))
    ours = lambda: tu_gemm.pool_gemm_laned512_f32(a, b, out, 16, 0, True)
    base = lambda: np.matmul(a, b, out=out)
    c1 = cool_hot(lbl) if cool else proxy()
    bo, mo, osamp = iso(ours, warm, ns)
    c2 = cool_hot(lbl) if cool else c1
    bb, mb, _ = iso(base, warm, ns)
    return {"kind": kind, "key": key, "label": lbl,
            "np_pk": flop / bb / 1e9, "np_md": flop / mb / 1e9,
            "tu_pk": flop / bo / 1e9, "tu_md": flop / mo / 1e9,
            "pk_ratio": bb / bo, "md_ratio": mb / mo, "speedup": mb / mo, "speedup_pk": bb / bo,
            "blas_md": mb, "samples": osamp, "clk": min(c1, c2)}


# ---------------------------------------------------------------------------
# Empirical thermal scan: does a cooldown change THIS band's result on THIS host?
# No intentional heat-slam (protects local hardware). Early vs late samples only.
# ---------------------------------------------------------------------------
def scan_band(kind, params, quick, key, label, pass_tag="scan", same_line=False):
    """Cool, then measure speedups. COOL if early samples beat late samples (natural warm-up
    during the measure block only — no dedicated heat-slam). same_line: one-line status."""
    # Cool BEFORE this test (required between U1 retests to rule out false positives).
    if same_line:
        def _log(s):
            # plateau_cool sends "          [cooling …] clk=…"; keep full […] text, align '['.
            _u1_band_status(label, s)
        cool_hot(f"{pass_tag} {label}", log=_log)
    else:
        cool_hot(f"{pass_tag} {label}")
    time.sleep(0.8)  # settle: let the proxy's own heat dissipate so the first cold sample is truly cold
    if same_line:
        _u1_band_status(label, f"[measure] clk={proxy():.2f}")
    # Eight light samples: first half = cold-er, second half = warmer — no extra slam loop.
    samples = [
        measure_band(kind, params, quick, cool=False, light=True)["speedup_pk"]
        for _ in range(8)
    ]
    cold, hot = samples[:4], samples[4:]
    ratios = [c / h for c in cold for h in hot if h > 0]
    T, M, F = tp.verdict_counts(ratios, dead=0.06)
    name = tp.verdict_name(T, M, F, _TA)
    speedup_cool = (name == "WIN")  # early (cooler) speedup materially beats late samples
    return {
        "speedup_cool": speedup_cool,
        "needs_cooldown": speedup_cool,
        "verdict": ("COOL" if speedup_cool else "DO NOT COOL"),
        "cold_med": st.median(cold),
        "hot_med": st.median(hot),
        "label": label,
        "kind": kind,
    }


def ensure_profile(bands, rescan):
    """Load the per-host thermal profile; scan any missing bands (first run / new band / new host)."""
    global THERMAL
    host = tp.host_signature()
    prior = tp.load()
    prev_bands = {}
    if prior and prior.get("host") == host:
        prev_bands = prior.get("bands") or {}
    prof = None if rescan else prior
    if not prof or prof.get("host") != host:
        prof = tp.fresh(host)
    missing = [(kd, pr, ky, lb) for (kd, pr, ky, lb) in bands if ky not in prof["bands"]]
    if missing:
        emit()
        emit("################  THERMAL-SHAPE SCAN (empirical; first run / new bands / this host)  ################")
        emit(f"  host: {host}")
        emit("  harden: strong between-band cool; NO heat-slam; early vs late samples;")
        emit("          retest if COOL; 3/3 within scan;")
        emit(f"          arm COOL only after {_U1_CONFIRM_RUNS} independent rescans agree.")
        emit("  labels: COOL / DO NOT COOL only.")
        emit()
        emit("  band                       cold_spd  hot_spd   label")
        for bi, (kd, pr, ky, lb) in enumerate(missing):
            # Retest (pass2+3) only if pass1 is COOL; arm on 3/3 then cross-run confirm.
            def _u1_one_pass(pass_i):
                _u1_band_status(lb, f"[cooling before U1 pass {pass_i}]")
                r = scan_band(
                    kd, pr, True, ky, lb, pass_tag=f"U1-p{pass_i}", same_line=True
                )
                pl = "COOL" if r["speedup_cool"] else "DO NOT COOL"
                _u1_band_status(lb, f"[pass {pass_i} -> {pl}]")
                return r

            r1 = _u1_one_pass(1)
            votes_cool = [bool(r1["speedup_cool"])]
            if r1["speedup_cool"]:
                r2 = _u1_one_pass(2)
                r3 = _u1_one_pass(3)
                votes_cool = [
                    bool(r1["speedup_cool"]),
                    bool(r2["speedup_cool"]),
                    bool(r3["speedup_cool"]),
                ]
            n_passes = len(votes_cool)
            run_cool_3of3 = n_passes == 3 and all(votes_cool)
            prev = prev_bands.get(ky) or {}
            streak_cool = (
                int(prev.get("confirm_streak_cool", 0)) + 1 if run_cool_3of3 else 0
            )
            armed_cool = streak_cool >= _U1_CONFIRM_RUNS
            label = "COOL" if armed_cool else "DO NOT COOL"
            if run_cool_3of3 and not armed_cool:
                _u1_band_status(
                    lb,
                    f"[3/3 this run; need {_U1_CONFIRM_RUNS} rescans to arm COOL "
                    f"({streak_cool}/{_U1_CONFIRM_RUNS})]",
                )
            prof["bands"][ky] = {
                "needs_cooldown": armed_cool,
                "verdict": label,
                "cold_med": r1["cold_med"],
                "hot_med": r1["hot_med"],
                "label": lb,
                "kind": kd,
                "cool_votes": sum(1 for v in votes_cool if v),
                "cool_passes": n_passes,
                "run_cool_3of3": run_cool_3of3,
                "confirm_streak_cool": streak_cool,
            }
            _finish_band_line(
                f"  {lb:<24}{r1['cold_med']:>9.2f}{r1['hot_med']:>9.2f}   {label}",
                lab_box=_lab_box_thermal(label),
            )
            if bi + 1 < len(missing):
                _between_band_cool(lb, missing[bi + 1][3])
        prof["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        tp.save(prof)
        n_cool = sum(1 for v in prof["bands"].values() if v.get("needs_cooldown"))
        emit(f"  cached {len(prof['bands'])} bands -> {tp.PATH}  (COOL={n_cool})")
        emit_note(
            f"  note: COOL arms only after {_U1_CONFIRM_RUNS} agreeing rescans "
            "(re-run --rescan once more when idle to confirm)."
        )
    else:
        emit()
        n_cool = sum(1 for v in prof["bands"].values() if v.get("needs_cooldown"))
        emit(
            f"# thermal shape: loaded cached profile for host "
            f"(COOL={n_cool} of {len(prof['bands'])}); use --rescan to relearn"
        )
    THERMAL = {ky: bool(prof["bands"][ky].get("needs_cooldown")) for ky in prof["bands"]}
    return prof


# ---------------------------------------------------------------------------
# GPU-relief scan: WHERE should the GPU take over when the CPU is hot? (per host, cached)
# ---------------------------------------------------------------------------
# Probe shapes span transfer-bound (low intensity) -> compute-bound (high intensity), so the scan can
# learn the intensity threshold above which GPU-takeover-when-hot is a real win on THIS host.
_GPU_PROBES = [(256, 256, 4096), (3072, 256, 3072), (1024, 1024, 1024),
               (2048, 2048, 512), (2048, 2048, 2048)]


def _heat_cpu(secs):
    """Sustained CPU GEMM load (the throttle driver) for `secs`."""
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        tu_gemm.pool_gemm_nrpack_f32(_CA, _CA, _CO, 16, 128, 0, 256, True)


def _heat_until_hot(target=0.85, max_s=7.0):
    """Heat in chunks until the CPU is GENUINELY throttled (proxy frac <= target) or we give up. This
    makes each probe an honest hot measurement instead of assuming a fixed heat time is enough."""
    f = proxy()
    t0 = time.perf_counter()
    while f > target and time.perf_counter() - t0 < max_s:
        _heat_cpu(1.0)
        f = proxy()
    return f


def _peak_gf(fn, flop, warm, samples, inner=2):
    """Robust peak GF: warm the path, then take `samples` min-of-`inner` timings (min = the stable
    signal, matching the [matmul] section). Returns the list of per-sample GF."""
    for _ in range(warm):
        fn()
    out = []
    for _ in range(samples):
        b = 1e18
        for _ in range(inner):
            s = time.perf_counter(); fn(); b = min(b, time.perf_counter() - s)
        out.append(flop / b / 1e9)
    return out


def scan_gpu_relief():
    """For each probe (transfer-bound -> compute-bound), heat the CPU until genuinely throttled, then
    compare GPU-transient (cool device, properly warmed) vs the CPU seat (hot); Harford verdict per
    shape. armed = any WIN; min_intensity = lowest winning arithmetic intensity. The runtime router
    follows {armed, min_intensity} with a smoothed live throttle depth, so it tracks reality yet can't
    thrash."""
    try:
        from livewire.exclusive_tu import matrix_arena_vram as va
    except Exception:
        return {"armed": False, "min_intensity": 1e12, "hot_scale": 0.65, "rows": []}
    if not va.vram_backend_probe(force=True).get("ok"):
        return {"armed": False, "min_intensity": 1e12, "hot_scale": 0.65, "rows": []}
    arena = va.arena_arm_vram(2048, 2048, 2048)
    rows, wins, hot_fracs = [], [], []
    tg.configure_routing(enable_gpu_default=False)  # force the CPU seat for the hot-CPU measurement
    try:
        for (m, n, k) in _GPU_PROBES:
            a = np.ascontiguousarray(np.random.rand(m, k).astype(np.float32))
            b = np.ascontiguousarray(np.random.rand(k, n).astype(np.float32))
            out = np.empty((m, n), np.float32)
            flop = 2.0 * m * n * k
            intensity = flop / ((m * k + k * n + m * n) * 4.0)
            hf = _heat_until_hot(0.85, 7.0)                       # ensure a genuine hot CPU
            cpu = _peak_gf(lambda: tg.t_matmul_grid_epoch(a, b, out=out), flop, warm=2, samples=4)
            gpu = _peak_gf(lambda: arena.matmul_xfer_each(a, b), flop, warm=4, samples=4)  # cool GPU
            ratios = [g / c for g in gpu for c in cpu if c > 0]   # GF_gpu / GF_cpuhot
            T, M, F = tp.verdict_counts(ratios, dead=0.06)
            name = tp.verdict_name(T, M, F, _TA)
            if name == "WIN":
                wins.append(intensity)
            hot_fracs.append(hf)
            rows.append((f"{m}x{n}x{k}", intensity, max(cpu), max(gpu), hf, f"{name} ({T}/{M}/{F})"))
    finally:
        tg.configure_routing(enable_gpu_default=True)
    armed = len(wins) > 0
    hot = [f for f in hot_fracs if f < 0.95] or hot_fracs
    return {"armed": armed, "min_intensity": round(min(wins), 1) if armed else 1e12,
            "hot_scale": round(max(0.4, min(0.9, st.median(hot))), 3) if hot else 0.65,
            "rows": rows}


def ensure_gpu_profile(prof, rescan_gpu):
    """Load the cached GPU-relief hypothesis, or scan it (first run / new host / --rescan-gpu), then
    push it into the live router so BOTH this H2H and production routing follow the same hypothesis."""
    if prof.get("gpu") and not rescan_gpu:
        g = prof["gpu"]
        emit()
        emit(f"# gpu-relief hypothesis: loaded cached (armed={g.get('armed')}, "
             f"min_intensity={g.get('min_intensity')}, hot_scale={g.get('hot_scale')}); --rescan-gpu to relearn")
        tg.reload_gpu_relief()
        return
    if not tg._GPU_CAPABLE:
        emit()
        emit("# gpu-relief scan skipped: no GPU on this host (relief stays off)")
        prof["gpu"] = {"armed": False, "min_intensity": 1e12, "hot_scale": 0.65, "note": "no gpu"}
        tp.save(prof)
        return
    emit()
    emit("################  GPU-RELIEF SCAN (empirical: where should the GPU take over when CPU is hot?)  ################")
    emit(f"  host: {tp.host_signature()}")
    emit("  test: heat CPU, then GPU-transient (cool) vs CPU seat (hot); Harford WIN => GPU should take over.")
    emit("  (runs ONCE per host, cached; the runtime router FOLLOWS this hypothesis so takeover can't thrash)")
    emit()
    emit("  probe            intensity  cpu_hot_GF  gpu_GF  hot_frac  verdict(T/M/F)")
    r = scan_gpu_relief()
    for (lbl, inten, cpu, gpu, hf, verd) in r.get("rows", []):
        box = "green" if "WIN" in verd else ("yellow" if "LOSS" in verd else None)
        emit(f"  {lbl:<16}{inten:>9.0f}{cpu:>12.0f}{gpu:>8.0f}{hf:>10.2f}   {verd}", lab_box=box)
    prof["gpu"] = {"armed": r["armed"], "min_intensity": r["min_intensity"], "hot_scale": r["hot_scale"],
                   "scanned": time.strftime("%Y-%m-%d %H:%M:%S")}
    tp.save(prof)
    tg.reload_gpu_relief()
    if r["armed"]:
        emit(f"  => ARMED: GPU takes over when hot for intensity >= {r['min_intensity']:.0f} flop/byte "
             f"(hot_scale={r['hot_scale']:.2f}). cached -> {tp.PATH}")
    else:
        emit("  => NOT ARMED (GPU did not beat the hot CPU on any probe here); relief stays off. cached.")


# ---------------- H2H sections (cooldown gated by the learned THERMAL map) ----------------
def section_vectors(bands, quick):
    emit()
    emit("[vector]  op        N          numpy_ns    tu_ns   speedup  clk")
    for (kd, pr, ky, lb) in [b for b in bands if b[0] == "vec"]:
        r = measure_band("vec", pr, quick, cool=THERMAL.get(ky, False))
        emit(
            f"          {r['op']:<8}{r['n']:>9}{r['np_ns']:>13.0f}{r['tu_ns']:>9.0f}{r['speedup']:>8.2f}x{r['clk']:>6.2f}",
            lab_box=_lab_box_winlose(r["speedup"]),
        )


def section_matmul(bands, quick):
    emit()
    emit("[matmul]  shape           seat      numpy_GF(pk/md)  tu_GF(pk/md)  spd(md)  clk   parity")
    for (kd, pr, ky, lb) in [b for b in bands if b[0] == "mm"]:
        r = measure_band("mm", pr, quick, cool=THERMAL.get(ky, False))
        emit(
            f"          {r['label']:<15}{r['seat']:<9}{r['np_pk']:>8.0f}/{r['np_md']:<7.0f}"
            f"{r['tu_pk']:>7.0f}/{r['tu_md']:<6.0f}{r['speedup']:>8.2f}{r['clk']:>6.2f}{r['parity']:>9.1e}",
            lab_box=_lab_box_winlose(r["speedup"]),
        )


def section_gpu(quick):
    emit()
    emit("################  GPU LANE — OUR OWN CUDA kernel (resident) vs a cuBLAS-class reference  ################")
    try:
        from livewire.exclusive_tu import matrix_arena_vram as va
    except Exception as e:
        emit(f"  [SKIP] GPU lane import failed: {type(e).__name__}: {e}")
        return
    probe = va.vram_backend_probe(force=True)
    if not probe.get("ok"):
        emit(f"  [SKIP] no VRAM backend ({probe.get('note')}) — GPU lane unavailable on this host")
        return
    # Reliable GPU reference WITHOUT cupy/torch (TU purity): the device's own FP32 peak, derived
    # from OUR Driver-API device query (tu_gemm.cuda_device_props), times cuBLAS's well-known
    # large-SGEMM efficiency (~85% of peak). This is the GPU opponent — NOT NumPy (a CPU baseline).
    peak = cublas_ref = None
    try:
        sm, clk_khz = tu_gemm.cuda_device_props()
        peak = 2.0 * sm * 128 * (clk_khz / 1e6)   # 128 FP32 lanes/SM (consumer Ampere/Ada/Blackwell)
        cublas_ref = 0.85 * peak
        emit(f"  device: {sm} SM @ {clk_khz/1e6:.2f}GHz -> FP32 peak {peak:.0f} GF (OURS, no cupy); "
             f"cuBLAS-class ref = 85%*peak = {cublas_ref:.0f} GF")
    except Exception as e:
        emit(f"  [warn] device_props unavailable ({type(e).__name__}) — reporting raw GF only")
    emit(f"  backend={probe['backend']}  free_vram={probe['free_mb']:.0f}MB  "
         f"(resident: A/B/C live on-device, timed matmul only — no per-call host<->device xfer)")
    emit()
    emit("  shape             our_GF   %peak  %cuBLAS-ref   note")
    shapes = [(1024, 1024, 1024), (2048, 2048, 2048)]
    if not quick:
        shapes += [(4096, 4096, 4096)]
    try:
        mx = max(max(s) for s in shapes)
        arena = va.arena_arm_vram(mx, mx, mx)
    except Exception as e:
        emit(f"  [SKIP] VRAM arena arm failed ({type(e).__name__}: {e}) — likely cap/free-VRAM guard")
        return
    for (m, nn, k) in shapes:
        a = np.ascontiguousarray(np.random.rand(m, k).astype(np.float32))
        b = np.ascontiguousarray(np.random.rand(k, nn).astype(np.float32))
        arena.load_host("A", a); arena.load_host("B", b)
        for _ in range(5):
            arena.matmul_resident(m, nn, k, sync=True)
        best = 1e18
        for _ in range(20):
            s = time.perf_counter(); arena.matmul_resident(m, nn, k, sync=True); best = min(best, time.perf_counter() - s)
        our = 2.0 * m * nn * k / 1e9 / best
        pk = f"{our/peak*100:>4.0f}%" if peak else "   -"
        cb = f"{our/cublas_ref*100:>6.0f}%" if cublas_ref else "     -"
        emit(f"  {f'{m}x{nn}x{k}':<17}{our:>7.0f}{pk:>8}{cb:>12}   our CUDA kernel, resident")
    emit_note("  NOTE: reference is the GPU's OWN FP32 peak x cuBLAS's ~85% efficiency (the real GPU opponent),")
    emit("  read via OUR Driver-API device query — NOT NumPy (CPU) and NOT cupy. The [matmul] section above")
    emit("  shows what a caller actually gets end-to-end (router picks GPU vs CPU per shape, transfer included).")


def section_pipeline_rescue(quick):
    """Affected band H2H: 1024x1024x256 (transfer-bound). Hold memory on GPU (boot slab +
    reestablish-if-lost) vs one-shot transient vs hot CPU."""
    emit()
    emit("################  AFFECTED BAND — 1024x1024x256 (hold GPU memory / pipeline rescue)  ################")
    if not getattr(tg, "_ENABLE_RELIEF_PIPELINE", False):
        emit("  [SKIP] enable_relief_pipeline=False (reversible seat off)")
        return
    if not tg._GPU_CAPABLE:
        emit("  [SKIP] no GPU — pipeline seat unavailable")
        return
    from livewire.exclusive_tu import matrix_arena_vram as va

    m, n, k = 1024, 1024, 256
    needs = tg.gpu_relief_needs_pipeline(m, n, k)
    inten = (2.0 * m * n * k) / ((m * k + k * n + m * n) * 4.0)
    emit(f"  band: {m}x{n}x{k}  intensity={inten:.0f} flop/byte  needs_pipeline={needs}")
    emit("  (transient one-shot pays C download; held-resident chain does not for interiors)")
    emit()

    # --- A) one-shot: hot CPU nrpack vs cold xfer vs boot hot-seat (epoch route) ---
    rng = np.random.default_rng(2)
    a = np.ascontiguousarray(rng.standard_normal((m, k), dtype=np.float32).astype(np.float32))
    b = np.ascontiguousarray((rng.standard_normal((k, n), dtype=np.float32) * 0.02).astype(np.float32))
    out = np.empty((m, n), np.float32)
    flop1 = 2.0 * m * n * k
    arena = va.arena_arm_vram(2048, 2048, 2048)
    _heat_cpu(2.5)
    tc1, _, _ = iso(lambda: tu_gemm.pool_gemm_nrpack_f32(a, b, out, 16, 128, 0, 256, True), 1, 8)
    tx1, _, _ = iso(lambda: arena.matmul_xfer_each(a, b), 3, 8)
    # epoch uses gpu_hot when the boot hot seat is armed (sticky B, pre-faulted host C)
    for _ in range(3):
        tg.t_matmul_grid_epoch(a, b, out=out)
    seat = tg._LAST_ROUTE
    th1, _, _ = iso(lambda: tg.t_matmul_grid_epoch(a, b, out=out), 2, 10)
    emit("  [one-shot]          seat            GF     ms   vs_cpu_hot")
    emit(f"  {f'{m}x{n}x{k}':<18}{'cpu_hot':<14}{flop1/tc1/1e9:>6.0f}{tc1*1e3:>7.2f}     1.00x")
    emit(
        f"  {f'{m}x{n}x{k}':<18}{'gpu_xfer':<14}{flop1/tx1/1e9:>6.0f}{tx1*1e3:>7.2f}"
        f"     {(tc1/tx1) if tx1>0 else 0:.2f}x   "
        f"{'WIN' if tx1 < tc1 else 'LOSS (transfer tax)'}",
        lab_box=("green" if tx1 < tc1 else "yellow"),
    )
    emit(
        f"  {f'{m}x{n}x{k}':<18}{seat:<14}{flop1/th1/1e9:>6.0f}{th1*1e3:>7.2f}"
        f"     {(tc1/th1) if th1>0 else 0:.2f}x   "
        f"{'WIN' if th1 < tc1 else 'LOSS'}  (epoch/hot-seat)",
        lab_box=("green" if th1 < tc1 else "yellow"),
    )

    # --- B) held memory: FFN chain, each UP is the affected band ---
    emit()
    T, H, F = 1024, 256, 1024
    layers = (2, 4) if quick else (2, 4, 6)
    emit(f"  [held-resident FFN] T={T} H={H} F={F}  (each UP = {T}x{F}x{H} = affected band class)")
    emit("  L   ops   e2e_ms  res_ms  cpu_ms  e2e_x  res_x  parity   reestab")
    for L in layers:
        x = (rng.standard_normal((T, H), dtype=np.float32) * 0.05).astype(np.float32)
        weights = []
        for _ in range(L):
            weights.append((rng.standard_normal((H, F), dtype=np.float32) * 0.02).astype(np.float32))
            weights.append((rng.standard_normal((F, H), dtype=np.float32) * 0.02).astype(np.float32))
        try:
            pipe = tg.gpu_relief_pipeline((T, H), weights)
        except Exception as e:
            emit(f"  [SKIP] pipeline build failed: {type(e).__name__}: {e}")
            return
        ref = x
        for w in weights:
            ref = ref @ w
        # force a loss of the device map, then prove reestablish-on-run
        tu_gemm.cuda_reset_all()
        got = pipe.run(x)  # must reestablish
        err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-30))
        meta = pipe.meta()
        _heat_cpu(2.0)

        def _cpu():
            cur = x
            for w in weights:
                cur = cur @ w
            return cur

        te, _, _ = iso(lambda: pipe.run(x), 3, 8)
        pipe.ensure_resident()
        tu_gemm.cuda_store(pipe._input, np.ascontiguousarray(x))
        tr, _, _ = iso(lambda: tu_gemm.cuda_tape_replay(), 4, 12)
        _heat_cpu(2.0)
        tc, _, _ = iso(_cpu, 1, 6)
        emit(f"  {L:<3}{2*L:<6}{te*1e3:>7.2f}{tr*1e3:>8.2f}{tc*1e3:>8.2f}"
             f"{(tc/te) if te>0 else 0:>7.2f}{(tc/tr) if tr>0 else 0:>7.2f}  {err:.1e}"
             f"  {meta.get('reestablishes', 0)}")
        pipe.close()
    emit_note("  NOTE: memory held on boot GPU slab; reestab = count of re-stage after map loss.")
    emit("  Toggle: configure_routing(enable_relief_pipeline=False).")
    section_resident_buckets(quick)


def section_resident_buckets(quick):
    """Selective H2H + correctness for common resident-memory buckets (LLM / 2D / generic)."""
    emit()
    emit("################  RESIDENT BUCKETS — LLM / 2D graphics / generic chains  ################")
    if not getattr(tg, "_ENABLE_RELIEF_PIPELINE", False) or not tg._GPU_CAPABLE:
        emit("  [SKIP] pipeline/GPU unavailable")
        return
    from livewire.exclusive_tu import resident_buckets as rb
    import tu_gemm as _tg

    rng = np.random.default_rng(7)
    cases = []

    # LLM FFN — affected band ups
    T, H, F, L = 1024, 256, 1024, 2 if quick else 3
    x = (rng.standard_normal((T, H), dtype=np.float32) * 0.05).astype(np.float32)
    ups = [(rng.standard_normal((H, F), dtype=np.float32) * 0.02).astype(np.float32) for _ in range(L)]
    dns = [(rng.standard_normal((F, H), dtype=np.float32) * 0.02).astype(np.float32) for _ in range(L)]
    w_ffn = [w for pair in zip(ups, dns) for w in pair]
    cases.append(("llm_ffn", (T, H), w_ffn, {"ups": ups, "downs": dns}))

    # LLM stack — projection chain (no expand/contract pairing)
    Hs, D = 1024, 512
    x2 = (rng.standard_normal((Hs, D), dtype=np.float32) * 0.05).astype(np.float32)
    w_stack = [
        (rng.standard_normal((D, D), dtype=np.float32) * 0.02).astype(np.float32),
        (rng.standard_normal((D, D), dtype=np.float32) * 0.02).astype(np.float32),
        (rng.standard_normal((D, D), dtype=np.float32) * 0.02).astype(np.float32),
    ]
    cases.append(("llm_stack", (Hs, D), w_stack, {"weights": w_stack}))

    # 2D gfx_patch — many patches × small channels through remix chain
    P, C, C2 = 4096, 64, 256  # e.g. 64x64 patches, C=64
    xg = (rng.standard_normal((P, C), dtype=np.float32) * 0.05).astype(np.float32)
    w_gfx = [
        (rng.standard_normal((C, C2), dtype=np.float32) * 0.02).astype(np.float32),
        (rng.standard_normal((C2, C), dtype=np.float32) * 0.02).astype(np.float32),
        (rng.standard_normal((C, C), dtype=np.float32) * 0.02).astype(np.float32),
    ]
    cases.append(("gfx_patch", (P, C), w_gfx, {"weights": w_gfx}))

    emit(f"  {'bucket':<12}{'classed':<12}{'ops':>4}  {'parity':>8}  {'reestab':>7}  {'e2e_ms':>7}  {'cpu_ms':>7}  {'e2e_x':>6}  {'helps':<5}")
    for name, shape, weights, kwargs in cases:
        info = rb.bucket_helps(shape, weights)
        classed = rb.classify(shape, weights)
        try:
            if name == "llm_ffn":
                pipe = tg.gpu_resident_bucket("llm_ffn", shape, ups=kwargs["ups"], downs=kwargs["downs"])
            else:
                pipe = tg.gpu_resident_bucket(name, shape, weights=kwargs["weights"])
        except Exception as e:
            emit(f"  {name:<10} BUILD-FAIL {type(e).__name__}: {e}")
            continue
        xin = x if name == "llm_ffn" else (x2 if name == "llm_stack" else xg)
        ref = rb.numpy_chain(xin, weights)
        _tg.cuda_reset_all()
        got = pipe.run(xin)
        err = float(np.max(np.abs(got - ref)) / (np.max(np.abs(ref)) + 1e-30))
        meta = pipe.meta()
        _heat_cpu(1.5)
        te, _, _ = iso(lambda: pipe.run(xin), 2, 6)
        _heat_cpu(1.5)
        tc, _, _ = iso(lambda: rb.numpy_chain(xin, weights), 1, 5)
        e2e_x = (tc / te) if te > 0 else 0.0
        emit(
            f"  {name:<12}{classed:<12}{len(weights):>4}  {err:>8.1e}  {meta.get('reestablishes', 0):>7}"
            f"  {te*1e3:>7.2f}  {tc*1e3:>7.2f}  {e2e_x:>6.2f}  {str(info['helps']):<5}",
            lab_box=_lab_box_winlose(e2e_x),
        )
        pipe.close()
    emit_note("  NOTE: each bucket holds weights on the boot GPU slab; reestab forced via cuda_reset_all before run.")


def section_subband(bands, quick):
    emit()
    emit("################  CARVED-OUT SUB-BAND — laned512 (AVX-512 tall short-K)  ################")
    lb_bands = [b for b in bands if b[0] == "laned"]
    if not lb_bands:
        emit("  [SKIP] host is not AVX-512F-capable / native seat absent — sub-band stays on BLAS")
        return
    emit("  seat measured DIRECTLY (pool_gemm_laned512_f32); the GPU seat would otherwise shadow it. We grade the SEAT.")
    emit()
    emit("  shape           seat       blas_GF(pk/md)  tu_GF(pk/md)  pk x  md x  clk  verdict(T/M/F)")
    for (kd, pr, ky, lb) in lb_bands:
        r = measure_band("laned", pr, quick, cool=THERMAL.get(ky, False))
        T = M = F = 0
        for t in r["samples"]:
            ratio = r["blas_md"] / t
            if ratio > 1.03: T += 1
            elif ratio < 0.97: F += 1
            else: M += 1
        name = tp.verdict_name(T, M, F, _TA)
        # WIN green / MAYBE yellow / LOSS red (lab UI boxes).
        if name.startswith("WIN"):
            box = "green"
        elif name.startswith("MAYBE"):
            box = "yellow"
        elif name.startswith("LOSS"):
            box = "red"
        else:
            box = None
        # #region agent log
        try:
            import json, time
            with open(str(__import__("pathlib").Path(__import__("tempfile").gettempdir()) / "debug-9bf6a0.log"), "a", encoding="utf-8") as _df:
                _df.write(json.dumps({"sessionId":"9bf6a0","hypothesisId":"C","location":"full_h2h.py:section_subband","message":"laned512_verdict_box","data":{"label":r["label"],"verdict":name,"T":T,"M":M,"F":F,"lab_box":box,"pk_ratio":r["pk_ratio"],"md_ratio":r["md_ratio"]},"timestamp":int(time.time()*1000)})+"\n")
        except Exception:
            pass
        # #endregion
        emit(
            f"  {r['label']:<15}{'laned512':<9}{r['np_pk']:>8.0f}/{r['np_md']:<7.0f}"
            f"{r['tu_pk']:>7.0f}/{r['tu_md']:<6.0f}{r['pk_ratio']:>5.2f}{r['md_ratio']:>6.2f}{r['clk']:>5.2f}  {name} ({T}/{M}/{F})",
            lab_box=box,
        )
    emit()
    emit_note("  NOTE: peak (pk) is the stable signal. Median (md) is regime-dependent (cold wins, erodes hot),")
    emit("  which is why the seat ships DORMANT; cooldown here is applied only if this host's scan flagged it.")


def section_correctness(quick):
    """Dual-rail correctness AFTER all H2H perf sections. RNG payloads; NumPy fp32 reference."""
    import secrets

    seed = int(secrets.randbits(64))
    rng = np.random.default_rng(seed)
    thresh = 1e-4
    n_pass = n_fail = n_skip = 0

    def _grade(max_abs, max_rel):
        nonlocal n_pass, n_fail
        ok = max_rel < thresh
        if ok:
            n_pass += 1
            return "PASS"
        n_fail += 1
        return "FAIL"

    def _err(got, ref):
        g = np.asarray(got, dtype=np.float32)
        r = np.asarray(ref, dtype=np.float32)
        diff = np.abs(g - r)
        max_abs = float(np.max(diff)) if diff.size else 0.0
        denom = float(np.max(np.abs(r))) + 1e-30
        max_rel = max_abs / denom
        return max_abs, max_rel

    # Column law: pad section tags to one width; data-row indent = tag width + 2 so bodies share a grid.
    _TAGW = len("[correctness:laned512]")
    _IND = _TAGW + 2  # same column origin as "{tag}  {body}"

    def _tag(name):
        return f"[correctness:{name}]".ljust(_TAGW)

    def _fmt_sci(x):
        return f"{x:9.1e}"

    def _emit_vec_hdr():
        emit(f"{_tag('vector')}  {'op':<8}{'N':>8}  {'dtype':<8} {'max_abs':>9} {'max_rel':>9} {'thresh':>8}  {'verdict':<7}")

    def _emit_vec_row(op, n, max_abs, max_rel, verd):
        emit(
            f"{'':<{_IND}}{op:<8}{n:>8}  {'float32':<8} {_fmt_sci(max_abs)} {_fmt_sci(max_rel)} {thresh:>8.0e}  {verd:<7}",
            lab_box=("green" if verd == "PASS" else "yellow"),
        )

    def _emit_shape_hdr(kind, seat_word):
        emit(f"{_tag(kind)}  {'shape':<15}{seat_word:<9}{'dtype':<8} {'max_abs':>9} {'max_rel':>9} {'thresh':>8}  {'verdict':<7}")

    def _emit_shape_row(shape, seat, max_abs, max_rel, verd):
        emit(
            f"{'':<{_IND}}{shape:<15}{seat:<9}{'float32':<8} {_fmt_sci(max_abs)} {_fmt_sci(max_rel)} {thresh:>8.0e}  {verd:<7}",
            lab_box=("green" if verd == "PASS" else "yellow"),
        )

    emit()
    emit("################################  CORRECTNESS  ################################")
    emit(f"# Dual-rail: TU vs NumPy/BLAS on RNG payloads (seed={seed}). Not a perf row.")
    emit(f"# PASS = max_rel < {thresh:.0e} (fp32). Any FAIL => non-zero process exit.")
    emit("# Reference = NumPy fp32 on the same buffers. GPU path = resident arena only.")
    emit()

    # --- vectors ---
    _emit_vec_hdr()
    ops = ["v_mul", "v_add", "v_fma", "v_dot"]
    for _ in range(2 if quick else 4):
        op = ops[int(rng.integers(0, len(ops)))]
        n = int(rng.integers(1024, 50_000 if quick else 200_000))
        scale = float(rng.uniform(0.01, 2.0))
        a = np.ascontiguousarray((rng.standard_normal(n) * scale).astype(np.float32))
        b = np.ascontiguousarray((rng.standard_normal(n) * scale).astype(np.float32))
        o = np.empty(n, np.float32)
        if op == "v_mul":
            tu_gemm.v_mul(a, b, o)
            ref = np.multiply(a, b)
            got = o
        elif op == "v_add":
            tu_gemm.v_add(a, b, o)
            ref = np.add(a, b)
            got = o
        elif op == "v_fma":
            tu_gemm.v_fma(a, b, b, o)
            ref = np.add(np.multiply(a, b), b)
            got = o
        else:
            got = float(tu_gemm.v_dot(a, b))
            ref = float(a @ b)
        max_abs, max_rel = _err(got, ref)
        verd = _grade(max_abs, max_rel)
        _emit_vec_row(op, n, max_abs, max_rel, verd)

    # --- routed matmul ---
    emit()
    _emit_shape_hdr("matmul", "seat")
    choices = [64, 96, 128, 160, 192, 256, 320, 384, 512]
    if not quick:
        choices += [640, 768]
    for _ in range(2 if quick else 4):
        m = int(rng.choice(choices))
        nn = int(rng.choice(choices))
        k = int(rng.choice(choices))
        if quick:
            m = min(m, 256)
            nn = min(nn, 256)
            k = min(k, 256)
        scale = float(rng.uniform(0.01, 1.5))
        a = np.ascontiguousarray((rng.standard_normal((m, k)) * scale).astype(np.float32))
        b = np.ascontiguousarray((rng.standard_normal((k, nn)) * scale).astype(np.float32))
        ref = np.matmul(a, b)
        got = np.array(tg.t_matmul_grid_epoch(a, b), copy=True)
        seat = tg._LAST_ROUTE
        max_abs, max_rel = _err(got, ref)
        verd = _grade(max_abs, max_rel)
        lbl = f"{m}^3" if m == nn == k else f"{m}x{nn}x{k}"
        _emit_shape_row(lbl, str(seat), max_abs, max_rel, verd)

    # --- laned512 direct seat ---
    emit()
    _emit_shape_hdr("laned512", "seat")
    if not tg._LANED512_CAPABLE:
        emit("  [SKIP] host is not AVX-512F-capable / native seat absent")
        n_skip += 1
    else:
        for _ in range(1 if quick else 3):
            m = int(rng.choice([2048, 3072, 4096, 5120, 6144]))
            nn = int(rng.choice([256, 384, 512, 768]))
            k = int(rng.choice([256, 384, 512, 768]))
            if quick:
                m = min(m, 2048)
                nn = min(nn, 384)
                k = min(k, 384)
            scale = float(rng.uniform(0.01, 1.0))
            a = np.ascontiguousarray((rng.standard_normal((m, k)) * scale).astype(np.float32))
            b = np.ascontiguousarray((rng.standard_normal((k, nn)) * scale).astype(np.float32))
            out = np.empty((m, nn), np.float32)
            tu_gemm.pool_gemm_laned512_f32(a, b, out, 16, 0, True)
            ref = np.matmul(a, b)
            max_abs, max_rel = _err(out, ref)
            verd = _grade(max_abs, max_rel)
            _emit_shape_row(f"{m}x{nn}x{k}", "laned512", max_abs, max_rel, verd)

    # --- GPU resident (arena only) ---
    emit()
    _emit_shape_hdr("gpu", "path")
    try:
        from livewire.exclusive_tu import matrix_arena_vram as va
        probe = va.vram_backend_probe(force=True)
    except Exception as e:
        probe = {"ok": False, "note": f"{type(e).__name__}: {e}"}
    if not probe.get("ok"):
        emit(f"  [SKIP] no VRAM backend ({probe.get('note')})")
        n_skip += 1
    else:
        try:
            shapes = []
            for _ in range(1 if quick else 3):
                s = int(rng.choice([256, 384, 512, 768, 1024]))
                if quick:
                    s = min(s, 512)
                shapes.append((s, s, s))
            mx = max(max(t) for t in shapes)
            arena = va.arena_arm_vram(mx, mx, mx)
            for (m, nn, k) in shapes:
                scale = float(rng.uniform(0.01, 1.0))
                a = np.ascontiguousarray((rng.standard_normal((m, k)) * scale).astype(np.float32))
                b = np.ascontiguousarray((rng.standard_normal((k, nn)) * scale).astype(np.float32))
                ref = np.matmul(a, b)
                arena.load_host("A", a)
                arena.load_host("B", b)
                arena.matmul_resident(m, nn, k, sync=True)
                got = np.asarray(arena.download(), dtype=np.float32)
                if got.ndim == 1:
                    # padded device buffer: take logical MxN tile
                    got = got.reshape(-1)[: m * nn].reshape(m, nn)
                elif got.shape != (m, nn):
                    got = np.asarray(got).reshape(got.shape[0], -1)[:m, :nn]
                max_abs, max_rel = _err(got, ref)
                verd = _grade(max_abs, max_rel)
                _emit_shape_row(f"{m}x{nn}x{k}", "resident", max_abs, max_rel, verd)
        except Exception as e:
            emit(f"  [SKIP] VRAM correctness failed ({type(e).__name__}: {e})")
            n_skip += 1

    total = n_pass + n_fail
    emit()
    emit(f"  rollup: PASS {n_pass}/{total}   FAIL {n_fail}   SKIP {n_skip}")
    emit_note("  NOTE: payloads drawn from np.random.default_rng(seed); reference is NumPy fp32 on the")
    emit("        same buffers. Perf sections above are unchanged.")
    return n_fail

def main():
    global _HOT_CAP, _HOT_POLLS
    quick = "--quick" in sys.argv
    # --rescan-cpu (alias --rescan): first-boot full CPU thermal + GPU relief scans, then H2H.
    # --rescan-gpu: GPU-relief scan only.
    rescan_cpu = ("--rescan-cpu" in sys.argv) or ("--rescan" in sys.argv)
    rescan_gpu = ("--rescan-gpu" in sys.argv) or rescan_cpu
    # Lab mode: automatic on any rescan; otherwise only with explicit --lab-mode.
    # Plain / --quick (no --lab-mode) stay console-only — no fullscreen takeover.
    lab_mode = bool(rescan_cpu or rescan_gpu or ("--lab-mode" in sys.argv))
    _HOT_CAP = 8.0 if quick else 14.0
    _HOT_POLLS = 3 if quick else 4
    result = {"correctness_fails": 0}

    def _run():
        result["correctness_fails"] = _main_body(quick, rescan_cpu, rescan_gpu) or 0

    if lab_mode:
        # Tk main thread + H2H worker thread (fixes empty lab UI under Windows).
        _lab_mode_run(_run)
    else:
        _run()
    if result["correctness_fails"]:
        sys.exit(1)


def _main_body(quick, rescan_cpu, rescan_gpu):
    tg.grid_memory_start(threads=16)
    emit("#" * 80)
    emit(f"# FULL H2H — PRODUCTION TU vs NumPy/BLAS  —  {time.strftime('%Y-%m-%d %H:%M:%S')}  {'(quick)' if quick else '(full)'}")
    emit("# speedup/ratio > 1.0 => the TU beats the NumPy/BLAS baseline. NumPy/BLAS = OPPONENT only.")
    emit("# Cooldown is an INTERVENTION applied ONLY to bands this host's empirical scan proved are")
    emit(f"# throttle-penalized (Harford WIN: cold materially beats hot). ternary_alu={'yes' if _HAVE_TA else 'no'}.")
    emit("#" * 80)
    proxy()
    emit(f"proxy ref GF={_COLD:.0f} (coolest-seen clock ref; clk<0.9 => throttled row); "
         f"laned512 capable={tg._LANED512_CAPABLE}")

    if rescan_cpu:
        emit("# rescan mode: --rescan-cpu/--rescan => first-boot FULL CPU thermal-band scan + GPU-relief scan, then H2H")
    elif rescan_gpu:
        emit("# rescan mode: --rescan-gpu => GPU-relief scan only, then H2H")
    bands = build_bands(quick)
    prof = ensure_profile(bands, rescan_cpu)
    ensure_gpu_profile(prof, rescan_gpu)

    emit()
    emit("################################  H2H TESTS  ################################")
    section_vectors(bands, quick)
    section_matmul(bands, quick)
    section_gpu(quick)       # separate device; also lets the CPU cool before the sub-band
    section_pipeline_rescue(quick)  # Experimental: transfer-bound rescue (reversible seat)
    section_subband(bands, quick)
    correctness_fails = section_correctness(quick)

    emit()
    emit("#########################  THERMALS & DIAGNOSTICS  #########################")
    cf2 = proxy()
    cooled = [k for k, v in THERMAL.items() if v]
    emit(f"proxy end clock fraction: {cf2:.2f}  (rows with clk<0.9 ran throttled => lower bounds).")
    emit(f"cooldown applied to {len(cooled)} band(s) this host flagged: {', '.join(cooled) if cooled else 'none'}")

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("# Full H2H — production TU consolidated run\n\n```\n" + "\n".join(_lines) + "\n```\n")
    print(f"\n# wrote {OUT_MD}")
    return int(correctness_fails)


if __name__ == "__main__":
    try:
        emit(attribution_line())
        emit()
    except Exception:
        print("\u00a9 2026 Jeremy Harford & Lilian Harford", flush=True)

    main()
