"""Beginner-friendly CLI for Livewire Tensor Liquid Surface.

Menu when run with no args; flags/subcommands for scripting.
Includes a matrix calculator backed by the Tensor Unit.

Copyright © 2026 Jeremy Harford & Lilian Harford
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np

# #region agent log
_DEBUG_LOG = Path(__file__).resolve().parents[2] / "debug-9bf6a0.log"


def _agent_log(hypothesis_id: str, location: str, message: str, data: dict) -> None:
    try:
        payload = {
            "sessionId": "9bf6a0",
            "runId": "cli",
            "hypothesisId": hypothesis_id,
            "location": location,
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=True) + "\n")
    except Exception:
        pass


# #endregion


def _attribution() -> str:
    from tensor_surface import ATTRIBUTION

    return ATTRIBUTION


def _project_root() -> Path:
    from tensor_surface import _project_root as pr

    return pr()


def _how_to_fix(msg: str, fix: str) -> int:
    print()
    print("ERROR:", msg)
    print("HOW TO FIX:")
    print(fix)
    print()
    # #region agent log
    _agent_log("ERR", "cli.py:_how_to_fix", "user-facing error", {"msg": msg[:200]})
    # #endregion
    return 1


def _traced(name: str, fn):
    def wrapper(args: argparse.Namespace) -> int:
        # #region agent log
        _agent_log("TRACE", f"cli.py:{name}", "enter", {"cmd": name})
        # #endregion
        code = int(fn(args))
        # #region agent log
        _agent_log("TRACE", f"cli.py:{name}", "exit", {"cmd": name, "code": code})
        # #endregion
        return code

    return wrapper


def cmd_status(_: argparse.Namespace) -> int:
    from tensor_surface import __version__, boot

    print(_attribution())
    print("Livewire Tensor Liquid Surface - status")
    print("version:", __version__)
    root = _project_root()
    print("project_root:", root)
    prod = Path(os.environ.get("LOCALAPPDATA", "")) / "Wet" / "TensorSurface"
    if prod.is_dir() and (prod / ".tensor_surface_root").is_file():
        print("production_install:", prod)
    else:
        print("production_install: (not found under %LOCALAPPDATA%\\Wet\\TensorSurface)")
    try:
        tu = boot()
        st = tu.status()
        print("booted: True")
        print("tu_gemm:", st.get("tu_gemm"))
        print("cuda_available:", st.get("cuda_available"))
        tu.close()
    except Exception as e:
        return _how_to_fix(
            f"Could not boot Tensor Unit ({e!r}).",
            "Run:  tensor install\n"
            "Or from the repo:  INSTALL.cmd\n"
            "Then open a NEW terminal and try:  tensor status",
        )
    return 0


def cmd_smoke(_: argparse.Namespace) -> int:
    from tensor_surface import boot

    print(_attribution())
    print("Running a tiny check (64x64 matmul)...")
    try:
        tu = boot()
        a = np.eye(64, dtype=np.float32)
        b = np.eye(64, dtype=np.float32)
        c = tu.matmul(a, b)
        ok = c.shape == (64, 64) and abs(float(c[0, 0]) - 1.0) < 1e-4
        st = tu.status()
        tu.close()
    except Exception as e:
        return _how_to_fix(
            f"Smoke check failed ({e!r}).",
            "Run:  tensor install\nThen retry:  tensor smoke",
        )
    if not ok:
        return _how_to_fix("Smoke matmul result looked wrong.", "Re-run tensor install, then tensor smoke.")
    print("SMOKE_OK  cuda_available=", st.get("cuda_available"))
    print("You're good to go.")
    return 0


def cmd_demo(_: argparse.Namespace) -> int:
    from tensor_surface import boot

    print(_attribution())
    print("Demo: multiply two random 256x256 matrices with the Tensor Unit.")
    try:
        tu = boot()
        rng = np.random.default_rng(0)
        a = rng.standard_normal((256, 256), dtype=np.float32)
        b = rng.standard_normal((256, 256), dtype=np.float32)
        t0 = time.perf_counter()
        c = tu.matmul(a, b)
        dt = time.perf_counter() - t0
        st = tu.status()
        tu.close()
    except Exception as e:
        return _how_to_fix(f"Demo failed ({e!r}).", "Run:  tensor install   then   tensor demo")
    print(f"result shape: {c.shape}  dtype: {c.dtype}")
    print(f"sample C[0,0]: {float(c[0, 0]):.6g}")
    print(f"wall time: {dt * 1000:.2f} ms")
    print("cuda_available:", st.get("cuda_available"))
    print("Tip: try  tensor calc  for an interactive matrix calculator.")
    return 0


def cmd_docs(_: argparse.Namespace) -> int:
    root = _project_root()
    html = root / "DOCS" / "TENSOR_DOCUMENTATION.html"
    if not html.is_file():
        return _how_to_fix(
            f"Docs not found: {html}",
            "Make sure you are in a full Tensor Surface tree (or installed copy).",
        )
    print("Opening:", html)
    # Avoid popping a browser during automated tests
    if os.environ.get("TENSOR_CLI_NO_BROWSER", "").strip() in {"1", "true", "yes"}:
        print("TENSOR_CLI_NO_BROWSER=1 - skipped browser open")
        return 0
    try:
        webbrowser.open(html.resolve().as_uri())
    except Exception:
        if sys.platform.startswith("win"):
            os.startfile(str(html))  # type: ignore[attr-defined]
        else:
            return _how_to_fix("Could not open a browser.", f"Open this file yourself:\n  {html}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from tensor_surface import boot

    print(_attribution())
    extra = ["--quick"] if getattr(args, "quick", True) else []
    if getattr(args, "full", False):
        extra = []
    print("Launching full-h2h", " ".join(extra) or "(full suite)...")
    # Dry-run path for CLI suite (does not invent H2H results - only checks launch wiring)
    if os.environ.get("TENSOR_CLI_BENCH_DRY", "").strip() in {"1", "true", "yes"}:
        root = _project_root()
        script = root / "livewire" / "exclusive_tu" / "full_h2h.py"
        if not script.is_file():
            return _how_to_fix(f"full_h2h.py missing: {script}", "Use a full Tensor Surface tree.")
        print("TENSOR_CLI_BENCH_DRY=1 - launch path OK:", script)
        print("args would be:", extra)
        return 0
    try:
        tu = boot()
        code = tu.launch_h2h(*extra)
        tu.close()
    except Exception as e:
        return _how_to_fix(
            f"Could not launch benchmark ({e!r}).",
            "Install first:  tensor install\n"
            "Or run:  full-h2h --quick",
        )
    return int(code)


def cmd_install(_: argparse.Namespace) -> int:
    root = _project_root()
    installer = root / "install" / "install_tensor_surface.cmd"
    if not installer.is_file():
        return _how_to_fix(
            f"Installer not found: {installer}",
            "Run this from the Tensor Surface repo, or double-click INSTALL.cmd there.",
        )
    print(_attribution())
    print("Starting installer...")
    print("(This copies a production build under %LOCALAPPDATA%\\Wet\\TensorSurface)")
    if os.environ.get("TENSOR_CLI_INSTALL_DRY", "").strip() in {"1", "true", "yes"}:
        print("TENSOR_CLI_INSTALL_DRY=1 - installer path OK:", installer)
        return 0
    if sys.platform.startswith("win"):
        code = subprocess.call(["cmd", "/c", str(installer), "-SourceRoot", str(root)])
    else:
        ps1 = root / "install" / "install_tensor_surface.ps1"
        if not ps1.is_file():
            return _how_to_fix(
                "Windows installer scripts only are shipped today.",
                "On Linux: pip install -e API  with this tree on PYTHONPATH / WET_TENSOR_ROOT, "
                "and build or install a Linux tu_gemm wheel (see BUILD.md).",
            )
        code = subprocess.call(
            ["pwsh", "-File", str(ps1), "-SourceRoot", str(root)]
        )
    return int(code)


def cmd_help_beginner(_: argparse.Namespace) -> int:
    print(_attribution())
    print(
        """
Beginner help - Livewire Tensor Liquid Surface
==============================================

First time?
  1. tensor install          Install a production copy + PATH helpers
  2. Open a NEW terminal
  3. tensor smoke            Quick "does it work?" check
  4. tensor demo             Tiny demo matmul
  5. tensor calc             Matrix calculator (Tensor Unit)

Common commands
  tensor                 Interactive menu
  tensor status          Version, paths, GPU/CPU
  tensor docs            Open the HTML manual
  tensor bench --quick   Quick performance check (full-h2h)
  tensor calc --size 128 One-shot NxN matmul (random matrices)
  tensor calc --a A.npy --b B.npy --out C.npy

If something fails
  • Install Python 3.12 (Windows wheels are built for 3.12)
  • Run tensor install, then open a new terminal
  • GPU is optional - CPU still works; NVIDIA driver is not bundled
  • Read BUILD.md for rebuilding native wheels

More detail:  tensor docs
""".strip()
    )
    return 0


def _load_matrix(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        return np.ascontiguousarray(np.load(path), dtype=np.float32)
    if path.suffix.lower() in {".csv", ".txt"}:
        return np.ascontiguousarray(np.loadtxt(path, delimiter=","), dtype=np.float32)
    raise ValueError(f"Unsupported matrix file type: {path} (use .npy or .csv)")


def _save_matrix(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".npy":
        np.save(path, arr)
    elif path.suffix.lower() in {".csv", ".txt"}:
        np.savetxt(path, arr, delimiter=",")
    else:
        raise ValueError(f"Unsupported output type: {path} (use .npy or .csv)")


def _run_matmul(
    a: np.ndarray,
    b: np.ndarray,
    out_path: Optional[Path],
    *,
    quiet: bool = False,
) -> int:
    from tensor_surface import boot

    if a.ndim != 2 or b.ndim != 2:
        return _how_to_fix("Matrices must be 2-D.", "Check your --a / --b files or --size.")
    if a.shape[1] != b.shape[0]:
        return _how_to_fix(
            f"Shapes do not multiply: {a.shape} @ {b.shape}",
            "Inner dimensions must match (columns of A = rows of B).",
        )
    try:
        tu = boot()
        t0 = time.perf_counter()
        c = tu.matmul(a, b)
        dt = time.perf_counter() - t0
        st = tu.status()
        tu.close()
    except Exception as e:
        return _how_to_fix(f"Matmul failed ({e!r}).", "Run:  tensor smoke   or   tensor install")
    if out_path is not None:
        try:
            _save_matrix(out_path, c)
        except Exception as e:
            return _how_to_fix(f"Could not save {out_path} ({e!r}).", "Use --out result.npy or result.csv")
    if not quiet:
        print(f"C = A @ B   shape {c.shape}   wall {dt * 1000:.2f} ms")
        print(f"C[0,0]={float(c[0, 0]):.6g}  cuda_available={st.get('cuda_available')}")
        if out_path is not None:
            print("saved:", out_path.resolve())
        else:
            # small printable preview
            preview = c if max(c.shape) <= 8 else c[: min(4, c.shape[0]), : min(4, c.shape[1])]
            print("preview:")
            print(np.array2string(preview, precision=4, suppress_small=True))
            if max(c.shape) > 8:
                print("(showing top-left up to 4x4 - pass --out file.npy to save the full result)")
    return 0


def cmd_calc(args: argparse.Namespace) -> int:
    """Matrix calculator - flag mode or interactive REPL."""
    print(_attribution())
    size = getattr(args, "size", None)
    a_path = getattr(args, "a", None)
    b_path = getattr(args, "b", None)
    out = getattr(args, "out", None)
    seed = int(getattr(args, "seed", 0) or 0)
    interactive = getattr(args, "interactive", False)

    if a_path or b_path or size is not None:
        if size is not None:
            n = int(size)
            if n < 1 or n > 8192:
                return _how_to_fix("Size out of range.", "Use --size between 1 and 8192.")
            rng = np.random.default_rng(seed)
            a = rng.standard_normal((n, n), dtype=np.float32)
            b = rng.standard_normal((n, n), dtype=np.float32)
            print(f"Random {n}x{n} @ {n}x{n}  (seed={seed})")
        else:
            if not a_path or not b_path:
                return _how_to_fix(
                    "Need both --a and --b (or use --size N).",
                    "Example:  tensor calc --a A.npy --b B.npy --out C.npy",
                )
            try:
                a = _load_matrix(Path(a_path))
                b = _load_matrix(Path(b_path))
            except Exception as e:
                return _how_to_fix(
                    f"Could not load matrices ({e!r}).",
                    "Check --a / --b paths. Use .npy or .csv files.",
                )
        out_path = Path(out) if out else None
        return _run_matmul(a, b, out_path)

    # Interactive calculator
    print("Matrix calculator (Tensor Unit)")
    print("Commands:  matmul | status | help | quit")
    print("Tip:  tensor calc --size 64   or   tensor calc --a A.npy --b B.npy --out C.npy")
    print()
    while True:
        try:
            line = input("calc> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        low = line.lower()
        if low in {"q", "quit", "exit", "0"}:
            return 0
        if low in {"h", "help", "?"}:
            print(
                "matmul          prompt for size or file paths, then A @ B\n"
                "status          show Tensor Unit status\n"
                "quit            leave calculator\n"
                "Also non-interactive:\n"
                "  tensor calc --size 128\n"
                "  tensor calc --a A.npy --b B.npy --out C.npy"
            )
            continue
        if low == "status":
            cmd_status(args)
            continue
        if low.startswith("matmul"):
            parts = line.split()
            # matmul 64  OR matmul A.npy B.npy [out.npy]
            if len(parts) == 2 and parts[1].isdigit():
                n = int(parts[1])
                rng = np.random.default_rng(seed)
                a = rng.standard_normal((n, n), dtype=np.float32)
                b = rng.standard_normal((n, n), dtype=np.float32)
                _run_matmul(a, b, None)
                continue
            if len(parts) >= 3:
                ap, bp = Path(parts[1]), Path(parts[2])
                op = Path(parts[3]) if len(parts) >= 4 else None
                try:
                    _run_matmul(_load_matrix(ap), _load_matrix(bp), op)
                except Exception as e:
                    _how_to_fix(str(e), "Use .npy or .csv files; check paths.")
                continue
            # prompts
            mode = input("  size (number) or files? [size/files]: ").strip().lower() or "size"
            try:
                if mode.startswith("f"):
                    ap = Path(input("  path to A (.npy/.csv): ").strip())
                    bp = Path(input("  path to B (.npy/.csv): ").strip())
                    op_s = input("  path to save C (Enter to skip): ").strip()
                    op = Path(op_s) if op_s else None
                    _run_matmul(_load_matrix(ap), _load_matrix(bp), op)
                else:
                    n = int(input("  N for NxN random matrices: ").strip())
                    rng = np.random.default_rng(seed)
                    a = rng.standard_normal((n, n), dtype=np.float32)
                    b = rng.standard_normal((n, n), dtype=np.float32)
                    _run_matmul(a, b, None)
            except Exception as e:
                _how_to_fix(str(e), "Try again, or: tensor calc --size 64")
            continue
        print("Unknown command. Type  help")
    # interactive flag unused path
    if interactive:
        return 0
    return 0


def _menu() -> int:
    print(_attribution())
    print()
    print("Livewire Tensor Liquid Surface")
    print("Beginner menu - pick a number (or run with flags; see tensor --help)")
    print()
    print("  1) Install / repair")
    print("  2) Check that it works (smoke matmul)")
    print("  3) Show status (version, GPU, paths)")
    print("  4) Run a quick demo")
    print("  5) Open the docs")
    print("  6) Quick benchmark (full-h2h --quick)")
    print("  7) Matrix calculator")
    print("  8) Help / common fixes")
    print("  0) Exit")
    print()
    try:
        choice = input("Choice: ").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return 0
    ns = argparse.Namespace(quick=True, full=False, size=None, a=None, b=None, out=None, seed=0, interactive=True)
    mapping = {
        "1": cmd_install,
        "2": cmd_smoke,
        "3": cmd_status,
        "4": cmd_demo,
        "5": cmd_docs,
        "6": cmd_bench,
        "7": cmd_calc,
        "8": cmd_help_beginner,
        "0": lambda _a: 0,
    }
    fn = mapping.get(choice)
    if fn is None:
        print("Please enter a number from the list.")
        return 1
    # #region agent log
    _agent_log("CLI", "cli.py:_menu", "menu choice", {"choice": choice})
    # #endregion
    return int(fn(ns))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="tensor",
        description="Beginner-friendly CLI for Livewire Tensor Liquid Surface "
        "(menu, status, demo, docs, bench, and matrix calculator).",
    )
    p.add_argument("--version", action="store_true", help="Print version and exit")

    # Flag aliases (no subcommand)
    p.add_argument("--menu", action="store_true", help="Show interactive menu")
    p.add_argument("--install", action="store_true", help="Run installer")
    p.add_argument("--smoke", action="store_true", help="Tiny matmul smoke check")
    p.add_argument("--status", action="store_true", help="Show status")
    p.add_argument("--demo", action="store_true", help="Quick demo matmul")
    p.add_argument("--docs", action="store_true", help="Open HTML docs")
    p.add_argument("--bench", action="store_true", help="Run full-h2h benchmark")
    p.add_argument("--quick", action="store_true", help="With --bench: quick mode (default for menu)")
    p.add_argument("--full", action="store_true", help="With --bench: full suite")
    p.add_argument("--calc", action="store_true", help="Open matrix calculator (or use with calc flags)")
    p.add_argument("--help-beginner", action="store_true", help="Plain-English help")

    # Calculator flags usable with --calc or calc subcommand
    p.add_argument("--size", type=int, default=None, help="Calculator: random NxN matmul")
    p.add_argument("--a", dest="a", default=None, help="Calculator: matrix A (.npy/.csv)")
    p.add_argument("--b", dest="b", default=None, help="Calculator: matrix B (.npy/.csv)")
    p.add_argument("--out", dest="out", default=None, help="Calculator: save result path")
    p.add_argument("--seed", type=int, default=0, help="Calculator: RNG seed for --size")

    sub = p.add_subparsers(dest="command")

    sub.add_parser("menu", help="Interactive menu")
    sub.add_parser("install", help="Install / repair production copy")
    sub.add_parser("smoke", help="Check that it works")
    sub.add_parser("status", help="Show status")
    sub.add_parser("demo", help="Quick demo")
    sub.add_parser("docs", help="Open docs")
    sub.add_parser("help", help="Beginner help")

    p_bench = sub.add_parser("bench", help="Run full-h2h")
    p_bench.add_argument("--quick", action="store_true", default=True)
    p_bench.add_argument("--full", action="store_true")

    p_calc = sub.add_parser("calc", help="Matrix calculator (interactive or flags)")
    p_calc.add_argument("--size", type=int, default=None)
    p_calc.add_argument("--a", dest="a", default=None)
    p_calc.add_argument("--b", dest="b", default=None)
    p_calc.add_argument("--out", dest="out", default=None)
    p_calc.add_argument("--seed", type=int, default=0)
    p_calc.add_argument("-i", "--interactive", action="store_true")

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    argv_list: List[str] = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(argv_list)

    # #region agent log
    _agent_log("CLI", "cli.py:main", "cli invoke", {"argv": argv_list, "command": getattr(args, "command", None)})
    # #endregion

    if args.version:
        from tensor_surface import __version__

        print(__version__)
        return 0

    ns = args
    # Normalize bench quick/full on top-level flags
    if not hasattr(ns, "quick"):
        ns.quick = True
    if getattr(ns, "full", False):
        ns.quick = False

    # Flag modes (traced enter/exit for suite debugging)
    if args.help_beginner:
        return _traced("help_beginner", cmd_help_beginner)(ns)
    if args.install or args.command == "install":
        return _traced("install", cmd_install)(ns)
    if args.smoke or args.command == "smoke":
        return _traced("smoke", cmd_smoke)(ns)
    if args.status or args.command == "status":
        return _traced("status", cmd_status)(ns)
    if args.demo or args.command == "demo":
        return _traced("demo", cmd_demo)(ns)
    if args.docs or args.command == "docs":
        return _traced("docs", cmd_docs)(ns)
    if args.bench or args.command == "bench":
        if args.command == "bench" and getattr(args, "full", False):
            ns.quick = False
        elif args.bench and args.full:
            ns.quick = False
        elif args.bench and args.quick:
            ns.quick = True
        elif args.command == "bench":
            ns.quick = not bool(getattr(args, "full", False))
        else:
            ns.quick = True
        return _traced("bench", cmd_bench)(ns)
    if args.calc or args.command == "calc" or args.size is not None or args.a or args.b:
        return _traced("calc", cmd_calc)(ns)
    if args.menu or args.command == "menu":
        return _traced("menu", lambda _a: _menu())(ns)
    if args.command == "help":
        return _traced("help_beginner", cmd_help_beginner)(ns)

    # No args -> menu
    if not argv_list:
        return _traced("menu", lambda _a: _menu())(ns)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
