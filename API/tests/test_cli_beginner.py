"""Full suite for beginner tensor CLI (flags, menu stdin, calculator).

Run from project root:
  set WET_TENSOR_ROOT=%CD%
  set PYTHONPATH=%CD%
  py -3.12 API/tests/test_cli_beginner.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOG = ROOT / "debug-9bf6a0.log"
PY = sys.executable


def _agent_log(case: str, message: str, data: dict) -> None:
    payload = {
        "sessionId": "9bf6a0",
        "runId": "cli-suite",
        "hypothesisId": "SUITE",
        "location": "test_cli_beginner.py",
        "message": message,
        "data": {"case": case, **data},
        "timestamp": int(time.time() * 1000),
    }
    with LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=True) + "\n")


def run_cli(
    args: list[str],
    *,
    stdin_text: str | None = None,
    expect: int = 0,
    env_extra: dict | None = None,
    case: str = "",
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["WET_TENSOR_ROOT"] = str(ROOT)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["TENSOR_CLI_NO_BROWSER"] = "1"
    env["TENSOR_CLI_BENCH_DRY"] = "1"
    env["TENSOR_CLI_INSTALL_DRY"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    if env_extra:
        env.update(env_extra)
    cmd = [PY, "-m", "tensor_surface", *args]
    _agent_log(case or " ".join(args), "spawn", {"cmd": cmd, "stdin": bool(stdin_text)})
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        text=True,
        capture_output=True,
        cwd=str(ROOT),
        env=env,
        encoding="utf-8",
        errors="replace",
    )
    ok = proc.returncode == expect
    _agent_log(
        case or " ".join(args),
        "result",
        {
            "expect": expect,
            "code": proc.returncode,
            "ok": ok,
            "stdout_tail": (proc.stdout or "")[-400:],
            "stderr_tail": (proc.stderr or "")[-400:],
        },
    )
    if not ok:
        raise AssertionError(
            f"FAIL {case!r} args={args} expect={expect} got={proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    return proc


def main() -> int:
    if LOG.is_file():
        LOG.unlink()
    _agent_log("suite", "start", {"root": str(ROOT), "py": PY})

    # --- non-interactive happy paths ---
    cases_ok = [
        (["--help"], 0, "help"),
        (["--version"], 0, "version"),
        (["--help-beginner"], 0, "help_beginner_flag"),
        (["help"], 0, "help_subcommand"),
        (["status"], 0, "status_sub"),
        (["--status"], 0, "status_flag"),
        (["smoke"], 0, "smoke_sub"),
        (["--smoke"], 0, "smoke_flag"),
        (["demo"], 0, "demo_sub"),
        (["--demo"], 0, "demo_flag"),
        (["docs"], 0, "docs_sub"),
        (["--docs"], 0, "docs_flag"),
        (["bench"], 0, "bench_sub_dry"),
        (["bench", "--quick"], 0, "bench_quick_dry"),
        (["--bench", "--quick"], 0, "bench_flag_dry"),
        (["install"], 0, "install_sub_dry"),
        (["--install"], 0, "install_flag_dry"),
        (["calc", "--size", "16", "--seed", "2"], 0, "calc_size"),
        (["--calc", "--size", "8"], 0, "calc_flag_size"),
        (["--size", "8"], 0, "size_implies_calc"),
    ]
    for args, expect, name in cases_ok:
        run_cli(args, expect=expect, case=name)

    # --- file I/O calculator ---
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        a = np.eye(4, dtype=np.float32)
        b = np.arange(16, dtype=np.float32).reshape(4, 4)
        a_npy = td_path / "A.npy"
        b_npy = td_path / "B.npy"
        c_npy = td_path / "C.npy"
        a_csv = td_path / "A.csv"
        b_csv = td_path / "B.csv"
        c_csv = td_path / "C.csv"
        np.save(a_npy, a)
        np.save(b_npy, b)
        np.savetxt(a_csv, a, delimiter=",")
        np.savetxt(b_csv, b, delimiter=",")

        run_cli(
            ["calc", "--a", str(a_npy), "--b", str(b_npy), "--out", str(c_npy)],
            case="calc_npy_roundtrip",
        )
        c = np.load(c_npy)
        assert c.shape == (4, 4), c.shape
        assert abs(float(c[0, 0]) - float(b[0, 0])) < 1e-3

        run_cli(
            ["calc", "--a", str(a_csv), "--b", str(b_csv), "--out", str(c_csv)],
            case="calc_csv_roundtrip",
        )
        assert c_csv.is_file()

        # shape mismatch -> exit 1
        bad = td_path / "bad.npy"
        np.save(bad, np.ones((2, 3), dtype=np.float32))
        run_cli(
            ["calc", "--a", str(a_npy), "--b", str(bad)],
            expect=1,
            case="calc_shape_mismatch",
        )

        # missing partner file args
        run_cli(["calc", "--a", str(a_npy)], expect=1, case="calc_a_without_b")

        # bad size
        run_cli(["calc", "--size", "0"], expect=1, case="calc_size_zero")
        run_cli(["calc", "--size", "99999"], expect=1, case="calc_size_huge")

        # missing file
        run_cli(
            ["calc", "--a", str(td_path / "nope.npy"), "--b", str(b_npy)],
            expect=1,
            case="calc_missing_file",
        )

    # --- interactive calculator (simulated stdin) ---
    calc_script = "\n".join(
        [
            "help",
            "status",
            "matmul 12",
            "matmul",
            "size",
            "8",
            "quit",
            "",
        ]
    )
    run_cli(["calc"], stdin_text=calc_script, case="calc_repl_simulated")

    # --- menu simulations (each choice once; skip real install/bench) ---
    menu_cases = [
        ("0\n", 0, "menu_exit"),
        ("9\n", 1, "menu_invalid"),
        ("2\n", 0, "menu_smoke"),
        ("3\n", 0, "menu_status"),
        ("4\n", 0, "menu_demo"),
        ("5\n", 0, "menu_docs"),
        ("6\n", 0, "menu_bench_dry"),
        ("1\n", 0, "menu_install_dry"),
        ("8\n", 0, "menu_help"),
        ("7\nhelp\nquit\n", 0, "menu_calc_then_quit"),
    ]
    for stdin, expect, name in menu_cases:
        run_cli([], stdin_text=stdin, expect=expect, case=name)
        run_cli(["--menu"], stdin_text=stdin, expect=expect, case=name + "_flag")
        run_cli(["menu"], stdin_text=stdin, expect=expect, case=name + "_sub")

    # --- TENSOR.cmd wrapper ---
    if sys.platform.startswith("win"):
        cmd_path = ROOT / "TENSOR.cmd"
        env = os.environ.copy()
        env["WET_TENSOR_ROOT"] = str(ROOT)
        env["PYTHONPATH"] = str(ROOT)
        env["TENSOR_CLI_NO_BROWSER"] = "1"
        env["TENSOR_CLI_BENCH_DRY"] = "1"
        env["TENSOR_CLI_INSTALL_DRY"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        _agent_log("TENSOR.cmd", "spawn", {})
        proc = subprocess.run(
            ["cmd", "/c", str(cmd_path), "smoke"],
            capture_output=True,
            text=True,
            cwd=str(ROOT),
            env=env,
            encoding="utf-8",
            errors="replace",
        )
        _agent_log(
            "TENSOR.cmd",
            "result",
            {"code": proc.returncode, "ok": proc.returncode == 0, "stdout_tail": (proc.stdout or "")[-300:]},
        )
        if proc.returncode != 0:
            raise AssertionError(f"TENSOR.cmd smoke failed: {proc.stdout}\n{proc.stderr}")

    # --- parse summary from log ---
    lines = LOG.read_text(encoding="utf-8").strip().splitlines()
    results = [json.loads(x) for x in lines if '"result"' in x or '"message": "result"' in x]
    fails = [r for r in results if r.get("data", {}).get("ok") is False]
    _agent_log(
        "suite",
        "complete",
        {"log_lines": len(lines), "result_events": len(results), "fails": len(fails)},
    )
    print("CLI_SUITE_OK", "cases_logged=", len(results), "log=", LOG)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except AssertionError as e:
        print("CLI_SUITE_FAIL", e, file=sys.stderr)
        _agent_log("suite", "fail", {"error": str(e)[:500]})
        raise SystemExit(1)
