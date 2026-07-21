"""Compare Rust atomizer CLI to recorded goldens (A1c / A1-I)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = Path(
    r"C:/Users/lilla/Documents/GitHub/Wet/Livewire Endocrine Liquid Surface/symbol_tables"
)
DEBUG_LOG = Path(
    r"C:/Users/lilla/Documents/GitHub/Wet/Experiments/ternary_alu_report/debug-048558.log"
)


def _resolve_bin() -> Path:
    """Prefer CARGO_TARGET_DIR (sandbox may redirect cargo output)."""
    td = os.environ.get("CARGO_TARGET_DIR")
    candidates = []
    if td:
        tdp = Path(td)
        candidates.extend(
            [
                tdp / "debug" / "atomizer.exe",
                tdp / "debug" / "atomizer",
            ]
        )
    candidates.extend(
        [
            ROOT / "target" / "debug" / "atomizer.exe",
            ROOT / "target" / "debug" / "atomizer",
        ]
    )
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


BIN = _resolve_bin()


def _dbg(hypothesis_id: str, message: str, data: dict) -> None:
    # #region agent log
    try:
        line = {
            "sessionId": "048558",
            "runId": "a1i-goldens",
            "hypothesisId": hypothesis_id,
            "location": "check_goldens.py",
            "message": message,
            "data": data,
            "timestamp": int(time.time() * 1000),
        }
        with DEBUG_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")
    except OSError:
        pass
    # #endregion


def run_rust(source: str, path: str, language: str | None) -> dict:
    cmd = [
        str(BIN),
        "--symbol-tables",
        str(TABLES),
        "atomize",
        "--path",
        path,
        "--source",
        source,
    ]
    if language:
        cmd.extend(["--language", language])
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    if p.returncode not in (0, 1):
        raise RuntimeError(f"rust atomizer exit {p.returncode}: {p.stderr}")
    return json.loads(p.stdout)


def main() -> int:
    goldens = sorted((ROOT / "goldens").glob("*.json"))
    if not goldens:
        print("NO_GOLDENS")
        return 2
    if not BIN.is_file():
        print(f"MISSING_BIN {BIN} — run cargo build")
        return 2
    failed = 0
    for gpath in goldens:
        g = json.loads(gpath.read_text(encoding="utf-8"))
        oracle = g["oracle"]
        got = run_rust(g["source"], g["path"], g.get("language"))
        checks = [
            ("bind_status", oracle.get("bind_status"), got.get("bind_status")),
            ("language", oracle.get("language"), got.get("language")),
            ("count", oracle.get("count"), got.get("count")),
            ("fingerprint", oracle.get("fingerprint"), got.get("fingerprint")),
        ]
        op_ok = (oracle.get("opcodes") or []) == (got.get("opcodes") or [])
        kinds_ok = oracle.get("atoms_kinds") == [
            a.get("kind") for a in (got.get("atoms") or [])
        ]
        ok = all(a == b for _, a, b in checks) and op_ok and kinds_ok
        # #region agent log
        _dbg(
            "H1-H5",
            "golden_compare",
            {
                "id": g.get("id"),
                "ok": ok,
                "bind": got.get("bind_status"),
                "lang": got.get("language"),
                "count": got.get("count"),
                "op_ok": op_ok,
                "kinds_ok": kinds_ok,
                "payload_error": got.get("payload_error"),
                "oracle_bind": oracle.get("bind_status"),
                "oracle_count": oracle.get("count"),
            },
        )
        # #endregion
        if ok:
            print(f"OK {gpath.name}")
        else:
            failed += 1
            print(f"FAIL {gpath.name}")
            for name, a, b in checks:
                if a != b:
                    print(f"  {name}: oracle={a!r} got={b!r}")
            if not op_ok:
                print("  opcodes mismatch")
            if not kinds_ok:
                print(
                    f"  atoms_kinds oracle={oracle.get('atoms_kinds')!r} got={[a.get('kind') for a in (got.get('atoms') or [])]!r}"
                )
            if got.get("payload_error"):
                print(f"  payload_error={got.get('payload_error')}")
    print(f"SUMMARY failed={failed}/{len(goldens)}")
    # #region agent log
    _dbg("H1-H5", "summary", {"failed": failed, "total": len(goldens)})
    # #endregion
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
