"""A2 Option A: atomize --pour writes under --surface (lab pour artifact)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLES = Path(
    r"C:/Users/lilla/Documents/GitHub/Wet/Livewire Endocrine Liquid Surface/symbol_tables"
)
DEBUG_LOG = Path(
    r"C:/Users/lilla/Documents/GitHub/Wet/Experiments/ternary_alu_report/debug-048558.log"
)

# Tonight distribute set (no razor; no rust compiler exception)
CASES = [
    ("python", "x=1", "sample.py"),
    ("javascript", "const x = 1;", "sample.js"),
    ("typescript", "const x = 1;", "sample.ts"),
    ("ruby", "x = 1", "sample.rb"),
    ("perl", "$x = 1;", "sample.pl"),
    ("php", "$x = 1;", "sample.php"),
    ("lua", "x = 1", "sample.lua"),
    ("shell", "x=1", "sample.sh"),
    ("powershell", "$x = 1", "sample.ps1"),
    ("r", "x <- 1", "sample.R"),
    ("julia", "x = 1", "sample.jl"),
    ("matlab", "x = 1", "sample.m"),
    ("octave", "x = 1", "sample.m"),
    ("tcl", "set x 1", "sample.tcl"),
    ("groovy", "def x = 1", "sample.groovy"),
    ("starlark", "x = 1", "sample.star"),
    ("clojure", "(def x 1)", "sample.clj"),
    ("scheme", "(define x 1)", "sample.scm"),
    ("racket", "(define x 1)", "sample.rkt"),
    ("elixir", "x = 1", "sample.ex"),
    ("erlang", "X = 1.", "sample.erl"),
    ("html", "<div>hi</div>", "sample.html"),
    ("css", "color: red;", "sample.css"),
    ("json", '{"a": 1}', "sample.json"),
    ("markdown", "# Title\n", "sample.md"),
]


def _dbg(msg: str, data: dict) -> None:
    # #region agent log
    try:
        with DEBUG_LOG.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "sessionId": "048558",
                        "runId": "a2-step5",
                        "hypothesisId": "W4",
                        "location": "check_pour.py",
                        "message": msg,
                        "data": data,
                        "timestamp": int(time.time() * 1000),
                    }
                )
                + "\n"
            )
    except OSError:
        pass
    # #endregion


def resolve_bin() -> Path:
    td = os.environ.get("CARGO_TARGET_DIR")
    cands = []
    if td:
        cands += [Path(td) / "debug" / "atomizer.exe", Path(td) / "debug" / "atomizer"]
    cands += [ROOT / "target" / "debug" / "atomizer.exe", ROOT / "target" / "debug" / "atomizer"]
    for c in cands:
        if c.is_file():
            return c
    return cands[0]


def main() -> int:
    bin_path = resolve_bin()
    if not bin_path.is_file():
        print(f"MISSING_BIN {bin_path}")
        return 2
    failed = 0
    with tempfile.TemporaryDirectory(prefix="a2_pour_") as tmp:
        surface = Path(tmp)
        for lang, source, path in CASES:
            cmd = [
                str(bin_path),
                "--symbol-tables",
                str(TABLES),
                "--surface",
                str(surface),
                "atomize",
                "--path",
                path,
                "--source",
                source,
                "--language",
                lang,
                "--pour",
            ]
            p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
            try:
                out = json.loads(p.stdout)
            except json.JSONDecodeError:
                failed += 1
                print(f"FAIL {lang} bad_json exit={p.returncode}")
                _dbg("pour_case", {"lang": lang, "ok": False, "reason": "bad_json"})
                continue
            pour_path = out.get("pour_path")
            side_ok = False
            if isinstance(pour_path, str):
                pp = Path(pour_path)
                side_file = pp.with_name(pp.stem + ".new_nodes.json")
                side_ok = side_file.is_file()
            ok = (
                p.returncode == 0
                and out.get("bind_status") == "bound"
                and out.get("language") == lang
                and isinstance(pour_path, str)
                and Path(pour_path).is_file()
                and out.get("pour_error") is None
                and (out.get("count") or 0) > 0
                and side_ok
            )
            _dbg(
                "pour_case",
                {
                    "lang": lang,
                    "ok": ok,
                    "exit": p.returncode,
                    "count": out.get("count"),
                    "pour_path": pour_path,
                    "side_ok": side_ok,
                    "files_under_surface": len(list(surface.rglob("*.json"))),
                },
            )
            if ok:
                print(f"OK {lang} pour={pour_path}")
            else:
                failed += 1
                print(
                    f"FAIL {lang} exit={p.returncode} lang={out.get('language')!r} "
                    f"pour_path={pour_path!r} err={out.get('pour_error')!r} side_ok={side_ok}"
                )
    total = len(CASES)
    print(f"SUMMARY pour_failed={failed}/{total}")
    _dbg("summary", {"failed": failed, "total": total})
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
