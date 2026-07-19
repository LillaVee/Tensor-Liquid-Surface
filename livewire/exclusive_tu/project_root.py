"""Resolve Livewire Tensor Liquid Surface project root (portable)."""
from __future__ import annotations
import os
from pathlib import Path

_MARKER = ".tensor_surface_root"


def project_root() -> Path:
    env = os.environ.get("WET_TENSOR_ROOT", "").strip()
    if env:
        p = Path(env).expanduser().resolve()
        if p.is_dir():
            return p
        raise RuntimeError(f"WET_TENSOR_ROOT is set but not a directory: {p}")
    here = Path(__file__).resolve().parent
    for cand in [here, *here.parents]:
        if (cand / _MARKER).is_file() and (cand / "livewire").is_dir() and (cand / "DOCS").is_dir():
            return cand
    # fallback: livewire/exclusive_tu -> parents[2] == project root
    return Path(__file__).resolve().parents[2]


def data_dir() -> Path:
    """Writable data directory (thermal profiles, H2H markdown)."""
    env = os.environ.get("WET_TENSOR_DATA", "").strip()
    if env:
        p = Path(env).expanduser().resolve()
        p.mkdir(parents=True, exist_ok=True)
        return p
    d = project_root() / "livewire" / "exclusive_tu" / "data"
    d.mkdir(parents=True, exist_ok=True)
    return d


def debug_log_path(name: str = "debug-tensor.log") -> Path:
    """Session debug logs go to OS temp (not the project tree)."""
    import tempfile
    return Path(tempfile.gettempdir()) / name
