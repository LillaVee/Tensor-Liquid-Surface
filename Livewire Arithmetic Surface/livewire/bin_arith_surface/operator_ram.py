"""Operator-corpus RAM hot path (ported from Memory neuro_grep_lease dual-role pattern).

Role mapping for Arith / Bin-Arith / Logos / Bin-Logos:
  Search/query (hot)  ? serve operator dump from pinned shm + process RAM (_DUMP_DOC_RAM).
                        No hex REGION_READ, no digest recompute, no disk witnesses.
  Idle/optimize       ? optional persist_disk=True flush; never interleaved on warm fire.

Lives in THIS surface package only (not Memory Surface).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path
import tempfile
from typing import Any, Dict, Optional

# Surface-local config (LEASE_PEER / SURFACE_NAME)
from .config import SURFACE_NAME  # type: ignore
try:
    from .config import LEASE_PEER  # type: ignore
except ImportError:  # pragma: no cover
    LEASE_PEER = SURFACE_NAME

# Operator corpora are tiny (~0.5 KiB); pin a modest singleton (Memory search uses 500 MiB).
OPERATOR_RAM_BYTES = int(os.environ.get("OPERATOR_RAM_BYTES", str(4 * 1024 * 1024)))
OPERATOR_RAM_TTL_SEC = 365 * 24 * 3600
WRITE_CHUNK = 256 * 1024

_OPERATOR_SURFACE: Optional[Dict[str, Any]] = None
_LAST_LEASE_RAM: Optional[Dict[str, Any]] = None
_DUMP_DOC_RAM: Optional[Dict[str, Any]] = None
_WITNESSES_RAM: Dict[str, Dict[str, Any]] = {}
_OPTIMIZE_PAUSED: bool = False

_DEBUG_LOG = Path(tempfile.gettempdir()) / "debug-surface.log"
_SESSION = "a53383"


def _dbg(message: str, *, hypothesisId: str = "ORAM", **data: Any) -> None:
    # RAM default silent. Set LIVEWIRE_DISK_DEBUG=1 to simulate/debug on disk.
    if os.environ.get("LIVEWIRE_DISK_DEBUG", "").strip().lower() not in ("1", "true", "yes"):
        return
    # #region agent log
    try:
        row = {
            "sessionId": _SESSION,
            "runId": "operator-ram",
            "hypothesisId": hypothesisId,
            "timestamp": int(time.time() * 1000),
            "location": f"{SURFACE_NAME}/operator_ram.py",
            "message": message,
            "data": {"surface": SURFACE_NAME, "peer": LEASE_PEER, **data},
        }
        with _DEBUG_LOG.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        pass
    # #endregion


def _central_on_path() -> None:
    # Walk up to Wet, then Central ? packages sit under Livewire * Surface/livewire/<pkg>
    here = Path(__file__).resolve()
    wet = None
    for p in here.parents:
        if (p / "Livewire Central Liquid Surface").is_dir():
            wet = p
            break
    if wet is None:
        wet = Path(__file__).resolve().parents[4]  # Wet monorepo parent if present
    central = wet / "Livewire Central Liquid Surface"
    mem = wet / "Livewire Memory Liquid Surface"
    for root in (central, mem):
        s = str(root)
        if s not in sys.path:
            sys.path.insert(0, s)


def _import_region_lease():
    _central_on_path()
    from livewire_memory import region_lease  # type: ignore

    return region_lease


def get_last_lease_witness() -> Optional[Dict[str, Any]]:
    return dict(_LAST_LEASE_RAM) if _LAST_LEASE_RAM else None


def remember_witness(name: str, doc: Dict[str, Any]) -> None:
    _WITNESSES_RAM[str(name)] = dict(doc)


def load_witness(name: str) -> Optional[Dict[str, Any]]:
    key = str(name)
    if key in _WITNESSES_RAM:
        return dict(_WITNESSES_RAM[key])
    # Idle/disk fallback only ? hot search must not rely on this.
    recall = Path(__file__).resolve().parent / "recall" / f"{key}.json"
    if recall.is_file():
        try:
            return json.loads(recall.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def write_witness(name: str, doc: Dict[str, Any], *, persist_disk: bool = False) -> Dict[str, Any]:
    remember_witness(name, doc)
    if persist_disk:
        recall = Path(__file__).resolve().parent / "recall"
        recall.mkdir(parents=True, exist_ok=True)
        path = recall / f"{name}.json"
        path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        return {"ok": True, "persist_disk": True, "path": str(path)}
    return {"ok": True, "persist_disk": False}


def pause_optimize(*, query_id: str = "", reason: str = "search", persist_disk: bool = False) -> None:
    global _OPTIMIZE_PAUSED
    _OPTIMIZE_PAUSED = True
    if persist_disk:
        flag = Path(__file__).resolve().parent / "recall" / "optimize_paused.flag"
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text(f"{query_id}:{reason}\n", encoding="utf-8")
    _dbg("pause_optimize", query_id=query_id, reason=reason, persist_disk=persist_disk)


def resume_optimize(*, persist_disk: bool = False) -> None:
    global _OPTIMIZE_PAUSED
    _OPTIMIZE_PAUSED = False
    if persist_disk:
        flag = Path(__file__).resolve().parent / "recall" / "optimize_paused.flag"
        if flag.is_file():
            flag.unlink(missing_ok=True)


def is_paused() -> bool:
    if _OPTIMIZE_PAUSED:
        return True
    flag = Path(__file__).resolve().parent / "recall" / "optimize_paused.flag"
    return flag.is_file()


def ensure_operator_ram_surface(*, force_new: bool = False) -> Dict[str, Any]:
    """Allocate ONE long-lived shm operator surface per process; reuse thereafter."""
    global _OPERATOR_SURFACE
    region_lease = _import_region_lease()
    if _OPERATOR_SURFACE and not force_new:
        lid = str(_OPERATOR_SURFACE.get("lease_id") or "")
        if lid:
            st = region_lease.dispatch("STAT", {"lease_id": lid})
            if st.get("ok"):
                _dbg("ensure_reuse", hypothesisId="ORAM1", lease_id=lid, bytes=OPERATOR_RAM_BYTES)
                return {"ok": True, "reused": True, **_OPERATOR_SURFACE}
    reserve = region_lease.dispatch(
        "RESERVE",
        {
            "peer": "memory",
            "bytes": OPERATOR_RAM_BYTES,
            "mode": "rw",
            "backend": "shm",
            "program_id": f"{SURFACE_NAME}_operator_ram",
            "ttl_sec": OPERATOR_RAM_TTL_SEC,
        },
    )
    if not reserve.get("ok"):
        return {"ok": False, "stage": "RESERVE", "detail": reserve}
    desc = reserve.get("descriptor") or {}
    _OPERATOR_SURFACE = {
        "lease_id": str(desc.get("lease_id") or ""),
        "epoch": int(desc.get("epoch") or 1),
        "bytes": OPERATOR_RAM_BYTES,
        "peer_writer": "memory",
    }
    _dbg(
        "ensure_allocated",
        hypothesisId="ORAM1",
        lease_id=_OPERATOR_SURFACE["lease_id"],
        bytes=OPERATOR_RAM_BYTES,
    )
    return {"ok": True, "reused": False, **_OPERATOR_SURFACE}


def _write_payload(lease_id: str, epoch: int, payload: bytes) -> Dict[str, Any]:
    region_lease = _import_region_lease()
    offset = 0
    while offset < len(payload):
        chunk = payload[offset : offset + WRITE_CHUNK]
        wr = region_lease.dispatch(
            "WRITE",
            {
                "lease_id": lease_id,
                "peer": "memory",
                "epoch": epoch,
                "offset": offset,
                "hex": chunk.hex(),
            },
        )
        if not wr.get("ok"):
            return {"ok": False, "stage": "WRITE", "detail": wr, "offset": offset}
        offset += len(chunk)
    commit = region_lease.dispatch(
        "COMMIT", {"lease_id": lease_id, "peer": "memory", "epoch": epoch}
    )
    if not commit.get("ok"):
        return {"ok": False, "stage": "COMMIT", "detail": commit}
    attach = region_lease.dispatch(
        "ATTACH", {"lease_id": lease_id, "peer": LEASE_PEER, "mode": "ro"}
    )
    if not attach.get("ok"):
        return {"ok": False, "stage": "ATTACH", "detail": attach}
    return {"ok": True}


def dump_operator_doc_to_lease(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Cold/rebuild: overwrite pinned surface in place; fill _DUMP_DOC_RAM + digest."""
    global _LAST_LEASE_RAM, _DUMP_DOC_RAM
    pause_optimize(reason="operator_dump", persist_disk=False)
    t_build = time.perf_counter()
    payload = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    build_ms = round((time.perf_counter() - t_build) * 1000.0, 3)
    # cold build is in-process JSON only ? disk pour_ms stays 0 for ops units
    pour_ms = 0.0
    if len(payload) + 64 > OPERATOR_RAM_BYTES:
        return {
            "ok": False,
            "error": "operator_doc_exceeds_ram_budget",
            "payload_bytes": len(payload),
            "budget": OPERATOR_RAM_BYTES,
        }
    ens = ensure_operator_ram_surface()
    if not ens.get("ok"):
        return ens
    lease_id = str(ens["lease_id"])
    epoch = int(ens.get("epoch") or 1)
    t_w = time.perf_counter()
    wrote = _write_payload(lease_id, epoch, payload)
    lease_write_ms = round((time.perf_counter() - t_w) * 1000.0, 3)
    if not wrote.get("ok"):
        return wrote
    dump_digest = hashlib.sha256(payload).hexdigest()
    # refill parsed corpus in process RAM (hot path must not hex-READ this back)
    _DUMP_DOC_RAM = dict(doc)
    _LAST_LEASE_RAM = {
        "lease_id": lease_id,
        "epoch": epoch,
        "payload_bytes": len(payload),
        "payload_length": len(payload),
        "dump_digest": dump_digest,
        "cell_count": len((doc.get("operators") or {})),
        "root": SURFACE_NAME,
        "root_key": SURFACE_NAME,
        "peer": LEASE_PEER,
        "surface": SURFACE_NAME,
    }
    write_witness("last_operator_lease", _LAST_LEASE_RAM, persist_disk=False)
    _dbg(
        "dump_ok",
        hypothesisId="ORAM2",
        lease_id=lease_id,
        payload_bytes=len(payload),
        pour_ms=pour_ms,
        build_ms=build_ms,
        lease_write_ms=lease_write_ms,
        dump_digest=dump_digest[:16],
        reused_surface=bool(ens.get("reused")),
    )
    return {
        "ok": True,
        "lease_id": lease_id,
        "epoch": epoch,
        "payload_bytes": len(payload),
        "dump_ms": round(build_ms + lease_write_ms, 3),
        "pour_ms": pour_ms,
        "build_ms": build_ms,
        "lease_write_ms": lease_write_ms,
        "dump_digest": dump_digest,
        "from_ram_seeded": True,
        "peer": LEASE_PEER,
    }


def read_operator_doc_from_lease(
    lease_id: str, *, payload_bytes: Optional[int] = None
) -> Dict[str, Any]:
    """Warm: return _DUMP_DOC_RAM when lease matches; hex READ is cold recovery only."""
    global _DUMP_DOC_RAM
    t_all = time.perf_counter()
    if (
        _DUMP_DOC_RAM is not None
        and _LAST_LEASE_RAM
        and str(_LAST_LEASE_RAM.get("lease_id") or "") == str(lease_id)
    ):
        total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)
        _dbg(
            "read_dump_stages",
            hypothesisId="ORAM3",
            lease_id=lease_id,
            from_ram=True,
            hex_ms=0.0,
            parse_ms=0.0,
            read_dispatch_ms=0.0,
            total_ms=total_ms,
            cell_count=len((_DUMP_DOC_RAM.get("operators") or {})),
            dump_digest_ms=0.0,
        )
        return {
            "ok": True,
            "doc": _DUMP_DOC_RAM,
            "read_ms": total_ms,
            "bytes": int(_LAST_LEASE_RAM.get("payload_bytes") or 0),
            "from_ram": True,
            "dump_digest": _LAST_LEASE_RAM.get("dump_digest"),
        }

    # Cold recovery: ATTACH/READ/parse then refill RAM
    region_lease = _import_region_lease()
    t_rd = time.perf_counter()
    stat = region_lease.dispatch("STAT", {"lease_id": lease_id})
    if not stat.get("ok"):
        return {"ok": False, "stage": "STAT", "detail": stat}
    desc = stat.get("descriptor") or {}
    epoch = int(desc.get("epoch") or 1)
    region_len = int(desc.get("length") or 0)
    total = (
        payload_bytes
        if payload_bytes is not None and payload_bytes <= region_len
        else region_len
    )
    attachers = list(desc.get("attachers") or [])
    if LEASE_PEER not in attachers:
        att = region_lease.dispatch(
            "ATTACH", {"lease_id": lease_id, "peer": LEASE_PEER, "mode": "ro"}
        )
        if not att.get("ok"):
            return {"ok": False, "stage": "ATTACH", "detail": att}
    buf = bytearray()
    off = 0
    t_hex = time.perf_counter()
    while off < total:
        n = min(WRITE_CHUNK, total - off)
        rd = region_lease.dispatch(
            "READ",
            {
                "lease_id": lease_id,
                "peer": LEASE_PEER,
                "epoch": epoch,
                "offset": off,
                "n": n,
            },
        )
        if not rd.get("ok"):
            return {"ok": False, "stage": "READ", "detail": rd, "offset": off}
        buf.extend(bytes.fromhex(str(rd.get("hex") or "")))
        off += int(rd.get("n") or n)
    hex_ms = round((time.perf_counter() - t_hex) * 1000.0, 3)
    read_dispatch_ms = round((time.perf_counter() - t_rd) * 1000.0, 3)
    t_parse = time.perf_counter()
    raw = buf.decode("utf-8", errors="replace").lstrip("\ufeff")
    try:
        doc, _end = json.JSONDecoder().raw_decode(raw)
    except json.JSONDecodeError:
        doc = json.loads(raw.rstrip("\x00").strip())
    parse_ms = round((time.perf_counter() - t_parse) * 1000.0, 3)
    _DUMP_DOC_RAM = dict(doc)
    digest = hashlib.sha256(bytes(buf[: int(payload_bytes or len(buf))])).hexdigest()
    if _LAST_LEASE_RAM and str(_LAST_LEASE_RAM.get("lease_id")) == str(lease_id):
        _LAST_LEASE_RAM["dump_digest"] = digest
    total_ms = round((time.perf_counter() - t_all) * 1000.0, 3)
    _dbg(
        "read_dump_stages",
        hypothesisId="ORAM3",
        lease_id=lease_id,
        from_ram=False,
        hex_ms=hex_ms,
        parse_ms=parse_ms,
        read_dispatch_ms=read_dispatch_ms,
        total_ms=total_ms,
        cell_count=len((doc.get("operators") or {})),
    )
    return {
        "ok": True,
        "doc": doc,
        "read_ms": total_ms,
        "bytes": len(buf),
        "from_ram": False,
        "dump_digest": digest,
    }


def cached_dump_digest() -> Optional[str]:
    if _LAST_LEASE_RAM:
        return str(_LAST_LEASE_RAM.get("dump_digest") or "") or None
    return None


def release_operator_lease(lease_id: str, *, peer: str = "memory") -> Dict[str, Any]:
    """Suppress teardown of the pinned operator RAM surface (kept_search_ram equivalent)."""
    if _OPERATOR_SURFACE and str(lease_id) == str(_OPERATOR_SURFACE.get("lease_id") or ""):
        _dbg("release_suppressed", hypothesisId="ORAM1", lease_id=lease_id, kept_operator_ram=True)
        return {
            "ok": True,
            "released": None,
            "kept_operator_ram": True,
            "lease_id": lease_id,
        }
    region_lease = _import_region_lease()
    return region_lease.dispatch("RELEASE", {"lease_id": lease_id, "peer": peer})


__all__ = [
    "OPERATOR_RAM_BYTES",
    "cached_dump_digest",
    "dump_operator_doc_to_lease",
    "ensure_operator_ram_surface",
    "get_last_lease_witness",
    "is_paused",
    "load_witness",
    "pause_optimize",
    "read_operator_doc_from_lease",
    "release_operator_lease",
    "remember_witness",
    "resume_optimize",
    "write_witness",
]
