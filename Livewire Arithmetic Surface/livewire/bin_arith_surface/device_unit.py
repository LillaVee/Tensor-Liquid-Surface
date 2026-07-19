"""Device unit arm + ResultMailbox re-exports for math surfaces."""
from __future__ import annotations

import sys
from pathlib import Path

# Wet/<Surface>/livewire/<pkg>/device_unit.py ? parents[3] = Wet root
_HELPER = Path(__file__).resolve().parents[3] / "output" / "_agent_os_minimal" / "arith_logos_profile"
if str(_HELPER) not in sys.path:
    sys.path.insert(0, str(_HELPER))

from cupy_transfer import (  # noqa: E402
    OperandBatch,
    ResultMailbox,
    default_mailbox,
    deposit_to_mailbox,
    device_arm_status,
    ensure_device_armed,
    mailbox_boundary,
    stacked_upload,
    to_host,
)

__all__ = [
    "OperandBatch",
    "ResultMailbox",
    "default_mailbox",
    "deposit_to_mailbox",
    "device_arm_status",
    "ensure_device_armed",
    "mailbox_boundary",
    "stacked_upload",
    "to_host",
]

# --- Shared memory window (circular buffer + atomic flag) ---
try:
    from cupy_transfer import (  # type: ignore
        SharedMemoryWindow,
        default_shm_window,
        soft_then_shm,
        FLAG_RESULT_READY,
        FLAG_WORK_READY,
    )
except Exception:
    from shared_memory_window import (  # type: ignore
        SharedMemoryWindow,
        default_window as default_shm_window,
        FLAG_RESULT_READY,
        FLAG_WORK_READY,
    )
    from cupy_transfer import soft_then_shm  # type: ignore

