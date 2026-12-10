"""Colab / Drive sync worker package for NeDO Hybrid Physics.

Uses PEP 562 lazy attribute loading so `python -m worker.folder_watcher` runs
without triggering runpy's double-import RuntimeWarning.
"""
from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "FolderWatcher",
    "TERMINAL_STATES",
    "VALID_STATES",
    "is_safe_job_id",
    "read_status",
    "watch_sync_dir",
    "write_status",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = importlib.import_module(".folder_watcher", __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
