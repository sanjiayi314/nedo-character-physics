# SPDX-License-Identifier: Apache-2.0
"""Standalone GPUDock Direct Colab Bridge for NeDO Hybrid Physics.

Invoked by `blender_nedo/gpudock_client.py` using the user's local `gpudock-core`
Python environment so Blender's embedded Python remains 100% zero-dependency.

Capabilities:
1. `--check`: Verify Colab OAuth credentials, list active runtimes & eligible GPUs (JSON stdout).
2. `--release-all`: Emergency teardown of all active Colab runtimes (JSON stdout).
3. `--release-runtime <name_or_id>`: Teardown a single Colab runtime by name or id (JSON stdout).
4. Direct Solve (`--inbox-dir`, `--outbox-dir`, `--repo-dir`):
   - Strictly verifies `inbox/manifest.json` SHA-256 before touching Colab.
   - Pre-generates `runtime_id` and persists `outbox/runtime.json` before creating a runtime.
   - Auto-queues Colab GPU (`L4,A100,T4`, strictly `SHAPE_STANDARD` unless explicitly specified).
   - Packs & uploads whitelisted solver repo (`nedo_hybrid/`, `worker/`, `pyproject.toml`) + inbox bundle.
   - Bootstraps locked `micromamba` `nedo` CUDA environment (`zhojyu/nedo`).
   - Runs `python -m worker.folder_watcher --once` detached, with reconnectable log streaming,
     live `status.json` polling, and periodic heartbeats.
   - Downloads `.pc2` outbox bundle, verifies SHA-256 manifest, and performs two-phase commit
     (`manifest.json` verified BEFORE writing `done.flag`).
   - Releases the runtime in `finally:` unless a successful solve opts into `--keep-runtime`.
   - Supports `--reuse-runtime` to attach to a warm runtime and `--draft` to stage a preview.
5. `--mock-bridge`: Exercises the full status/cancel/manifest/teardown lifecycle offline via
   `nedo_hybrid.runner.run_job_dir(..., mock_solve=True)` with zero Colab compute spend.
"""

from __future__ import annotations

import argparse
import ast
from concurrent.futures import Future, wait
from contextlib import suppress
import hashlib
import hmac
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import signal
import stat
import sys
import tempfile
import threading
import time
import traceback
from typing import Any
import uuid
import zipfile
import zlib

# Ensure repo root is importable when invoked as a script path (needed only for --mock-bridge)
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SHA256_HEX_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def validate_safe_job_id(job_id: str) -> str:
    """Pure-stdlib job_id validator (zero numpy/nedo_hybrid import needed in gpudock venv)."""
    if not isinstance(job_id, str) or not _SAFE_JOB_ID_RE.match(job_id) or ".." in job_id:
        raise ValueError(f"Unsafe job_id: {job_id!r}")
    return job_id


def _validate_safe_relpath(name: str) -> str:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid manifest filename: {name!r}")
    if "\\" in name or name.startswith("/") or name.startswith("~") or ":" in name:
        raise ValueError(f"Unsafe manifest path: {name!r}")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise ValueError(f"Unsafe manifest path traversal: {name!r}")
    return name


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(dir_path: str | Path) -> dict[str, Any]:
    """Pure-stdlib strict SHA-256 manifest verifier matching nedo_hybrid.manifest 100%."""
    root = Path(dir_path).resolve()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing manifest.json in {root}")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupt manifest.json in {root}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("manifest.json root must be a JSON object.")
    validate_safe_job_id(data.get("job_id"))
    version = data.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ValueError(f"Invalid manifest version: {version!r}")
    files = data.get("files")
    if not isinstance(files, list) or len(files) == 0:
        raise ValueError("manifest.json must contain a non-empty 'files' list.")

    seen: set[str] = set()
    for entry in files:
        if not isinstance(entry, dict):
            raise ValueError("manifest.json file entry must be a JSON object.")
        rel_name = _validate_safe_relpath(entry.get("name"))
        if rel_name in seen:
            raise ValueError(f"Duplicate manifest entry: {rel_name!r}")
        seen.add(rel_name)
        expected_size = entry.get("size")
        expected_sha = entry.get("sha256")
        if (
            not isinstance(expected_size, int)
            or isinstance(expected_size, bool)
            or expected_size < 0
        ):
            raise ValueError(f"Invalid size for {rel_name!r}: {expected_size!r}")
        if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha):
            raise ValueError(f"Invalid SHA-256 hex digest for {rel_name!r}: {expected_sha!r}")
        file_path = (root / rel_name).resolve()
        try:
            file_path.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Manifest path escapes directory: {rel_name!r}") from exc
        if not file_path.is_file():
            raise ValueError(f"Missing file listed in manifest: {rel_name!r}")
        actual_size = int(file_path.stat().st_size)
        if actual_size != expected_size:
            raise ValueError(
                f"Size mismatch for {rel_name!r}: expected {expected_size}, got {actual_size}"
            )
        actual_sha = _sha256_file(file_path)
        if not hmac.compare_digest(actual_sha.lower(), expected_sha.lower()):
            raise ValueError(
                f"SHA-256 mismatch for {rel_name!r}: expected {expected_sha}, got {actual_sha}"
            )
    return data


_ABORT_EVENT = threading.Event()

_REPO_WHITELIST_DIRS = ("nedo_hybrid", "worker")
_REPO_WHITELIST_FILES = ("pyproject.toml",)
_SKIP_BYTECODE_SUFFIXES = frozenset({".pyc", ".pyo"})
_SAFE_RUNTIME_RE = re.compile(r"^(?:runtimes/)?[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_RECONNECT_BACKOFF = (3.0, 6.0, 10.0, 15.0, 20.0)
_SOLVE_LOG_PREFIX = "__NEDO_LOG__:"
_SOLVE_POLL_HEARTBEAT = "__NEDO_LOG_POLL__"
_DEFINITE_NO_RUNTIME_STATUSES = frozenset(
    {
        "RESOURCE_EXHAUSTED",
        "INVALID_ARGUMENT",
        "PERMISSION_DENIED",
        "FAILED_PRECONDITION",
        "NOT_FOUND",
    }
)

_BOOTSTRAP_SH = r"""set -euo pipefail
_BOOTSTRAP_START=$(date +%s)
(
    _SLP_PID=""
    trap '[ -n "$_SLP_PID" ] && kill "$_SLP_PID" 2>/dev/null || true; exit 0' TERM INT
    while true; do
        sleep 30 </dev/null >/dev/null 2>&1 &
        _SLP_PID=$!
        wait "$_SLP_PID" 2>/dev/null || exit 0
        _ELAPSED=$(( $(date +%s) - _BOOTSTRAP_START ))
        echo "[bootstrap] heartbeat (${_ELAPSED}s)..."
    done
) &
_BOOTSTRAP_HB_PID=$!
trap 'kill "$_BOOTSTRAP_HB_PID" 2>/dev/null || true' EXIT

echo "[bootstrap] GPU check..."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ! -d /content/nedo/.git ]; then
    echo "[bootstrap] Cloning upstream zhojyu/nedo..."
    git clone --depth 1 https://github.com/zhojyu/nedo.git /content/nedo
fi

if [ ! -x /usr/local/bin/micromamba ]; then
    echo "[bootstrap] Installing micromamba..."
    curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /usr/local/bin --strip-components=1 bin/micromamba
fi

export MAMBA_ROOT_PREFIX=/content/micromamba
if [ ! -d "$MAMBA_ROOT_PREFIX/envs/nedo" ]; then
    echo "[bootstrap] Creating locked nedo conda env..."
    micromamba create -y -f /content/nedo/environment.yml
fi

echo "[bootstrap] Ensuring meshing/extra deps..."
micromamba run -n nedo pip install --quiet --no-cache-dir -r /content/nedo_blender/worker/requirements-extra.txt || \
    micromamba run -n nedo pip install --quiet --no-cache-dir pytetwild pytest

echo "[bootstrap] Smoke checking CUDA + warp + nedo_hybrid..."
PYTHONPATH=/content/nedo:/content/nedo_blender micromamba run -n nedo python -c "
import torch, warp as wp, nedo, nedo_hybrid
wp.init()
assert torch.cuda.is_available(), 'CUDA unavailable'
print('BOOTSTRAP_OK', torch.cuda.get_device_name(0))
"
"""


class BridgeCancelled(Exception):
    """Raised when local cancel.flag or SIGTERM/SIGINT requests cancellation."""


class _RemoteCommandError(RuntimeError):
    """A completed Jupyter command reported failure."""


class _SolveDeadlineExceeded(TimeoutError):
    """The bridge's overall solve deadline expired."""


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    tmp = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        path.write_text(text, encoding="utf-8")


def write_bridge_status(
    outbox_dir: Path,
    job_id: str,
    state: str,
    *,
    progress: float = 0.0,
    message: str = "",
    frame: int = 0,
    total_frames: int = 0,
    error: str | None = None,
    reconnect_count: int = 0,
) -> Path:
    """Write `<outbox_dir>/status.json` using the shared folder_watcher/Blender schema."""
    payload: dict[str, Any] = {
        "job_id": job_id,
        "state": state,
        "progress": round(max(0.0, min(1.0, float(progress))), 4),
        "message": str(message),
        "frame": int(frame),
        "total_frames": int(total_frames),
        "updated_at": round(time.time(), 3),
        "reconnect_count": reconnect_count,
    }
    if error is not None:
        payload["error"] = str(error)
    target = outbox_dir / "status.json"
    _atomic_write_json(target, payload)
    return target


def _load_gpudock_core() -> dict[str, Any]:
    """Lazy-import gpudock_core primitives so unit tests can mock or run --mock-bridge cleanly."""
    try:
        from gpudock_core.auth import Authenticator
        from gpudock_core.colab_api import ColabApi, SpecKey
        from gpudock_core.files import download as gd_download
        from gpudock_core.files import upload as gd_upload
        from gpudock_core.jupyter import Kernel, RuntimeConnection
    except ImportError as exc:
        raise RuntimeError(
            "gpudock_core is not installed in this Python interpreter. "
            "Configure 'GPUDock Python' in NeDO Add-on Preferences to point to your "
            "gpudock-core uv tool python.exe."
        ) from exc

    return {
        "Authenticator": Authenticator,
        "ColabApi": ColabApi,
        "SpecKey": SpecKey,
        "upload": gd_upload,
        "download": gd_download,
        "Kernel": Kernel,
        "RuntimeConnection": RuntimeConnection,
    }


def _make_api(gd: dict[str, Any]) -> Any:
    auth = gd["Authenticator"]()
    return gd["ColabApi"](auth.headers)


def _check_cancelled(cancel_flag: Path | None) -> None:
    if _ABORT_EVENT.is_set():
        raise BridgeCancelled("Bridge interrupted by signal")
    if cancel_flag is not None and cancel_flag.is_file():
        raise BridgeCancelled("cancel.flag detected")


def _parse_gpu_order(gpu_order: str) -> list[tuple[str, str]]:
    """Parse 'L4,A100,T4' into [(accelerator, shape), ...], rejecting invalid HIGHMEM shape."""
    entries: list[tuple[str, str]] = []
    for raw in (gpu_order or "L4,A100,T4").split(","):
        tok = raw.strip()
        if not tok:
            continue
        if ":" in tok:
            gpu_name, shape = tok.split(":", 1)
            gpu_name = gpu_name.strip().upper()
            shape = shape.strip().upper()
            # Colab REST API rejects raw 'HIGHMEM' with INVALID_ARGUMENT
            if shape == "HIGHMEM":
                shape = "SHAPE_STANDARD"
        else:
            gpu_name = tok.upper()
            shape = "SHAPE_STANDARD"
        if gpu_name:
            entries.append((gpu_name, shape))
    return entries or [("L4", "SHAPE_STANDARD"), ("A100", "SHAPE_STANDARD"), ("T4", "SHAPE_STANDARD")]


def _normalize_runtime_name(name_or_id: str) -> str:
    raw = str(name_or_id or "").strip()
    if not raw or ".." in raw or not _SAFE_RUNTIME_RE.match(raw):
        raise ValueError(f"Invalid Colab runtime name/id: {name_or_id!r}")
    return raw if raw.startswith("runtimes/") else f"runtimes/{raw}"


def _is_invalid_argument_error(exc: Exception) -> bool:
    status = str(getattr(exc, "status", "") or "").upper()
    if status == "INVALID_ARGUMENT":
        return True
    return "INVALID_ARGUMENT" in str(exc).upper()


def _is_definite_no_runtime_error(exc: Exception) -> bool:
    status = str(getattr(exc, "status", "") or "").upper()
    if status in _DEFINITE_NO_RUNTIME_STATUSES:
        return True
    return _is_invalid_argument_error(exc)


def _probe_runtime_exists(api: Any, runtime_name: str) -> bool | None:
    """Return True if runtime currently exists, False if absent, None if probe failed."""
    try:
        target = _normalize_runtime_name(runtime_name)
    except ValueError:
        target = str(runtime_name)
    if hasattr(api, "list_runtimes"):
        try:
            runtimes = api.list_runtimes()
            for rt in runtimes or ():
                name = str(getattr(rt, "name", "") or "").strip()
                if not name:
                    continue
                norm = name if name.startswith("runtimes/") else f"runtimes/{name}"
                if norm == target:
                    return True
            return False
        except Exception:
            pass
    if hasattr(api, "get_runtime"):
        try:
            rt = api.get_runtime(target)
            return rt is not None
        except Exception as exc:
            status = str(getattr(exc, "status", "") or "").upper()
            http_status = getattr(exc, "http_status", None)
            if status == "NOT_FOUND" or http_status == 404 or "NOT_FOUND" in str(exc).upper():
                return False
            return None
    return None


def _write_runtime_record(
    outbox_dir: Path,
    *,
    runtime_name: str,
    runtime_id: str,
    job_id: str,
    released: bool,
    created_at: float,
    pending_create: bool = False,
    release_error: str | None = None,
    kept_for_reuse: bool = False,
) -> Path:
    """Persist `<outbox_dir>/runtime.json` so Blender or operators can always release leaked GPUs."""
    payload: dict[str, Any] = {
        "runtime_name": str(runtime_name),
        "runtime_id": str(runtime_id),
        "job_id": str(job_id),
        "released": bool(released),
        "pending_create": bool(pending_create),
        "created_at": round(float(created_at), 3),
    }
    if released:
        payload["released_at"] = round(time.time(), 3)
    if release_error is not None:
        payload["release_error"] = str(release_error)
    if kept_for_reuse:
        payload["kept_for_reuse"] = True
    target = outbox_dir / "runtime.json"
    _atomic_write_json(target, payload)
    return target


def _pack_repo_zip(repo_dir: Path, dst_zip: Path) -> int:
    """Pack ONLY whitelisted NeDO solver code (`nedo_hybrid/`, `worker/`, `pyproject.toml`)."""
    repo_root = repo_dir.resolve()
    count = 0
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_dir in _REPO_WHITELIST_DIRS:
            sub = repo_root / rel_dir
            if not sub.is_dir():
                continue
            for p in sorted(sub.rglob("*")):
                if not p.is_file():
                    continue
                rel = p.relative_to(repo_root)
                if "__pycache__" in rel.parts:
                    continue
                if p.suffix.lower() in _SKIP_BYTECODE_SUFFIXES:
                    continue
                zf.write(p, arcname=rel.as_posix())
                count += 1
        for rel_file in _REPO_WHITELIST_FILES:
            fp = repo_root / rel_file
            if fp.is_file():
                zf.write(fp, arcname=rel_file)
                count += 1
    return count


def _pack_inbox_zip(inbox_dir: Path, manifest: dict[str, Any], dst_zip: Path) -> int:
    """Pack verified manifest files + manifest.json + ready.flag into `dst_zip`."""
    count = 0
    with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for entry in manifest["files"]:
            rel_name = str(entry["name"])
            fp = (inbox_dir / rel_name).resolve()
            zf.write(fp, arcname=rel_name)
            count += 1
        mf = inbox_dir / "manifest.json"
        if mf.is_file():
            zf.write(mf, arcname="manifest.json")
            count += 1
        rf = inbox_dir / "ready.flag"
        if rf.is_file():
            zf.write(rf, arcname="ready.flag")
            count += 1
    return count


_DRAFT_JOB_MAX_COMPRESSED_BYTES: int = 2_000_000_000
_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES: int = 2_000_000_000
_DRAFT_JOB_MAX_MEMBERS: int = 1024
_DRAFT_CONFIG_MAX_BYTES: int = 4 * 1024 * 1024
_DRAFT_ALLOWED_COMPRESS_TYPES: frozenset[int] = frozenset(
    {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
)
_DRAFT_STREAM_CHUNK_BYTES: int = 64 * 1024


def _validate_draft_npz_member_name(name: str) -> str:
    """Validate that a draft job.npz member name is a safe canonical relative .npy path."""
    if not isinstance(name, str) or not name or "\x00" in name:
        raise ValueError(f"Invalid job.npz member filename: {name!r}")
    if "\\" in name:
        raise ValueError(f"Backslashes not permitted in job.npz member filename: {name!r}")
    if name.startswith("/") or name.startswith("~") or name.endswith("/"):
        raise ValueError(f"Unsafe job.npz member filename: {name!r}")

    win_path = PureWindowsPath(name)
    if win_path.is_absolute() or win_path.drive or win_path.root:
        raise ValueError(f"Absolute or drive-qualified job.npz member path not permitted: {name!r}")

    if any(p in {"", ".", ".."} for p in name.split("/")):
        raise ValueError(f"Unsafe path component in job.npz member filename: {name!r}")
    posix = PurePosixPath(name)
    if posix.is_absolute() or not posix.parts:
        raise ValueError(f"Invalid relative job.npz member path: {name!r}")

    for part in posix.parts:
        if part in {"", ".", ".."} or ":" in part:
            raise ValueError(f"Unsafe path component {part!r} in job.npz member filename: {name!r}")

    if not name.endswith(".npy") or name == ".npy" or posix.name == ".npy":
        raise ValueError(f"Unexpected non-.npy member in job.npz: {name!r}")
    return name


def _preflight_draft_job_zip(
    zf: zipfile.ZipFile,
    *,
    compressed_size: int,
    config_name: str,
) -> tuple[list[zipfile.ZipInfo], zipfile.ZipInfo]:
    """Pre-screen job.npz central directory metadata before decompressing any member."""
    infos = zf.infolist()
    if not 1 <= len(infos) <= _DRAFT_JOB_MAX_MEMBERS:
        raise ValueError(
            f"job.npz member count {len(infos)} outside allowed range [1, {_DRAFT_JOB_MAX_MEMBERS}]"
        )

    seen_names: set[str] = set()
    seen_offsets: set[int] = set()
    total_declared = 0
    config_info: zipfile.ZipInfo | None = None

    for member in infos:
        raw_name = member.orig_filename
        _validate_draft_npz_member_name(raw_name)
        if raw_name != member.filename:
            raise ValueError(f"Non-canonical job.npz member filename: {raw_name!r}")
        if raw_name in seen_names:
            raise ValueError(f"Duplicate job.npz member: {raw_name!r}")
        seen_names.add(raw_name)

        if member.flag_bits & 1:
            raise ValueError(f"Encrypted job.npz member is forbidden: {raw_name!r}")
        if member.compress_type not in _DRAFT_ALLOWED_COMPRESS_TYPES:
            raise ValueError(
                f"Unsupported compression type {member.compress_type} for job.npz member {raw_name!r}"
            )
        if stat.S_IFMT(member.external_attr >> 16) not in (0, stat.S_IFREG):
            raise ValueError(f"Non-regular job.npz member is forbidden: {raw_name!r}")
        if (
            member.header_offset in seen_offsets
            or member.header_offset < 0
            or member.file_size < 0
            or not 0 <= member.compress_size <= compressed_size
        ):
            raise ValueError(f"Invalid job.npz member extent: {raw_name!r}")
        if member.compress_type == zipfile.ZIP_STORED and member.compress_size != member.file_size:
            raise ValueError(f"Stored job.npz member size mismatch: {raw_name!r}")
        seen_offsets.add(member.header_offset)

        if raw_name == config_name:
            if member.file_size > _DRAFT_CONFIG_MAX_BYTES:
                raise ValueError(
                    f"job.npz member {raw_name!r} declared size ({member.file_size} bytes) "
                    f"exceeds limit={_DRAFT_CONFIG_MAX_BYTES}"
                )
            config_info = member

        total_declared += member.file_size
        if total_declared > _DRAFT_JOB_MAX_UNCOMPRESSED_BYTES:
            raise ValueError(
                f"Declared uncompressed job.npz payload ({total_declared} bytes) "
                f"exceeds limit={_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES}"
            )

    if config_info is None:
        raise ValueError(f"job.npz missing required {config_name!r}")

    return infos, config_info


def _read_bounded_zip_member(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    *,
    max_bytes: int,
    total_budget_remaining: int,
) -> bytes:
    """Stream-read a ZIP member with strict per-member and archive-wide byte caps."""
    effective_limit = min(member.file_size, max_bytes, total_budget_remaining)
    if effective_limit < 0:
        raise ValueError(
            f"Decompressed job.npz bytes exceed limit={_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES} "
            f"before reading {member.filename!r}"
        )
    buf = bytearray()
    with zf.open(member, "r") as src:
        while True:
            remaining = effective_limit - len(buf)
            to_read = min(_DRAFT_STREAM_CHUNK_BYTES, remaining + 1)
            chunk = src.read(to_read)
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > member.file_size:
                raise ValueError(
                    f"Actual decompressed bytes ({len(buf)}) for {member.filename!r} "
                    f"exceed declared file_size={member.file_size}"
                )
            if len(buf) > max_bytes:
                raise ValueError(
                    f"Decompressed size of {member.filename!r} exceeds limit={max_bytes}"
                )
            if len(buf) > total_budget_remaining:
                raise ValueError(
                    f"Decompressed job.npz bytes exceed limit={_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES} "
                    f"while reading {member.filename!r}"
                )
    if len(buf) != member.file_size:
        raise ValueError(
            f"Decompressed size mismatch for {member.filename!r}: "
            f"expected {member.file_size}, got {len(buf)}"
        )
    return bytes(buf)


def _copy_bounded_zip_member(
    zf: zipfile.ZipFile,
    member: zipfile.ZipInfo,
    dst: Any,
    *,
    total_budget_remaining: int,
) -> int:
    """Stream-copy a ZIP member while enforcing declared size and archive-wide budget."""
    effective_limit = min(member.file_size, total_budget_remaining)
    if effective_limit < 0:
        raise ValueError(
            f"Decompressed job.npz bytes exceed limit={_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES} "
            f"before copying {member.filename!r}"
        )
    copied = 0
    with zf.open(member, "r") as src:
        while True:
            remaining = effective_limit - copied
            to_read = min(_DRAFT_STREAM_CHUNK_BYTES, remaining + 1)
            chunk = src.read(to_read)
            if not chunk:
                break
            copied += len(chunk)
            if copied > member.file_size:
                raise ValueError(
                    f"Actual decompressed bytes ({copied}) for {member.filename!r} "
                    f"exceed declared file_size={member.file_size}"
                )
            if copied > total_budget_remaining:
                raise ValueError(
                    f"Decompressed job.npz bytes exceed limit={_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES} "
                    f"while copying {member.filename!r}"
                )
            dst.write(chunk)
    if copied != member.file_size:
        raise ValueError(
            f"Decompressed size mismatch for {member.filename!r}: "
            f"expected {member.file_size}, got {copied}"
        )
    return copied


def _draft_config_npy(data: bytes) -> bytes:
    """Patch the exported UTF-8 uint8 config without NumPy in the GPUDock environment."""
    if data[:6] != b"\x93NUMPY" or data[6:8] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError("Invalid config_json.npy format in job.npz")
    header_start = 10 if data[6] == 1 else 12
    header_end = header_start + int.from_bytes(data[8:header_start], "little")
    if header_end > len(data):
        raise ValueError("Truncated config_json.npy header in job.npz")
    header = ast.literal_eval(data[header_start:header_end].decode("ascii"))
    payload = data[header_end:]
    if header["descr"] != "|u1" or header["shape"] != (len(payload),):
        raise ValueError("config_json must be a one-dimensional uint8 array")

    config = json.loads(payload)
    solver = config.get("solver") or {}
    config["solver"] = solver
    solver["draft_mode"] = True
    solver["substeps"] = min(int(solver.get("substeps", 5)), 3)
    solver["iterations"] = min(int(solver.get("iterations", 30)), 24)
    payload = json.dumps(config, ensure_ascii=False).encode("utf-8")
    header = repr({"descr": "|u1", "fortran_order": False, "shape": (len(payload),)}).encode("ascii")
    header += b" " * (-(10 + len(header) + 1) % 64) + b"\n"
    return b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + payload


def _stage_draft_inbox(
    inbox_dir: Path, manifest: dict[str, Any], tmp_dir: Path
) -> tuple[Path, dict[str, Any]]:
    """Stage the verified payload and update the digest for the patched job archive."""
    staged = tmp_dir / "draft" / inbox_dir.name
    staged.mkdir(parents=True)
    files = [dict(entry) for entry in manifest["files"]]
    if not any(entry["name"] == "job.npz" for entry in files):
        raise ValueError("Draft inbox manifest must include job.npz")
    for entry in files:
        name = entry["name"]
        source = inbox_dir / name
        dest = staged / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name != "job.npz":
            shutil.copyfile(source, dest)
            continue
        st = source.stat()
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"job.npz must be a regular file: {source}")
        compressed_size = int(st.st_size)
        if not 0 < compressed_size <= _DRAFT_JOB_MAX_COMPRESSED_BYTES:
            raise ValueError(
                f"job.npz compressed size ({compressed_size} bytes) outside allowed range "
                f"(0, {_DRAFT_JOB_MAX_COMPRESSED_BYTES}]"
            )
        config_name = "config_json.npy"
        try:
            with zipfile.ZipFile(source, "r") as original:
                infos, config_info = _preflight_draft_job_zip(
                    original,
                    compressed_size=compressed_size,
                    config_name=config_name,
                )
                total_decompressed = 0
                raw_config = _read_bounded_zip_member(
                    original,
                    config_info,
                    max_bytes=_DRAFT_CONFIG_MAX_BYTES,
                    total_budget_remaining=_DRAFT_JOB_MAX_UNCOMPRESSED_BYTES - total_decompressed,
                )
                total_decompressed += len(raw_config)
                config_data = _draft_config_npy(raw_config)
                with zipfile.ZipFile(dest, "w") as patched:
                    for member in infos:
                        dest_info = zipfile.ZipInfo(
                            filename=member.filename, date_time=member.date_time
                        )
                        dest_info.compress_type = member.compress_type
                        if member.filename == config_name:
                            patched.writestr(dest_info, config_data)
                        else:
                            with patched.open(dest_info, "w", force_zip64=True) as dst:
                                total_decompressed += _copy_bounded_zip_member(
                                    original,
                                    member,
                                    dst,
                                    total_budget_remaining=(
                                        _DRAFT_JOB_MAX_UNCOMPRESSED_BYTES - total_decompressed
                                    ),
                                )
        except (zipfile.BadZipFile, zlib.error, EOFError) as exc:
            dest.unlink(missing_ok=True)
            raise ValueError(f"Invalid or corrupted job.npz archive: {exc}") from exc
        except BaseException:
            dest.unlink(missing_ok=True)
            raise
        entry.update(size=dest.stat().st_size, sha256=_sha256_file(dest))
    if (inbox_dir / "ready.flag").is_file():
        shutil.copyfile(inbox_dir / "ready.flag", staged / "ready.flag")
    _atomic_write_json(staged / "manifest.json", {**manifest, "files": files})
    return staged, verify_manifest(staged)


def _safe_extract_outbox_zip(src_zip: Path, outbox_dir: Path) -> list[str]:
    """Safely extract outbox bundle EXCEPT `done.flag` (enforces two-phase commit + zip-slip guard)."""
    root = outbox_dir.resolve()
    extracted: list[str] = []
    with zipfile.ZipFile(src_zip, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            if raw_name.startswith("/") or ":" in raw_name or ".." in raw_name.split("/"):
                raise ValueError(f"Unsafe path in remote outbox archive: {info.filename!r}")
            # Never extract done.flag before local SHA-256 verification succeeds!
            if Path(raw_name).name == "done.flag":
                continue
            target = (root / raw_name).resolve()
            try:
                target.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Archive path escapes outbox_dir: {info.filename!r}") from exc
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(target, "wb") as dst_f:
                while True:
                    chunk = src_f.read(1024 * 1024)
                    if not chunk:
                        break
                    dst_f.write(chunk)
                dst_f.flush()
                os.fsync(dst_f.fileno())
            extracted.append(raw_name)
    return extracted


_FAILURE_REPORTS = frozenset({
    "first_failure.json", "first_bad.pt", "last_good.pt", "run_identity.json",
    "cage_diagnostics.json", "dynamic_pins.json", "fixed_baseline.zip",
})
_FAILURE_TIMEOUT = 30.0


def _pack_failure_reports(remote_outbox: Path, archive: Path) -> str | None:
    """Run on the worker. Send the archive digest separately over the kernel channel."""
    paths = [remote_outbox / name for name in sorted(_FAILURE_REPORTS)]
    paths = [p for p in paths if p.is_file() and not p.is_symlink()]
    if not paths:
        return None
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as zf:
        for path in paths:
            zf.write(path, arcname=path.name)
    return _sha256_file(archive)


def _save_failure_reports(archive: Path, digest: str, outbox: Path, stop: threading.Event) -> None:
    """Copy only verified, opaque diagnostics into a separate directory, never the result path."""
    if not hmac.compare_digest(_sha256_file(archive), digest):
        raise ValueError("Failure diagnostics SHA-256 mismatch")
    with tempfile.TemporaryDirectory(dir=outbox, prefix=".staging_reports_") as tmp:
        stage = Path(tmp) / "reports"
        stage.mkdir()
        with zipfile.ZipFile(archive) as zf:
            names = zf.namelist()
            if not names or len(set(names)) != len(names) or not set(names) <= _FAILURE_REPORTS:
                raise ValueError("Invalid failure diagnostic file list")
            for info in zf.infolist():
                if (info.orig_filename != info.filename or info.compress_type != zipfile.ZIP_STORED
                        or info.file_size != info.compress_size):
                    raise ValueError("Invalid failure diagnostic archive")
                # Stream bytes only. Checkpoints and nested ZIP files are never interpreted here.
                with zf.open(info) as src, (stage / info.filename).open("xb") as dst:
                    while chunk := src.read(1024 * 1024):
                        if stop.is_set():
                            return
                        dst.write(chunk)
        if not stop.is_set():
            dest = outbox / "failure_diagnostics"
            if dest.exists():
                dest = outbox / f"failure_diagnostics_{uuid.uuid4().hex[:8]}"
            stage.rename(dest)
            print(f"[gpudock-bridge] Verified failure diagnostics: {dest}", flush=True)


def _recover_failure_reports(gd, conn, kernel_id, job_id, outbox, cancel_flag):
    """Bound the entire best-effort recovery, even if the file client stalls."""
    job_id = validate_safe_job_id(job_id)
    remote = f"content/nedo_failure_{job_id}.zip"
    marker = "__NEDO_FAILURE_SHA256__:"
    script = f"""cd /content/nedo_blender
python3 - <<'PY'
from pathlib import Path
from worker.gpudock_bridge import _pack_failure_reports
digest = _pack_failure_reports(Path("/content/nedo_work/outbox/{job_id}"), Path("/{remote}"))
if digest:
    print("{marker}" + digest, flush=True)
PY
"""
    stop = threading.Event()

    def fetch():
        hashes = []

        def on_line(line):
            if line.startswith(marker):
                hashes.append(line[len(marker):].strip())

        try:
            _run_remote_shell(conn, gd["Kernel"], kernel_id, script, cancel_flag=cancel_flag,
                              on_line=on_line, idle_timeout=12.0, total_timeout=15.0)
            if stop.is_set() or len(hashes) != 1 or not _SHA256_HEX_RE.fullmatch(hashes[0]):
                return
            _check_cancelled(cancel_flag)
            with tempfile.TemporaryDirectory(prefix="nedo_failure_") as tmp:
                archive = Path(tmp) / "reports.zip"
                gd["download"](conn, remote, archive, resume=False)
                _check_cancelled(cancel_flag)
                if not stop.is_set():
                    _save_failure_reports(archive, hashes[0], outbox, stop)
        except Exception as exc:
            print(f"[gpudock-bridge] Could not recover diagnostics: {exc}", file=sys.stderr)

    worker = threading.Thread(target=fetch, name="nedo-failure-recovery", daemon=True)
    worker.start()
    worker.join(timeout=_FAILURE_TIMEOUT)
    if worker.is_alive():
        stop.set()
        print("[gpudock-bridge] Failure diagnostics timed out; releasing runtime.", file=sys.stderr)


def _write_done_flag(outbox_dir: Path, job_id: str) -> Path:
    done_flag = outbox_dir / "done.flag"
    tmp = outbox_dir / f".done.flag.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with tmp.open("w", encoding="utf-8") as handle:
            handle.write(f"done {job_id} {time.time():.3f}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, done_flag)
    finally:
        tmp.unlink(missing_ok=True)
    return done_flag


def cmd_check() -> int:
    """Check GPUDock authentication, active runtimes, and eligible GPUs."""
    try:
        gd = _load_gpudock_core()
        api = _make_api(gd)
        try:
            runtimes = api.list_runtimes()
            specs = api.list_specs()
        finally:
            api.close()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "authenticated": False,
                    "active_runtimes": [],
                    "eligible_gpus": [],
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1

    rt_list = [
        {
            "name": str(getattr(rt, "name", "")),
            "gpu": str(getattr(getattr(rt, "spec", None), "label", "?")),
        }
        for rt in runtimes
    ]
    eligible_gpus: list[str] = []
    for s in specs:
        key = getattr(s, "key", None)
        if key is None or not getattr(s, "eligible", False):
            continue
        acc = str(getattr(key, "accelerator", "")).upper()
        if acc and acc != "NONE" and acc not in eligible_gpus:
            eligible_gpus.append(acc)

    msg = f"Ready ({len(rt_list)} active runtime(s); GPUs: {', '.join(eligible_gpus) or 'none'})"
    print(
        json.dumps(
            {
                "ok": True,
                "authenticated": True,
                "active_runtimes": rt_list,
                "eligible_gpus": eligible_gpus,
                "message": msg,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def cmd_release_all() -> int:
    """Unconditionally release all active Colab runtimes for the authenticated user."""
    try:
        gd = _load_gpudock_core()
        api = _make_api(gd)
        deleted: list[str] = []
        try:
            runtimes = api.list_runtimes()
            for rt in runtimes:
                name = str(getattr(rt, "name", ""))
                if not name:
                    continue
                api.delete_runtime(name, allow_missing=True)
                deleted.append(name)
        finally:
            api.close()
    except Exception as exc:
        print(
            json.dumps({"ok": False, "deleted": [], "count": 0, "error": str(exc)}, ensure_ascii=False),
            flush=True,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "deleted": deleted,
                "count": len(deleted),
                "message": f"Released {len(deleted)} Colab runtime(s)",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def _sweep_uncertain_runtime(
    api: Any,
    runtime_name: str,
    *,
    sweep_seconds: float,
    deadline: float | None = None,
) -> tuple[bool, bool, str | None]:
    """Sweep a runtime whose creation had an uncertain outcome until confirmed deleted or window expires.

    Returns ``(confirmed_released, still_pending, last_error)``.
    """
    sweep_s = max(0.0, float(sweep_seconds))
    end_t = deadline if deadline is not None else (time.monotonic() + sweep_s)
    interval = min(15.0, max(0.05, sweep_s / 4.0)) if sweep_s > 0.0 else 0.0

    existed_before = _probe_runtime_exists(api, runtime_name)
    ok, last_err = _safe_delete_runtime(api, runtime_name)
    if ok and existed_before is True:
        if _probe_runtime_exists(api, runtime_name) is False:
            return True, False, None

    while time.monotonic() < end_t:
        sleep_for = min(interval, max(0.01, end_t - time.monotonic()))
        time.sleep(sleep_for)
        exists = _probe_runtime_exists(api, runtime_name)
        if exists is True:
            del_ok, del_err = _safe_delete_runtime(api, runtime_name)
            if del_ok:
                if _probe_runtime_exists(api, runtime_name) is False:
                    return True, False, None
            else:
                last_err = del_err
        elif exists is None:
            del_ok, del_err = _safe_delete_runtime(api, runtime_name)
            if not del_ok:
                last_err = del_err

    # Final defensive delete at sweep expiry (if a sweep window actually ran)
    if sweep_s > 0.0:
        final_ok, final_err = _safe_delete_runtime(api, runtime_name)
        if not final_ok:
            last_err = final_err

    err_msg = last_err or (
        f"Uncertain create for {runtime_name}; not observed live during {sweep_s:.1f}s sweep"
    )
    return False, True, err_msg


def _sweep_pending_runtime_teardown(
    api: Any,
    runtime_name: str,
    *,
    create_done: threading.Event | None,
    create_box: dict[str, Any] | None,
    sweep_seconds: float,
    outbox_dir: Path,
    job_id: str,
    created_at: float,
) -> tuple[str, bool, bool, str | None]:
    """Wait for an in-flight create_runtime thread and sweep until deleted cleanly or window expires.

    Returns ``(final_runtime_name, released_ok, still_pending, release_error)``.
    """
    final_name = runtime_name
    sweep_s = max(0.0, float(sweep_seconds))
    deadline = time.monotonic() + sweep_s
    interval = min(15.0, max(0.05, sweep_s / 4.0)) if sweep_s > 0.0 else 0.0

    # Keep runtime.json explicitly marked released=False, pending_create=True while sweeping
    _write_runtime_record(
        outbox_dir,
        runtime_name=final_name,
        runtime_id=final_name.split("/", 1)[-1],
        job_id=job_id,
        released=False,
        pending_create=True,
        created_at=created_at,
    )

    # Immediate defensive delete in case the runtime already exists on backend
    _safe_delete_runtime(api, final_name)

    if create_done is not None:
        while not create_done.is_set() and time.monotonic() < deadline:
            wait_for = min(interval, max(0.01, deadline - time.monotonic()))
            if create_done.wait(wait_for):
                break
            exists = _probe_runtime_exists(api, final_name)
            if exists is not False:
                _safe_delete_runtime(api, final_name)

        if create_done.is_set():
            box = create_box or {}
            late_rt = box.get("rt")
            if late_rt is not None:
                late_name = str(getattr(late_rt, "name", "") or final_name)
                if late_name != final_name:
                    final_name = late_name
                    _write_runtime_record(
                        outbox_dir,
                        runtime_name=final_name,
                        runtime_id=final_name.split("/", 1)[-1],
                        job_id=job_id,
                        released=False,
                        pending_create=True,
                        created_at=created_at,
                    )
                rel_ok, rel_err = _safe_delete_runtime(api, final_name)
                _write_runtime_record(
                    outbox_dir,
                    runtime_name=final_name,
                    runtime_id=final_name.split("/", 1)[-1],
                    job_id=job_id,
                    released=rel_ok,
                    pending_create=False,
                    created_at=created_at,
                    release_error=rel_err,
                )
                return final_name, rel_ok, False, rel_err

            late_err = box.get("err")
            if late_err is not None and _is_definite_no_runtime_error(late_err):
                _safe_delete_runtime(api, final_name)
                _write_runtime_record(
                    outbox_dir,
                    runtime_name=final_name,
                    runtime_id=final_name.split("/", 1)[-1],
                    job_id=job_id,
                    released=True,
                    pending_create=False,
                    created_at=created_at,
                )
                return final_name, True, False, None

            # create_thread finished with an uncertain error -> sweep remaining window
            rel_ok, still_pending, rel_err = _sweep_uncertain_runtime(
                api, final_name, sweep_seconds=sweep_s, deadline=deadline
            )
            _write_runtime_record(
                outbox_dir,
                runtime_name=final_name,
                runtime_id=final_name.split("/", 1)[-1],
                job_id=job_id,
                released=rel_ok,
                pending_create=still_pending,
                created_at=created_at,
                release_error=rel_err,
            )
            return final_name, rel_ok, still_pending, rel_err

        # create_thread NEVER finished before sweep expired -> MUST keep released=False, pending_create=True!
        if sweep_s > 0.0:
            _safe_delete_runtime(api, final_name)
        pending_err = f"Colab create_runtime still pending after {sweep_s:.1f}s sweep"
        _write_runtime_record(
            outbox_dir,
            runtime_name=final_name,
            runtime_id=final_name.split("/", 1)[-1],
            job_id=job_id,
            released=False,
            pending_create=True,
            created_at=created_at,
            release_error=pending_err,
        )
        return final_name, False, True, pending_err

    # No create thread handle (uncertain error handoff)
    rel_ok, still_pending, rel_err = _sweep_uncertain_runtime(
        api, final_name, sweep_seconds=sweep_s, deadline=deadline
    )
    _write_runtime_record(
        outbox_dir,
        runtime_name=final_name,
        runtime_id=final_name.split("/", 1)[-1],
        job_id=job_id,
        released=rel_ok,
        pending_create=still_pending,
        created_at=created_at,
        release_error=rel_err,
    )
    return final_name, rel_ok, still_pending, rel_err


def cmd_release_runtime(runtime_name_or_id: str, *, sweep_seconds: float = 0.0) -> int:
    """Release a single Colab runtime by resource name (`runtimes/<id>`) or bare `<id>`.

    When ``sweep_seconds > 0``, deletes immediately AND re-checks/deletes periodically
    every ``min(15.0, sweep_seconds / 4)`` until ``sweep_seconds`` elapses (or a late-
    materializing runtime is observed and confirmed deleted).
    """
    try:
        target = _normalize_runtime_name(runtime_name_or_id)
    except ValueError as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "runtime_name": str(runtime_name_or_id or ""),
                    "deleted": [],
                    "count": 0,
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1

    sweep_s = max(0.0, float(sweep_seconds))
    delete_calls = 0
    caught_late = False
    try:
        gd = _load_gpudock_core()
        api = _make_api(gd)
        try:
            api.delete_runtime(target, allow_missing=True)
            delete_calls += 1

            if sweep_s > 0.0:
                deadline = time.monotonic() + sweep_s
                interval = min(15.0, max(0.05, sweep_s / 4.0))
                last_sweep_err: Exception | None = None
                confirmed_gone = False
                while time.monotonic() < deadline:
                    sleep_for = min(interval, max(0.01, deadline - time.monotonic()))
                    time.sleep(sleep_for)
                    exists = _probe_runtime_exists(api, target)
                    if exists is True:
                        caught_late = True
                        try:
                            api.delete_runtime(target, allow_missing=True)
                            delete_calls += 1
                            last_sweep_err = None
                        except Exception as sweep_exc:
                            last_sweep_err = sweep_exc
                            continue
                        if _probe_runtime_exists(api, target) is False:
                            confirmed_gone = True
                            break
                    elif exists is None:
                        try:
                            api.delete_runtime(target, allow_missing=True)
                            delete_calls += 1
                            last_sweep_err = None
                        except Exception as sweep_exc:
                            last_sweep_err = sweep_exc
                if not confirmed_gone:
                    # Final defensive delete at end of sweep window
                    api.delete_runtime(target, allow_missing=True)
                    delete_calls += 1
                elif last_sweep_err is not None:
                    raise last_sweep_err
        finally:
            api.close()
    except Exception as exc:
        print(
            json.dumps(
                {
                    "ok": False,
                    "runtime_name": target,
                    "deleted": [],
                    "count": 0,
                    "delete_calls": delete_calls,
                    "sweep_seconds": sweep_s,
                    "caught_late": caught_late,
                    "error": str(exc),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 1

    print(
        json.dumps(
            {
                "ok": True,
                "runtime_name": target,
                "deleted": [target],
                "count": 1,
                "delete_calls": delete_calls,
                "sweep_seconds": sweep_s,
                "caught_late": caught_late,
                "message": f"Released Colab runtime {target}",
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return 0


def _safe_delete_runtime(api: Any, runtime_name: str) -> tuple[bool, str | None]:
    """Best-effort guaranteed Colab GPU teardown with 1 retry (never raises out of finally).

    Returns ``(released_ok, release_error)``.
    """
    last_exc: Exception | None = None
    for attempt in range(2):
        try:
            print(
                f"[gpudock-bridge] Releasing Colab runtime {runtime_name} (attempt {attempt + 1})...",
                flush=True,
            )
            api.delete_runtime(runtime_name, allow_missing=True)
            print(f"[gpudock-bridge] Released Colab runtime {runtime_name}.", flush=True)
            return True, None
        except Exception as exc:
            last_exc = exc
            print(
                f"[gpudock-bridge] WARNING: delete_runtime({runtime_name}) attempt {attempt + 1} failed: {exc}",
                file=sys.stderr,
                flush=True,
            )
            if attempt == 0:
                time.sleep(1.0)
    return False, str(last_exc) if last_exc is not None else "unknown delete_runtime failure"


def _run_remote_shell(
    conn: Any,
    kernel_cls: Any,
    kernel_id: str,
    script: str,
    *,
    cancel_flag: Path | None,
    on_line: Any = None,
    idle_timeout: float = 360.0,
    total_timeout: float = 3600.0,
    echo_output: bool = True,
) -> None:
    """Execute a bash script in the remote Colab Jupyter kernel with line streaming & cancel watch."""
    _check_cancelled(cancel_flag)
    py_code = (
        "import subprocess, sys\n"
        f"_script = {script!r}\n"
        "p = subprocess.Popen(['bash', '-euo', 'pipefail', '-c', _script], "
        "stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
        "rc = 0\n"
        "try:\n"
        "    for line in p.stdout:\n"
        "        sys.stdout.write(line)\n"
        "        sys.stdout.flush()\n"
        "    rc = p.wait()\n"
        "finally:\n"
        "    if p.poll() is None:\n"
        "        p.terminate()\n"
        "if rc != 0:\n"
        "    raise SystemExit(rc)\n"
    )
    line_buf = [""]
    cancel_hit = threading.Event()
    done_exec = threading.Event()

    def _handle_output(_kind: str, text: str) -> None:
        if echo_output:
            sys.stdout.write(text)
            sys.stdout.flush()
        if on_line is None:
            return
        combined = line_buf[0] + text
        lines = combined.splitlines(keepends=True)
        if lines and not (lines[-1].endswith("\n") or lines[-1].endswith("\r")):
            line_buf[0] = lines.pop()
        else:
            line_buf[0] = ""
        for raw_ln in lines:
            on_line(raw_ln.rstrip("\r\n"))

    res = None
    exec_exc: Exception | None = None
    deadline = time.monotonic() + total_timeout
    kernel = kernel_cls(conn, kernel_id)
    if hasattr(kernel, "open_timeout"):
        kernel.open_timeout = min(kernel.open_timeout, total_timeout)
    with kernel as k:
        def _cancel_watchdog() -> None:
            while not done_exec.wait(0.25):
                if _ABORT_EVENT.is_set() or (cancel_flag is not None and cancel_flag.is_file()):
                    cancel_hit.set()

                    def _do_interrupt() -> None:
                        try:
                            conn.interrupt(kernel_id)
                        except Exception:
                            pass

                    int_thread = threading.Thread(
                        target=_do_interrupt, name="gpudock-interrupt", daemon=True
                    )
                    int_thread.start()
                    int_thread.join(timeout=2.0)
                    try:
                        k.close()
                    except Exception:
                        pass
                    return

        wd = threading.Thread(target=_cancel_watchdog, name="gpudock-cancel-wd", daemon=True)
        wd.start()
        try:
            if getattr(k, "connected_at", None) is not None:
                total_timeout = max(0.001, deadline - time.monotonic())
            res = k.execute(
                py_code,
                on_output=_handle_output,
                idle_timeout=idle_timeout,
                total_timeout=total_timeout,
            )
        except Exception as exc:
            exec_exc = exc
        finally:
            done_exec.set()
            wd.join(timeout=3.0)

    if cancel_hit.is_set() or _ABORT_EVENT.is_set() or (cancel_flag is not None and cancel_flag.is_file()):
        raise BridgeCancelled("Cancelled during remote Colab execution")

    if exec_exc is None and line_buf[0] and on_line is not None:
        on_line(line_buf[0])

    if exec_exc is not None:
        raise exec_exc

    if res is None or not res.ok:
        err_txt = res.error_text() if res is not None else "empty execution result"
        raise _RemoteCommandError(f"Remote Colab command failed: {err_txt}")


def _is_transient_ws_error(exc: Exception) -> bool:
    if isinstance(exc, (BridgeCancelled, _RemoteCommandError, _SolveDeadlineExceeded)):
        return False
    if isinstance(exc, (EOFError, OSError)):
        return True
    # Match the optional websockets/httpx dependencies without importing them.
    transport_errors = {"ConnectionClosed", "TransportError", "WebSocketConnectionClosedException"}
    if any(cls.__name__ in transport_errors for cls in type(exc).__mro__):
        return True
    if getattr(exc, "status", None) in {"UNAVAILABLE", "DEADLINE_EXCEEDED"}:
        return True
    if getattr(getattr(exc, "response", None), "status_code", None) in {408, 429, 500, 502, 503, 504}:
        return True
    message = str(exc).lower()
    return any(fragment in message for fragment in (
        "connectionclosed", "no close frame", "unexpected end of stream", "socket closed",
        "socket is closed", "websocket closed", "connection reset", "broken pipe", "没有任何输出",
    ))


def _open_runtime_session(
    gd: dict[str, Any], api: Any, runtime_name: str, job_id: str, *,
    rt: Any = None, timeout: float = 180.0,
) -> tuple[Any, str, str]:
    refreshing = rt is None
    if refreshing:
        rt = api.get_runtime(runtime_name)
    if rt.connection is None:
        msg = f"Colab runtime {runtime_name} returned empty connection info."
        if refreshing:
            raise ConnectionError(msg)
        raise RuntimeError(msg)

    def _refresh() -> tuple[str, str]:
        fresh = api.get_runtime(runtime_name)
        assert fresh.connection is not None
        return fresh.connection.url, fresh.connection.token

    conn = gd["RuntimeConnection"](
        rt.connection.url, rt.connection.token, refresh=_refresh, timeout=timeout
    )
    try:
        session_id, kernel_id = conn.create_session(name=f"nedo_{job_id[:8]}_{uuid.uuid4().hex[:8]}")
    except Exception:
        with suppress(Exception):
            conn.close()
        raise
    return conn, session_id, kernel_id


def _solve_remaining(deadline: float, cancel_flag: Path | None) -> float:
    _check_cancelled(cancel_flag)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise _SolveDeadlineExceeded("Total timeout expired during remote Colab solve")
    return remaining


def _await_reconnect_call(call: Any, deadline: float, cancel_flag: Path | None, discard=None) -> Any:
    """Bound slow Colab REST calls by the solve deadline and allow cancel while they run."""
    _solve_remaining(deadline, cancel_flag)
    result = Future()

    def _worker() -> None:
        try:
            value = call()
        except Exception as exc:
            if result.set_running_or_notify_cancel():
                result.set_exception(exc)
        else:
            if result.set_running_or_notify_cancel():
                result.set_result(value)
            elif discard is not None:
                discard(value)

    threading.Thread(target=_worker, name="gpudock-reconnect", daemon=True).start()
    try:
        while not wait([result], timeout=min(0.25, _solve_remaining(deadline, cancel_flag))).done:
            pass
        _solve_remaining(deadline, cancel_flag)
    except (BridgeCancelled, _SolveDeadlineExceeded):
        if not result.cancel() and discard is not None:
            with suppress(Exception):
                discard(result.result())
        raise
    return result.result()


def _wait_reconnect_backoff(delay: float, deadline: float, cancel_flag: Path | None) -> None:
    end = time.monotonic() + delay
    while True:
        remaining = min(_solve_remaining(deadline, cancel_flag), end - time.monotonic())
        if remaining <= 0:
            return
        _ABORT_EVENT.wait(min(0.25, remaining))


def _run_detached_remote_solve(
    conn: Any,
    kernel_cls: Any,
    kernel_id: str,
    script: str,
    *,
    api: Any,
    runtime_name: str,
    reconnect: Any,
    on_reconnect: Any,
    on_line: Any,
    cancel_flag: Path | None,
    total_timeout: float,
    max_reconnects: int = 5,
) -> None:
    """Stream a detached solver's append-only log, resuming by byte offset after drops."""
    solve_dir = f"/content/nedo_work/.solve-{uuid.uuid4().hex}"
    launch = f"""set -euo pipefail
solve_dir={solve_dir}
mkdir -p "$solve_dir"
(
    flock -x 9
    if [ ! -f "$solve_dir/_nedo_solve.pid" ]; then
        cat > "$solve_dir/_nedo_run.sh" <<'NEDO_SOLVE_SCRIPT'
{script}
NEDO_SOLVE_SCRIPT
        : > "$solve_dir/_nedo_solve.log"
        nohup bash -c '
            rc=0
            bash "$1/_nedo_run.sh" || rc=$?
            printf "%s\\n" "$rc" > "$1/_nedo_solve.exit.tmp"
            mv "$1/_nedo_solve.exit.tmp" "$1/_nedo_solve.exit"
        ' nedo-solve "$solve_dir" </dev/null >> "$solve_dir/_nedo_solve.log" 2>&1 9>&- &
        printf "%s\\n" "$!" > "$solve_dir/_nedo_solve.pid"
    fi
) 9>"$solve_dir/launch.lock"
"""
    tail = f"""python3 - <<'NEDO_LOG_TAIL'
import json, pathlib, time

root = pathlib.Path({solve_dir!r})
exit_path = root / "_nedo_solve.exit"
with (root / "_nedo_solve.log").open("rb") as log:
    log.seek(OFFSET)
    last_output = time.monotonic()
    while True:
        done = exit_path.is_file()
        while True:
            offset = log.tell()
            raw = log.readline()
            if not raw or (not done and not raw.endswith(b"\\n")):
                log.seek(offset)
                break
            line = raw.rstrip(b"\\r\\n").decode("utf-8", errors="replace")
            print({_SOLVE_LOG_PREFIX!r} + str(log.tell()) + ":" + json.dumps(line), flush=True)
            last_output = time.monotonic()
        if done:
            raise SystemExit(int(exit_path.read_text()))
        if time.monotonic() - last_output >= 4.0:
            print({_SOLVE_POLL_HEARTBEAT!r}, flush=True)
            last_output = time.monotonic()
        time.sleep(0.5)
NEDO_LOG_TAIL
"""
    offset = 0
    launched = False
    line_error = None

    def _handle_line(line: str) -> None:
        nonlocal offset, launched, line_error
        try:
            if line == _SOLVE_POLL_HEARTBEAT:
                launched = True
                return
            if line.startswith(_SOLVE_LOG_PREFIX):
                launched = True
                raw_offset, _, payload = line[len(_SOLVE_LOG_PREFIX):].partition(":")
                next_offset = int(raw_offset)
                if next_offset <= offset:
                    return
                line = json.loads(payload)
                offset = next_offset
            print(line, flush=True)
            on_line(line)
        except Exception as exc:
            line_error = exc
            raise

    deadline = time.monotonic() + total_timeout
    timeout = total_timeout
    attempt = 0
    _solve_remaining(deadline, cancel_flag)
    while True:
        try:
            command = ("" if launched else launch) + tail.replace("log.seek(OFFSET)", f"log.seek({offset})")
            _run_remote_shell(
                conn, kernel_cls, kernel_id, command, cancel_flag=cancel_flag, on_line=_handle_line,
                idle_timeout=min(12.0, timeout), total_timeout=timeout, echo_output=False,
            )
            _solve_remaining(deadline, cancel_flag)
            return
        except Exception as exc:
            if line_error is not None:
                raise line_error
            if not _is_transient_ws_error(exc):
                raise
            failure = exc

        while attempt < max_reconnects:
            exists = _await_reconnect_call(
                lambda: _probe_runtime_exists(api, runtime_name), deadline, cancel_flag
            )
            if exists is False:
                raise RuntimeError(f"Colab runtime {runtime_name} disappeared during solve") from failure
            _wait_reconnect_backoff(
                _RECONNECT_BACKOFF[min(attempt, len(_RECONNECT_BACKOFF) - 1)], deadline, cancel_flag
            )
            attempt += 1
            on_reconnect(attempt)
            try:
                conn, kernel_id = reconnect(deadline)
            except Exception as exc:
                if not _is_transient_ws_error(exc):
                    raise
                failure = exc
            else:
                timeout = _solve_remaining(deadline, cancel_flag)
                break
        else:
            _solve_remaining(deadline, cancel_flag)
            raise RuntimeError(
                f"Colab WebSocket reconnect limit reached ({attempt}) for {runtime_name}: {failure}"
            ) from failure


def run_solve_bridge(
    *,
    inbox_dir: Path,
    outbox_dir: Path,
    repo_dir: Path,
    gpu_order: str = "L4,A100,T4",
    retry_interval: float = 30.0,
    max_wait_minutes: float = 15.0,
    total_timeout: float = 5400.0,
    sweep_seconds: float = 180.0,
    cancel_flag: Path | None = None,
    mock_bridge: bool = False,
    max_reconnects: int = 5,
    keep_runtime: bool = False,
    reuse_runtime: str = "",
    draft_mode: bool = False,
) -> int:
    """Execute one GPUDock solve and release the runtime unless explicitly kept on success."""
    inbox_dir = inbox_dir.resolve()
    outbox_dir = outbox_dir.resolve()
    repo_dir = repo_dir.resolve()
    outbox_dir.mkdir(parents=True, exist_ok=True)
    job_id = inbox_dir.name
    validate_safe_job_id(job_id)

    if cancel_flag is None:
        cancel_flag = inbox_dir / "cancel.flag"

    # 0. Pre-flight check before allocating any GPU
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="nedo_gpudock_bridge_")
    tmp_dir = Path(tmp_dir_obj.name)
    try:
        _check_cancelled(cancel_flag)
        write_bridge_status(outbox_dir, job_id, "queued", progress=0.02, message="Verifying inbox manifest...")
        manifest = verify_manifest(inbox_dir)
        if draft_mode:
            inbox_dir, manifest = _stage_draft_inbox(inbox_dir, manifest, tmp_dir)
    except BridgeCancelled as exc:
        tmp_dir_obj.cleanup()
        write_bridge_status(outbox_dir, job_id, "cancelled", progress=0.0, message=str(exc))
        return 0
    except Exception as exc:
        tmp_dir_obj.cleanup()
        write_bridge_status(outbox_dir, job_id, "failed", progress=0.0, message=str(exc), error=str(exc))
        return 1

    # Offline deterministic E2E mode (zero Colab spend)
    if mock_bridge:
        try:
            from nedo_hybrid.runner import run_job_dir

            _check_cancelled(cancel_flag)
            write_bridge_status(
                outbox_dir, job_id, "queued", progress=0.10, message="Mock GPUDock bridge solving locally..."
            )
            run_job_dir(inbox_dir, outbox_dir, mock_solve=True, cancel_flag_path=cancel_flag)
            if (outbox_dir / "done.flag").is_file():
                verify_manifest(outbox_dir)
            return 0
        except BridgeCancelled as exc:
            write_bridge_status(outbox_dir, job_id, "cancelled", progress=0.0, message=str(exc))
            return 0
        except Exception as exc:
            write_bridge_status(outbox_dir, job_id, "failed", progress=0.0, message=str(exc), error=str(exc))
            return 1
        finally:
            tmp_dir_obj.cleanup()

    # Real Colab GPU execution with teardown armed as soon as a runtime is acquired.
    api: Any = None
    runtime_name: str | None = None
    runtime_id: str | None = None
    runtime_created_at: float | None = None
    runtime_pending_create = False
    pending_create_done: threading.Event | None = None
    pending_create_box: dict[str, Any] | None = None
    conn: Any = None
    session_ids: list[str] = []
    chosen_gpu = "GPU"
    final_state = "failed"
    final_progress = 0.0
    final_message = ""
    final_error: str | None = None
    should_commit_done = False
    remote_solving = False
    exit_code = 1
    reconnect_count = 0

    try:
        gd = _load_gpudock_core()
        api = _make_api(gd)
        _check_cancelled(cancel_flag)
        rt = None
        requested_reuse_runtime = _normalize_runtime_name(reuse_runtime) if reuse_runtime else None
        if requested_reuse_runtime:
            print(f"[gpudock-bridge] Reusing Colab runtime {requested_reuse_runtime}...", flush=True)
            rt = api.get_runtime(requested_reuse_runtime)
            if (getattr(rt, "connection", None) is None
                    or _normalize_runtime_name(getattr(rt, "name", "")) != requested_reuse_runtime):
                raise RuntimeError(f"Invalid runtime returned for {requested_reuse_runtime}")
            runtime_name = requested_reuse_runtime
            runtime_id = runtime_name.split("/", 1)[-1]
            runtime_created_at = time.time()
            _write_runtime_record(
                outbox_dir, runtime_name=runtime_name, runtime_id=runtime_id, job_id=job_id,
                released=False, created_at=runtime_created_at,
            )
            chosen_gpu = str(getattr(getattr(rt, "spec", None), "label", None) or "GPU")
        else:
            gpu_entries = _parse_gpu_order(gpu_order)
            specs = api.list_specs()
        deadline = time.monotonic() + max(0.5, float(max_wait_minutes)) * 60.0
        last_err: Exception | None = None
        round_idx = 0

        while not requested_reuse_runtime:
            _check_cancelled(cancel_flag)
            round_idx += 1
            order_str = ",".join(g for g, _ in gpu_entries)
            q_prog = min(0.16, 0.04 + 0.02 * round_idx)
            write_bridge_status(
                outbox_dir,
                job_id,
                "queued",
                progress=q_prog,
                message=f"Queueing Colab GPU ({order_str}) — round {round_idx}...",
            )

            for gpu_name, shape_name in gpu_entries:
                _check_cancelled(cancel_flag)
                match = next(
                    (
                        s
                        for s in specs
                        if getattr(s.key, "accelerator", "").upper() == gpu_name
                        and getattr(s.key, "shape", "") == shape_name
                        and getattr(s, "eligible", False)
                    ),
                    None,
                )
                spec = match.key if match is not None else gd["SpecKey"]("VARIANT_GPU", gpu_name, shape_name)
                attempt_runtime_id = f"nedo-{uuid.uuid4().hex[:12]}"
                attempt_runtime_name = f"runtimes/{attempt_runtime_id}"
                attempt_created_at = time.time()
                # Persist runtime.json BEFORE calling create_runtime so external watchdogs can always tear it down!
                _write_runtime_record(
                    outbox_dir,
                    runtime_name=attempt_runtime_name,
                    runtime_id=attempt_runtime_id,
                    job_id=job_id,
                    released=False,
                    pending_create=True,
                    created_at=attempt_created_at,
                )
                print(
                    f"[gpudock-bridge] [round {round_idx}] Requesting {spec.label} ({spec.shape}) "
                    f"as {attempt_runtime_name}...",
                    flush=True,
                )

                create_box: dict[str, Any] = {
                    "rt": None,
                    "err": None,
                    "fallback_without_id": False,
                }
                create_done = threading.Event()

                def _do_create(
                    _spec: Any = spec,
                    _rt_id: str = attempt_runtime_id,
                    _box: dict[str, Any] = create_box,
                    _done: threading.Event = create_done,
                ) -> None:
                    try:
                        try:
                            _box["rt"] = api.create_runtime(_spec, runtime_id=_rt_id)
                        except Exception as first_exc:
                            if not _is_invalid_argument_error(first_exc):
                                raise
                            if _ABORT_EVENT.is_set() or (
                                cancel_flag is not None and cancel_flag.is_file()
                            ):
                                raise
                            print(
                                f"[gpudock-bridge] runtimeId {_rt_id} rejected with INVALID_ARGUMENT; "
                                f"retrying {_spec.label} without client runtime_id...",
                                flush=True,
                            )
                            _box["fallback_without_id"] = True
                            _box["rt"] = api.create_runtime(_spec)
                    except Exception as exc:
                        _box["err"] = exc
                    finally:
                        _done.set()

                create_thread = threading.Thread(
                    target=_do_create, name="gpudock-create-rt", daemon=True
                )
                create_thread.start()

                while not create_done.wait(0.25):
                    if _ABORT_EVENT.is_set() or (cancel_flag is not None and cancel_flag.is_file()):
                        # Arm finally: with pending_create sweep so a late-materializing runtime is STILL deleted!
                        finished_rt = create_box.get("rt")
                        actual_name = (
                            str(getattr(finished_rt, "name", "") or "")
                            if finished_rt is not None
                            else ""
                        )
                        runtime_name = actual_name or attempt_runtime_name
                        runtime_id = runtime_name.split("/", 1)[-1]
                        runtime_created_at = attempt_created_at
                        runtime_pending_create = not create_done.is_set()
                        pending_create_done = create_done
                        pending_create_box = create_box
                        _write_runtime_record(
                            outbox_dir,
                            runtime_name=runtime_name,
                            runtime_id=runtime_id,
                            job_id=job_id,
                            released=False,
                            pending_create=runtime_pending_create,
                            created_at=runtime_created_at,
                        )
                        raise BridgeCancelled("Cancelled while creating Colab runtime")

                if create_box["rt"] is not None:
                    rt = create_box["rt"]
                    # IMMEDIATELY record rt.name so finally: is armed against any subsequent error!
                    actual_name = str(getattr(rt, "name", "") or attempt_runtime_name)
                    runtime_name = actual_name
                    runtime_id = actual_name.split("/", 1)[-1]
                    runtime_created_at = attempt_created_at
                    runtime_pending_create = False
                    chosen_gpu = str(getattr(spec, "label", gpu_name))
                    _write_runtime_record(
                        outbox_dir,
                        runtime_name=runtime_name,
                        runtime_id=runtime_id,
                        job_id=job_id,
                        released=False,
                        pending_create=False,
                        created_at=runtime_created_at,
                    )
                    _check_cancelled(cancel_flag)
                    break

                exc = create_box["err"] or RuntimeError(f"create_runtime returned None for {gpu_name}")
                print(f"[gpudock-bridge] {gpu_name} unavailable: {exc}", flush=True)
                last_err = exc

                # If cancelled right as create_runtime raised, arm finally: sweep so any server-side VM is cleaned up
                if _ABORT_EVENT.is_set() or (cancel_flag is not None and cancel_flag.is_file()):
                    runtime_name = attempt_runtime_name
                    runtime_id = attempt_runtime_id
                    runtime_created_at = attempt_created_at
                    runtime_pending_create = not _is_definite_no_runtime_error(exc)
                    pending_create_done = create_done
                    pending_create_box = create_box
                    raise BridgeCancelled("Cancelled while creating Colab runtime")

                if _is_definite_no_runtime_error(exc):
                    _write_runtime_record(
                        outbox_dir,
                        runtime_name=attempt_runtime_name,
                        runtime_id=attempt_runtime_id,
                        job_id=job_id,
                        released=True,
                        pending_create=False,
                        created_at=attempt_created_at,
                    )
                else:
                    # create_runtime may have raised AFTER creating the backend VM (e.g. timeout / get_runtime fail).
                    # Keep runtime.json marked released=False, pending_create=True while sweeping!
                    rel_ok, still_pending, rel_err = _sweep_uncertain_runtime(
                        api,
                        attempt_runtime_name,
                        sweep_seconds=sweep_seconds,
                    )
                    _write_runtime_record(
                        outbox_dir,
                        runtime_name=attempt_runtime_name,
                        runtime_id=attempt_runtime_id,
                        job_id=job_id,
                        released=rel_ok,
                        pending_create=still_pending,
                        created_at=attempt_created_at,
                        release_error=rel_err,
                    )

            if rt is not None:
                break

            remaining = deadline - time.monotonic()
            if remaining <= 0.0 or retry_interval <= 0.0:
                break

            sleep_total = min(float(retry_interval), remaining)
            write_bridge_status(
                outbox_dir,
                job_id,
                "queued",
                progress=q_prog,
                message=f"Waiting for Colab GPU ({order_str}); retry in {int(sleep_total)}s...",
            )
            sleep_end = time.monotonic() + sleep_total
            while time.monotonic() < sleep_end:
                _check_cancelled(cancel_flag)
                time.sleep(min(0.5, max(0.05, sleep_end - time.monotonic())))

        if rt is None or runtime_name is None:
            raise RuntimeError(
                f"Failed to acquire Colab GPU ({gpu_order}) after {round_idx} round(s): {last_err}"
            )

        _check_cancelled(cancel_flag)
        conn, session_id, kernel_id = _open_runtime_session(gd, api, runtime_name, job_id, rt=rt)
        session_ids.append(session_id)
        _check_cancelled(cancel_flag)

        # 2. Pack and upload repo + inbox bundle
        write_bridge_status(
            outbox_dir,
            job_id,
            "queued",
            progress=0.20,
            message=f"Uploading NeDO solver & job bundle to Colab {chosen_gpu}...",
        )
        repo_zip = tmp_dir / "nedo_blender.zip"
        inbox_zip = tmp_dir / "nedo_job_inbox.zip"
        _pack_repo_zip(repo_dir, repo_zip)
        _pack_inbox_zip(inbox_dir, manifest, inbox_zip)

        _check_cancelled(cancel_flag)
        gd["upload"](conn, repo_zip, "content/nedo_blender.zip", chunk_size=8 * 1024 * 1024)
        _check_cancelled(cancel_flag)
        print(f"[gpudock-bridge] Uploading inbox zip ({inbox_zip.stat().st_size / 1e6:.2f} MB)...", flush=True)
        gd["upload"](conn, inbox_zip, "content/nedo_job_inbox.zip", chunk_size=8 * 1024 * 1024)
        print("[gpudock-bridge] Inbox upload complete!", flush=True)
        _check_cancelled(cancel_flag)

        unpack_sh = (
            "set -euo pipefail\n"
            "rm -rf /content/nedo_blender /content/nedo_work\n"
            "mkdir -p /content/nedo_blender "
            f"/content/nedo_work/inbox/{job_id} /content/nedo_work/outbox/{job_id}\n"
            "python3 -c \"import zipfile; zipfile.ZipFile('/content/nedo_blender.zip').extractall('/content/nedo_blender')\"\n"
            f"python3 -c \"import zipfile; zipfile.ZipFile('/content/nedo_job_inbox.zip').extractall('/content/nedo_work/inbox/{job_id}')\"\n"
            f"touch /content/nedo_work/inbox/{job_id}/ready.flag\n"
        )
        _run_remote_shell(
            conn,
            gd["Kernel"],
            kernel_id,
            unpack_sh,
            cancel_flag=cancel_flag,
            idle_timeout=120.0,
            total_timeout=300.0,
        )

        # 3. Bootstrap locked micromamba CUDA environment
        _check_cancelled(cancel_flag)
        write_bridge_status(
            outbox_dir,
            job_id,
            "meshing",
            progress=0.28,
            message=f"Bootstrapping locked NeDO CUDA env on {chosen_gpu}...",
        )
        warm_env = False
        if requested_reuse_runtime:
            def _check_warm_env(line: str) -> None:
                nonlocal warm_env
                if line == "__NEDO_WARM_ENV__":
                    warm_env = True

            _run_remote_shell(
                conn, gd["Kernel"], kernel_id,
                "if [ -x /content/micromamba/envs/nedo/bin/python ] && [ -d /content/nedo ]; "
                "then echo __NEDO_WARM_ENV__; fi",
                cancel_flag=cancel_flag, on_line=_check_warm_env, idle_timeout=12.0, total_timeout=30.0,
            )
        if not warm_env:
            _run_remote_shell(
                conn,
                gd["Kernel"],
                kernel_id,
                _BOOTSTRAP_SH,
                cancel_flag=cancel_flag,
                idle_timeout=480.0,
                total_timeout=1800.0,
            )

        # 4. Run NeDO solver via folder_watcher --once with non-blocking status polling & heartbeats
        _check_cancelled(cancel_flag)
        write_bridge_status(
            outbox_dir,
            job_id,
            "solving",
            progress=0.40,
            message=f"Solving on Colab {chosen_gpu}...",
        )

        remote_out_zip_rel = f"content/nedo_outbox_{job_id}.zip"
        solve_sh = f"""set -euo pipefail
export MAMBA_ROOT_PREFIX=/content/micromamba
export PYTHONPATH=/content/nedo:/content/nedo_blender

python3 - <<'PY'
import json, pathlib, subprocess, sys, threading, time, zipfile

job_id = {job_id!r}
status_path = pathlib.Path(f"/content/nedo_work/outbox/{{job_id}}/status.json")
outbox_dir = pathlib.Path(f"/content/nedo_work/outbox/{{job_id}}")
ckpt_dir = pathlib.Path("/content/nedo/checkpoints")
weights_path = ckpt_dir / "2026-12-05.pt"
if not weights_path.is_file():
    candidates = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.is_dir() else []
    if not candidates:
        err_msg = f"No .pt weights checkpoint found in {{ckpt_dir}}"
        print("__NEDO_REMOTE_FAILED__:" + err_msg, flush=True)
        raise SystemExit(1)
    weights_path = candidates[0]
print(f"[solve] Using weights checkpoint: {{weights_path}}", flush=True)

cmd = [
    "micromamba", "run", "-n", "nedo", "python", "-m", "worker.folder_watcher",
    "--sync-dir", "/content/nedo_work",
    "--weights", str(weights_path),
    "--once",
]
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
io_lock = threading.Lock()
start_t = time.monotonic()
last_output_at = [start_t]
last_raw = [""]

def _drain_stdout():
    assert proc.stdout is not None
    try:
        for line in proc.stdout:
            with io_lock:
                sys.stdout.write(line)
                sys.stdout.flush()
                last_output_at[0] = time.monotonic()
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass

reader = threading.Thread(target=_drain_stdout, name="nedo-stdout-drain", daemon=True)
reader.start()

def emit_status():
    if status_path.is_file():
        try:
            raw = status_path.read_text(encoding="utf-8").strip()
            if raw and raw != last_raw[0]:
                obj = json.loads(raw)
                last_raw[0] = raw
                with io_lock:
                    print("__NEDO_STATUS__:" + json.dumps(obj, separators=(",", ":")), flush=True)
                    last_output_at[0] = time.monotonic()
        except Exception:
            pass

while proc.poll() is None:
    emit_status()
    now = time.monotonic()
    with io_lock:
        quiet = now - last_output_at[0]
        if quiet >= 15.0:
            elapsed = int(now - start_t)
            print(f"__NEDO_HEARTBEAT__:{{elapsed}}s", flush=True)
            last_output_at[0] = now
    try:
        proc.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        pass

rc = proc.wait()
reader.join(timeout=5.0)
emit_status()

final_status = None
if status_path.is_file():
    try:
        final_status = json.loads(status_path.read_text(encoding="utf-8"))
    except Exception:
        final_status = None

if isinstance(final_status, dict):
    f_state = str(final_status.get("state", ""))
    if f_state == "failed":
        err_detail = str(final_status.get("error") or final_status.get("message") or "Remote solver failed")
        print("__NEDO_REMOTE_FAILED__:" + " ".join(err_detail.splitlines()), flush=True)
        raise SystemExit(1)
    if f_state == "cancelled":
        cancel_detail = str(final_status.get("message") or "Remote solver cancelled")
        print("__NEDO_REMOTE_CANCELLED__:" + " ".join(cancel_detail.splitlines()), flush=True)
        raise SystemExit(2)

if rc != 0:
    raise SystemExit(rc)

mf_path = outbox_dir / "manifest.json"
if not mf_path.is_file():
    hint = ""
    if isinstance(final_status, dict):
        hint = str(final_status.get("error") or final_status.get("message") or "")
    if hint:
        print("__NEDO_REMOTE_FAILED__:" + " ".join(hint.splitlines()), flush=True)
        raise RuntimeError(f"Remote solver finished without manifest.json: {{hint}}")
    raise RuntimeError(f"Remote solver finished without manifest.json in {{outbox_dir}}")

mf = json.loads(mf_path.read_text(encoding="utf-8"))
zip_path = pathlib.Path("/{remote_out_zip_rel}")
# ZIP_STORED packs float32 PC2 caches in <1s (ZIP_DEFLATED takes ~16 min on 1 GB float32 arrays and risks Colab token expiry!)
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for entry in mf.get("files", []):
        rel = entry["name"]
        fp = outbox_dir / rel
        if fp.is_file():
            zf.write(fp, arcname=rel)
    zf.write(mf_path, arcname="manifest.json")
    if status_path.is_file():
        zf.write(status_path, arcname="status.json")
print(f"__NEDO_OUTBOX_PACKED__:{{zip_path.stat().st_size}}", flush=True)
PY
"""

        remote_outcome: dict[str, Any] = {
            "failed": None,
            "cancelled": None,
            "last_status": None,
        }
        last_live: dict[str, Any] = {
            "state": "solving",
            "progress": 0.40,
            "message": f"Solving on Colab {chosen_gpu}...",
            "frame": 0,
            "total_frames": 0,
        }

        def _write_live_status() -> None:
            write_bridge_status(outbox_dir, job_id, **last_live, reconnect_count=reconnect_count)

        def _on_reconnect(count: int) -> None:
            nonlocal reconnect_count
            reconnect_count = count
            print(f"[gpudock-bridge] Reconnecting to {runtime_name} ({count}/{max_reconnects})...", flush=True)
            status = {**last_live, "message": f"Reconnecting to Colab {chosen_gpu} ({count}/{max_reconnects})..."}
            write_bridge_status(outbox_dir, job_id, **status, reconnect_count=count)

        def _replace_session(solve_deadline: float) -> tuple[Any, str]:
            nonlocal conn, kernel_id

            def _discard_session(session: tuple[Any, str, str]) -> None:
                with suppress(Exception):
                    session[0].close()

            timeout = min(30.0, _solve_remaining(solve_deadline, cancel_flag))
            new_conn, new_session_id, new_kernel_id = _await_reconnect_call(
                lambda: _open_runtime_session(gd, api, runtime_name, job_id, timeout=timeout),
                solve_deadline, cancel_flag, discard=_discard_session,
            )
            with suppress(Exception):
                conn.close()
            conn, kernel_id = new_conn, new_kernel_id
            session_ids.append(new_session_id)
            return conn, kernel_id

        def _on_solve_line(line: str) -> None:
            if line.startswith("__NEDO_REMOTE_FAILED__:"):
                detail = line[len("__NEDO_REMOTE_FAILED__:") :].strip()
                remote_outcome["failed"] = detail or remote_outcome["failed"] or "Remote solver failed"
                return
            if line.startswith("__NEDO_REMOTE_CANCELLED__:"):
                detail = line[len("__NEDO_REMOTE_CANCELLED__:") :].strip()
                remote_outcome["cancelled"] = (
                    detail or remote_outcome["cancelled"] or "Remote solver cancelled"
                )
                return
            if line.startswith("__NEDO_HEARTBEAT__:"):
                if remote_outcome["failed"] is None and remote_outcome["cancelled"] is None:
                    _write_live_status()
                return

            prefix = "__NEDO_STATUS__:"
            if not line.startswith(prefix):
                return
            try:
                payload = json.loads(line[len(prefix) :])
            except json.JSONDecodeError:
                return
            if not isinstance(payload, dict):
                return
            remote_outcome["last_status"] = payload
            r_state = str(payload.get("state", "solving"))
            r_prog = float(payload.get("progress", 0.0))
            r_msg = str(payload.get("message", r_state))
            r_frame = int(payload.get("frame", 0) or 0)
            r_total = int(payload.get("total_frames", 0) or 0)

            if r_state == "failed":
                err_detail = str(payload.get("error") or payload.get("message") or "Remote solver failed")
                remote_outcome["failed"] = err_detail
                return
            if r_state == "cancelled":
                cancel_detail = str(payload.get("message") or "Remote solver cancelled")
                remote_outcome["cancelled"] = cancel_detail
                return

            # Map remote progress [0, 1] cleanly into [0.40, 0.92] so download/verify is [0.92, 1.0]
            if r_state == "done":
                mapped_state = "exporting"
                mapped_prog = 0.92
            elif r_state in {"queued", "meshing", "solving", "exporting"}:
                mapped_state = r_state
                mapped_prog = 0.40 + 0.52 * max(0.0, min(1.0, r_prog))
            else:
                mapped_state = "solving"
                mapped_prog = 0.40 + 0.52 * max(0.0, min(1.0, r_prog))

            last_live["state"] = mapped_state
            last_live["progress"] = mapped_prog
            last_live["message"] = f"[{chosen_gpu}] {r_msg}"
            last_live["frame"] = r_frame
            last_live["total_frames"] = r_total
            _write_live_status()

        remote_solving = True
        try:
            _run_detached_remote_solve(
                conn,
                gd["Kernel"],
                kernel_id,
                solve_sh,
                cancel_flag=cancel_flag,
                on_line=_on_solve_line,
                api=api,
                runtime_name=runtime_name,
                reconnect=_replace_session,
                on_reconnect=_on_reconnect,
                total_timeout=float(total_timeout),
                max_reconnects=max_reconnects,
            )
        except BridgeCancelled:
            raise
        except Exception as exc:
            if remote_outcome["cancelled"] is not None:
                raise BridgeCancelled(f"Remote solver cancelled: {remote_outcome['cancelled']}") from exc
            if remote_outcome["failed"] is not None:
                raise RuntimeError(
                    f"Remote solver failed on {chosen_gpu}: {remote_outcome['failed']}"
                ) from exc
            last_st = remote_outcome.get("last_status")
            if isinstance(last_st, dict):
                detail = str(last_st.get("error") or last_st.get("message") or "").strip()
                if detail and "without manifest.json" in str(exc):
                    raise RuntimeError(f"Remote solver failed on {chosen_gpu}: {detail}") from exc
            raise

        if remote_outcome["cancelled"] is not None:
            raise BridgeCancelled(f"Remote solver cancelled: {remote_outcome['cancelled']}")
        if remote_outcome["failed"] is not None:
            raise RuntimeError(f"Remote solver failed on {chosen_gpu}: {remote_outcome['failed']}")

        remote_solving = False
        # 5. Download outbox zip, safely extract (excluding done.flag), verify SHA-256, commit done.flag LAST
        _check_cancelled(cancel_flag)
        write_bridge_status(
            outbox_dir,
            job_id,
            "exporting",
            progress=0.94,
            message=f"Downloading & verifying .pc2 caches from {chosen_gpu}...",
            reconnect_count=reconnect_count,
        )
        local_out_zip = tmp_dir / f"outbox_{job_id}.zip"
        _check_cancelled(cancel_flag)
        # Proactively refresh Colab OAuth token after long GPU solves before downloading outbox zip!
        try:
            conn.refresh_token()
        except Exception:
            pass
        gd["download"](conn, remote_out_zip_rel, local_out_zip, resume=True)
        _check_cancelled(cancel_flag)
        _safe_extract_outbox_zip(local_out_zip, outbox_dir)
        verify_manifest(outbox_dir)
        _check_cancelled(cancel_flag)

        write_bridge_status(
            outbox_dir,
            job_id,
            "exporting",
            progress=0.98,
            message=(
                f"Verified .pc2 caches from {chosen_gpu}"
                if keep_runtime else f"Verified .pc2 caches from {chosen_gpu}; releasing Colab GPU..."
            ),
            reconnect_count=reconnect_count,
        )
        final_state = "done"
        final_progress = 1.0
        final_message = f"Solved on Colab {chosen_gpu}"
        should_commit_done = True
        exit_code = 0
    except BridgeCancelled as exc:
        pre_msg = (
            f"Cancelled ({exc}); releasing Colab GPU..."
            if runtime_name is not None
            else f"Cancelled ({exc})"
        )
        write_bridge_status(
            outbox_dir,
            job_id,
            "cancelled",
            progress=0.0,
            message=pre_msg,
            reconnect_count=reconnect_count,
        )
        final_state = "cancelled"
        final_progress = 0.0
        final_message = f"Cancelled ({exc})"
        exit_code = 0
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        err_str = str(exc)
        pre_msg = f"{err_str} (releasing Colab GPU...)" if runtime_name is not None else err_str
        write_bridge_status(
            outbox_dir,
            job_id,
            "failed",
            progress=0.0,
            message=pre_msg,
            error=err_str,
            reconnect_count=reconnect_count,
        )
        final_state = "failed"
        final_progress = 0.0
        final_message = err_str
        final_error = err_str
        exit_code = 1
        if remote_solving:
            try:
                _recover_failure_reports(gd, conn, kernel_id, job_id, outbox_dir, cancel_flag)
            except Exception as report_exc:
                print(f"[gpudock-bridge] Could not recover diagnostics: {report_exc}", file=sys.stderr)
    finally:
        kept_for_reuse = False
        if keep_runtime and final_state == "done" and exit_code == 0 and runtime_name is not None:
            try:
                _check_cancelled(cancel_flag)
                if hasattr(conn, "delete_session"):
                    for session_id in dict.fromkeys(session_ids):
                        conn.delete_session(session_id)
                conn.close()
                conn = None
                tmp_dir_obj.cleanup()
                _check_cancelled(cancel_flag)
                _write_runtime_record(
                    outbox_dir, runtime_name=runtime_name,
                    runtime_id=runtime_id or runtime_name.split("/", 1)[-1], job_id=job_id,
                    released=False, created_at=runtime_created_at or time.time(), kept_for_reuse=True,
                )
                write_bridge_status(
                    outbox_dir, job_id, final_state, progress=final_progress,
                    message=f"{final_message}; Colab GPU kept for reuse ({runtime_name})",
                    reconnect_count=reconnect_count,
                )
                _check_cancelled(cancel_flag)
                _write_done_flag(outbox_dir, job_id)
                kept_for_reuse = True
            except BridgeCancelled as exc:
                final_state = "cancelled"
                final_progress = 0.0
                final_message = f"Cancelled ({exc})"
                should_commit_done = False
            except Exception as exc:
                final_state = "failed"
                final_progress = 0.0
                final_message = final_error = f"Failed to finalize warm runtime: {exc}"
                should_commit_done = False
                exit_code = 1

        # Teardown runs for every acquired runtime except an explicit, committed warm solve.
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

        release_ok = True
        still_pending = False
        release_error: str | None = None
        if runtime_name is not None and api is not None and not kept_for_reuse:
            if runtime_pending_create:
                runtime_name, release_ok, still_pending, release_error = _sweep_pending_runtime_teardown(
                    api,
                    runtime_name,
                    create_done=pending_create_done,
                    create_box=pending_create_box,
                    sweep_seconds=sweep_seconds,
                    outbox_dir=outbox_dir,
                    job_id=job_id,
                    created_at=runtime_created_at if runtime_created_at is not None else time.time(),
                )
            else:
                release_ok, release_error = _safe_delete_runtime(api, runtime_name)
                _write_runtime_record(
                    outbox_dir,
                    runtime_name=runtime_name,
                    runtime_id=runtime_id or runtime_name.split("/", 1)[-1],
                    job_id=job_id,
                    released=release_ok,
                    pending_create=False,
                    created_at=runtime_created_at if runtime_created_at is not None else time.time(),
                    release_error=release_error,
                )

        if api is not None:
            try:
                api.close()
            except Exception:
                pass

        # Update status.json AFTER teardown finishes so we never falsely claim "Colab GPU released"
        teardown_note = None
        if kept_for_reuse:
            print(
                f"[gpudock-bridge] Runtime kept warm for reuse: {runtime_name} "
                "(release with --release-runtime <name> or --release-all when finished)",
                flush=True,
            )
        elif runtime_name is not None:
            if release_ok and not still_pending:
                teardown_note = "Colab GPU released"
            elif still_pending:
                teardown_note = (
                    f"WARNING: Colab GPU creation still pending ({release_error}) — run Release GPUs!"
                )
            else:
                teardown_note = (
                    f"WARNING: Colab GPU release failed ({release_error}) — run Release GPUs!"
                )
            if final_state == "failed":
                post_message = f"{final_message} ({teardown_note})"
            else:
                post_message = f"{final_message}; {teardown_note}"
        else:
            post_message = final_message

        if not kept_for_reuse:
            if should_commit_done:
                exit_code = 1
            try:
                write_bridge_status(
                    outbox_dir,
                    job_id,
                    final_state,
                    progress=final_progress,
                    message=post_message,
                    error=final_error,
                    reconnect_count=reconnect_count,
                )
                if should_commit_done:
                    try:
                        _write_done_flag(outbox_dir, job_id)
                    except Exception as exc:
                        error = f"Failed to write done.flag: {exc}"
                        write_bridge_status(
                            outbox_dir, job_id, "failed", progress=0.0,
                            message=f"{error} ({teardown_note})" if teardown_note else error,
                            error=error, reconnect_count=reconnect_count,
                        )
                    else:
                        exit_code = 0
            except Exception as status_exc:
                print(
                    f"[gpudock-bridge] WARNING: failed to finalize outbox status: {status_exc}",
                    file=sys.stderr,
                    flush=True,
                )
        tmp_dir_obj.cleanup()

    return exit_code


def _install_signal_handlers() -> None:
    def _on_signal(_signum: int, _frame: Any) -> None:
        _ABORT_EVENT.set()

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="GPUDock Direct Colab Bridge for NeDO Hybrid Physics"
    )
    p.add_argument("--check", action="store_true", help="Check GPUDock auth & GPUs (JSON stdout)")
    p.add_argument(
        "--release-all",
        action="store_true",
        help="Emergency release of all active Colab runtimes (JSON stdout)",
    )
    p.add_argument(
        "--release-runtime",
        default="",
        help="Release a single Colab runtime by full name (runtimes/<id>) or bare id (JSON stdout)",
    )
    p.add_argument("--inbox-dir", default="", help="Local inbox/<job_id> directory")
    p.add_argument("--outbox-dir", default="", help="Local outbox/<job_id> directory")
    p.add_argument("--repo-dir", default=str(_REPO_ROOT), help="Local nedo_blender repository root")
    p.add_argument("--gpu-order", default="L4,A100,T4", help="Comma-separated Colab GPU priority")
    p.add_argument("--retry-interval", type=float, default=30.0, help="Seconds between GPU queue retries")
    p.add_argument("--max-wait-minutes", type=float, default=15.0, help="Max minutes to queue for GPU")
    p.add_argument(
        "--total-timeout",
        type=float,
        default=5400.0,
        help="Max seconds for remote Colab solve step (default: 5400.0)",
    )
    p.add_argument(
        "--max-reconnects", type=int, default=5,
        help="Maximum reconnect attempts on the same runtime after a solve disconnect (default: 5)",
    )
    p.add_argument(
        "--keep-runtime", action="store_true",
        help="Keep the Colab runtime warm after a successful solve",
    )
    p.add_argument(
        "--reuse-runtime", default="",
        help="Attach to an existing Colab runtime by name or ID",
    )
    p.add_argument(
        "--draft", action="store_true",
        help="Stage a fast preview with at most 3 substeps and 24 iterations",
    )
    p.add_argument(
        "--sweep-seconds",
        type=float,
        default=None,
        help=(
            "Seconds to sweep for late-materializing runtimes after mid-create cancel or "
            "with --release-runtime (default: 0.0 for --release-runtime, 180.0 for solve)"
        ),
    )
    p.add_argument("--cancel-flag", default="", help="Optional path to cancel.flag")
    p.add_argument(
        "--mock-bridge",
        action="store_true",
        help="Run offline deterministic mock-solve through bridge lifecycle (zero Colab spend)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    _install_signal_handlers()
    args = build_arg_parser().parse_args(argv)

    if args.check:
        return cmd_check()
    if args.release_all:
        return cmd_release_all()
    if args.release_runtime:
        rel_sweep = 0.0 if args.sweep_seconds is None else float(args.sweep_seconds)
        return cmd_release_runtime(str(args.release_runtime), sweep_seconds=rel_sweep)

    if not args.inbox_dir or not args.outbox_dir:
        print("Error: --inbox-dir and --outbox-dir are required for solve mode.", file=sys.stderr)
        return 2
    if args.max_reconnects < 0:
        print("Error: --max-reconnects must be non-negative.", file=sys.stderr)
        return 2

    solve_sweep = 180.0 if args.sweep_seconds is None else float(args.sweep_seconds)
    return run_solve_bridge(
        inbox_dir=Path(args.inbox_dir),
        outbox_dir=Path(args.outbox_dir),
        repo_dir=Path(args.repo_dir),
        gpu_order=str(args.gpu_order),
        retry_interval=float(args.retry_interval),
        max_wait_minutes=float(args.max_wait_minutes),
        total_timeout=float(args.total_timeout),
        sweep_seconds=solve_sweep,
        cancel_flag=Path(args.cancel_flag) if args.cancel_flag else None,
        mock_bridge=bool(args.mock_bridge),
        max_reconnects=args.max_reconnects,
        keep_runtime=args.keep_runtime,
        reuse_runtime=args.reuse_runtime,
        draft_mode=args.draft,
    )


if __name__ == "__main__":
    raise SystemExit(main())
