"""Drive / local folder sync watcher daemon for NeDO Hybrid Physics.

Monitors `<sync_dir>/inbox/<job_id>/ready.flag`, verifies `<job_id>/manifest.json`
SHA-256 integrity before starting (retrying cleanly on incomplete Google Drive
syncs), supports cancellation via `<job_id>/cancel.flag`, writes structured
progress updates to `<sync_dir>/outbox/<job_id>/status.json`, and delegates
solving to `nedo_hybrid.runner.run_job_dir`.

CLI usage:
    python -m worker.folder_watcher \\
        --sync-dir /content/drive/MyDrive/nedo_sync \\
        --weights /content/nedo/checkpoints/2026-12-05.pt \\
        [--checkpoint-dir /content/drive/MyDrive/nedo_sync/checkpoints] \\
        [--poll-interval 2.0] [--mock-solve] [--once]
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import signal
import sys
import time
import traceback
from typing import Any

VALID_STATES = frozenset(
    {"queued", "meshing", "solving", "exporting", "done", "failed", "cancelled"}
)
TERMINAL_STATES = frozenset({"done", "failed", "cancelled"})

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_UNSAFE_MANIFEST_HINTS = (
    "traversal",
    "unsafe",
    "outside",
    "escapes",
    "not permitted",
    "backslash",
    "drive-qualified",
    "absolute",
)


def is_safe_job_id(job_id: str) -> bool:
    """Validate that job_id is a safe single path component with no traversal."""
    if not isinstance(job_id, str) or not job_id:
        return False
    if "/" in job_id or "\\" in job_id or "\x00" in job_id:
        return False
    if ".." in job_id or job_id in (".", ".."):
        return False
    return _SAFE_JOB_ID_RE.match(job_id) is not None


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError:
        # Fallback for FUSE / Google Drive mounts that occasionally reject rename
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        path.write_text(text, encoding="utf-8")


def write_status(
    outbox_job_dir: Path,
    job_id: str,
    state: str,
    *,
    progress: float = 0.0,
    message: str = "",
    frame: int = 0,
    total_frames: int = 0,
    error: str | None = None,
    checkpoint_bypass_reasons: tuple[str, ...] | list[str] | None = None,
    pinch_recovery_receipt: object = None,
) -> Path:
    """Write `<outbox_job_dir>/status.json` matching the shared Blender/runner contract."""
    if state not in VALID_STATES:
        raise ValueError(f"Invalid job state {state!r}; expected one of {sorted(VALID_STATES)}")
    clamped = max(0.0, min(1.0, float(progress)))
    payload: dict[str, Any] = {
        "job_id": job_id,
        "state": state,
        "progress": round(clamped, 4),
        "message": str(message),
        "frame": int(frame),
        "total_frames": int(total_frames),
        "updated_at": round(time.time(), 3),
    }
    if error is not None:
        payload["error"] = str(error)
    if checkpoint_bypass_reasons:
        payload["checkpoint_bypassed"] = True
        payload["checkpoint_bypass_reasons"] = list(checkpoint_bypass_reasons)
    if state == "failed" and type(pinch_recovery_receipt) is dict:
        payload["pinch_recovery_receipt"] = pinch_recovery_receipt
    status_path = outbox_job_dir / "status.json"
    _atomic_write_json(status_path, payload)
    return status_path


def _merge_bypass_into_status(
    outbox_job_dir: Path,
    reasons: tuple[str, ...],
    notice: str,
) -> None:
    """Preserve checkpoint bypass notice and metadata in `<outbox_job_dir>/status.json`."""
    if not reasons:
        return
    status = read_status(outbox_job_dir)
    if status is None:
        return
    msg = str(status.get("message", "") or "")
    if notice and notice not in msg:
        status["message"] = f"{msg} ({notice})" if msg else notice
    status["checkpoint_bypassed"] = True
    status["checkpoint_bypass_reasons"] = list(reasons)
    _atomic_write_json(outbox_job_dir / "status.json", status)


def inspect_checkpoint_incompatibility(job_dir: Path) -> tuple[str, ...]:
    """Read-only `allow_pickle=False` check for solver options incompatible with legacy checkpoints.

    Must be called AFTER `verify_manifest(job_dir)`. Returns a tuple of reason tags
    (`initial_overlap_exemption`, `soft_pinch_recovery`), or `()` for standard jobs.
    """
    npz_path = Path(job_dir) / "job.npz"
    if not npz_path.is_file():
        return ()

    import numpy as np
    from nedo_hybrid.manifest import CONFIG_JSON_KEY
    from nedo_hybrid.safe_npz import (
        DEFAULT_JOB_MAX_BYTES,
        DEFAULT_JOB_MAX_MEMBERS,
        DEFAULT_MAX_META_JSON_BYTES,
        open_safe_npz,
    )

    with open_safe_npz(
        npz_path,
        max_compressed_bytes=DEFAULT_JOB_MAX_BYTES,
        max_uncompressed_bytes=DEFAULT_JOB_MAX_BYTES,
        max_members=DEFAULT_JOB_MAX_MEMBERS,
        max_member_bytes={
            CONFIG_JSON_KEY: min(DEFAULT_JOB_MAX_BYTES, DEFAULT_MAX_META_JSON_BYTES),
            "ignored_self_pairs": min(DEFAULT_JOB_MAX_BYTES, 7168),
        },
    ) as data:
        if CONFIG_JSON_KEY not in data.files:
            return ()
        data.check_headers({
            CONFIG_JSON_KEY: (np.dtype(np.uint8), 1),
            "ignored_self_pairs": (np.dtype("<i4"), 2),
        })
        cfg_arr = np.asarray(data[CONFIG_JSON_KEY])
        if cfg_arr.dtype != np.uint8 or cfg_arr.ndim != 1:
            raise ValueError(
                f"{CONFIG_JSON_KEY!r} must be a 1-D uint8 array, "
                f"got dtype={cfg_arr.dtype}, shape={cfg_arr.shape}"
            )
        try:
            config = json.loads(cfg_arr.tobytes().decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Corrupt UTF-8 JSON in {CONFIG_JSON_KEY!r}: {exc}") from exc

        reasons: list[str] = []
        if "ignored_self_pairs" in data.files:
            pairs = data["ignored_self_pairs"]
            if len(pairs) > 0:
                reasons.append("initial_overlap_exemption")
        solver_cfg = config.get("solver") if isinstance(config, dict) else None
        if isinstance(solver_cfg, dict) and solver_cfg.get("soft_pinch_recovery") is True:
            reasons.append("soft_pinch_recovery")
        return tuple(reasons)


def _find_existing_checkpoint_files(
    checkpoint_dir: Path,
    job_id: str,
    *,
    per_job_dir: bool = False,
) -> list[Path]:
    """Return existing legacy checkpoint files in `checkpoint_dir` for `job_id`."""
    if not checkpoint_dir.is_dir():
        return []
    found: dict[str, Path] = {}
    for fname in (f"{job_id}_state.pt", f"{job_id}_frames.npy", f"{job_id}_mesh_cache.npz"):
        candidate = checkpoint_dir / fname
        if candidate.is_file():
            found[candidate.name] = candidate
    if per_job_dir:
        try:
            for entry in checkpoint_dir.iterdir():
                if entry.is_file() and entry.name.endswith(("_state.pt", "_frames.npy", "_mesh_cache.npz")):
                    found[entry.name] = entry
        except OSError:
            pass
    return [found[name] for name in sorted(found)]


def resolve_checkpoint_dir_for_job(
    job_dir: Path,
    checkpoint_dir: Path | None,
    *,
    job_id: str,
    per_job_dir: bool = False,
) -> tuple[Path | None, tuple[str, ...], str | None]:
    """Resolve effective `checkpoint_dir` for a manifest-verified job.

    Returns `(effective_checkpoint_dir, bypass_reasons, bypass_notice)`.
    Raises `ValueError` if incompatible solver options are enabled and historical
    checkpoint files already exist in `checkpoint_dir`.
    """
    if checkpoint_dir is None:
        return None, (), None

    ckpt_path = Path(checkpoint_dir)
    reasons = inspect_checkpoint_incompatibility(job_dir)
    if not reasons:
        return ckpt_path, (), None

    existing = _find_existing_checkpoint_files(ckpt_path, job_id, per_job_dir=per_job_dir)
    reason_text = ", ".join(reasons)
    if existing:
        names = ", ".join(p.name for p in existing)
        raise ValueError(
            f"Existing checkpoint file(s) ({names}) found in {ckpt_path} for job {job_id!r}, "
            f"but legacy checkpoint/resume is incompatible with {reason_text}. "
            f"Remove --checkpoint-dir or use a fresh checkpoint/output directory to solve from scratch."
        )

    notice = (
        f"Checkpoint/resume disabled for this job (incompatible mode: {reason_text}); "
        "running with checkpoint_dir=None"
    )
    return None, reasons, notice


def read_status(outbox_job_dir: Path) -> dict[str, Any] | None:
    """Read `<outbox_job_dir>/status.json` if present and valid JSON; else None."""
    status_path = outbox_job_dir / "status.json"
    if not status_path.is_file():
        return None
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _log(job_id: str, state: str, message: str, **extra: Any) -> None:
    ts = time.strftime("%H:%M:%S")
    suffix = " ".join(f"{k}={v}" for k, v in extra.items())
    line = f"[{ts}] [watcher] job={job_id} state={state}"
    if suffix:
        line += f" {suffix}"
    if message:
        line += f" msg={message}"
    print(line, flush=True)


def _is_unsafe_manifest_error(exc: Exception) -> bool:
    """Distinguish security/path-traversal errors (fail fast) from Drive partial syncs (retry)."""
    if not isinstance(exc, ValueError):
        return False
    low = str(exc).lower()
    if any(tok in low for tok in ("mismatch", "missing", "size", "sha256", "sha-256", "not found")):
        return False
    return any(tok in low for tok in _UNSAFE_MANIFEST_HINTS)


def _snapshot_dir_progress(job_dir: Path) -> tuple[tuple[str, int, int], ...]:
    """Capture `(filename, size, mtime_ns)` for all files in `job_dir` to detect ongoing Drive sync progress."""
    entries: list[tuple[str, int, int]] = []
    try:
        for child in job_dir.iterdir():
            try:
                if child.is_file():
                    st = child.stat()
                    entries.append((child.name, int(st.st_size), int(st.st_mtime_ns)))
            except OSError:
                continue
    except OSError:
        return ()
    entries.sort()
    return tuple(entries)


@dataclass
class _PendingRetry:
    first_seen: float
    last_progress_at: float
    last_snapshot: tuple[tuple[str, int, int], ...]
    attempts: int = 0
    last_error: str = ""


class FolderWatcher:
    """Polls `<sync_dir>/inbox/` for ready jobs and runs `nedo_hybrid.runner.run_job_dir`."""

    def __init__(
        self,
        sync_dir: Path,
        *,
        weights_path: Path | None = None,
        checkpoint_dir: Path | None = None,
        poll_interval: float = 2.0,
        sync_timeout: float = 120.0,
        mock_solve: bool = False,
    ) -> None:
        self.sync_dir = Path(sync_dir).resolve()
        self.inbox_dir = self.sync_dir / "inbox"
        self.outbox_dir = self.sync_dir / "outbox"
        self.weights_path = None if weights_path is None else Path(weights_path).resolve()
        self.checkpoint_dir = None if checkpoint_dir is None else Path(checkpoint_dir).resolve()
        self.poll_interval = max(0.1, float(poll_interval))
        self.sync_timeout = max(1.0, float(sync_timeout))
        self.mock_solve = bool(mock_solve)
        self._stop_requested = False
        self._retries: dict[str, _PendingRetry] = {}
        self._warned_unsafe: set[str] = set()

        if not self.mock_solve:
            if self.weights_path is None:
                raise ValueError("--weights is required unless --mock-solve is set")
            if not self.weights_path.is_file():
                raise FileNotFoundError(f"Weights checkpoint not found: {self.weights_path}")

    def request_stop(self) -> None:
        self._stop_requested = True

    def ensure_dirs(self) -> None:
        self.inbox_dir.mkdir(parents=True, exist_ok=True)
        self.outbox_dir.mkdir(parents=True, exist_ok=True)
        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _safe_child_dir(self, parent: Path, job_id: str) -> Path | None:
        if not is_safe_job_id(job_id):
            if job_id not in self._warned_unsafe:
                self._warned_unsafe.add(job_id)
                _log(repr(job_id), "skipped", "rejected unsafe job_id")
            return None
        candidate = parent / job_id
        try:
            resolved_parent = parent.resolve()
            resolved_child = candidate.resolve(strict=False)
            if resolved_child.parent != resolved_parent:
                if job_id not in self._warned_unsafe:
                    self._warned_unsafe.add(job_id)
                    _log(job_id, "skipped", "rejected path escape outside sync_dir")
                return None
        except OSError:
            return None
        return candidate

    def _is_terminal(self, outbox_job_dir: Path) -> bool:
        if (outbox_job_dir / "done.flag").is_file():
            return True
        status = read_status(outbox_job_dir)
        if status is not None and status.get("state") in TERMINAL_STATES:
            return True
        return False

    def discover_ready_jobs(self) -> list[tuple[str, Path]]:
        """Return FIFO-sorted list of `(job_id, inbox_job_dir)` with `ready.flag` not yet terminal."""
        if not self.inbox_dir.is_dir():
            return []
        found: list[tuple[float, str, Path]] = []
        try:
            entries = list(self.inbox_dir.iterdir())
        except OSError as exc:
            _log("-", "warning", f"failed to list inbox: {exc}")
            return []

        for entry in entries:
            if not entry.is_dir():
                continue
            job_id = entry.name
            safe_in = self._safe_child_dir(self.inbox_dir, job_id)
            if safe_in is None:
                continue
            ready_flag = safe_in / "ready.flag"
            if not ready_flag.is_file():
                continue
            safe_out = self._safe_child_dir(self.outbox_dir, job_id)
            if safe_out is None or self._is_terminal(safe_out):
                self._retries.pop(job_id, None)
                continue
            try:
                mtime = ready_flag.stat().st_mtime
            except OSError:
                mtime = time.time()
            found.append((mtime, job_id, safe_in))

        found.sort(key=lambda item: (item[0], item[1]))
        return [(job_id, path) for _, job_id, path in found]

    def process_job(self, job_id: str, inbox_job_dir: Path, *, once: bool = False) -> str:
        """Process a single discovered job. Returns final state string or 'retry'."""
        from nedo_hybrid.manifest import verify_manifest
        from nedo_hybrid.runner import run_job_dir

        outbox_job_dir = self._safe_child_dir(self.outbox_dir, job_id)
        if outbox_job_dir is None:
            return "skipped"
        outbox_job_dir.mkdir(parents=True, exist_ok=True)
        cancel_flag = inbox_job_dir / "cancel.flag"

        # 1. Check cancellation before starting.
        if cancel_flag.is_file():
            write_status(outbox_job_dir, job_id, "cancelled", progress=0.0, message="Cancelled before start")
            self._retries.pop(job_id, None)
            _log(job_id, "cancelled", "cancel.flag detected before start")
            return "cancelled"

        # 2. Verify manifest SHA-256 BEFORE starting (skip/retry cleanly on incomplete Drive sync).
        try:
            manifest = verify_manifest(inbox_job_dir)
            manifest_job_id = manifest.get("job_id")
            if manifest_job_id is not None and str(manifest_job_id) != job_id:
                raise ValueError(
                    f"Manifest job_id mismatch: manifest={manifest_job_id!r}, dir={job_id!r}"
                )
        except (FileNotFoundError, json.JSONDecodeError, ValueError, OSError) as exc:
            if _is_unsafe_manifest_error(exc):
                err_msg = f"Manifest security check failed: {exc}"
                write_status(outbox_job_dir, job_id, "failed", progress=0.0, message=err_msg, error=err_msg)
                self._retries.pop(job_id, None)
                _log(job_id, "failed", err_msg)
                return "failed"

            now = time.monotonic()
            snapshot = _snapshot_dir_progress(inbox_job_dir)
            retry = self._retries.get(job_id)
            made_progress = False
            if retry is None:
                retry = _PendingRetry(
                    first_seen=now,
                    last_progress_at=now,
                    last_snapshot=snapshot,
                )
                self._retries[job_id] = retry
            elif snapshot != retry.last_snapshot:
                # Upload/sync is actively progressing (file sizes or mtimes changed): reset stall timer.
                retry.last_snapshot = snapshot
                retry.last_progress_at = now
                made_progress = True
            retry.attempts += 1
            retry.last_error = str(exc)
            stalled = now - retry.last_progress_at

            if not once and stalled >= self.sync_timeout:
                err_msg = (
                    f"Manifest verification stalled with zero sync progress for {stalled:.1f}s: {exc}"
                )
                write_status(outbox_job_dir, job_id, "failed", progress=0.0, message=err_msg, error=err_msg)
                self._retries.pop(job_id, None)
                _log(job_id, "failed", err_msg, attempts=retry.attempts)
                return "failed"

            write_status(
                outbox_job_dir,
                job_id,
                "queued",
                progress=0.0,
                message=(
                    f"Waiting for Drive sync / manifest verification "
                    f"(attempt {retry.attempts}, stalled {stalled:.0f}s)"
                ),
            )
            _log(
                job_id,
                "queued",
                f"incomplete sync, will retry ({exc})",
                attempt=retry.attempts,
                progress="active" if made_progress else f"stalled_{stalled:.1f}s",
            )
            return "retry"

        self._retries.pop(job_id, None)

        # 3. Resolve checkpoint compatibility before launching solver.
        raw_ckpt_dir = None if self.checkpoint_dir is None else (self.checkpoint_dir / job_id)
        try:
            job_ckpt_dir, bypass_reasons, bypass_notice = resolve_checkpoint_dir_for_job(
                inbox_job_dir,
                raw_ckpt_dir,
                job_id=job_id,
                per_job_dir=True,
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            write_status(
                outbox_job_dir,
                job_id,
                "failed",
                progress=0.0,
                message=err_msg,
                error=err_msg,
            )
            _log(job_id, "failed", err_msg)
            return "failed"

        queued_msg = "Manifest verified; launching solver"
        if bypass_reasons and bypass_notice:
            queued_msg = f"{queued_msg} ({bypass_notice})"
            _log(
                job_id,
                "warning",
                bypass_notice,
                reasons=",".join(bypass_reasons),
                checkpoint_dir="None",
            )

        write_status(
            outbox_job_dir,
            job_id,
            "queued",
            progress=0.0,
            message=queued_msg,
            checkpoint_bypass_reasons=bypass_reasons or None,
        )
        mode = "mock" if self.mock_solve else "gpu"
        _log(job_id, "queued", "manifest verified, starting solve", mode=mode)

        t0 = time.monotonic()
        try:
            result = run_job_dir(
                inbox_job_dir,
                outbox_job_dir,
                weights_path=self.weights_path,
                mock_solve=self.mock_solve,
                checkpoint_dir=job_ckpt_dir,
                cancel_flag_path=cancel_flag,
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            elapsed = time.monotonic() - t0
            if (outbox_job_dir / "done.flag").is_file():
                if bypass_reasons and bypass_notice:
                    _merge_bypass_into_status(outbox_job_dir, bypass_reasons, bypass_notice)
                _log(job_id, "done", f"completed before post-run error ({type(exc).__name__})", seconds=f"{elapsed:.2f}")
                return "done"
            if cancel_flag.is_file():
                write_status(
                    outbox_job_dir,
                    job_id,
                    "cancelled",
                    progress=0.0,
                    message="Job cancelled during execution",
                    checkpoint_bypass_reasons=bypass_reasons or None,
                )
                _log(job_id, "cancelled", "cancelled during solve", seconds=f"{elapsed:.2f}")
                return "cancelled"
            err_msg = f"{type(exc).__name__}: {exc}"
            write_status(
                outbox_job_dir,
                job_id,
                "failed",
                progress=0.0,
                message=err_msg,
                error=err_msg,
                checkpoint_bypass_reasons=bypass_reasons or None,
                pinch_recovery_receipt=getattr(exc, "pinch_recovery_receipt", None),
            )
            _log(job_id, "failed", err_msg, seconds=f"{elapsed:.2f}")
            traceback.print_exc(file=sys.stderr)
            return "failed"

        elapsed = time.monotonic() - t0
        status = read_status(outbox_job_dir)
        final_state = (
            result.get("state")
            if isinstance(result, dict) and result.get("state") in VALID_STATES
            else (status.get("state") if status is not None else None)
        )

        # Terminal precedence: a committed completion (done.flag / state=='done')
        # must NEVER be overwritten by a late-arriving cancel.flag.
        if (outbox_job_dir / "done.flag").is_file() or final_state == "done":
            if status is None or status.get("state") != "done":
                done_msg = f"Completed ({bypass_notice})" if (bypass_reasons and bypass_notice) else "Completed"
                write_status(
                    outbox_job_dir,
                    job_id,
                    "done",
                    progress=1.0,
                    message=done_msg,
                    checkpoint_bypass_reasons=bypass_reasons or None,
                )
            elif bypass_reasons and bypass_notice:
                _merge_bypass_into_status(outbox_job_dir, bypass_reasons, bypass_notice)
            _log(job_id, "done", "completed", seconds=f"{elapsed:.2f}")
            return "done"

        if cancel_flag.is_file() or final_state == "cancelled":
            if status is None or status.get("state") != "cancelled":
                write_status(
                    outbox_job_dir,
                    job_id,
                    "cancelled",
                    progress=0.0,
                    message="Job cancelled",
                    checkpoint_bypass_reasons=bypass_reasons or None,
                )
            elif bypass_reasons and bypass_notice:
                _merge_bypass_into_status(outbox_job_dir, bypass_reasons, bypass_notice)
            _log(job_id, "cancelled", "job cancelled", seconds=f"{elapsed:.2f}")
            return "cancelled"

        if final_state == "failed":
            if bypass_reasons and bypass_notice:
                _merge_bypass_into_status(outbox_job_dir, bypass_reasons, bypass_notice)
            _log(job_id, "failed", (status or {}).get("message", "runner reported failure"), seconds=f"{elapsed:.2f}")
            return "failed"

        # Unexpected non-terminal return from runner without done.flag
        err_msg = "Runner returned without writing done.flag"
        write_status(
            outbox_job_dir,
            job_id,
            "failed",
            progress=0.0,
            message=err_msg,
            error=err_msg,
            checkpoint_bypass_reasons=bypass_reasons or None,
        )
        _log(job_id, "failed", err_msg, seconds=f"{elapsed:.2f}")
        return "failed"

    def poll_once(self, *, once: bool = False) -> dict[str, str]:
        """Scan inbox once and process all ready jobs. Returns `{job_id: outcome}`."""
        self.ensure_dirs()
        outcomes: dict[str, str] = {}
        for job_id, inbox_job_dir in self.discover_ready_jobs():
            if self._stop_requested:
                break
            try:
                outcomes[job_id] = self.process_job(job_id, inbox_job_dir, once=once)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                _log(job_id, "failed", f"unhandled watcher error: {type(exc).__name__}: {exc}")
                traceback.print_exc(file=sys.stderr)
                outcomes[job_id] = "failed"
        return outcomes

    def run_forever(self) -> None:
        """Continuously watch `<sync_dir>/inbox` until interrupted."""
        self.ensure_dirs()
        _log(
            "-",
            "watching",
            f"inbox={self.inbox_dir} outbox={self.outbox_dir}",
            mode="mock" if self.mock_solve else "gpu",
            poll=f"{self.poll_interval:.1f}s",
        )
        while not self._stop_requested:
            self.poll_once(once=False)
            if self._stop_requested:
                break
            time.sleep(self.poll_interval)
        _log("-", "stopped", "watcher shut down cleanly")


def watch_sync_dir(
    sync_dir: Path,
    *,
    weights_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    poll_interval: float = 2.0,
    sync_timeout: float = 120.0,
    mock_solve: bool = False,
    once: bool = False,
) -> dict[str, str]:
    """Convenience entry point for programmatic invocation."""
    watcher = FolderWatcher(
        sync_dir=sync_dir,
        weights_path=weights_path,
        checkpoint_dir=checkpoint_dir,
        poll_interval=poll_interval,
        sync_timeout=sync_timeout,
        mock_solve=mock_solve,
    )
    if once:
        return watcher.poll_once(once=True)
    watcher.run_forever()
    return {}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m worker.folder_watcher",
        description="Watch a Drive/local sync folder and run NeDO Hybrid Physics jobs.",
    )
    parser.add_argument(
        "--sync-dir",
        type=Path,
        required=True,
        help="Root sync directory containing inbox/ and outbox/ subdirectories.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Path to upstream NeDO weights checkpoint (.pt). Required unless --mock-solve is set.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for periodic Drive resume checkpoints.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Seconds between inbox scans in daemon mode (default: 2.0).",
    )
    parser.add_argument(
        "--sync-timeout",
        type=float,
        default=120.0,
        help="Seconds to retry incomplete Drive manifest sync before marking failed (default: 120.0).",
    )
    parser.add_argument(
        "--mock-solve",
        action="store_true",
        help="Use CPU deterministic mock solver instead of GPU NeDO solver.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Process currently ready jobs once and exit.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        watcher = FolderWatcher(
            sync_dir=args.sync_dir,
            weights_path=args.weights,
            checkpoint_dir=args.checkpoint_dir,
            poll_interval=args.poll_interval,
            sync_timeout=args.sync_timeout,
            mock_solve=args.mock_solve,
        )
    except (ValueError, FileNotFoundError) as exc:
        print(f"[watcher] ERROR: {exc}", file=sys.stderr)
        return 2

    def _handle_signal(_signum: int, _frame: Any) -> None:
        watcher.request_stop()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    try:
        if args.once:
            outcomes = watcher.poll_once(once=True)
            _log("-", "idle", f"single pass complete; jobs={len(outcomes)}")
            return 0
        watcher.run_forever()
        return 0
    except KeyboardInterrupt:
        _log("-", "stopped", "interrupted by user")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
