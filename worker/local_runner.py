# SPDX-License-Identifier: Apache-2.0
"""Local GPU / CPU Direct Solver Bridge for NeDO Hybrid Physics.

Standalone CLI script runnable directly from a source checkout OR from the
self-contained `blender_nedo/_bundled_runtime` directory packaged in release zips:

    python worker/local_runner.py \
        --job-dir <inbox/job_id> \
        --outbox-dir <outbox/job_id> \
        --device auto|cuda|cpu

Design invariants:
- Pure Python stdlib at import time so `--help` works in any Python interpreter
  and missing solver packages (`torch`, `scipy`, `numpy`) produce crisp, actionable
  errors in `<outbox>/status.json` instead of raw tracebacks.
- Resolves compute device (`cuda` when available under `auto`, otherwise `cpu` with
  a clear notice in `status.json`).
- Handles `SIGTERM` / `SIGINT` cleanly by writing `cancel.flag` so `nedo_hybrid.runner`
  exits cooperatively with `state="cancelled"`.
- Executes the exact same `nedo_hybrid.runner` solver + SHA-256 `manifest.json` +
  `.pc2` two-phase commit pipeline (`done.flag` written LAST) as Colab so
  `blender_nedo/importer.py` imports results identically.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
import traceback
from typing import Any

# Ensure parent repo root (or `_bundled_runtime` root) is importable regardless of CWD.
_RUNTIME_ROOT = Path(__file__).resolve().parent.parent
if str(_RUNTIME_ROOT) not in sys.path:
    sys.path.insert(0, str(_RUNTIME_ROOT))

_UPSTREAM_ENV = os.environ.get("NEDO_UPSTREAM_DIR", "").strip()
if _UPSTREAM_ENV and Path(_UPSTREAM_ENV).is_dir() and _UPSTREAM_ENV not in sys.path:
    sys.path.insert(0, _UPSTREAM_ENV)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ABORT_EVENT = threading.Event()
_ACTIVE_CANCEL_FLAG: Path | None = None


def _safe_job_id(raw: str) -> str:
    text = str(raw or "").strip()
    if text and ".." not in text and _SAFE_JOB_ID_RE.match(text):
        return text
    return "local_job"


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
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())


def _write_cancel_flag(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.parent / f".cancel.flag.{os.getpid()}.{time.time_ns()}.tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            handle.write(f"cancelled {time.time():.3f}\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except OSError:
        try:
            path.write_text(f"cancelled {time.time():.3f}\n", encoding="utf-8")
        except OSError:
            pass


def write_local_status(
    outbox_dir: Path,
    job_id: str,
    state: str,
    *,
    stage: str = "init",
    device: str = "auto",
    device_name: str = "",
    progress: float = 0.0,
    message: str = "",
    frame: int = 0,
    total_frames: int = 0,
    error: str | None = None,
) -> Path:
    """Atomically write `<outbox_dir>/status.json` with local stage & device diagnostics."""
    norm_state = state if state in ("running", "done", "failed", "cancelled") else "running"
    payload: dict[str, Any] = {
        "job_id": _safe_job_id(job_id),
        "state": norm_state,
        "stage": str(stage or norm_state),
        "device": str(device or "auto"),
        "progress": round(max(0.0, min(1.0, float(progress))), 4),
        "message": str(message),
        "frame": int(frame),
        "total_frames": int(total_frames),
        "updated_at": round(time.time(), 3),
    }
    if device_name:
        payload["device_name"] = str(device_name)
    if error is not None:
        payload["error"] = str(error)
    target = outbox_dir / "status.json"
    _atomic_write_json(target, payload)
    return target


def _infer_job_id(inbox_dir: Path) -> str:
    manifest_path = inbox_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data.get("job_id"):
                return _safe_job_id(str(data["job_id"]))
        except (OSError, json.JSONDecodeError):
            pass
    return _safe_job_id(inbox_dir.name)


def _discover_local_weights(explicit: Path | None) -> Path | None:
    """Locate an optional upstream NeDO LearnedOptimizer `.pt` checkpoint locally."""
    if explicit is not None:
        resolved = explicit.expanduser().resolve()
        return resolved if resolved.is_file() else None

    env_weights = os.environ.get("NEDO_WEIGHTS_PATH", "").strip()
    if env_weights:
        cand = Path(env_weights).expanduser().resolve()
        if cand.is_file():
            return cand

    search_dirs: list[Path] = [
        _RUNTIME_ROOT / "checkpoints",
        Path.home() / "nedo" / "checkpoints",
    ]
    if _UPSTREAM_ENV:
        search_dirs.insert(0, Path(_UPSTREAM_ENV) / "checkpoints")

    for ckpt_dir in search_dirs:
        if not ckpt_dir.is_dir():
            continue
        pts = sorted(ckpt_dir.glob("*.pt"), reverse=True)
        if pts:
            return pts[0].resolve()
    return None


def _check_missing_packages(required: tuple[str, ...]) -> list[str]:
    missing: list[str] = []
    for pkg in required:
        if importlib.util.find_spec(pkg) is None:
            missing.append(pkg)
            continue
        try:
            __import__(pkg)
        except Exception:
            missing.append(pkg)
    return missing


def _install_signal_handlers() -> None:
    def _on_signal(_signum: int, _frame: Any) -> None:
        _ABORT_EVENT.set()
        if _ACTIVE_CANCEL_FLAG is not None:
            _write_cancel_flag(_ACTIVE_CANCEL_FLAG)

    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _on_signal)
            except (ValueError, OSError):
                pass


def run_local_job(
    job_dir: Path,
    outbox_dir: Path,
    *,
    device: str = "auto",
    weights_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    cancel_flag_path: Path | None = None,
    mock_solve: bool = False,
) -> int:
    """Execute one local NeDO job from `job_dir` into `outbox_dir`."""
    global _ACTIVE_CANCEL_FLAG

    inbox = Path(job_dir).resolve()
    outbox = Path(outbox_dir).resolve()
    outbox.mkdir(parents=True, exist_ok=True)
    cancel_flag = (
        Path(cancel_flag_path).resolve()
        if cancel_flag_path is not None
        else (inbox / "cancel.flag")
    )
    _ACTIVE_CANCEL_FLAG = cancel_flag

    req_device = str(device or "auto").strip().lower()
    if req_device not in ("auto", "cuda", "cpu"):
        req_device = "auto"

    job_id = _infer_job_id(inbox)
    resolved_device = "cpu" if req_device == "cpu" else req_device
    device_name = "CPU"

    try:
        if _ABORT_EVENT.is_set() or cancel_flag.is_file():
            write_local_status(
                outbox,
                job_id,
                "cancelled",
                stage="cancelled",
                device=resolved_device,
                progress=0.0,
                message="Cancelled before start",
            )
            return 0

        write_local_status(
            outbox,
            job_id,
            "running",
            stage="init",
            device=req_device,
            progress=0.01,
            message="Checking local Python dependencies and compute device...",
        )

        # 1. Dependency guard
        if mock_solve:
            missing = _check_missing_packages(("numpy",))
            if missing:
                err_msg = (
                    f"Missing required package(s): {', '.join(missing)}. "
                    "Install via: pip install torch scipy numpy (or switch Mode to Colab Direct)."
                )
                write_local_status(
                    outbox,
                    job_id,
                    "failed",
                    stage="preflight",
                    device=req_device,
                    progress=0.0,
                    message=err_msg,
                    error=err_msg,
                )
                print(f"[local_runner] ERROR: {err_msg}", file=sys.stderr, flush=True)
                return 1
            resolved_device = "cpu"
            device_name = "CPU (mock)"
            use_gpu_nedo = False
            device_notice = "Local CPU mock-solve"
        else:
            missing = _check_missing_packages(("torch", "scipy", "numpy"))
            if missing:
                err_msg = (
                    f"Missing required package(s): {', '.join(missing)}. "
                    "Install with: pip install torch scipy numpy "
                    "(or switch Mode to Colab Direct in Step 3)."
                )
                write_local_status(
                    outbox,
                    job_id,
                    "failed",
                    stage="preflight",
                    device=req_device,
                    progress=0.0,
                    message=err_msg,
                    error=err_msg,
                )
                print(f"[local_runner] ERROR: {err_msg}", file=sys.stderr, flush=True)
                return 1

            import torch

            cuda_available = bool(torch.cuda.is_available())
            if req_device == "cuda" and not cuda_available:
                err_msg = (
                    "CUDA device requested (--device cuda), but torch.cuda.is_available() is False. "
                    "Switch Local Device to Auto/CPU, install CUDA PyTorch, or use Colab Direct."
                )
                write_local_status(
                    outbox,
                    job_id,
                    "failed",
                    stage="preflight",
                    device="cuda",
                    progress=0.0,
                    message=err_msg,
                    error=err_msg,
                )
                print(f"[local_runner] ERROR: {err_msg}", file=sys.stderr, flush=True)
                return 1

            has_nedo_gpu_stack = (
                importlib.util.find_spec("nedo") is not None
                and importlib.util.find_spec("warp") is not None
            )
            found_weights = _discover_local_weights(weights_path)

            if req_device in ("auto", "cuda") and cuda_available:
                resolved_device = "cuda"
                try:
                    device_name = str(torch.cuda.get_device_name(0))
                except Exception:
                    device_name = "CUDA GPU"
                if has_nedo_gpu_stack and found_weights is not None:
                    use_gpu_nedo = True
                    device_notice = f"CUDA GPU ({device_name})"
                else:
                    use_gpu_nedo = False
                    missing_gpu_parts: list[str] = []
                    if not has_nedo_gpu_stack:
                        missing_gpu_parts.append("upstream nedo/warp")
                    if found_weights is None:
                        missing_gpu_parts.append("weights .pt")
                    device_notice = (
                        f"Preview/Mock Elastic Fallback ({device_name}; missing local "
                        f"{', '.join(missing_gpu_parts)} — use Colab Direct for full coupled contact)"
                    )
            else:
                resolved_device = "cpu"
                device_name = "CPU"
                use_gpu_nedo = False
                if req_device == "auto":
                    device_notice = (
                        "Preview/Mock Elastic Fallback (no CUDA / no local NeDO Warp+.pt weights "
                        "— use Colab Direct for full coupled contact)"
                    )
                else:
                    device_notice = (
                        "Preview/Mock Elastic Fallback (CPU mode — use Colab Direct for full coupled contact)"
                    )

        if not inbox.is_dir():
            err_msg = f"Input job directory does not exist: {inbox}"
            write_local_status(
                outbox,
                job_id,
                "failed",
                stage="preflight",
                device=resolved_device,
                device_name=device_name,
                progress=0.0,
                message=err_msg,
                error=err_msg,
            )
            print(f"[local_runner] ERROR: {err_msg}", file=sys.stderr, flush=True)
            return 1

        # 2. Import nedo_hybrid.runner from repo or _bundled_runtime
        from nedo_hybrid import runner as nedo_runner

        device_tag = f"{resolved_device}:{device_name}" if resolved_device == "cuda" else "cpu"
        write_local_status(
            outbox,
            job_id,
            "running",
            stage="queued",
            device=resolved_device,
            device_name=device_name,
            progress=0.03,
            message=f"[{device_tag}] {device_notice}",
        )

        # Wrap runner._write_status so every stage progress update preserves
        # our normalized state (`running`/`done`/`failed`/`cancelled`), `stage`, and `device`.
        orig_write_status = nedo_runner._write_status

        def _wrapped_write_status(
            target_outbox: Path,
            st_job_id: str,
            raw_state: str,
            *,
            progress: float = 0.0,
            message: str = "",
            frame: int = 0,
            total_frames: int = 0,
            error: str | None = None,
        ) -> None:
            if _ABORT_EVENT.is_set():
                _write_cancel_flag(cancel_flag)
            stage_name = str(raw_state or "running")
            pub_state = stage_name if stage_name in ("done", "failed", "cancelled") else "running"
            clean_msg = str(message or stage_name)
            if not clean_msg.startswith(f"[{device_tag}]"):
                clean_msg = f"[{device_tag}] {clean_msg}"
            write_local_status(
                target_outbox,
                st_job_id,
                pub_state,
                stage=stage_name,
                device=resolved_device,
                device_name=device_name,
                progress=progress,
                message=clean_msg,
                frame=frame,
                total_frames=total_frames,
                error=error,
            )

        nedo_runner._write_status = _wrapped_write_status  # type: ignore[assignment]
        try:
            res = nedo_runner.run_job_dir(
                inbox_job_dir=inbox,
                outbox_job_dir=outbox,
                weights_path=(
                    _discover_local_weights(weights_path) if use_gpu_nedo else None
                ),
                mock_solve=(not use_gpu_nedo),
                checkpoint_dir=checkpoint_dir,
                cancel_flag_path=cancel_flag,
            )
        finally:
            nedo_runner._write_status = orig_write_status  # type: ignore[assignment]

        final_state = str(res.get("state", "done")) if isinstance(res, dict) else "done"
        if final_state == "cancelled":
            print(
                json.dumps(
                    {
                        "job_id": job_id,
                        "state": "cancelled",
                        "device": resolved_device,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            return 0

        print(
            json.dumps(
                {
                    "job_id": res.get("job_id", job_id) if isinstance(res, dict) else job_id,
                    "state": final_state,
                    "device": resolved_device,
                    "device_name": device_name,
                    "outputs": res.get("outputs", []) if isinstance(res, dict) else [],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return 0

    except KeyboardInterrupt:
        write_local_status(
            outbox,
            job_id,
            "cancelled",
            stage="cancelled",
            device=resolved_device,
            device_name=device_name,
            progress=0.0,
            message="Local solve interrupted by signal",
        )
        return 0
    except Exception as exc:
        if _ABORT_EVENT.is_set() or cancel_flag.is_file():
            write_local_status(
                outbox,
                job_id,
                "cancelled",
                stage="cancelled",
                device=resolved_device,
                device_name=device_name,
                progress=0.0,
                message="Local solve cancelled",
            )
            return 0
        traceback.print_exc(file=sys.stderr)
        err_msg = f"{type(exc).__name__}: {exc}"
        write_local_status(
            outbox,
            job_id,
            "failed",
            stage="failed",
            device=resolved_device,
            device_name=device_name,
            progress=0.0,
            message=err_msg,
            error=err_msg,
        )
        return 1
    finally:
        _ACTIVE_CANCEL_FLAG = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python worker/local_runner.py",
        description="Run a NeDO Hybrid Physics job locally on GPU (CUDA) or CPU.",
    )
    parser.add_argument(
        "--job-dir",
        "--inbox-dir",
        dest="job_dir",
        type=Path,
        required=True,
        help="Input job directory containing job.npz and manifest.json (<work>/inbox/<job_id>).",
    )
    parser.add_argument(
        "--outbox-dir",
        type=Path,
        required=True,
        help="Output job directory for verified .pc2 caches, manifest.json, and status.json.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Compute device selection: auto (CUDA if available, else CPU), cuda, or cpu.",
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Optional path to upstream NeDO LearnedOptimizer checkpoint (.pt) for full CUDA solving.",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for intermediate resume checkpoints.",
    )
    parser.add_argument(
        "--cancel-flag",
        type=Path,
        default=None,
        help="Optional path to cancel.flag (defaults to <job-dir>/cancel.flag).",
    )
    parser.add_argument(
        "--mock-solve",
        action="store_true",
        help="Run deterministic NumPy/CPU pipeline without requiring torch/scipy (for offline tests).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    _install_signal_handlers()
    args = build_arg_parser().parse_args(argv)
    return run_local_job(
        job_dir=args.job_dir,
        outbox_dir=args.outbox_dir,
        device=args.device,
        weights_path=args.weights,
        checkpoint_dir=args.checkpoint_dir,
        cancel_flag_path=args.cancel_flag,
        mock_solve=bool(args.mock_solve),
    )


if __name__ == "__main__":
    raise SystemExit(main())
