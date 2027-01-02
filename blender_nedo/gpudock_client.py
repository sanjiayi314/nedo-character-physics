# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib Blender client for local GPU/CPU solving and GPUDock Colab bridging.

Zero external pip dependencies: Blender's embedded Python spawns either
`worker/local_runner.py` (for Local GPU/CPU solving) or `worker/gpudock_bridge.py`
(for GPUDock Colab Direct solving) as a background subprocess (with `CREATE_NO_WINDOW`
on Windows) so Blender's UI remains responsive and isolated.
"""

from __future__ import annotations

from contextlib import suppress
import importlib.util
import json
import os
import re
import time
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import bpy

from .amd_opencl_client import DEVICE as AMD_OPENCL_DEVICE, opencl_status, selected_local_device
from .properties import get_addon_preferences


def _load_secret_redaction():
    """Load pure-stdlib nedo_hybrid/secret_redaction.py without importing numpy/nedo_hybrid."""
    cached = sys.modules.get("_nedo_secret_redaction")
    if cached is not None:
        return cached
    addon_dir = Path(__file__).resolve().parent
    for candidate in (
        addon_dir / "_bundled_runtime" / "nedo_hybrid" / "secret_redaction.py",
        addon_dir.parent / "nedo_hybrid" / "secret_redaction.py",
    ):
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("_nedo_secret_redaction", candidate)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["_nedo_secret_redaction"] = mod
                spec.loader.exec_module(mod)
                return mod
    raise ImportError("Could not locate nedo_hybrid/secret_redaction.py")


# Shared report sanitization for local and remote solver diagnostics. Both the
# Blender operators, scripting API, and GPUDock bridge use these exact same functions.
_REDACTION = _load_secret_redaction()
_SECRET_KEY_SUBSTRINGS = _REDACTION._SECRET_KEY_SUBSTRINGS
_is_sensitive_key = _REDACTION._is_sensitive_key
_unique_sanitized_key = _REDACTION._unique_sanitized_key
_redact_url_userinfo = _REDACTION._redact_url_userinfo
_decode_flag_candidate = _REDACTION._decode_flag_candidate
_is_sensitive_cli_flag_arg = _REDACTION._is_sensitive_cli_flag_arg
_sanitize_sequence_items = _REDACTION._sanitize_sequence_items
_sanitize_json_structure = _REDACTION._sanitize_json_structure
_redact_secret_text = _REDACTION._redact_secret_text
_sanitize_env_payload = _REDACTION._sanitize_env_payload


def _open_private_log(log_path: Path):
    """Open a bridge/solver log file with owner-only 0o600 permissions on POSIX."""
    if os.name == "nt":
        return open(log_path, "w", encoding="utf-8")
    fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        if hasattr(os, "fchmod"):
            with suppress(OSError):
                os.fchmod(fd, 0o600)
        else:
            with suppress(OSError):
                os.chmod(log_path, 0o600)
        return os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        with suppress(OSError):
            os.close(fd)
        raise


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
    return 0


def resolve_gpudock_python(context: bpy.types.Context | None = None) -> str:
    """Auto-detect the local `gpudock-core` Python executable."""
    prefs = get_addon_preferences(context)
    candidates: list[Path] = []

    if prefs is not None:
        raw = (getattr(prefs, "gpudock_python_path", "") or "").strip()
        if raw:
            candidates.append(Path(bpy.path.abspath(raw)))

    env_py = os.environ.get("NEDO_GPUDOCK_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py))

    home = Path.home()
    if sys.platform == "win32":
        candidates.extend(
            [
                home / "AppData" / "Roaming" / "uv" / "tools" / "gpudock-core" / "Scripts" / "python.exe",
                home / "AppData" / "Local" / "uv" / "tools" / "gpudock-core" / "Scripts" / "python.exe",
            ]
        )
    else:
        candidates.extend(
            [
                home / ".local" / "share" / "uv" / "tools" / "gpudock-core" / "bin" / "python",
                home / ".local" / "share" / "uv" / "tools" / "gpudock-core" / "bin" / "python3",
            ]
        )

    for cli_name in ("gpudock-m0", "gpudock"):
        found = shutil.which(cli_name)
        if found:
            cli_dir = Path(found).resolve().parent
            for py_name in ("python.exe", "python", "python3"):
                candidates.append(cli_dir / py_name)

    for cand in candidates:
        try:
            if cand.is_file():
                return str(cand.resolve())
        except OSError:
            continue
    return ""


def _is_valid_nedo_repo(path: Path) -> bool:
    return (path / "worker" / "gpudock_bridge.py").is_file() and (
        path / "nedo_hybrid" / "runner.py"
    ).is_file()


def resolve_nedo_repo_dir(context: bpy.types.Context | None = None) -> str:
    """Locate the NeDO runtime root containing `worker/gpudock_bridge.py` and `nedo_hybrid/runner.py`.

    Priority:
    1. Explicit `NeDO Repo Folder` in Add-on Preferences.
    2. `NEDO_REPO_DIR` environment variable.
    3. Self-contained `_bundled_runtime` packaged inside the installed extension zip.
    4. Source checkout parent directory (when running directly from a git clone).
    5. Default user-home checkout (`~/nedo-character-physics`, legacy fallback `~/nedo_blender`).
    """
    prefs = get_addon_preferences(context)
    candidates: list[Path] = []

    if prefs is not None:
        raw = (getattr(prefs, "nedo_repo_dir", "") or "").strip()
        if raw:
            candidates.append(Path(bpy.path.abspath(raw)))

    env_repo = os.environ.get("NEDO_REPO_DIR", "").strip()
    if env_repo:
        candidates.append(Path(env_repo))

    addon_dir = Path(__file__).resolve().parent
    # Self-contained release zip runtime (no repo clone needed)
    candidates.append(addon_dir / "_bundled_runtime")
    # Running directly from source checkout
    candidates.append(addon_dir.parent)
    # Generic user-home fallbacks (new repo name first, legacy name supported)
    candidates.append(Path.home() / "nedo-character-physics")
    candidates.append(Path.home() / "nedo_blender")

    for cand in candidates:
        try:
            if _is_valid_nedo_repo(cand):
                return str(cand.resolve())
        except OSError:
            continue
    return ""


def _is_windows_store_python_stub(path: Path) -> bool:
    if sys.platform != "win32":
        return False
    low = str(path).lower().replace("/", "\\")
    return "\\microsoft\\windowsapps\\python" in low


def resolve_local_python(context: bpy.types.Context | None = None) -> str:
    """Resolve the local Python executable used for `LOCAL_SOLVE` mode.

    Priority:
    1. Explicit `local_python_path` in Add-on Preferences.
    2. `NEDO_LOCAL_PYTHON` environment variable.
    3. Active virtual / Conda environment (`VIRTUAL_ENV` / `CONDA_PREFIX`).
    4. System PATH `python3` / `python` (skipping Windows Store app-alias stubs).
    5. Blender's embedded `sys.executable` fallback.

    Preserves virtualenv symlink paths (`os.path.abspath`, NOT `.resolve()`) so
    Linux/macOS venvs retain their `pyvenv.cfg` site-packages.
    """
    prefs = get_addon_preferences(context)
    candidates: list[Path] = []

    if prefs is not None:
        raw = (getattr(prefs, "local_python_path", "") or "").strip()
        if raw:
            candidates.append(Path(bpy.path.abspath(raw)))

    env_py = os.environ.get("NEDO_LOCAL_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py))

    for env_var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        env_root = os.environ.get(env_var, "").strip()
        if not env_root:
            continue
        root = Path(env_root)
        if sys.platform == "win32":
            candidates.extend([root / "Scripts" / "python.exe", root / "python.exe"])
        else:
            candidates.extend([root / "bin" / "python3", root / "bin" / "python"])

    path_dirs = [p for p in os.environ.get("PATH", "").split(os.pathsep) if p]
    exe_names = ("python3.exe", "python.exe") if sys.platform == "win32" else ("python3", "python")
    for exe_name in exe_names:
        for pdir in path_dirs:
            cand = Path(pdir) / exe_name
            if _is_windows_store_python_stub(cand):
                continue
            candidates.append(cand)
        found = shutil.which(exe_name)
        if found:
            cand = Path(found)
            if not _is_windows_store_python_stub(cand):
                candidates.append(cand)

    if sys.executable:
        candidates.append(Path(sys.executable))

    for cand in candidates:
        try:
            if cand.is_file():
                return os.path.abspath(str(cand))
        except OSError:
            continue
    return ""


def resolve_local_work_dir(context: bpy.types.Context, settings, *, require_local: bool = False) -> str:
    """Resolve an isolated local work root (`inbox/` + `outbox/`) for `LOCAL_SOLVE` mode."""
    raw_cache = (getattr(settings, "cache_dir", "") or "").strip()
    if raw_cache:
        if raw_cache.startswith("//") and not bpy.data.filepath:
            base = Path(tempfile.gettempdir()) / "nedo_local_work"
        else:
            root = Path(bpy.path.abspath(raw_cache))
            if require_local and (not root.is_absolute() or str(root).startswith(("\\\\", "//"))):
                raise ValueError("Choose a local AMD OpenCL Preview cache folder before submitting.")
            base = root.resolve() / "_local_work"
    else:
        base = Path(tempfile.gettempdir()) / "nedo_local_work"
    if require_local and str(base.resolve()).startswith(("\\\\", "//")):
        raise ValueError("AMD OpenCL Preview work folders cannot be on a network path.")
    base.mkdir(parents=True, exist_ok=True)
    return str(base)


_LOCAL_PROBE_CODE = r"""
import importlib.util, json, os, platform, sys
from pathlib import Path

def _pkg_ver(mod_name):
    if importlib.util.find_spec(mod_name) is None:
        return None
    try:
        mod = __import__(mod_name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return None

def _find_local_weights():
    env_w = os.environ.get("NEDO_WEIGHTS_PATH", "").strip()
    if env_w:
        cand = Path(env_w).expanduser()
        if cand.is_file():
            return str(cand.resolve())
    search_dirs = []
    up_dir = os.environ.get("NEDO_UPSTREAM_DIR", "").strip()
    if up_dir:
        search_dirs.append(Path(up_dir) / "checkpoints")
    repo_dir = os.environ.get("NEDO_PROBE_REPO_DIR", "").strip()
    if repo_dir:
        search_dirs.append(Path(repo_dir) / "checkpoints")
    search_dirs.append(Path.home() / "nedo" / "checkpoints")
    for cdir in search_dirs:
        if cdir.is_dir():
            pts = sorted(cdir.glob("*.pt"), reverse=True)
            if pts:
                return str(pts[0].resolve())
    return ""

weights_path = _find_local_weights()
info = {
    "python": sys.executable,
    "python_version": platform.python_version(),
    "numpy": _pkg_ver("numpy"),
    "scipy": _pkg_ver("scipy"),
    "torch": None,
    "cuda_available": False,
    "gpu_name": "",
    "cuda_version": None,
    "pytetwild": _pkg_ver("pytetwild"),
    "wildmeshing": _pkg_ver("wildmeshing"),
    "warp": _pkg_ver("warp"),
    "nedo": importlib.util.find_spec("nedo") is not None,
    "has_weights": bool(weights_path),
    "weights_path": weights_path,
}
try:
    import torch
    info["torch"] = str(getattr(torch, "__version__", "installed"))
    info["cuda_version"] = getattr(getattr(torch, "version", None), "cuda", None)
    cuda_ok = bool(torch.cuda.is_available())
    info["cuda_available"] = cuda_ok
    if cuda_ok:
        try:
            info["gpu_name"] = str(torch.cuda.get_device_name(0))
        except Exception:
            info["gpu_name"] = "CUDA GPU"
except Exception:
    pass

print(json.dumps(info, ensure_ascii=False), flush=True)
""".strip()


def probe_local_env(
    context: bpy.types.Context | None = None,
    *,
    timeout: float = 15.0,
) -> tuple[bool, str, dict[str, object]]:
    """Fast subprocess diagnostic of local Python (`torch`, CUDA, GPU, `numpy`, `scipy`, mesher)."""
    prefs = get_addon_preferences(context)
    device_pref = selected_local_device(prefs)
    if device_pref == AMD_OPENCL_DEVICE:
        result = opencl_status(prefs)
        return result.ready, result.message, {
            "ok": result.ready, "requested_device": device_pref,
            "solver_mode": "amd_opencl", "preview_state": result.state,
            "full_gpu_nedo": False,  # Do not identify an AMD probe as the NVIDIA CUDA path.
        }

    py_exe = resolve_local_python(context)
    repo_dir = resolve_nedo_repo_dir(context)

    if not py_exe:
        msg = "Local Python not found. Set 'Local Python' in NeDO Add-on Preferences."
        return False, msg, {"ok": False, "error": msg, "requested_device": device_pref}

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    if repo_dir:
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_dir}{os.pathsep}{prev_pp}" if prev_pp else repo_dir
        env["NEDO_PROBE_REPO_DIR"] = repo_dir

    try:
        proc = subprocess.run(
            [py_exe, "-c", _LOCAL_PROBE_CODE],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=_subprocess_creationflags(),
        )
    except subprocess.TimeoutExpired:
        msg = f"Local environment probe timed out after {timeout:.0f}s."
        return False, msg, {"ok": False, "error": msg, "python_resolved": py_exe}
    except Exception as exc:
        msg = f"Failed to probe local Python: {exc}"
        return False, msg, {"ok": False, "error": msg, "python_resolved": py_exe}

    parsed: dict[str, object] | None = None
    raw_out = (proc.stdout or "").strip()
    if raw_out:
        for line in reversed(raw_out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    data = json.loads(line)
                    if isinstance(data, dict):
                        parsed = data
                        break
                except json.JSONDecodeError:
                    pass

    if parsed is None:
        err_tail = (proc.stderr or raw_out or f"exit code {proc.returncode}").strip()[:300]
        msg = f"Local env probe failed: {err_tail}"
        return False, msg, {"ok": False, "error": err_tail, "python_resolved": py_exe}

    missing = [pkg for pkg in ("torch", "scipy", "numpy") if not parsed.get(pkg)]
    has_cuda = bool(parsed.get("cuda_available"))
    gpu_name = str(parsed.get("gpu_name") or "").strip()
    mesher = (
        "wildmeshing"
        if parsed.get("wildmeshing")
        else ("pytetwild" if parsed.get("pytetwild") else "scipy-tet")
    )

    has_nedo_pkg = bool(parsed.get("nedo"))
    has_warp_pkg = bool(parsed.get("warp"))
    has_weights = bool(parsed.get("has_weights"))
    has_nedo_gpu = bool(has_nedo_pkg and has_warp_pkg and has_weights)
    full_gpu_ready = bool(has_cuda and device_pref != "CPU" and has_nedo_gpu)

    if missing:
        ok = False
        solver_mode = "missing_deps"
        msg = f"Missing {', '.join(missing)} — pip install {' '.join(missing)} (or use Colab Direct)"
    elif device_pref == "CPU":
        ok = False
        solver_mode = "cpu_unsupported"
        msg = (
            "CPU cannot run real NeDO physics (requires NVIDIA CUDA + Warp/Triton) "
            "— switch Mode to Colab Direct (GPUDock)"
        )
    elif not has_cuda:
        ok = False
        solver_mode = "cuda_unavailable"
        msg = (
            "No NVIDIA CUDA GPU detected — real NeDO physics requires CUDA "
            "(switch Mode to Colab Direct in Step 3)"
        )
    elif full_gpu_ready:
        ok = True
        solver_mode = "gpu_nedo"
        label = gpu_name or "CUDA GPU"
        msg = f"CUDA NeDO Ready: {label} (NeDO Warp + .pt weights, {mesher})"
    else:
        ok = False
        solver_mode = "missing_nedo_stack"
        missing_gpu_parts: list[str] = []
        if not has_nedo_pkg:
            missing_gpu_parts.append("upstream nedo")
        if not has_warp_pkg:
            missing_gpu_parts.append("warp-lang")
        if not has_weights:
            missing_gpu_parts.append("weights .pt")
        msg = (
            f"CUDA ({gpu_name or 'GPU'}) missing {', '.join(missing_gpu_parts)} "
            "— install locally or use Colab Direct (GPUDock)"
        )

    parsed["ok"] = ok
    parsed["full_gpu_nedo"] = full_gpu_ready
    parsed["solver_mode"] = solver_mode
    parsed["message"] = msg
    parsed["missing"] = missing
    parsed["requested_device"] = device_pref
    parsed["python_resolved"] = py_exe
    parsed["repo_dir"] = repo_dir
    return ok, msg, parsed


def spawn_local_solve_subprocess(
    context: bpy.types.Context,
    settings,
    inbox_job_dir: Path,
    outbox_job_dir: Path,
    *,
    device: str | None = None,
    weights_path: str | Path | None = None,
    mock_solve: bool = False,
) -> tuple[subprocess.Popen, Path]:
    """Launch `worker/local_runner.py` in a non-blocking background subprocess."""
    prefs = get_addon_preferences(context)
    raw_dev = device if device is not None else selected_local_device(prefs)
    device_arg = str(raw_dev or "auto").strip().lower()
    if device_arg == AMD_OPENCL_DEVICE.lower():
        raise RuntimeError("AMD OpenCL Preview must use the verified external worker, not the legacy local solver.")

    repo_dir = resolve_nedo_repo_dir(context)
    if not repo_dir:
        raise RuntimeError(
            "Cannot locate NeDO runtime (bundled runtime or repository containing worker/local_runner.py). "
            "Reinstall the NeDO extension zip or set 'NeDO Repo Folder' in Add-on Preferences."
        )

    runner_py = Path(repo_dir) / "worker" / "local_runner.py"
    if not runner_py.is_file():
        raise RuntimeError(
            f"Local solver runner not found at '{runner_py}'. "
            "Update your NeDO extension package or repository checkout."
        )

    if mock_solve:
        local_py = sys.executable
    else:
        local_py = resolve_local_python(context)
        if not local_py:
            raise RuntimeError(
                "Local Python not found. Set 'Local Python' in Edit -> Preferences -> "
                "Add-ons -> NeDO Character Physics."
            )

    if device_arg not in ("auto", "cuda", "cpu"):
        device_arg = "auto"

    outbox_job_dir.mkdir(parents=True, exist_ok=True)
    log_path = outbox_job_dir / "local_solve.log"
    cancel_flag = inbox_job_dir / "cancel.flag"

    cmd = [
        local_py,
        str(runner_py),
        "--job-dir",
        str(inbox_job_dir.resolve()),
        "--outbox-dir",
        str(outbox_job_dir.resolve()),
        "--device",
        device_arg,
        "--cancel-flag",
        str(cancel_flag.resolve()),
    ]
    if weights_path is not None and str(weights_path).strip():
        cmd.extend(["--weights", str(Path(weights_path).resolve())])
    if mock_solve:
        cmd.append("--mock-solve")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    popen_kwargs: dict[str, object] = {
        "cwd": repo_dir,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = _subprocess_creationflags() | int(
            getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)
        )
    else:
        popen_kwargs["start_new_session"] = True

    log_handle = _open_private_log(log_path)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            **popen_kwargs,
        )
    except Exception:
        log_handle.close()
        raise
    log_handle.close()
    return proc, log_path


def resolve_gpudock_work_dir(context: bpy.types.Context, settings) -> str:
    """Resolve an isolated local work root (`inbox/` + `outbox/`) for GPUDock Direct mode.

    Never reuses `settings.sync_dir` / `prefs.default_sync_dir` (which may be a Drive folder
    monitored by a separate remote Notebook watcher).
    """
    raw_cache = (getattr(settings, "cache_dir", "") or "").strip()
    if raw_cache:
        if raw_cache.startswith("//") and not bpy.data.filepath:
            base = Path(tempfile.gettempdir()) / "nedo_gpudock_work"
        else:
            base = Path(bpy.path.abspath(raw_cache)).resolve() / "_gpudock_work"
    else:
        base = Path(tempfile.gettempdir()) / "nedo_gpudock_work"
    base.mkdir(parents=True, exist_ok=True)
    return str(base)


def normalize_saved_runtime(value: object) -> str:
    """Match the bridge's normalized Colab resource grammar; reject malformed receipts."""
    raw = value.strip() if isinstance(value, str) else ""
    if ".." in raw or not re.fullmatch(r"(?:runtimes/)?[A-Za-z0-9][A-Za-z0-9._-]{0,127}", raw):
        return ""
    return raw if raw.startswith("runtimes/") else "runtimes/" + raw


def read_runtime_record(outbox_job_dir: Path | str | None) -> dict[str, object] | None:
    """Read `<outbox_job_dir>/runtime.json` as a dict, or return None if absent/invalid."""
    if outbox_job_dir is None:
        return None
    runtime_path = Path(outbox_job_dir) / "runtime.json"
    if not runtime_path.is_file():
        return None
    try:
        data = json.loads(runtime_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_kept_runtime(outbox_job_dir: Path | str | None) -> str:
    """Read the warm runtime name strictly when `kept_for_reuse` is True and not released."""
    data = read_runtime_record(outbox_job_dir)
    if data is None:
        return ""
    if data.get("kept_for_reuse") is not True:
        return ""
    if data.get("released") is not False or data.get("pending_create", False) is not False:
        return ""
    return str(data.get("runtime_name") or data.get("runtime_id") or "").strip()


def sync_warm_receipt(watcher, settings, msg, kind):
    """Only this direct job's confirmed terminal transition may change its saved handle."""
    outbox = watcher.outbox_job_dir
    if (watcher.execution_mode != "GPUDOCK_DIRECT" or outbox is None
            or msg.get("job_id") != watcher.job_id
            or Path(str(msg.get("outbox_dir") or "")) != outbox):
        return {}
    saved = str(getattr(settings, "reuse_remote_runtime", "") or "").strip()
    if saved != watcher.submitted_reuse_runtime.strip():
        return {}  # The artist has edited this field since submission.
    current = normalize_saved_runtime(saved)
    if saved and not current:
        return {}
    if (kind == "error" and current and msg.get("error_code") == "REUSE_RUNTIME_UNAVAILABLE"
            and msg.get("reuse_runtime_usable") is False and msg.get("invalid_reuse_runtime") == current):
        settings.reuse_remote_runtime = ""
        return {"cleared_reuse_runtime": saved, "error_code": "REUSE_RUNTIME_UNAVAILABLE"}
    rec = read_runtime_record(outbox)
    if not rec or rec.get("job_id") != watcher.job_id or rec.get("pending_create", False) is not False:
        return {}
    name = normalize_saved_runtime(rec.get("runtime_name") or rec.get("runtime_id"))
    if not name or (current and name != current):
        return {}
    if rec.get("released") is True and rec.get("kept_for_reuse", False) is False and current:
        settings.reuse_remote_runtime = ""
        return {"cleared_reuse_runtime": saved}
    if (kind == "done" and rec.get("kept_for_reuse") is True and rec.get("released") is False
            and (outbox / "done.flag").is_file()):
        settings.reuse_remote_runtime = name
        return {"kept_runtime_name": name}
    return {}


def _write_cancel_flag(inbox_job_dir: Path | None) -> bool:
    """Atomically write `<inbox_job_dir>/cancel.flag` so bridge/watcher tears down cleanly."""
    if inbox_job_dir is None:
        return False
    inbox_dir = Path(inbox_job_dir)
    if not inbox_dir.is_dir():
        return False

    cancel_flag = inbox_dir / "cancel.flag"
    payload = f"cancelled {time.time():.3f}\n"
    tmp_path = inbox_dir / f".cancel.flag.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with open(tmp_path, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, cancel_flag)
        return True
    except OSError:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        try:
            with open(cancel_flag, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            return True
        except OSError:
            return False


def read_unreleased_runtime(outbox_job_dir: Path | str | None, *, include_kept: bool = False) -> str:
    """Read the runtime name for cleanup, skipping successful warm runtimes by default."""
    if outbox_job_dir is None:
        return ""
    job_dir = Path(outbox_job_dir)
    data = read_runtime_record(job_dir)
    if data is None:
        return ""
    if bool(data.get("released", False)) and not bool(data.get("pending_create", False)):
        return ""
    if not include_kept and bool(data.get("kept_for_reuse", False)) and (job_dir / "done.flag").is_file():
        return ""
    return str(data.get("runtime_name") or data.get("runtime_id") or "").strip()


def spawn_release_runtime_detached(
    gpudock_py: str,
    bridge_py: str,
    runtime_name: str,
    *,
    sweep_seconds: float = 180.0,
) -> None:
    """Launch `--release-runtime <runtime_name> --sweep-seconds <sec>` detached from Blender."""
    py_exe = str(gpudock_py or "").strip()
    br_script = str(bridge_py or "").strip()
    rt_name = str(runtime_name or "").strip()
    if not py_exe or not br_script or not rt_name:
        return

    sweep = max(0.0, float(sweep_seconds))
    cmd = [
        py_exe,
        br_script,
        "--release-runtime",
        rt_name,
        "--sweep-seconds",
        f"{sweep:.1f}",
    ]
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    popen_kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
        "env": env,
    }
    if sys.platform == "win32":
        popen_kwargs["creationflags"] = (
            int(getattr(subprocess, "DETACHED_PROCESS", 0x00000008))
            | int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200))
            | int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))
        )
    else:
        popen_kwargs["start_new_session"] = True

    subprocess.Popen(cmd, **popen_kwargs)


def _run_bridge_json_command(
    context: bpy.types.Context | None,
    flag: str,
    *,
    timeout: float = 25.0,
) -> dict[str, object]:
    gpudock_py = resolve_gpudock_python(context)
    if not gpudock_py:
        return {
            "ok": False,
            "error": (
                "GPUDock Python not found. Set 'GPUDock Python' in NeDO Add-on Preferences "
                "(e.g. uv/tools/gpudock-core/Scripts/python.exe)."
            ),
        }

    repo_dir = resolve_nedo_repo_dir(context)
    if not repo_dir:
        return {
            "ok": False,
            "error": (
                "nedo-character-physics repository not found. Set 'NeDO Repo Folder' in Add-on Preferences."
            ),
        }

    bridge_py = Path(repo_dir) / "worker" / "gpudock_bridge.py"
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    try:
        proc = subprocess.run(
            [gpudock_py, str(bridge_py), flag],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            creationflags=_subprocess_creationflags(),
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"GPUDock bridge {flag} timed out after {timeout:.0f}s."}
    except Exception as exc:
        return {"ok": False, "error": f"Failed to run GPUDock bridge: {exc}"}

    raw_out = (proc.stdout or "").strip()
    if raw_out:
        # Parse last JSON line in case libraries emitted warnings earlier
        for line in reversed(raw_out.splitlines()):
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    data = json.loads(line)
                    if isinstance(data, dict):
                        return data
                except json.JSONDecodeError:
                    pass

    err_tail = (proc.stderr or raw_out or f"exit code {proc.returncode}").strip()
    return {"ok": False, "error": err_tail[:400]}


def check_gpudock_status(
    context: bpy.types.Context | None = None,
    *,
    timeout: float = 25.0,
) -> dict[str, object]:
    """Check GPUDock Colab auth, active runtimes, and eligible GPUs."""
    return _run_bridge_json_command(context, "--check", timeout=timeout)


def release_gpudock_runtimes(
    context: bpy.types.Context | None = None,
    *,
    timeout: float = 35.0,
) -> dict[str, object]:
    """Emergency teardown of all active Colab runtimes for the authenticated user."""
    return _run_bridge_json_command(context, "--release-all", timeout=timeout)


def spawn_gpudock_bridge(
    context: bpy.types.Context,
    settings,
    inbox_job_dir: Path,
    outbox_job_dir: Path,
    *,
    mock_bridge: bool = False,
    draft_mode: bool = False,
    keep_runtime: bool = False,
    reuse_runtime: str = "",
    max_reconnects: int = 5,
) -> tuple[subprocess.Popen, Path]:
    """Launch `worker/gpudock_bridge.py` in a non-blocking background subprocess.

    ``draft_mode``, ``keep_runtime``, ``reuse_runtime`` and ``max_reconnects`` map to the bridge's
    ``--draft``, ``--keep-runtime``, ``--reuse-runtime`` and ``--max-reconnects`` flags. The defaults
    (no draft, no warm runtime, 5 reconnects) match the bridge's own defaults.
    """
    repo_dir = resolve_nedo_repo_dir(context)
    if not repo_dir:
        raise RuntimeError(
            "Cannot locate nedo-character-physics repository (worker/gpudock_bridge.py). "
            "Set 'NeDO Repo Folder' in Edit -> Preferences -> Add-ons -> NeDO Character Physics."
        )

    if mock_bridge:
        # Offline mock-solve runs nedo_hybrid.runner locally (needs numpy, present in Blender's Python)
        gpudock_py = sys.executable
    else:
        gpudock_py = resolve_gpudock_python(context)
        if not gpudock_py:
            raise RuntimeError(
                "GPUDock Python not found. Install gpudock-core or set 'GPUDock Python' in "
                "NeDO Add-on Preferences."
            )

    prefs = get_addon_preferences(context)
    gpu_order = (
        getattr(prefs, "gpudock_gpu_order", "L4,A100,T4") if prefs is not None else "L4,A100,T4"
    )
    retry_s = float(getattr(prefs, "gpudock_retry_seconds", 30.0) if prefs is not None else 30.0)
    max_wait_m = float(
        getattr(prefs, "gpudock_max_wait_minutes", 15.0) if prefs is not None else 15.0
    )
    total_timeout_m = float(
        getattr(prefs, "gpudock_total_timeout_minutes", 90.0) if prefs is not None else 90.0
    )
    total_timeout_s = max(60.0, total_timeout_m * 60.0)

    bridge_py = Path(repo_dir) / "worker" / "gpudock_bridge.py"
    outbox_job_dir.mkdir(parents=True, exist_ok=True)
    log_path = outbox_job_dir / "bridge.log"
    cancel_flag = inbox_job_dir / "cancel.flag"

    cmd = [
        gpudock_py,
        str(bridge_py),
        "--inbox-dir",
        str(inbox_job_dir.resolve()),
        "--outbox-dir",
        str(outbox_job_dir.resolve()),
        "--repo-dir",
        str(Path(repo_dir).resolve()),
        "--gpu-order",
        str(gpu_order or "L4,A100,T4"),
        "--retry-interval",
        f"{retry_s:.1f}",
        "--max-wait-minutes",
        f"{max_wait_m:.1f}",
        "--total-timeout",
        f"{total_timeout_s:.1f}",
        "--cancel-flag",
        str(cancel_flag.resolve()),
    ]
    if mock_bridge:
        cmd.append("--mock-bridge")
    if draft_mode:
        cmd.append("--draft")
    if keep_runtime:
        cmd.append("--keep-runtime")
    reuse_name = str(reuse_runtime or "").strip()
    if reuse_name:
        cmd.extend(["--reuse-runtime", reuse_name])
    reconnects = int(max_reconnects)
    if reconnects < 0:
        raise ValueError(f"max_reconnects must be >= 0, got {max_reconnects!r}.")
    cmd.extend(["--max-reconnects", str(reconnects)])

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"

    log_handle = _open_private_log(log_path)
    try:
        proc = subprocess.Popen(
            cmd,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            cwd=repo_dir,
            env=env,
            creationflags=_subprocess_creationflags(),
        )
    except Exception:
        log_handle.close()
        raise
    # Parent can safely close its duplicate file descriptor; child inherited the OS handle.
    log_handle.close()
    return proc, log_path
